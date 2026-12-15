import math
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PointStamped, TwistStamped
import itertools

Q_SET_MAX_LEAD = 0.01  # [rad] how far the integrated velocity setpoint may lead the measured joint position (velocity mode)


def _ang_diff(a, b):
    """Signed smallest angle (a - b), wrapped to (-pi, pi]."""
    return math.atan2(math.sin(a - b), math.cos(a - b))

class ManipulatorController(Node):
    def __init__(self):
        """
        Joint controller for the UAM's 3-DOF arm(s).

        Drives one or more serial arms (q1, q2, q3 per arm) by streaming joint
        commands to the servo driver on /servo/in/state; joint feedback comes
        back on /servo/out/state.

        The controller is a two-stage pipeline:

          * Stage 1 (normalize) -- each of the four command interfaces is reduced
            to a joint-space reference, either a joint position target (q_cmd) or
            a joint velocity target (qdot_cmd), regardless of the servo mode.
          * Stage 2 (emit) -- the reference is converted to the field the active
            `servo_mode` requires, cross-converting when the reference type and
            the servo mode do not line up:

              servo_mode = 'velocity' (servos run their internal velocity loop):
                q_cmd    -> PD law qdot = kp*(q_cmd - q) - kd*qdot, zeroed within
                            `tolerance`, published on JointState.velocity
                qdot_cmd -> feedforward plus kp*(q_set - q), with q_set += qdot*dt
                            kept within Q_SET_MAX_LEAD of the measured pose, so
                            velocities below the servo resolution still add up to
                            motion; published on JointState.velocity
              servo_mode = 'position' (servos run their internal position loop):
                q_cmd    -> published straight through on JointState.position
                qdot_cmd -> integrated into a moving setpoint q_set += qdot*dt
                            (seeded from the measured pose, clamped to joint
                            limits), published on JointState.position

        Only the active field is filled; the other is left empty so that a
        servo_mode mismatch with the driver is detectable downstream.

        Each arm exposes four command interfaces (indexed by arm):
          * /manipulator/in/arm_<i>/joint/position  (JointState) -- target joint
            angles.
          * /manipulator/in/arm_<i>/joint/velocity  (JointState) -- joint rates.
          * /manipulator/in/arm_<i>/task/position   (PointStamped) -- an
            end-effector position [x, y, z] in the arm base frame, converted to a
            joint target via the analytic inverse kinematics.
          * /manipulator/in/arm_<i>/task/velocity   (PointStamped) -- an
            end-effector velocity, mapped to joint rates via the pseudo-inverse
            of the arm Jacobian.
          * /manipulator/in/arm_<i>/task/velocity_orientation (TwistStamped) --
            body x/y end-effector velocity (twist.linear.x/y) while holding the
            sensor-axis angle phi about body x (twist.angular.x, NaN = hold the
            angle at mode entry). Body z is left free. See velocity_orientation_ik.
        The most recent command wins; a position command clears any standing
        velocity command and vice versa.

        Each cycle (at `frequency` Hz) the node also publishes the measured
        end-effector pose and velocity from forward kinematics on
        /manipulator/out/arm_<i>/task/{position,velocity}.

        For multi-arm morphologies (n_arms > 1) a collision guard keeps opposed
        arms' base joints at least `minimum_pivot_distance` apart, measured as a
        wrapped angular distance so a wrap-around approach (one joint near +pi,
        the other near -pi) is caught. In velocity mode it scales down only the
        *closing* joint velocities (ramped over `pivot_ramp`); in position mode it
        pushes the two commanded base-joint setpoints symmetrically apart whenever
        they are within `minimum_pivot_distance`. Link geometry is set by
        `link_lengths`.

        TODO: Implement singularity guards and out of workspace guards (for position commands)
        """
        # Param definitions
        super().__init__('manipulator_controller')
        self.declare_parameter('frequency', 10.) # Hz
        self.declare_parameter('servo_mode', 'velocity') # 'position' or 'velocity' -- must match the servo driver
        self.declare_parameter('minimum_pivot_distance', 1.5) # rad
        self.declare_parameter('pivot_ramp', 1.0) # dimensionless
        self.declare_parameter('verbose', False) # boolean
        self.declare_parameter('n_arms', 1) # integer
        self.declare_parameter('kp', 2.0) # joint position control p gain (velocity mode only)
        self.declare_parameter('kd', 0.3) # joint position control d gain (velocity mode only)
        self.declare_parameter('tolerance', 0.2) # velocity-mode position tolerance
        self.declare_parameter('link_lengths', [0.12025, 0.336, 0.325])
        self.declare_parameter('k_phi', 2.0) # [1/s] orientation-hold gain (task/velocity_orientation)

        # Param grabbing
        self.frequency = self.get_parameter('frequency').get_parameter_value().double_value
        self.servo_mode = self.get_parameter('servo_mode').get_parameter_value().string_value
        self.min_pivot_distance = self.get_parameter('minimum_pivot_distance').get_parameter_value().double_value
        self.pivot_ramp = self.get_parameter('pivot_ramp').get_parameter_value().double_value
        self.verbose = self.get_parameter('verbose').get_parameter_value().bool_value
        self.n_arms = self.get_parameter('n_arms').get_parameter_value().integer_value
        self.kp = self.get_parameter('kp').get_parameter_value().double_value # Arm position control proportional gain
        self.kd = self.get_parameter('kd').get_parameter_value().double_value # Arm position control derivative gain
        self.tol = self.get_parameter('tolerance').get_parameter_value().double_value

        if self.servo_mode not in ('position', 'velocity'):
            self.get_logger().error(
                f"Invalid servo_mode '{self.servo_mode}', expected 'position' or 'velocity'. "
                f"Falling back to 'velocity'.")
            self.servo_mode = 'velocity'

        # Per-joint limits for the position-mode integrator, as FLAT length-(n_arms*3)
        # vectors indexed exactly like the servos (arm 0 joints 0..2, arm 1 joints
        # 3..5, ...), matching the driver's servos.min_angles/max_angles. Both limits
        # zero for a joint means no limit on that joint. Default: no limits anywhere.
        n_joints = self.n_arms * 3
        no_limits = [0.0] * n_joints
        self.declare_parameter('min_angles', no_limits)
        self.declare_parameter('max_angles', no_limits)
        min_angles = list(self.get_parameter('min_angles').get_parameter_value().double_array_value)
        max_angles = list(self.get_parameter('max_angles').get_parameter_value().double_array_value)
        if len(min_angles) != n_joints:
            self.get_logger().error(
                f"min_angles length {len(min_angles)} != n_arms*3 ({n_joints}); ignoring (no lower limits)")
            min_angles = no_limits
        if len(max_angles) != n_joints:
            self.get_logger().error(
                f"max_angles length {len(max_angles)} != n_arms*3 ({n_joints}); ignoring (no upper limits)")
            max_angles = no_limits

        self.arm_params = {
            'link_lengths': self.get_parameter('link_lengths').get_parameter_value().double_array_value,
            'min_angles': min_angles,
            'max_angles': max_angles,
            'k_phi': self.get_parameter('k_phi').get_parameter_value().double_value,
        }

        # Servo interface
        self.subscriber_servo = self.create_subscription(JointState, '/servo/out/state', self.callback_servo, 1)
        self.publisher_servo = self.create_publisher(JointState, '/servo/in/state', 1)

        # Controller interface
        self.task_pos_subscribers_ = []
        self.joint_pos_subscribers_ = []
        self.task_vel_subscribers_ = []
        self.joint_vel_subscribers_ = []
        self.task_vel_orientation_subscribers_ = []

        self.task_pos_publishers_ = []
        self.task_vel_publishers_ = []
        self.task_orientation_publishers_ = []
        self.arms = [Arm(i, self.arm_params) for i in range(self.n_arms)]
        for arm in self.arms:
            self.task_pos_subscribers_.append(self.create_subscription(PointStamped, '/manipulator/in/arm_'+str(arm.index)+'/task/position', arm.on_task_position, 10))
            self.joint_pos_subscribers_.append(self.create_subscription(JointState, '/manipulator/in/arm_'+str(arm.index)+'/joint/position', arm.on_joint_position, 10))
            self.task_vel_subscribers_.append(self.create_subscription(PointStamped, '/manipulator/in/arm_'+str(arm.index)+'/task/velocity', arm.on_task_velocity, 10))
            self.joint_vel_subscribers_.append(self.create_subscription(JointState, '/manipulator/in/arm_'+str(arm.index)+'/joint/velocity', arm.on_joint_velocity, 10))
            self.task_vel_orientation_subscribers_.append(self.create_subscription(TwistStamped, '/manipulator/in/arm_'+str(arm.index)+'/task/velocity_orientation', arm.on_task_velocity_orientation, 10))

            self.task_pos_publishers_.append(self.create_publisher(PointStamped, '/manipulator/out/arm_'+str(arm.index)+'/task/position', 10))
            self.task_vel_publishers_.append(self.create_publisher(PointStamped, '/manipulator/out/arm_'+str(arm.index)+'/task/velocity', 10))
            self.task_orientation_publishers_.append(self.create_publisher(PointStamped, '/manipulator/out/arm_'+str(arm.index)+'/task/orientation', 10))
        # Data
        self.servo_state = None
        self.last_time = None  # for measured-dt integration in position mode

        # Timer
        self.get_logger().info(f"Starting manipulator controller in '{self.servo_mode}' servo mode...")
        self.period = 1./self.frequency
        self.timer = self.create_timer(self.period, self.execute)

    def execute(self):
        if self.servo_state is None:
            return

        # Measured dt for the position-mode integrator. Guard against the first
        # cycle and against pathological gaps (use the nominal period instead).
        now = self.get_clock().now()
        if self.last_time is None:
            dt = self.period
        else:
            dt = (now - self.last_time).nanoseconds * 1e-9
            if dt <= 0.0 or dt > 1.0:
                dt = self.period
        self.last_time = now

        cmd_servo = [0.0] * self.n_arms * 3
        for arm in self.arms:
            if arm.q_cmd is None and arm.qdot_cmd is None:
                self.get_logger().warn(
                    f"[Arm {arm.index}] no command received yet", throttle_duration_sec=1)
            qvec = arm.compute_command(self.servo_mode, dt, self.kp, self.kd, self.tol)
            if len(qvec) == 3:
                cmd_servo[arm.joint_slice] = qvec
            else:
                self.get_logger().warn(f"[Manipulator] command for arm {arm.index} is not length 3: {len(qvec)}")

        # Publish command to servo driver node
        self.publish_servo_command(cmd_servo)

        # Publish most recent arm position and velocities
        for i, arm in enumerate(self.arms):
            arm.update()
            self.publish_arm_task_positions(i)
            self.publish_arm_task_velocities(i)
            self.publish_arm_task_orientation(i)

    def callback_servo(self, msg):
        """ Update the servo data
        """
        self.servo_state = msg
        for arm in self.arms:
            arm.q_present = msg.position[arm.joint_slice]
            arm.qdot_present = msg.velocity[arm.joint_slice]

    def publish_arm_task_positions(self, index):
            positions = self.arms[index].task_positions
            if len(positions) != 3:
                self.get_logger().warn("Position vector is not 3")
                return
            msg = PointStamped()
            msg.point.x, msg.point.y, msg.point.z = positions
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_pos_publishers_[index].publish(msg)

    def publish_arm_task_velocities(self, index):
            velocities = self.arms[index].task_velocities
            if len(velocities) != 3:
                self.get_logger().warn("Position vector is not 3")
                return
            msg = PointStamped()
            msg.point.x, msg.point.y, msg.point.z = velocities
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_vel_publishers_[index].publish(msg)

    def publish_arm_task_orientation(self, index):
            msg = PointStamped()
            msg.point.x = self.arms[index].task_orientation
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_orientation_publishers_[index].publish(msg)

    def publish_servo_command(self, cmd):
        if self.n_arms > 1:
            cmd = self.apply_collision_guard(cmd)

        msg = JointState()
        msg.name = ['q'+str(i) for i in range(len(cmd))]
        msg.header.stamp = self.get_clock().now().to_msg()
        # Fill ONLY the field the active servo mode uses; leave the other empty so
        # a servo_mode mismatch with the driver is detectable downstream.
        if self.servo_mode == 'velocity':
            msg.velocity = cmd
        else:  # position
            msg.position = cmd
        self.publisher_servo.publish(msg)

    def apply_collision_guard(self, cmd_servo):
        # Base-joint separation is an ANGLE, so it is measured on the circle (wrapped
        # to (-pi, pi]) -- a plain subtraction misreads a wrap-around approach (e.g.
        # +pi vs -pi, physically adjacent) as a wide-open ~2*pi gap and never fires.
        for a, b in itertools.combinations(self.arms, 2):
            if a.q_present is None or b.q_present is None:
                continue
            ia, ib = a.index * 3, b.index * 3
            d = _ang_diff(a.q_present[0], b.q_present[0])   # a relative to b, signed
            gap = abs(d)
            side = 1.0 if d >= 0.0 else -1.0                # +1: a sits on b's positive side

            if self.servo_mode == 'velocity':
                # Scale ONLY the closing component (the one that shrinks |d|) -> opening
                # stays at full speed. a closes moving -side; b closes moving +side.
                scale = float(np.clip((gap - self.min_pivot_distance) / self.pivot_ramp, 0.0, 1.0))
                if side * cmd_servo[ia] < 0.0:
                    cmd_servo[ia] *= scale
                if side * cmd_servo[ib] > 0.0:
                    cmd_servo[ib] *= scale
            else:  # position: keep the two COMMANDED setpoints >= min_pivot apart.
                # Clamp against each other (both are known here) and split the
                # correction symmetrically, so there is no one-cycle mutual lag.
                dc = _ang_diff(cmd_servo[ia], cmd_servo[ib])   # commanded separation, signed
                if abs(dc) < self.min_pivot_distance:
                    s = (1.0 if dc > 0.0 else -1.0) if dc != 0.0 else side
                    push = 0.5 * (self.min_pivot_distance - abs(dc))
                    cmd_servo[ia] += s * push
                    cmd_servo[ib] -= s * push
                    if a.q_set is not None:  # keep the integrator from winding up past the clamp
                        a.q_set[0] = cmd_servo[ia]
                    if b.q_set is not None:
                        b.q_set[0] = cmd_servo[ib]

        return cmd_servo

class Arm:
    def __init__(self, index, arm_params):
        self.index = index
        self.link_lengths = arm_params['link_lengths']
        self.joint_slice = slice(index*3, index*3+3)
        # This arm's slice of the flat, per-joint limit vectors.
        self.min_angles = arm_params['min_angles'][self.joint_slice]
        self.max_angles = arm_params['max_angles'][self.joint_slice]
        self.q_present = None
        self.q_cmd = None
        self.qdot_present = None
        self.qdot_cmd = None
        self.q_set = None  # integrated position setpoint for velocity commands (both servo modes)
        self.vo_cmd = None  # (vx, vy, phi_des) for the orientation-holding task velocity mode
        self.k_phi = arm_params['k_phi']

        self.task_positions = None
        self.task_velocities = None
        self.task_orientation = None

    def on_task_position(self, msg):
        solution = self.position_inverse_kinematics(target_position=[msg.point.x, msg.point.y, msg.point.z])
        if solution is not None:
            self.q_cmd = solution
            self.qdot_cmd = None
            self.q_set = None  # entering position intent; force the integrator to re-seed next time
            self.vo_cmd = None
        else:
            return

    def on_joint_position(self, msg):
        self.q_cmd = [msg.position[0], msg.position[1], msg.position[2]]
        self.qdot_cmd = None
        self.q_set = None  # entering position intent; force the integrator to re-seed next time
        self.vo_cmd = None

    def on_task_velocity(self, msg):
        solution = self.velocity_inverse_kinematics(target_velocity=[msg.point.x, msg.point.y, msg.point.z])
        if solution is not None:
            self.qdot_cmd = solution
            self.q_cmd = None
            self.vo_cmd = None

    def on_joint_velocity(self, msg):
        self.qdot_cmd = [msg.velocity[0], msg.velocity[1], msg.velocity[2]]
        self.q_cmd = None
        self.vo_cmd = None

    def on_task_velocity_orientation(self, msg):
        """Body x/y velocity with the sensor-axis angle phi held. NaN phi holds the
        angle latched when the mode was entered (or the last given setpoint)."""
        if self.q_present is None:
            return
        phi_des = msg.twist.angular.x
        if math.isnan(phi_des):
            phi_des = self.vo_cmd[2] if self.vo_cmd is not None else self.phi()
        self.vo_cmd = (msg.twist.linear.x, msg.twist.linear.y, phi_des)
        self.q_cmd = None

    def compute_command(self, servo_mode, dt, kp, kd, tol):
        """Stage 2: convert the current joint-space reference into the field the
        active servo mode needs. Always returns a length-3 list."""
        if self.vo_cmd is not None:  # orientation hold needs fresh feedback every cycle
            self.qdot_cmd = self.velocity_orientation_ik(*self.vo_cmd)
        if servo_mode == 'velocity':
            if self.q_cmd is not None and self.qdot_cmd is None:  # position intent -> PD
                qdot_cmd = []
                error = 0.
                for i in range(len(self.q_cmd)):
                    qdot_cmd.append(kp*(self.q_cmd[i] - self.q_present[i]) - kd*self.qdot_present[i])
                    error += abs(self.q_cmd[i] - self.q_present[i])**2
                if np.sqrt(error) <= tol:
                    qdot_cmd = [0.0 for _ in self.q_cmd]  # stop within epsilon
                return qdot_cmd
            elif self.qdot_cmd is not None:  # velocity intent -> feedforward + correction on the integrated setpoint
                # The servos resolve velocity in steps (0.024 rad/s at the horn) and drop anything below one, so a slow
                # command alone may never move a joint. Integrating it into q_set and closing the loop on that lets
                # small commands add up. q_set may lead the measured pose by at most Q_SET_MAX_LEAD: a blocked joint
                # (a tip pressing on an object) must not wind it up into extra push.
                if self.q_set is None:
                    self.q_set = list(self.q_present)  # seed from the measured pose
                qdot_out = []
                for i in range(len(self.q_set)):
                    self.q_set[i] += self.qdot_cmd[i] * dt
                    self.q_set[i] = min(max(self.q_set[i], self.q_present[i] - Q_SET_MAX_LEAD), self.q_present[i] + Q_SET_MAX_LEAD)
                    qdot_out.append(self.qdot_cmd[i] + kp*(self.q_set[i] - self.q_present[i]))
                return qdot_out
            else:  # no command yet -> stop
                return [0.0, 0.0, 0.0]
        else:  # position mode
            if self.qdot_cmd is not None:  # velocity intent -> integrate into a setpoint
                if self.q_set is None:
                    self.q_set = list(self.q_present)  # seed from the measured pose
                for i in range(len(self.q_set)):
                    self.q_set[i] += self.qdot_cmd[i] * dt
                self._clamp_to_limits(self.q_set)
                return list(self.q_set)
            elif self.q_cmd is not None:  # position intent -> passthrough
                return list(self.q_cmd)
            else:  # no command yet -> hold present pose
                return list(self.q_present)

    def _clamp_to_limits(self, q):
        """Clamp joint setpoints in place. Both limits zero for a joint = no limit."""
        for i in range(len(q)):
            if not (self.min_angles[i] == 0.0 and self.max_angles[i] == 0.0):
                q[i] = min(max(q[i], self.min_angles[i]), self.max_angles[i])

    def update(self):
        self.task_positions = self.position_forward_kinematics()
        self.task_velocities = self.velocity_forward_kinematics()
        self.task_orientation = self.phi()

    def position_forward_kinematics(self):
        q_1 = self.q_present[0]
        q_2 = self.q_present[1]
        q_3 = self.q_present[2]
        x_BS = -self.link_lengths[1]*np.sin(q_2) - self.link_lengths[2]*np.sin(q_2)*np.cos(q_3)
        y_BS = self.link_lengths[0]*np.sin(q_1) + self.link_lengths[1]*np.sin(q_1)*np.cos(q_2) + self.link_lengths[2]*np.sin(q_1)*np.cos(q_2)*np.cos(q_3) + self.link_lengths[2]*np.sin(q_3)*np.cos(q_1)
        z_BS = -self.link_lengths[0]*np.cos(q_1) - self.link_lengths[1]*np.cos(q_1)*np.cos(q_2) + self.link_lengths[2]*np.sin(q_1)*np.sin(q_3) - self.link_lengths[2]*np.cos(q_1)*np.cos(q_2)*np.cos(q_3)
        return [x_BS, y_BS, z_BS]

    def velocity_forward_kinematics(self):
        return self.jacobian() @ np.array(self.qdot_present)

    def position_inverse_kinematics(self, target_position:list, tol = 1e-9) -> list:
        if self.q_present is None:
            return None

        X = target_position[0]
        Y = target_position[1]
        Z = target_position[2]
        # Step 1: compute D
        S = X**2 + Y**2 + Z**2
        D = S - (self.link_lengths[0]**2 + self.link_lengths[1]**2 + self.link_lengths[2]**2)

        # Step 2: quadratic coefficients for u = cos(q3)
        a = 4 * self.link_lengths[2]**2 * (self.link_lengths[1]**2 - self.link_lengths[0]**2)
        b = -4 * self.link_lengths[1] * self.link_lengths[2] * (D + 2 * self.link_lengths[0]**2)
        c = D**2 - 4 * self.link_lengths[0]**2 * self.link_lengths[1]**2 + 4 * self.link_lengths[0]**2 * X**2

        solutions = []

        # Step 3: solve quadratic
        if abs(a) < tol:  # degenerate to linearf
            if abs(b) < tol:
                return None  # no equation to solve
            u_roots = [-c / b]
        else:
            disc = b**2 - 4*a*c
            if disc < -tol:
                return None  # no real solutions
            elif abs(disc) < tol:
                u_roots = [-b / (2*a)]
            else:
                sqrt_disc = math.sqrt(max(disc, 0.0))
                u_roots = [(-b + sqrt_disc) / (2*a),
                        (-b - sqrt_disc) / (2*a)]

        # Step 4: loop over cos(q3) solutions
        for u in u_roots:
            if abs(u) > 1 + 1e-9:
                continue  # invalid
            u = max(-1, min(1, u))  # clamp

            for s3_sign in [1, -1]:
                s3 = s3_sign * math.sqrt(max(0.0, 1 - u**2))
                C = self.link_lengths[1] + self.link_lengths[2] * u

                if abs(C) < tol:
                    continue  # singular, skip or handle separately

                # q2 from atan2 form
                num = -X
                den = (D - 2 * self.link_lengths[1] * self.link_lengths[2] * u) / (2 * self.link_lengths[0])
                q2 = math.atan2(num, den)

                # compute A, B
                A = self.link_lengths[0] + C * math.cos(q2)
                B = self.link_lengths[2] * s3

                # q1
                q1 = math.atan2(Y, -Z) - math.atan2(B, A)

                # q3
                q3 = math.atan2(s3, u)
                solutions.append((q1, q2, q3))

        # Step 5: Find lowest Euclidean distance solution
        lowest_diff = np.inf
        if not solutions:
            return None
        else:
            for solution in solutions:
                diff = np.linalg.norm(np.array(solution) - np.array(self.q_present[0:3]))
                if diff < lowest_diff:
                    lowest_diff = diff
                    best_solution = solution

        return best_solution

    def velocity_inverse_kinematics(self, target_velocity:list) -> list:
        if self.q_present is None:
            return

        jacobian = self.jacobian()

        # Evaluate jacobian
        jacobian_pinv = np.linalg.pinv(jacobian)
        joint_velocities = jacobian_pinv @ np.array(target_velocity)

        return joint_velocities.tolist()

    def phi(self):
        """Angle of the sensor axis z_S about body x (= q1 + q3 when q2 = 0).

        R_BS = Rx(q1) Ry(q2) Rx(q3), so z_S = [s2c3, -(c1s3 + s1c2c3), c1c2c3 - s1s3].
        """
        q1, q2, q3 = self.q_present[0:3]
        return math.atan2(math.cos(q1)*math.sin(q3) + math.sin(q1)*math.cos(q2)*math.cos(q3),
                          math.cos(q1)*math.cos(q2)*math.cos(q3) - math.sin(q1)*math.sin(q3))

    def phi_jacobian(self):
        """Gradient of phi w.r.t. q: [1, s2 s3 c3 / n, c2 / n], n = 1 - (s2 c3)^2.
        Singular only when z_S is parallel to body x (n = 0)."""
        q2, q3 = self.q_present[1], self.q_present[2]
        n = max(1.0 - (math.sin(q2)*math.cos(q3))**2, 1e-6)
        return np.array([1.0, math.sin(q2)*math.sin(q3)*math.cos(q3)/n, math.cos(q2)/n])

    def task_orientation_jacobian(self):
        """Task Jacobian for [vx, vy, phi_dot]: body z is the relinquished DOF."""
        J = self.jacobian()
        return np.vstack((J[0, :], J[1, :], self.phi_jacobian()))

    def velocity_orientation_ik(self, vx, vy, phi_des):
        """Joint rates for body x/y velocity with phi servoed to phi_des.

        Singular at q1 = +-pi/2 when q2 = 0 (shoulder horizontal).
        """
        J = self.task_orientation_jacobian()
        task = np.array([vx, vy, self.k_phi * _ang_diff(phi_des, self.phi())])
        return (np.linalg.pinv(J) @ task).tolist()

    def jacobian(self):
        jac = np.empty((3,3))
        q1 = self.q_present[0]
        q2 = self.q_present[1]
        q3 = self.q_present[2]

        # Evaluate jacobian
        jac[0,0]=0.0
        jac[0,1]=-self.link_lengths[1]*math.cos(q2) - self.link_lengths[2]*math.cos(q2)*math.cos(q3)
        jac[0,2]=self.link_lengths[2]*math.sin(q2)*math.sin(q3)
        jac[1,0]=self.link_lengths[0]*math.cos(q1) + self.link_lengths[1]*math.cos(q1)*math.cos(q2) - self.link_lengths[2]*math.sin(q1)*math.sin(q3) + self.link_lengths[2]*math.cos(q1)*math.cos(q2)*math.cos(q3)
        jac[1,1]=-self.link_lengths[1]*math.sin(q1)*math.sin(q2) - self.link_lengths[2]*math.sin(q1)*math.sin(q2)*math.cos(q3)
        jac[1,2]=-self.link_lengths[2]*math.sin(q1)*math.sin(q3)*math.cos(q2) + self.link_lengths[2]*math.cos(q1)*math.cos(q3)
        jac[2,0]=self.link_lengths[0]*math.sin(q1) + self.link_lengths[1]*math.sin(q1)*math.cos(q2) + self.link_lengths[2]*math.sin(q1)*math.cos(q2)*math.cos(q3) + self.link_lengths[2]*math.sin(q3)*math.cos(q1)
        jac[2,1]=self.link_lengths[1]*math.sin(q2)*math.cos(q1) + self.link_lengths[2]*math.sin(q2)*math.cos(q1)*math.cos(q3)
        jac[2,2]=self.link_lengths[2]*math.sin(q1)*math.cos(q3) + self.link_lengths[2]*math.sin(q3)*math.cos(q1)*math.cos(q2)
        return jac

def main():
    rclpy.init(args=None)
    manipulator_controller = ManipulatorController()
    rclpy.spin(manipulator_controller)

    # Destroy the node explicitly
    manipulator_controller.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
