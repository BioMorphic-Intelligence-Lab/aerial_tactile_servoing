import datetime

import numpy as np

from rclpy.node import Node
from std_msgs.msg import Int32
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PointStamped, TwistStamped

from px4_msgs.msg import TrajectorySetpoint
from px4_msgs.msg import OffboardControlMode
from px4_msgs.msg import VehicleCommand
from px4_msgs.msg import VehicleStatus
from px4_msgs.msg import VehicleOdometry
from px4_msgs.msg import VehicleLocalPosition
from px4_msgs.msg import RcChannels
from px4_msgs.msg import VehicleAttitude

from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

class UAMStateMachine(Node):
    def __init__(self, node_name: str):
        super().__init__(node_name)

        # Parameters
        self.declare_parameter('sm.frequency', 10.0)
        self.frequency = self.get_parameter('sm.frequency').get_parameter_value().double_value
        self.timer_period = 1.0 / self.frequency
        self.declare_parameter('sm.position_clip', 0.0)
        self.position_clip = self.get_parameter('sm.position_clip').get_parameter_value().double_value
        self.declare_parameter('sm.fcu_on', True)
        self.fcu_on = self.get_parameter('sm.fcu_on').get_parameter_value().bool_value
        self.declare_parameter('sm.sim', False)
        self.sim = self.get_parameter('sm.sim').get_parameter_value().bool_value
        self.declare_parameter('sm.n_arms', 1)
        self.n_arms = self.get_parameter('sm.n_arms').get_parameter_value().integer_value
        self.declare_parameter('sm.tolerance', 0.1)
        self.tolerance = self.get_parameter('sm.tolerance').get_parameter_value().double_value
        if self.sim:
            self.fcu_on = False  # In sim, FCU is always off

        self.get_logger().info(f"StateMachine node '{node_name}' initialized with params: \n"
                                f"frequency={self.frequency}, \n position_clip={self.position_clip}, \n fcu_on={self.fcu_on}, \n sim={self.sim}")

        # State machine publishers and subscribers
        self.pub_sm_state = self.create_publisher(Int32, '/md/state', 10)
        self.sub_sm_input = self.create_subscription(Int32, '/md/input', self.input_callback, 10)

        # Flight controller interfaces
        px4_qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.pub_vehicle_trajectory_setpoint = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', 10)
        self.pub_offboard_control_mode = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode',10)
        self.pub_vehicle_command = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', 10)

        self.sub_vehicle_status = self.create_subscription(VehicleStatus, '/fmu/out/vehicle_status_v4', self.vehicle_status_callback, px4_qos_profile)
        self.sub_vehicle_odometry = self.create_subscription(VehicleOdometry, '/fmu/out/vehicle_odometry', self.vehicle_odometry_callback, px4_qos_profile)
        self.sub_vehicle_local_position = self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position_v1', self.vehicle_local_position_callback, px4_qos_profile)
        self.sub_rc_channels = self.create_subscription(RcChannels, '/fmu/out/rc_channels', self.rc_callback, px4_qos_profile)
        self.sub_vehicle_attitude = self.create_subscription(VehicleAttitude, '/fmu/out/vehicle_attitude', self.vehicle_attitude_callback, px4_qos_profile)
        self.rc_channels_ = None  # latest normalized RC channel values (see ats_planner.py for the channel map)
        self.rc_edges_ = set()    # channels flipped up (rising edge) during the current state, consumed by rc_switch_flipped

        # Manipulator interfaces
        self.task_pos_publishers_ = []
        self.joint_pos_publishers_ = []
        self.task_vel_publishers_ = []
        self.joint_vel_publishers_ = []
        self.task_vel_orientation_publishers_ = []
        self.task_pos_subscribers_ = []
        self.task_vel_subscribers_ = []
        self.task_orientation_subscribers_ = []

        self.arm_task_positions_ = [None] * self.n_arms
        self.arm_task_velocities_ = [None] * self.n_arms
        self.arm_task_orientations_ = [None] * self.n_arms  # sensor-axis angle about body x [rad]
        for i in range(self.n_arms):
            self.task_pos_publishers_.append(self.create_publisher(PointStamped, '/manipulator/in/arm_'+str(i)+'/task/position', 10))
            self.joint_pos_publishers_.append(self.create_publisher(JointState, '/manipulator/in/arm_'+str(i)+'/joint/position', 10))
            self.task_vel_publishers_.append(self.create_publisher(PointStamped, '/manipulator/in/arm_'+str(i)+'/task/velocity', 10))
            self.joint_vel_publishers_.append(self.create_publisher(JointState, '/manipulator/in/arm_'+str(i)+'/joint/velocity', 10))
            self.task_vel_orientation_publishers_.append(self.create_publisher(TwistStamped, '/manipulator/in/arm_'+str(i)+'/task/velocity_orientation', 10))

            self.task_pos_subscribers_.append(self.create_subscription(
                PointStamped, '/manipulator/out/arm_'+str(i)+'/task/position', self._make_task_pos_callback(i), 10))
            self.task_vel_subscribers_.append(self.create_subscription(
                PointStamped, '/manipulator/out/arm_'+str(i)+'/task/velocity', self._make_task_vel_callback(i), 10))
            self.task_orientation_subscribers_.append(self.create_subscription(
                PointStamped, '/manipulator/out/arm_'+str(i)+'/task/orientation', self._make_task_orientation_callback(i), 10))
            
        self.sub_servo_states = self.create_subscription(JointState, '/servo/out/state', self.servo_state_callback, 10)

        # Attributes
        self.FSM_state = "entrypoint"
        self.counter = 0
        self.input_state = 0
        self.first_state_loop = True
        self.flying = False
        self.armed = False
        self.offboard = False
        self.takeoff_altitude = 1.5  # Default takeoff altitude
        self.vehicle_local_position = VehicleLocalPosition()
        self.vehicle_odometry = VehicleOdometry()
        self.vehicle_status = VehicleStatus()
        self.state_start_time = datetime.datetime.now()
        self.servo_state = JointState()
        self.home_position = np.zeros(4)  # x, y, z, heading
        self.hover_position = np.zeros(4)  # x, y, z, heading
        self.land_position = np.zeros(4)  # x, y, z, heading
        self.running_position = np.zeros(4)  # x, y, z, heading
        self.max_speed = 3.0 # Maximum platform speed for velocity setpoints
        self.last_setpoint = None  # x, y, z, yaw of the last published position setpoint

        # Low-passed roll and pitch [rad], for placing body-frame points (e.g. the arm tips) in the world. The vehicle tilts
        # to move, so the raw attitude would couple the setpoints that use it to the position controller's own motion; the
        # filter keeps only the steady tilt. None until the first attitude message (then R_WB assumes level flight).
        self.tilt_filter_tau = 1.0  # [s]
        self.tilt_filtered = None
        self.last_attitude_timestamp = None

    def publish_offboard_position_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.pub_offboard_control_mode.publish(msg)

    def publish_trajectory_position_setpoint(self, x: float, y: float, z: float, yaw: float, yawspeed: float = 0.):
        # If clipping is not zero, clip the position
        if self.position_clip > 0.1:
            x_clipped = np.clip(x, -self.position_clip+self.home_position[0], self.position_clip+self.home_position[0])
            y_clipped = np.clip(y, -self.position_clip+self.home_position[1], self.position_clip+self.home_position[1])
            z_clipped = np.clip(z, -self.position_clip, 0.0) # Negative up
            if (x != x_clipped) or (y != y_clipped) or (z != z_clipped):
                self.get_logger().warn(f"Position setpoint clipped to ({x_clipped:.2f}, {y_clipped:.2f}, {z_clipped:.2f}) from ({x:.2f}, {y:.2f}, {z:.2f})", throttle_duration_sec=1)
        else:
            x_clipped = x
            y_clipped = y
            z_clipped = z
        msg = TrajectorySetpoint()
        msg.position[0] = x_clipped
        msg.position[1] = y_clipped
        msg.position[2] = z_clipped
        msg.yaw = yaw
        msg.yawspeed=yawspeed
        self.last_setpoint = np.array([x_clipped, y_clipped, z_clipped, yaw], dtype=float)
        msg.timestamp = int(self.get_clock().now().nanoseconds/1000)
        self.pub_vehicle_trajectory_setpoint.publish(msg)

    def publish_trajectory_velocity_setpoint(self, vx: float, vy: float, vz: float, yawspeed: float, acceleration: list = None):
        # If clipping is not zero, clip the position
        if self.position_clip > 0.1:
            vx_max = min(self.max_speed, max(0.0, self.position_clip - abs(self.vehicle_odometry.position[0])))
            vy_max = min(self.max_speed, max(0.0, self.position_clip - abs(self.vehicle_odometry.position[1])))
            vz_max = min(self.max_speed, max(0.0, self.position_clip + self.vehicle_odometry.position[2]))
            vx_clipped = np.clip(vx, -vx_max, vx_max)
            vy_clipped = np.clip(vy, -vy_max, vy_max)
            vz_clipped = np.clip(vz, -vz_max, vz_max)
        else:
            vx_clipped = vx
            vy_clipped = vy
            vz_clipped = vz

        msg = TrajectorySetpoint()
        msg.position = [np.nan, np.nan, np.nan]
        msg.velocity[0] = vx_clipped
        msg.velocity[1] = vy_clipped
        msg.velocity[2] = vz_clipped
        if acceleration is not None:
            msg.acceleration[0] = acceleration[0]
            msg.acceleration[1] = acceleration[1]
            msg.acceleration[2] = acceleration[2]
        msg.yaw = np.nan
        msg.yawspeed = yawspeed
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.pub_vehicle_trajectory_setpoint.publish(msg)

    def transition_to_state(self, new_state='emergency'):
        if self.input_state != 0:
            self.get_logger().info('Manually triggered state transition')
            self.input_state = 0
        self.state_start_time = datetime.datetime.now() # Reset start time for next state
        self.first_state_loop = True # Reset first loop flag
        self.get_logger().info(f"[TRANSITION] {self.FSM_state} -> {new_state}")
        self.FSM_state = new_state
        self.counter = 0
        self.rc_edges_.clear()  # only switch flips made during the new state count

    def handle_state(self, state_number: int):
        self.publish_md_state(state_number)
        self.publish_offboard_position_mode()
        self.counter += 1

    def publish_md_state(self, state):
        msg = Int32()
        msg.data = state
        self.pub_sm_state.publish(msg)

    def sim_engage_offboard_mode(self):
        """Switch to offboard mode."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
        self.get_logger().info("Switching to offboard mode")

    def sim_arm_vehicle(self):
        """Send an arm command to the vehicle."""
        self.publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
        self.get_logger().info('Arm command sent')

    def publish_land_command(self):
        """Switch to Auto.Land and land at the current position."""
        self.publish_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.get_logger().info("Land command sent")

    def publish_vehicle_command(self, command, **params) -> None:
        """Publish a vehicle command."""
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = params.get("param1", 0.0)
        msg.param2 = params.get("param2", 0.0)
        msg.param3 = params.get("param3", 0.0)
        msg.param4 = params.get("param4", 0.0)
        msg.param5 = params.get("param5", 0.0)
        msg.param6 = params.get("param6", 0.0)
        msg.param7 = params.get("param7", 0.0)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.pub_vehicle_command.publish(msg)

    def publish_joint_pos(self, arm_index: int, q_des: list):
            if len(q_des) != 3:
                self.get_logger().warn("q_des into publish_joint_pos is not length 3! Not publishing.")
                return
            msg = JointState()
            msg.name = [f'q{arm_index*3+j+1}' for j in range(3)]
            msg.position = list(q_des)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.joint_pos_publishers_[arm_index].publish(msg)

    def publish_joint_vel(self, arm_index: int, qdot_des: list):
            if len(qdot_des) != 3:
                self.get_logger().warn("qdot_des into publish_joint_vel is not length 3! Not publishing.")
                return
            msg = JointState()
            msg.name = [f'q{arm_index*3+j+1}' for j in range(3)]
            msg.velocity = list(qdot_des)
            msg.header.stamp = self.get_clock().now().to_msg()
            self.joint_vel_publishers_[arm_index].publish(msg)

    #--------------------------------------------------------------------------
    # Callbacks
    #--------------------------------------------------------------------------
    def input_callback(self, msg: Int32):
        self.input_state = msg.data

    def vehicle_status_callback(self, msg: VehicleStatus):
        if msg.arming_state == VehicleStatus.ARMING_STATE_ARMED:
            self.armed = True
        else:
            self.armed = False

        if msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            self.offboard = True
        else:
            self.offboard = False

        if msg.latest_disarming_reason == VehicleStatus.ARM_DISARM_REASON_KILL_SWITCH:
            self.killed = True
        else:
            self.killed = False

        self.vehicle_status = msg
    
    def vehicle_odometry_callback(self, msg: VehicleOdometry):
        self.vehicle_odometry = msg

    def vehicle_local_position_callback(self, msg: VehicleLocalPosition):
        self.vehicle_local_position = msg

    def vehicle_attitude_callback(self, msg: VehicleAttitude):
        w, x, y, z = msg.q  # body FRD -> world NED
        tilt = np.array([np.arctan2(2.*(w*x + y*z), 1. - 2.*(x*x + y*y)),     # roll
                         np.arcsin(np.clip(2.*(w*y - z*x), -1., 1.))])         # pitch
        if self.tilt_filtered is None:
            self.tilt_filtered = tilt
        else:
            dt = max(0., (msg.timestamp - self.last_attitude_timestamp) * 1e-6)
            self.tilt_filtered += dt / (self.tilt_filter_tau + dt) * (tilt - self.tilt_filtered)
        self.last_attitude_timestamp = msg.timestamp

    def R_WB(self) -> np.ndarray:
        """Rotation body (FRD) -> world (NED) from the low-passed roll and pitch and the current heading. Level
        (heading only) until an attitude has been received, e.g. in dry tests."""
        roll, pitch = (0., 0.) if self.tilt_filtered is None else self.tilt_filtered
        yaw = self.vehicle_local_position.heading
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                         [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                         [-sp,   cp*sr,            cp*cr]])

    def _enter_uam_target(self):
        """Start the vehicle setpoint of a state with a uam_target from the last published setpoint, so it is continuous
        across states, or from the vehicle position if none was published yet."""
        if self.last_setpoint is not None:
            self.hover_position[0:3] = self.last_setpoint[0:3]

    def _step_to_uam_target(self, uam_target, uam_speed: float):
        """Step the vehicle setpoint (hover_position) towards uam_target at uam_speed [m/s]."""
        error = np.asarray(uam_target, dtype=float)[0:3] - self.hover_position[0:3]
        distance = np.linalg.norm(error)
        step = uam_speed / self.frequency
        self.hover_position[0:3] += error if distance <= step else error * step / distance
    
    def rc_callback(self, msg: RcChannels):
        threshold = 0.5
        if self.rc_channels_ is not None:
            for ch, value in enumerate(msg.channels):
                if self.rc_channels_[ch] <= threshold < value:
                    self.rc_edges_.add(ch)
        self.rc_channels_ = list(msg.channels)

    def rc_switch_flipped(self, channel: int) -> bool:
        """True once per flip of an RC switch up (rising edge) during the current state."""
        if channel in self.rc_edges_:
            self.rc_edges_.discard(channel)
            return True
        return False

    def servo_state_callback(self, msg: JointState):
        self.servo_state = msg

    def _make_task_pos_callback(self, index):
        def callback(msg: PointStamped):
            self.arm_task_positions_[index] = np.array([msg.point.x, msg.point.y, msg.point.z])
        return callback

    def _make_task_vel_callback(self, index):
        def callback(msg: PointStamped):
            self.arm_task_velocities_[index] = np.array([msg.point.x, msg.point.y, msg.point.z])
        return callback

    def _make_task_orientation_callback(self, index):
        def callback(msg: PointStamped):
            self.arm_task_orientations_[index] = msg.point.x
        return callback


    #--------------------------------------------------------------------------
    # State Machine state executors
    #--------------------------------------------------------------------------
    def state_entrypoint(self, next_state='emergency'):
        self.handle_state(state_number=0)
        self.home_position[0] = self.vehicle_local_position.x
        self.home_position[1] = self.vehicle_local_position.y
        self.home_position[2] = self.vehicle_local_position.z
        self.home_position[3] = self.vehicle_local_position.heading

        if (self.home_position[0] == 0.0 and self.home_position[1] == 0.0):        
            self.get_logger().info(f"[ENTRYPOINT] Waiting for position fix!, vehicle_x {self.vehicle_local_position.x:.4f}, vehicle_y {self.vehicle_local_position.y:.4f}", throttle_duration_sec=1)
        elif len(self.servo_state.position)==0:
            self.get_logger().info(f"[ENTRYPOINT] Got position fix but no servo state yet!", throttle_duration_sec=1)

        # State transition
        if (self.home_position[0] != 0.0 and self.home_position[1] != 0.0 and len(self.servo_state.position)>0):
            self.get_logger().info(f'Got position fix! \t x: {self.home_position[0]:.3f} [m] \t y: {self.home_position[1]:.3f} [m] \t {np.rad2deg(self.home_position[3]):.2f} [deg]')
            self.transition_to_state(new_state=next_state)
        elif self.input_state == 1 or (self.fcu_on==False and len(self.servo_state.position)>0):
            self.get_logger().info('Bypassing position fix wait')
            self.transition_to_state(new_state=next_state)

    def state_do_nothing(self, next_state='emergency', state_number :int=1):
        self.handle_state(state_number=state_number)
        self.get_logger().info('['+str(state_number)+'] Doing nothing... Publish 1 to continue \n ros2 topic pub --once /md/input std_msgs/msg/Int32 "{data: 1}"', throttle_duration_sec=5)

        # State transition
        if self.input_state == 1:
            self.transition_to_state(new_state=next_state)

    def state_wait_for_arming(self, next_state='emergency'):
        self.handle_state(state_number=3)
        self.publish_trajectory_position_setpoint(*self.home_position)

        self.get_logger().info('[3] Waiting for arming and offboard mode', throttle_duration_sec=1)

        if self.sim:
            if not self.offboard and self.counter%self.frequency==0:
                self.get_logger().info("[3] Sending sim offboard command")
                self.sim_engage_offboard_mode()
                self.counter = 0
            if not self.armed and self.offboard and self.counter%self.frequency==0:
                self.get_logger().info("[3] Sending sim arm command")
                self.sim_arm_vehicle()
                self.counter = 0

        # State transition
        if self.armed and not self.offboard:
            self.get_logger().info('[3] Armed but not offboard -- waiting', throttle_duration_sec=1)
        elif not self.armed and self.offboard:
            self.get_logger().info('[3] Not armed but offboard -- waiting', throttle_duration_sec=1)
        elif (self.armed and self.offboard) or self.input_state == 1:
            self.transition_to_state(new_state=next_state)

    def state_takeoff(self, target_altitude = 1.5, next_state='emergency'):
        self.handle_state(state_number=4)

        # First state loop
        if self.first_state_loop:
            self.takeoff_altitude = -abs(target_altitude)
            self.home_position[2] = self.takeoff_altitude
            self.get_logger().info(f'[4] Vehicle local position heading: {self.home_position[3]} rad')
            self.get_logger().info(f'[4] Takeoff z-coord: {self.home_position[2]} m')
            self.first_state_loop = False

        self.publish_trajectory_position_setpoint(*self.home_position)
        current_altitude = self.vehicle_local_position.z

        # State transition
        if not self.offboard and self.fcu_on:
            self.get_logger().info(f'Not in offboard mode, transitioning to emergency state. Offboard {self.offboard}, FCU {self.fcu_on}')
            self.transition_to_state('emergency')
        elif (abs(current_altitude)+0.1 > abs(self.home_position[2]) and abs(self.vehicle_local_position.heading-self.home_position[3])< 0.05) or self.input_state==1:
            self.transition_to_state(new_state=next_state)
            self.flying = True

    def state_land(self, landing_speed=0.5, next_state='emergency'):
        self.handle_state(state_number=5)

        # First state loop
        if self.first_state_loop:
            self.land_position[0] = self.vehicle_local_position.x
            self.land_position[1] = self.vehicle_local_position.y
            self.land_position[2] = self.vehicle_local_position.z
            self.land_position[3] = self.vehicle_local_position.heading
            self.publish_land_command()
            self.get_logger().info(f'[5] Landing from altitude: {self.land_position[2]} m at speed {landing_speed} m/s')
            self.first_state_loop = False

        # self.publish_trajectory_position_setpoint(*self.land_position)
        # self.land_position[2] += landing_speed / self.frequency  # Increase z (down) at landing speed

        # State transition
        if not self.offboard and self.fcu_on:
            self.transition_to_state('emergency')
        elif (self.vehicle_local_position.z >= -0.1 and self.land_position[2] > 0.5) or not self.armed or self.input_state==1:
            self.transition_to_state(new_state=next_state)
            self.flying = False

    def state_done(self, next_state='emergency'):
        self.handle_state(state_number = -1)
        self.get_logger().info(f"Mission completed successfully. Publish 1 on /md/input to go to state {next_state}", throttle_duration_sec=5.)
        if self.input_state == 1:
            self.transition_to_state(new_state=next_state)

    def state_hover(self, duration_sec: float, next_state='emergency'):
        self.handle_state(state_number=10)

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            self.get_logger().info(f'[5] Hovering at altitude: {self.hover_position[2]:.2f} m, yaw {self.hover_position[3]} for {duration_sec} seconds')
            self.first_state_loop = False

        # Keep publishing position at first state loop as position reference
        self.publish_trajectory_position_setpoint(*self.hover_position)
        self.get_logger().info(f'Hovering... {(datetime.datetime.now()-self.state_start_time).seconds:.1f}/{duration_sec} sec', throttle_duration_sec=1)

        # Publish arm velocity zero and keep current position
        for i in range(self.n_arms):
            self.publish_joint_pos(arm_index=i, q_des=self.servo_state.position[i*3:i*3+3])

        # State transition
        if not self.offboard and self.fcu_on:
            self.transition_to_state('emergency')
        elif (datetime.datetime.now()-self.state_start_time).seconds > duration_sec or self.input_state==1:
            self.transition_to_state(new_state=next_state)

    """ Move the arms to the specified joint positions 'q' using either servo position or velocity control mode. Always goes to a specified position
    using either servo position or servo velocity as the controlled variables.
    Args:
        q (list): Target joint positions for the arms.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        uam_target (list, optional): World position [x, y, z] (local NED) for the vehicle while the arms move. The vehicle
            setpoint starts at the last published setpoint and moves towards it at uam_speed. None publishes no vehicle
            setpoint (the flight controller holds the last one). Defaults to None.
        uam_speed (float, optional): Speed of the vehicle setpoint towards uam_target [m/s]. Defaults to 0.1.
    """
    def state_move_arms_joint_position(self, q_des: list, next_state='emergency', state_number :int=11,
                                       uam_target: list=None, uam_speed: float=0.1):
        self.handle_state(state_number=state_number)

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            if uam_target is not None:
                self._enter_uam_target()
            self.get_logger().info(f'[{state_number}] Hovering at altitude: {self.hover_position[2]:.2f} m while moving arms to states {q_des} in mode joint position')
            self.first_state_loop = False

        error = 0.
        dof = len(q_des)//self.n_arms
        for i in range(self.n_arms):
            self.publish_joint_pos(arm_index=i, q_des=q_des[i*3:i*3+3])
            error = max(error, max(abs(np.array(q_des[i*dof : (i+1)*dof]) - np.array(self.servo_state.position[i*dof : (i+1)*dof]))))

        if uam_target is not None:
            self._step_to_uam_target(uam_target, uam_speed)
            self.publish_trajectory_position_setpoint(*self.hover_position)
        
        self.get_logger().info(f"[{state_number}] q_des: {q_des}, servo_state: {self.servo_state.position} Total position error = {error} tolerance: {self.tolerance}", throttle_duration_sec=5.)

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif (len(self.servo_state.position) >= self.n_arms*dof and (error < self.tolerance)) or self.input_state == 1: # If error is small enough or input state is 1
            self.transition_to_state(new_state=next_state)

    """ Move arms to end-effector positions. Transitions automatically when positions are reached.
    Args:
        p_des (list): Target end-effector positions for the arms. Should be length 3*n_arms.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        state_number (int, optional): Manually specified state number. Defaults to 12.
    """
    def state_move_arms_task_position(self, p_des: list, next_state='emergency', transition: bool=False, state_number: int=12):
        self.handle_state(state_number=state_number)

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            self.get_logger().info(f'[{state_number}] Hovering at altitude: {self.hover_position[2]:.2f} m while moving arms to location {p_des} in mode task position')
            self.first_state_loop = False

        error = 0.
        feedback_ready = all(p is not None for p in self.arm_task_positions_)
        for i in range(self.n_arms):
            # publish
            msg = PointStamped()
            msg.point.x = p_des[i*3]
            msg.point.y = p_des[i*3+1]
            msg.point.z = p_des[i*3+2]
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_pos_publishers_[i].publish(msg)

            if feedback_ready:
                error += np.linalg.norm(np.array(p_des[i*3:i*3+3]) - self.arm_task_positions_[i])

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif (feedback_ready and error < self.tolerance) or self.input_state == 1 or transition:
            self.transition_to_state(new_state=next_state)

    """ Move arms by specifying joint velocities.
    Args:
        qdot_des (list): Target joint velocities for the arms. Should be length 3*n_arms.
        transition (bool, optional): Set to True to transition to the next state. Default False.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        state_number (int, optional): Manually specified state number. Defaults to 13.
    """
    def state_move_arms_joint_velocity(self, qdot_des: list, transition: bool=False, next_state='emergency', state_number: int=13):
        self.handle_state(state_number=state_number)

        if len(qdot_des) != self.n_arms*3:
            self.get_logger().error(f"[STATE {state_number}] Commanded joint velocities is not length {self.n_arms*3}. Terminating.")
            self.transition_to_state(new_state='emergency')
            return

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            self.get_logger().info(f'[{state_number}] Hovering at altitude: {self.hover_position[2]:.2f} m while moving arms to at speed {qdot_des} in mode joint velocity')
            self.first_state_loop = False

        dof = len(qdot_des)//self.n_arms
        for n in range(self.n_arms):
            # publish
            self.publish_joint_vel(arm_index=n, qdot_des=qdot_des[n*dof:(n+1)*dof])

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif transition or self.input_state == 1: # If error is small enough or input state is 1
            # Set all joint velocities to zero before exiting state
            for n in range(self.n_arms):
                self.publish_joint_vel(arm_index=n, qdot_des=[0.0 for x in range(dof)])
            self.transition_to_state(new_state=next_state)

    """ Move arms by specifying a linear end-effector xyz velocity.
    Args:
        pdot_des (list): Target end-effector velocities for the arms. Should be length 3*n_arms.
        transition (bool, optional): Set to True to transition to the next state. Default False.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        state_number (int, optional): Manually specified state number. Defaults to 14.
        uam_target (list, optional): World position [x, y, z] (local NED) to fly to while the arms move. The vehicle
            setpoint moves towards it at uam_speed. None holds the position the state was entered at. Defaults to None.
        uam_speed (float, optional): Speed of the vehicle setpoint towards uam_target [m/s]. Defaults to 0.1.
        keep_setpoint (bool, optional): Start from the last published vehicle setpoint instead of the vehicle position at
            entry, so the setpoint is continuous across states. Defaults to False.
    """
    def state_move_arms_task_velocity(self, pdot_des: list, transition: bool=False, next_state: str='emergency', state_number :int=14,
                                      uam_target: list=None, uam_speed: float=0.1, keep_setpoint: bool=False):
        self.handle_state(state_number=state_number)

        if len(pdot_des) != self.n_arms*3:
            self.get_logger().error(f"[STATE {state_number}] Commanded EE velocity is not length {self.n_arms*3}. Terminating.")
            self.transition_to_state(new_state='emergency')
            return

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            if keep_setpoint:
                self._enter_uam_target()
            self.get_logger().info(f'[{state_number}] Hovering at altitude: {self.hover_position[2]:.2f} m while moving arms to at speed {pdot_des} in mode task velocity')
            self.first_state_loop = False

        for i in range(self.n_arms):
            # publish
            msg = PointStamped()
            msg.point.x = pdot_des[i*3]
            msg.point.y = pdot_des[i*3+1]
            msg.point.z = pdot_des[i*3+2]
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_vel_publishers_[i].publish(msg)

        # Vehicle: step the setpoint towards the target at uam_speed, or hold the entry position
        if uam_target is not None:
            error = np.asarray(uam_target, dtype=float) - self.hover_position[0:3]
            distance = np.linalg.norm(error)
            step = uam_speed / self.frequency
            self.hover_position[0:3] += error if distance <= step else error * step / distance
        self.publish_trajectory_position_setpoint(*self.hover_position)

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif transition or self.input_state == 1: # If error is small enough or input state is 1
            # Set all joint velocities to zero before exiting state
            for n in range(self.n_arms):
                self.publish_joint_vel(arm_index=n, qdot_des=[0.0 for x in range(3)])
            self.transition_to_state(new_state=next_state)

    def uam_target_reached(self, uam_target: list, tolerance: float=0.1) -> bool:
        """True when the vehicle setpoint has reached uam_target and, with a flight controller, the vehicle is within
        tolerance [m] of it. Without one (sim, dry tests) the vehicle position never updates, so only the setpoint counts."""
        target = np.asarray(uam_target, dtype=float)
        if np.linalg.norm(target - self.hover_position[0:3]) > 1e-3:
            return False
        if not self.fcu_on:
            return True
        position = np.array([self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z])
        return np.linalg.norm(target - position) < tolerance


    """ Move arms with a body x/y end-effector velocity while holding the end-effector orientation.
    Body z is relinquished: the manipulator controller servoes x, y and the sensor-axis angle phi about
    body x. With q2 = 0 and zero x velocity the full end-effector orientation is held.
    Args:
        v_xy (list): Body x/y end-effector velocities [vx0, vy0, vx1, vy1, ...]. Length 2*n_arms.
        phi_des (list, optional): Sensor-axis angle about body x per arm [rad]. None (or NaN entries) holds the
            orientation the arm has when the state is entered. Defaults to None.
        uam_target (list, optional): World position [x, y, z] (local NED) for the vehicle while the arms move, e.g. one
            that keeps the end effectors at a world point. The vehicle setpoint starts at the last published setpoint
            and moves towards it at uam_speed. None holds the position the state was entered at. Defaults to None.
        uam_speed (float, optional): Speed of the vehicle setpoint towards uam_target [m/s]. Defaults to 0.1.
        transition (bool, optional): Set to True to transition to the next state. Default False.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        state_number (int, optional): Manually specified state number. Defaults to 16.
    """
    def state_move_arms_task_velocity_orientation(self, v_xy: list, phi_des: list=None, uam_target: list=None, uam_speed: float=0.1,
                                                  transition: bool=False, next_state: str='emergency', state_number: int=16):
        self.handle_state(state_number=state_number)

        if len(v_xy) != self.n_arms*2 or (phi_des is not None and len(phi_des) != self.n_arms):
            self.get_logger().error(f"[STATE {state_number}] v_xy must be length {self.n_arms*2} and phi_des length {self.n_arms}. Terminating.")
            self.transition_to_state(new_state='emergency')
            return

        # Run once when the state is called for the first time.
        if self.first_state_loop:
            self.hover_position[0] = self.vehicle_local_position.x
            self.hover_position[1] = self.vehicle_local_position.y
            self.hover_position[2] = self.vehicle_local_position.z
            self.hover_position[3] = self.vehicle_local_position.heading
            if uam_target is not None:
                self._enter_uam_target()
            self.get_logger().info(f'[{state_number}] Hovering at altitude: {self.hover_position[2]:.2f} m while moving arms at body xy speed {v_xy}, '
                                   f'orientation {"hold" if phi_des is None else phi_des}, vehicle target {"hold" if uam_target is None else np.round(uam_target, 3)}')
            self.first_state_loop = False

        for i in range(self.n_arms):
            msg = TwistStamped()
            msg.twist.linear.x = float(v_xy[i*2])
            msg.twist.linear.y = float(v_xy[i*2+1])
            msg.twist.angular.x = float('nan') if phi_des is None else float(phi_des[i])
            msg.header.stamp = self.get_clock().now().to_msg()
            self.task_vel_orientation_publishers_[i].publish(msg)

        if uam_target is not None:
            self._step_to_uam_target(uam_target, uam_speed)
        self.publish_trajectory_position_setpoint(*self.hover_position)

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif transition or self.input_state == 1:
            # Set all joint velocities to zero before exiting state (also ends the orientation-hold mode)
            for n in range(self.n_arms):
                self.publish_joint_vel(arm_index=n, qdot_des=[0.0 for x in range(3)])
            self.transition_to_state(new_state=next_state)

    """ Move the UAM to a specified position using position control mode until a transition condition is met.
    Args:
        target_position (list): Target position as [x, y, z, heading]. Heading is optional and will be kept constant if not provided.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
        speed (float, optional): Speed [m/s] at which the position setpoint moves towards the target. None sends the
            target directly, so PX4 closes the gap at its own velocity limits. Defaults to None.
    """
    def state_move_uam_to_position(self, target_position: list, next_state='emergency', speed: float=None):
        self.handle_state(state_number=15)

        # First state loop
        if self.first_state_loop:
            self.running_position[0] = self.vehicle_local_position.x
            self.running_position[1] = self.vehicle_local_position.y
            self.running_position[2] = self.vehicle_local_position.z
            self.get_logger().info(f'[15] Moving UAM to position: {target_position} at speed {speed} m/s')
            self.first_state_loop = False
        if len(target_position) == 3:
            target_position.append(self.vehicle_local_position.heading)  # Keep current heading if not provided
        if speed is None:
            self.publish_trajectory_position_setpoint(*target_position)
        else:
            # Step the setpoint towards the target at speed; heading goes to the target directly
            step_error = np.asarray(target_position[0:3], dtype=float) - self.running_position[0:3]
            distance = np.linalg.norm(step_error)
            step = speed / self.frequency
            self.running_position[0:3] += step_error if distance <= step else step_error * step / distance
            self.running_position[3] = target_position[3]
            self.publish_trajectory_position_setpoint(*self.running_position)
        # Calculate euclidean distance between current and target positions
        current_position = np.array([self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z, 
                                     self.vehicle_local_position.heading])
        target_pos = np.array(target_position)  # x, y, z
        error = np.linalg.norm(current_position - target_pos)
        self.get_logger().info(f'Current position: {current_position}, Target position: {target_pos}, Error: {error:.4f}', throttle_duration_sec=1)

        # State transition
        if not self.offboard and self.fcu_on and self.flying:
            self.transition_to_state('emergency')
        elif (error < 0.05) or self.input_state==1: # If error is small enough or input state is 1
            self.transition_to_state(new_state=next_state)

    """ 
    Approach a wall using position control mode until a transition condition is met.
    Args:
        approach_speed (float): Speed at which to approach the wall (m/s) defined in world frame.
        approach_heading (float, optional): Heading to maintain during approach in radians. If None, maintains current heading. Defaults to None.
        transition (bool): Condition to trigger state transition. Defaults to False.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
    """
    def state_approach_wall_position(self, approach_speed: list, approach_heading=None, transition: bool=False, next_state='emergency'):
        self.handle_state(state_number=21)

        # First state loop
        if self.first_state_loop:
            self.running_position[0] = self.vehicle_local_position.x
            self.running_position[1] = self.vehicle_local_position.y
            self.running_position[2] = self.vehicle_local_position.z
            if approach_heading is None:
                self.running_position[3] = self.vehicle_local_position.heading
                self.get_logger().info(f'[21] Approaching contact surface at {approach_speed} m/s \t {self.running_position[3]:.3f} rad (no heading provided)')
            else:
                self.running_position[3] = approach_heading
                self.get_logger().info(f'[21] Approaching contact surface at {approach_speed} m/s \t {self.running_position[3]:.3f} rad')
            self.first_state_loop = False

            if len(approach_speed) !=3:
                self.get_logger().error(f'Approach speed must be a list of 3 (vx, vy, vz). Got {approach_speed}')
                self.transition_to_state('emergency')
        
        # Update position setpoint
        self.running_position[0] += approach_speed[0] / self.frequency  # Increase x at approach
        self.running_position[1] += approach_speed[1] / self.frequency  # Increase y at approach
        self.running_position[2] += approach_speed[2] / self.frequency  # Increase z at approach
        self.get_logger().info(f'Approaching... XYZ setpoint: {self.running_position[0]:.2f}, {self.running_position[1]:.2f}, {self.running_position[2]:.2f} m', throttle_duration_sec=1)
        self.publish_trajectory_position_setpoint(
            self.running_position[0],
            self.running_position[1],
            self.running_position[2],
            self.running_position[3]
        )

        # State transition
        if not self.offboard and self.fcu_on:
            self.transition_to_state('emergency')
        elif transition or self.input_state==1:
            self.transition_to_state(new_state=next_state)

    def state_approach_wall_velocity(self, approach_speed: list, transition: bool=False, next_state='emergency'): # Better way is to command a negative z velocity on the end-effector and run it through the inverse kinematics
        self.handle_state(state_number=22)

        # First state loop
        if self.first_state_loop:
            self.get_logger().info(f'[22] Approaching contact surface at {approach_speed} (world Y-axis) m/s')
            self.first_state_loop = False
        
        # Update position setpoint
        self.get_logger().info(f'Approaching... : {self.vehicle_odometry.velocity[1]:.3f}/{approach_speed} m/s, {self.vehicle_odometry.position[1]:.2f}/{self.position_clip} m', throttle_duration_sec=1)
        self.publish_trajectory_velocity_setpoint(
            approach_speed[0],
            approach_speed[1],
            approach_speed[2],
            0.0
        )

        # State transition
        if not self.offboard and self.fcu_on:
            self.transition_to_state('emergency')
        elif transition or self.input_state==1:
            self.transition_to_state(new_state=next_state)
    
    """ Disengage from the wall by commanding a velocity away from the wall until a transition condition is met.
    Args:
        disengage_speed (float): Speed at which to disengage from the wall (m/s). Applied on body Y-axis.
        transition (bool): Condition to trigger state transition. Defaults to False.
        next_state (str, optional): Next state to transition to after completion. Defaults to 'emergency'.
    """
    def state_disengage_wall_velocity(self, disengage_speed: float, duration_sec: float=1.0, next_state='emergency'):
        self.handle_state(state_number=23)
        
        # First state loop
        if self.first_state_loop:
            self.get_logger().info(f'[23] Disengaging from contact surface at {disengage_speed} (body Y-axis) m/s')
            self.first_state_loop = False
        
        # Update position setpoint
        self.get_logger().info(f'Disengaging... ', throttle_duration_sec=1)
        self.publish_trajectory_velocity_setpoint(
            np.sin(self.vehicle_local_position.heading)*disengage_speed,
            -np.cos(self.vehicle_local_position.heading)*disengage_speed,
            0.0,
            0.0
        )

        # State transition
        if not self.offboard and self.fcu_on:
            self.transition_to_state('emergency')
        elif (datetime.datetime.now()-self.state_start_time).seconds > duration_sec or self.input_state==1:
            self.transition_to_state(new_state=next_state)

    def state_emergency(self):
        self.handle_state(state_number=-2)
        self.get_logger().warn("EMERGENCY STATE! No offboard mode.", throttle_duration_sec=1)

        q_emergency = [1.578, 0.0, -1.85, -1.578, 0.0, 1.85]
        for n in range(self.n_arms):
            self.publish_joint_pos(n, q_des=q_emergency[n*3:n*3+3])
