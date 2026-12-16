import datetime
import numpy as np


from geometry_msgs.msg import TwistStamped, PoseStamped, PointStamped
from std_msgs.msg import Float64
from mission_director.base_classes.tactile_mission_director import TactileMissionDirector, run_mission

# TODO: Add enum class for state numbers

class PinchGraspMission(TactileMissionDirector):
    """Tactile pinch grasping mission.

    The flying version of the pinch grasp dry test (testing/pinch_grasp_dry_test.py): take off, grasp with the same
    approach and grasp control, then lift the object, fly it to a world position, hover, release, return home and land.
    """

    def __init__(self):
        super().__init__('mission_director')

        # --- Mission-graph constants (from the per-mission YAML) ---
        self.declare_parameter('im.takeoff_altitude', 1.5)  # [m]
        self.declare_parameter('im.pre_contact_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad] arm position during takeoff
        self.declare_parameter('im.pre_grasp_arm_position', [2.0943, 0.0, 1.0, -2.0943, 0.0, -1.0])
        self.declare_parameter('im.land_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad]
        # Transport: after the grasp is loaded, lift, fly to a world position and hover there, all while holding the grasp
        self.declare_parameter('im.grasp_hold_time', 1.0)           # [s] minimum time in control_grasp before lifting
        self.declare_parameter('im.lift_height', 0.5)               # [m] climb above the grasp position
        self.declare_parameter('im.lift_speed', 0.1)                # [m/s]
        self.declare_parameter('im.transport_position', [0.0, 0.0, -1.5])  # [m] x, y, z in the PX4 local frame (NED, z negative up)
        self.declare_parameter('im.transport_speed', 0.2)           # [m/s]
        self.declare_parameter('im.transport_hover_time', 3.0)      # [s] hover at the transport position before releasing

        # Make into parameters
        self.kp_force = 0.02        # [m/s/N] squeeze speed per newton of force error (mean of both tips)
        self.squeeze_force_ref = 4.0  # [N] final squeeze force the force target ramps up to
        self.approach_speed = 0.05   # [m/s] speed of each tip towards the object during the approach
        self.approach_phi = [-np.pi/2, np.pi/2]  # [rad] sensor-axis angle about body x per arm during the approach
        self.go_above_speed = 0.3   # [m/s] vehicle setpoint speed flying to above the object
        self.descend_speed = 0.1    # [m/s] vehicle setpoint speed descending onto the object
        self.go_home_speed = 0.3    # [m/s] vehicle setpoint speed flying back home

        self.line_alpha = 0.5       # low-pass coefficient of the squeeze direction, per control tick
        self.contact_loss_time = 0.2  # [s] how long either tip may report no contact before releasing
        self.min_tip_gap = 0.02     # [m] release when the tips are closer together than this along body y: the object is gone
        self.align_tolerance = 0.005  # [m] body y error of the tip midpoint below which the arms start closing
        self.aligned = False        # set once the tips are aligned with the object; the arms close from then on

        # Object orientation hold during the squeeze: opposite tangential tip motion turns the object back to the
        # face normal latched when the grasp first loaded. Only active once the object is lifted: on the support, its
        # friction holds the object while the tips wind up a tangential offset, which it then releases in one snap.
        self.k_rot = 2.5            # [1/s] commanded object rotation rate per rad of orientation error
        self.v_rot_max = 0.02       # [m/s] maximum tangential tip speed of the orientation hold
        self.rot_deadband = np.deg2rad(5.0)  # [rad] no orientation correction below this error

        # Squeeze loading: the force target ramps up from the force at first contact, and only while the object holds its
        # orientation, so the rotation disturbance (which grows with the squeeze force) builds no faster than the
        # orientation hold corrects it
        self.force_ramp_rate = 2.0  # [N/s] rate at which the force target rises
        self.ramp_gate = np.deg2rad(10.0)  # [rad] the force ramp pauses while the orientation error exceeds this
        self.grasp_load_timeout = 30.0  # [s] release if the grasp is not loaded (ready to lift) within this time

        # Lift gate: the grasp counts as loaded once the measured forces reach lift_force (mean, and each tip at least half
        # of it) with the object steady (rotation below settle_angle), uninterrupted for settle_time. Below the squeeze
        # force, which the force control only creeps up to; the force keeps ramping up to it during the lift.
        self.lift_force = 0.6 * self.squeeze_force_ref  # [N]
        self.settle_angle = np.deg2rad(10.0)  # [rad]
        self.settle_time = 0.3      # [s]
        self.settled_since = None   # time the grasp became loaded and steady; None while it is not

        self.grasp_n = None         # squeeze direction: inward normal of arm 0 on the object (unit)
        self.grasp_n_ref = None     # face normal latched when both tips first loaded: orientation to hold
        self.grasp_h = None         # [m] half the contact gap at the latch: lever arm of the tips about the object centre
        self.force_target = None    # [N] ramped squeeze force target
        self.lost_ticks = 0

        self.transport_phase = None  # control_grasp sub-phase: hold -> lift -> transport -> hover
        self.phase_start_time = None
        self.lift_position = None   # [m] lift target, set when the lift starts

        self.grasp_object_pose = None
        # self.grasp_object_pose = PoseStamped().pose
        # self.grasp_object_pose.position.x = 1.0
        # self.grasp_object_pose.position.y = 1.0
        # self.grasp_object_pose.position.z = -0.1

        self.sub_grasp_object = self.create_subscription(PoseStamped, "/mocap/grasp_object/pose", self.grasp_object_callback, 1)

        self.takeoff_altitude = self.get_parameter('im.takeoff_altitude').get_parameter_value().double_value
        self.pre_contact_arm_position = list(self.get_parameter('im.pre_contact_arm_position').get_parameter_value().double_array_value)
        self.pre_grasp_arm_position = list(self.get_parameter('im.pre_grasp_arm_position').get_parameter_value().double_array_value)
        self.land_arm_position = list(self.get_parameter('im.land_arm_position').get_parameter_value().double_array_value)
        self.grasp_hold_time = self.get_parameter('im.grasp_hold_time').get_parameter_value().double_value
        self.lift_height = self.get_parameter('im.lift_height').get_parameter_value().double_value
        self.lift_speed = self.get_parameter('im.lift_speed').get_parameter_value().double_value
        self.transport_position = list(self.get_parameter('im.transport_position').get_parameter_value().double_array_value)
        self.transport_speed = self.get_parameter('im.transport_speed').get_parameter_value().double_value
        self.transport_hover_time = self.get_parameter('im.transport_hover_time').get_parameter_value().double_value

        self.pre_grasp_tip_midpoint_B = self.tip_midpoint_B(self.pre_grasp_arm_position)  # [m] tip midpoint in the pre-grasp pose, body frame

        self.pub_log_vcmd = self.create_publisher(TwistStamped, "/log/vcmd", 10)
        self.pub_log_force_target = self.create_publisher(Float64, "/log/force_target", 10)  # [N] ramped squeeze force target
        self.pub_log_tip_error = self.create_publisher(PointStamped, "/log/tip_error", 10)  # [m] grasp point minus tip midpoint, body axes

        self.get_logger().info('Tactile Pinch Grasping mission initialized.')

    def execute(self):
        match self.FSM_state:
            case "entrypoint":
                self.state_entrypoint(next_state="arms_takeoff_position")

            case "arms_takeoff_position":
                self.state_move_arms_joint_position(q_des=self.pre_contact_arm_position, next_state="wait_for_arm_offboard")

            case "wait_for_arm_offboard":
                self.state_wait_for_arming(next_state="takeoff")

            case "takeoff":
                self.state_takeoff(target_altitude=self.takeoff_altitude, next_state="hover_takeoff")

            case "hover_takeoff":
                if not self.got_ref and not self.sim:
                    self.set_new_ssim_ref(True)  # set the current tactip image as the SSIM reference
                self.state_hover(duration_sec=2.0, next_state="go_above_object")

            case "go_above_object":
                # Behaviour: If there is a grasp object position on Mocap, go there and proceed. Else, stay in place and prepare for landing.
                next_state = "release"
                if self.grasp_object_pose == None:
                    self.get_logger().info("No grasp object pose known. Proceeding to state release.")
                    self.grasp_object_position = [self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z, self.vehicle_local_position.heading]
                else:
                    self.grasp_object_position = [self.grasp_object_pose.position.x, self.grasp_object_pose.position.y, self.grasp_object_pose.position.z - 1.0]
                    next_state = "descend_to_object"
                self.state_move_uam_to_position(target_position=self.grasp_object_position, next_state=next_state, speed=self.go_above_speed)

            case "descend_to_object":
                # Behaviour: If there is a grasp object position on Mocap, go there and proceed. Else, stay in place and prepare for landing.
                next_state = "release"
                if self.grasp_object_pose == None:
                    self.get_logger().info("No grasp object pose known. Proceeding to state release.")
                    self.grasp_object_position = [self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z, self.vehicle_local_position.heading]
                else:
                    # Put the tip midpoint of the pre-grasp pose on the object, with the vehicle's actual tilt and heading
                    self.grasp_object_position = list(self.grasp_point() - self.R_WB() @ self.pre_grasp_tip_midpoint_B)
                    self.publish_tip_error(self.pre_grasp_tip_midpoint_B)
                    next_state = "pre_grasp_config"
                self.state_move_uam_to_position(target_position=self.grasp_object_position, next_state=next_state, speed=self.descend_speed)

            case "pre_grasp_config":
                # Hold the tips' target on the object while the arms move
                self.publish_tip_error(self.pre_grasp_tip_midpoint_B)
                self.state_move_arms_joint_position(q_des=self.pre_grasp_arm_position, next_state="approach_grasp", state_number=24,
                                                    uam_target=self.grasp_point() - self.R_WB() @ self.pre_grasp_tip_midpoint_B,
                                                    uam_speed=self.descend_speed)

            case "approach_grasp":
                # Straight-line approach along body y, holding the end effectors horizontal (body z is free). An arm stops
                # when its tip touches; once both touch, control_grasp loads and stabilizes the grasp. The arms wait until the
                # tips are aligned with the object in body y, so that both touch at about the same time.
                next_state = "control_grasp"
                transition = False
                if abs(self.arm_task_positions_[0][1]) < 0.01 or abs(self.arm_task_positions_[1][1]) < 0.01:
                    self.get_logger().info("Transition by approach of center")
                    next_state = "release"
                    transition = True
                elif all(self.tactip_contact_):
                    self.get_logger().info("Both tips in contact")
                    transition = True
                # Keep the live tip midpoint on the object in body x and z (this also follows the tips' body z drift as
                # they close). Body y stays at the pre-grasp midpoint: once one tip stops on contact the live midpoint
                # shifts in y, and following it would push the vehicle sideways against the touching tip.
                p_tip_B = self.live_tip_midpoint_B() # Tip midpoint in body frame
                self.publish_tip_error(p_tip_B) # Log
                p_tip_B[1] = self.pre_grasp_tip_midpoint_B[1]
                if self.first_state_loop:
                    self.aligned = False
                if not self.aligned:
                    y_error = self.tip_error(p_tip_B)[1]
                    self.aligned = abs(y_error) < self.align_tolerance or not self.fcu_on  # without FCU the vehicle can't align
                    self.get_logger().info(f"[25] Aligning with the object, body y error {y_error*1000:.1f} mm", throttle_duration_sec=1.0)
                v0 = 0.0 if self.tactip_contact_[0] or not self.aligned else -self.approach_speed
                v1 = 0.0 if self.tactip_contact_[1] or not self.aligned else self.approach_speed
                self.state_move_arms_task_velocity_orientation(v_xy=[0.0, v0, 0.0, v1], phi_des=self.approach_phi,
                                                               uam_target=self.grasp_point() - self.R_WB() @ p_tip_B,
                                                               uam_speed=self.descend_speed,
                                                               transition=transition, next_state=next_state, state_number=25)

            case "control_grasp":
                # Squeeze along the object's face normal, with equal and opposite velocities, so the contact forces are
                # normal to the faces and need no friction. Arm parameter errors (lengths, flex) leave the tips slightly
                # out of opposition, and the resulting couple turns the object; nothing in the squeeze resists that.
                # So, from the moment both tips are loaded (the latch):
                #  - orientation hold: the face normal at the latch is the reference, and the tips move tangentially in
                #    opposite directions (dragging the faces by friction) to turn the object back to it. This closes the
                #    loop on the effect of the misalignment, so the misalignment itself need not be known. Active from the
                #    lift on only: on the support the object sticks, and the hold winds up and then snaps it over;
                #  - force ramp: the squeeze force target rises only while the object holds its orientation.
                # The grasp control runs unchanged through the transport phases (one state, so the latch is never reset):
                #  hold      - vehicle holds position until grasp_hold_time has passed and the measured forces have been
                #              loaded with the object steady for settle_time
                #  lift      - climb lift_height above the grasp position
                #  transport - fly to transport_position
                #  hover     - hover there for transport_hover_time, then release
                if self.rc_switch_flipped(8):  # left black switch: abort the grasp and raise the arms
                    self.get_logger().info("Grasp aborted by RC switch")
                    self.transition_to_state("release")
                    return
                c0, n0 = self.contact_line(0)
                c1, n1 = self.contact_line(1)
                contact_line = c1 - c0  # tip line, arm 0 -> arm 1
                contact_distance = np.linalg.norm(contact_line)
                f0, f1 = self.tactip_wrench_[0].force, self.tactip_wrench_[1].force
                mean_squeeze_force = (f0.z + f1.z)/2.
                n = n0 - n1  # the faces are parallel: average both inward normals
                n /= np.linalg.norm(n) # normalize

                if self.first_state_loop:
                    self.force_target = mean_squeeze_force  # the ramp starts from the force at first contact
                    self.lost_ticks = 0
                    self.grasp_n = n.copy()
                    self.grasp_n_ref = n.copy()
                    self.grasp_h = contact_distance/2.
                    self.transport_phase = "hold"
                    self.phase_start_time = datetime.datetime.now()
                    self.settled_since = None
                    self.get_logger().info(f"[30] Latched object normal {np.round(n, 2)}, contact gap {self.grasp_h*2000:.1f} mm, "
                                            f"force target {self.force_target:.2f} N")

                self.grasp_n += self.line_alpha * (n - self.grasp_n) # Low pass filter grasp_n
                self.grasp_n /= np.linalg.norm(self.grasp_n) # normalize grasp_n again

                # Orientation error: angle between the current and the latched normal. Rotation about the normal itself
                # (the grasp axis) can't be seen from the normals nor driven by the tips.
                rot_angle = self.calculate_angle(self.grasp_n, self.grasp_n_ref)

                # Force target: ramp up to the squeeze force while the object holds its orientation
                ramp_paused = rot_angle > self.ramp_gate
                if not ramp_paused:
                    self.force_target = min(self.squeeze_force_ref, self.force_target + self.force_ramp_rate/self.frequency)

                # Squeeze controller
                s = self.kp_force * (self.force_target - mean_squeeze_force)  # >0 closes the grasp
                v_b_cmd = np.zeros(6)
                v_b_cmd[0:3] = s * self.grasp_n # Command velocity in the direction of the desired exerted force
                v_b_cmd[3:6] = -s * self.grasp_n

                # Orientation hold: tangential tip velocities that turn the object at omega about its centre, if the faces
                # stick to the tips (slip or rolling only lowers the effect, never its sign). Needs normal force for friction.
                # Off while the object rests on its support (hold phase), and within the deadband.
                if self.transport_phase != "hold" and rot_angle > self.rot_deadband:
                    axis = np.cross(self.grasp_n, self.grasp_n_ref)  # turns the current normal onto the latched one
                    omega = self.k_rot * rot_angle * axis/np.linalg.norm(axis)
                    v_rot = np.cross(omega, -self.grasp_h*self.grasp_n)  # arm 0; arm 1 moves the opposite way
                    v_rot = v_rot * min(1.0, self.v_rot_max/max(np.linalg.norm(v_rot), 1e-9))
                    v_b_cmd[0:3] += v_rot
                    v_b_cmd[3:6] -= v_rot
                self.publish_vcmd(v_b_cmd)
                self.pub_log_force_target.publish(Float64(data=float(self.force_target)))

                self.lost_ticks = 0 if all(self.tactip_contact_) else self.lost_ticks + 1
                phase_elapsed = (datetime.datetime.now() - self.phase_start_time).total_seconds()

                # Transport phases: each sets the vehicle target; the grasp control above is the same in all of them
                transition = False
                uam_target, uam_speed = None, self.lift_speed
                if self.transport_phase == "hold":
                    settled = (mean_squeeze_force >= self.lift_force
                               and min(f0.z, f1.z) >= self.lift_force/2.
                               and rot_angle < self.settle_angle)
                    if not settled:
                        self.settled_since = None
                    elif self.settled_since is None:
                        self.settled_since = datetime.datetime.now()
                    loaded = self.settled_since is not None and \
                        (datetime.datetime.now() - self.settled_since).total_seconds() >= self.settle_time
                    if phase_elapsed > self.grasp_hold_time and loaded:
                        self.lift_position = self.hover_position[0:3] + np.array([0.0, 0.0, -abs(self.lift_height)])  # NED: up is -z
                        self.set_transport_phase("lift")
                    elif phase_elapsed > self.grasp_load_timeout:
                        self.get_logger().warn(f"[30] Grasp not loaded within {self.grasp_load_timeout:.0f} s, releasing without lifting.")
                        transition = True
                if self.transport_phase == "lift":
                    uam_target = self.lift_position
                    if self.uam_target_reached(uam_target):
                        self.set_transport_phase("transport")
                if self.transport_phase == "transport":
                    uam_target, uam_speed = self.transport_position, self.transport_speed
                    if self.uam_target_reached(uam_target):
                        self.set_transport_phase("hover")
                if self.transport_phase == "hover":
                    uam_target = self.transport_position
                    if (datetime.datetime.now() - self.phase_start_time).total_seconds() > self.transport_hover_time:
                        self.get_logger().info("[30] Transport done, releasing.")
                        transition = True

                self.get_logger().info(
                    f"[30] {self.transport_phase} {phase_elapsed:.1f} s | grasp force: {f0.z:.2f} N | {f1.z:.2f} N, "
                    f"target {self.force_target:.2f} N{' (paused)' if ramp_paused else ''}, object rotation {np.rad2deg(rot_angle):.1f} deg, "
                    f"contact_distance {contact_distance*1000:.1f} mm, setpoint {np.round(self.hover_position[0:3], 2)}", throttle_duration_sec=1.0)

                # Object gone: no contact, or the tips closer together than the object allows. The contact flags can stay on for
                # seconds after the object is gone; the gap (arm 0 is on the +y side, negative once the tips cross) reacts at once.
                tip_gap = self.arm_task_positions_[0][1] - self.arm_task_positions_[1][1]
                if self.lost_ticks > self.contact_loss_time * self.frequency or tip_gap < self.min_tip_gap:
                    self.get_logger().warn(f"[30] Object out of grasp during {self.transport_phase} (tip gap {tip_gap*1000:.1f} mm, "
                                           f"contact {self.tactip_contact_}). Transitioning to release.")
                    v_b_cmd[:] = 0.0
                    uam_target = None  # hold where we are
                    transition = True

                self.state_move_arms_task_velocity(pdot_des=v_b_cmd, transition=transition, next_state="release", state_number=30,
                                                   uam_target=uam_target, uam_speed=uam_speed, keep_setpoint=True)

            case "release":
                self.state_move_arms_joint_position(q_des=self.land_arm_position, next_state="go_to_home")

            case "go_to_home":
                self.state_move_uam_to_position(target_position=self.home_position, next_state="land", speed=self.go_home_speed)

            case "land":
                self.state_land(next_state="done")

            case "done":
                self.state_done(next_state="entrypoint")

            # --- Do not remove these states ---
            case "emergency":
                self.state_emergency()

            case _:
                self.get_logger().error(f"Unknown state: {self.FSM_state}")
                self.transition_to_state(new_state="emergency")

    def set_transport_phase(self, phase):
        self.get_logger().info(f"[30] Transport phase {self.transport_phase} -> {phase}")
        self.transport_phase = phase
        self.phase_start_time = datetime.datetime.now()

    def grasp_point(self) -> np.ndarray:
        """Grasp point (local NED): the object position latched from mocap."""
        p = self.grasp_object_pose.position
        return np.array([p.x, p.y, p.z])

    def live_tip_midpoint_B(self) -> np.ndarray:
        """Tip midpoint in the body frame from the measured joint positions; the pre-grasp one until those arrive."""
        q = self.servo_state.position
        if len(q) < 3*self.n_arms:
            return self.pre_grasp_tip_midpoint_B.copy()
        return self.tip_midpoint_B(q[0:3*self.n_arms])

    def tip_error(self, p_tip_B) -> np.ndarray:
        """Grasp point relative to the tip midpoint p_tip_B, in body axes, with the vehicle's actual position: the miss to
        expect if the tips closed now."""
        p_vehicle = np.array([self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z])
        return self.R_WB().T @ (self.grasp_point() - p_vehicle) - np.asarray(p_tip_B, dtype=float)

    def publish_tip_error(self, p_tip_B):
        """Log the tip error of the tip midpoint p_tip_B."""
        if self.grasp_object_pose is None:
            return
        e_B = self.tip_error(p_tip_B)
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "body"
        msg.point.x, msg.point.y, msg.point.z = float(e_B[0]), float(e_B[1]), float(e_B[2])
        self.pub_log_tip_error.publish(msg)

    def contact_line(self, arm):
        """Grasp line of an arm in contact: contact point and inward unit normal, in body frame."""
        pose = self.tactip_pose_[arm]
        P_BC = self.evaluate_P_BC(
            *self.servo_state.position[arm*3 : arm*3+3],
            np.deg2rad(pose.angular.x), np.deg2rad(pose.angular.y),
            pose.linear.x/1000., pose.linear.y/1000., pose.linear.z/1000.)
        return P_BC[:3, 3].copy(), -P_BC[:3, 2]  # inward normal is -z of the contact frame

    def calculate_angle(self, v1, v2, axis=None):
        """Angle between v1 and v2 in radians.

        Without `axis`: unsigned angle in [0, pi].
        With `axis` (normal of the plane of rotation): signed angle in (-pi, pi],
        positive for a right-handed rotation from v1 to v2 about `axis`.
        """
        v1 = np.asarray(v1, dtype=float)
        v2 = np.asarray(v2, dtype=float)
        cross = np.cross(v1, v2)
        dot = np.dot(v1, v2)

        if axis is None:
            return np.arctan2(np.linalg.norm(cross), dot)

        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        return np.arctan2(np.dot(cross, axis), dot)

    def publish_vcmd(self, vcmd):
        msg = TwistStamped()
        msg.twist.linear.x = vcmd[0]
        msg.twist.linear.y = vcmd[1]
        msg.twist.linear.z = vcmd[2]
        msg.twist.angular.x = vcmd[3]
        msg.twist.angular.y = vcmd[4]
        msg.twist.angular.z = vcmd[5]
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_log_vcmd.publish(msg)

    def grasp_object_callback(self, msg):
        if self.grasp_object_pose == None: # only assign first time
            self.grasp_object_pose = msg.pose



def main():
    run_mission(PinchGraspMission)


if __name__ == '__main__':
    main()
