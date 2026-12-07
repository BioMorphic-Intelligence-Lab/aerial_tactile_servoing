import datetime
import numpy as np


from geometry_msgs.msg import TwistStamped, Vector3Stamped
from mission_director.base_classes.tactile_mission_director import TactileMissionDirector, run_mission

# TODO: Add enum class for state numbers

class PinchGraspMission(TactileMissionDirector):
    """Tactile pinch grasping dry test mission.


    """

    def __init__(self):
        super().__init__('mission_director')

        # --- Mission-graph constants (from the per-mission YAML) ---
        self.declare_parameter('im.takeoff_altitude', 1.5)  # [m]
        self.declare_parameter('im.pre_contact_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad] q1,q2,q3
        self.declare_parameter('im.pre_grasp_arm_position', [2.0943, 0.0, 1.0, -2.0943, 0.0, -1.0])
        self.declare_parameter('im.land_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad]


        # Make into parameters
        self.kp_shear = 0.02
        self.kp_drift = 0.01
        self.kp_force = 0.005
        self.squeeze_force_ref = 4.0
        self.min_separation = 0.005  # [m] contact points closer than this: nothing between the tips, stop squeezing
        self.approach_speed = 0.1
        self.approach_phi = [-np.pi/2, np.pi/2]  # [rad] sensor-axis angle about body x per arm during the approach: horizontal, facing inward
        self.approach_compensate_z = False  # move the drone with the arms' body z drift during the straight-line approach

        # Follower guidance field: attract to the grasp line, approach along it
        self.k_lat = 2.0            # [1/s] attraction to the grasp line
        self.v_app = 0.1            # [m/s] approach speed on the line
        self.w = 0.02               # [m] lateral error scale at which approach is allowed
        self.v_max = 0.15           # [m/s] speed cap, per arm
        self.leader_force_ref = 1.0  # [N] leader presses up to this force, never backs off
        self.leader_force_max = 3.0  # [N] above this the grasp is aborted (the leader cannot relieve force)
        self.k_leader = 0.02        # [m/s/N] leader force gain
        self.v_leader_max = 0.02    # [m/s] leader speed cap
        self.min_line_force = 0.5   # [N] below this the tactile normal is biased: don't update the line or move the follower
        self.load_time = 0.2        # [s] leader must be loaded this long before the follower moves
        self.line_alpha = 0.1       # low-pass coefficient of the grasp line
        self.follow_timeout = 15.0  # [s]
        self.contact_loss_time = 0.2  # [s] contact-loss debounce

        # Object orientation hold during the squeeze: opposite tangential tip motion turns the object back to the
        # face normal latched when the grasp first loaded
        self.k_rot = 2.0            # [1/s] object rotation rate per rad of orientation error
        self.rot_deadband = np.deg2rad(2.0)   # [rad] ignore smaller errors (normal estimate noise)
        self.v_rot_max = 0.02       # [m/s] tangential tip speed cap
        self.max_rot_error = np.deg2rad(20.0)  # [rad] object turned further than this: grasp lost, release (the TacTip angle estimate seems to saturate near 25 deg)

        # Leader is the arm that touches first; the other arm follows
        self.leader = 0
        self.line_c = None          # grasp line: leader contact point...
        self.line_n = None          # ...and inward contact normal (unit)
        self.grasp_n = None         # squeeze direction: inward normal of arm 0 on the object (unit)
        self.grasp_n_ref = None     # face normal latched when both tips first loaded: orientation to hold
        self.lost_ticks = 0
        self.loaded_ticks = 0

        self.takeoff_altitude = self.get_parameter('im.takeoff_altitude').get_parameter_value().double_value
        self.pre_contact_arm_position = list(self.get_parameter('im.pre_contact_arm_position').get_parameter_value().double_array_value)
        self.pre_grasp_arm_position = list(self.get_parameter('im.pre_grasp_arm_position').get_parameter_value().double_array_value)
        self.land_arm_position = list(self.get_parameter('im.land_arm_position').get_parameter_value().double_array_value)

        self.pub_log_vcmd = self.create_publisher(TwistStamped, "/log/vcmd", 10)
        self.pub_log_rot = self.create_publisher(Vector3Stamped, "/log/grasp_rot_error", 10)  # rotation vector [rad], body frame

        self.get_logger().info('Tactile Pinch Grasping mission initialized.')

    def execute(self):
        match self.FSM_state:
            case "entrypoint":
                self.state_entrypoint(next_state="pre_grasp_config")

            case "pre_grasp_config":
                self.state_move_arms_joint_position(q_des=self.pre_grasp_arm_position, next_state="wait", state_number=24)

            case "wait":
                if self.first_state_loop:
                    self.first_state_loop = False
                    if not self.sim:
                        self.set_new_ssim_ref(True) # Get new SSIM reference image
                self.state_do_nothing(next_state="approach_grasp")

            case "arms_pregrasp":
                self.state_move_arms_joint_position(q_des=self.pre_grasp_arm_position, next_state="approach_grasp")

            case "approach_grasp":
                # self.get_logger().info(f"{self.tactip_contact_}")
                next_state="emergency" # Placeholder, gets reassigned below
                if abs(self.arm_task_positions_[0][1]) < 0.01 or abs(self.arm_task_positions_[1][1]) < 0.01:
                    self.get_logger().info("Transition by approach of center")
                    next_state="release"
                    transition = True
                elif any(self.tactip_contact_):
                    self.leader = 0 if self.tactip_contact_[0] else 1
                    self.get_logger().info(f"Transition by contact on {self.leader}")
                    next_state="approach_follow"
                    transition = True
                else:
                    transition = False
                # Straight-line approach along body y, holding the end effectors horizontal (body z is free)
                self.state_move_arms_task_velocity_orientation(v_xy=[0.0, -self.approach_speed, 0.0, self.approach_speed], phi_des=self.approach_phi,
                                                               compensate_z=False, transition=transition, next_state=next_state, state_number=25)

            case "approach_follow":
                # Leader presses lightly; once it is loaded, the follower converges to its grasp line and approaches along it
                l, f = self.leader, 1 - self.leader
                if self.first_state_loop:
                    self.line_c, self.line_n = self.contact_line(l)
                    self.lost_ticks = 0
                    self.loaded_ticks = 0

                self.lost_ticks = 0 if self.tactip_contact_[l] else self.lost_ticks + 1
                leader_force = self.tactip_wrench_[l].force.z  # zero without contact
                if self.tactip_contact_[l] and leader_force > self.min_line_force:
                    c, n = self.contact_line(l)
                    if self.loaded_ticks == 0:  # newly loaded: replace the light-contact line
                        self.line_c, self.line_n = c, n
                    self.line_c += self.line_alpha * (c - self.line_c)
                    self.line_n += self.line_alpha * (n - self.line_n)
                    self.line_n /= np.linalg.norm(self.line_n)
                    self.loaded_ticks += 1
                else:
                    self.loaded_ticks = 0
                follow = self.loaded_ticks >= self.load_time * self.frequency

                v_f, e_perp = self.guidance_field(self.arm_task_positions_[f], self.line_c, self.line_n)
                v_cmd = np.zeros(6)
                v_cmd[l*3 : l*3+3] = min(self.v_leader_max, self.k_leader * max(0.0, self.leader_force_ref - leader_force)) * self.line_n
                if follow:
                    v_cmd[f*3 : f*3+3] = v_f
                self.publish_vcmd(v_cmd)
                self.get_logger().info(f"[26] Distance to grasp line: {np.linalg.norm(e_perp)*1000:.1f} mm, normal: {np.round(self.line_n, 2)}, leader force: {leader_force:.2f} N, following: {follow}", throttle_duration_sec=0.5)

                next_state = "control_grasp"
                transition = all(self.tactip_contact_)
                elapsed = (datetime.datetime.now() - self.state_start_time).total_seconds()
                if not transition and (self.lost_ticks > self.contact_loss_time * self.frequency or elapsed > self.follow_timeout):
                    self.get_logger().warn("Leader lost contact or follow timed out, retrying approach")
                    next_state = "approach_grasp"
                    transition = True
                if leader_force > self.leader_force_max and not all(self.tactip_contact_):
                    self.get_logger().warn(f"Leader force {leader_force:.2f} N too high, releasing")
                    v_cmd[:] = 0.0
                    next_state = "release"
                    transition = True
                self.state_move_arms_task_velocity(pdot_des=v_cmd, transition=transition, next_state=next_state, state_number=26)

            case "control_grasp": # TODO fly somewhere here
                # Squeeze along the object's face normal, with equal and opposite velocities, so the contact forces are
                # normal to the faces and need no friction. On its own this leaves the object's orientation free: the
                # couple from any offset between the tips turns it, and the squeeze direction follows. So the face normal
                # is latched when both tips first load, and the tips move tangentially in opposite directions (dragging
                # the faces by friction) to turn the object back to it.
                c0, n0 = self.contact_line(0)
                c1, n1 = self.contact_line(1)
                line = c1 - c0  # tip line, arm 0 -> arm 1
                separation = np.linalg.norm(line)
                f0, f1 = self.tactip_wrench_[0].force, self.tactip_wrench_[1].force
                mean_force = (f0.z + f1.z)/2.
                loaded = f0.z > self.min_line_force and f1.z > self.min_line_force

                if self.first_state_loop:
                    self.grasp_n = line/separation  # until both normals are reliable, squeeze along the tip line
                    self.grasp_n_ref = None
                    self.lost_ticks = 0
                if loaded:
                    n = n0 - n1  # the faces are parallel: average both inward normals
                    n /= np.linalg.norm(n)
                    if self.grasp_n_ref is None:  # first loaded tick: hold the object at this orientation
                        self.grasp_n = n.copy()
                        self.grasp_n_ref = n.copy()
                        self.get_logger().info(f"[30] Latched object normal {np.round(n, 2)}")
                    self.grasp_n += self.line_alpha * (n - self.grasp_n)
                    self.grasp_n /= np.linalg.norm(self.grasp_n)

                v_b_cmd = np.zeros(6)
                if separation > self.min_separation:
                    s = self.kp_force * (self.squeeze_force_ref - mean_force)  # >0 closes the grasp
                    v_b_cmd[0:3] = s * self.grasp_n
                    v_b_cmd[3:6] = -s * self.grasp_n

                # Orientation hold: rotation vector that turns the current normal back onto the latched one. Rotation
                # about the normal itself (the grasp axis) can't be seen from the normals nor driven by the tips.
                rot_err = np.zeros(3)
                rot_angle = 0.0
                if self.grasp_n_ref is not None:
                    rot_angle = self.calculate_angle(self.grasp_n, self.grasp_n_ref)
                    axis = np.cross(self.grasp_n, self.grasp_n_ref)
                    if np.linalg.norm(axis) > 1e-9:
                        rot_err = rot_angle * axis/np.linalg.norm(axis)
                    if loaded and rot_angle > self.rot_deadband:  # needs normal force for friction
                        omega = self.k_rot * (rot_angle - self.rot_deadband) * rot_err/rot_angle
                        # Lever arms from the object's centre to each contact, along the face normal (the measured tip
                        # line carries the kinematic offset errors, its component along the normal does not)
                        h = max(np.dot(line, self.grasp_n), self.min_separation)/2.
                        v_rot = np.cross(omega, -h*self.grasp_n)  # arm 0; arm 1 moves the opposite way
                        v_rot = v_rot * min(1.0, self.v_rot_max/max(np.linalg.norm(v_rot), 1e-9))
                        v_b_cmd[0:3] += v_rot
                        v_b_cmd[3:6] -= v_rot
                self.publish_vcmd(v_b_cmd)
                self.publish_rot_error(rot_err)

                # Shear over normal force per tip, for logging
                shear_ratio = [np.hypot(f.x, f.y)/f.z if f.z > self.min_line_force else 0.0 for f in (f0, f1)]
                self.lost_ticks = 0 if all(self.tactip_contact_) else self.lost_ticks + 1
                elapsed = (datetime.datetime.now()-self.state_start_time).total_seconds()

                self.get_logger().info(
                    f"[30] Grasp force: {f0.z:.2f} N | {f1.z:.2f} N, shear ratio {shear_ratio[0]:.2f} | {shear_ratio[1]:.2f}, "
                    f"tip line vs normal {np.rad2deg(self.calculate_angle(line, self.grasp_n)):.1f} deg, "
                    f"object rotation {np.rad2deg(rot_angle):.1f} deg {np.round(np.rad2deg(rot_err), 1)}, separation {separation*1000:.1f} mm, "
                    f"{elapsed:.1f}/30 sec", throttle_duration_sec=1.0)

                transition = False
                if self.lost_ticks > self.contact_loss_time * self.frequency:
                    self.get_logger().warn("Contact lost, object out of grasp? Transitioning to release.")
                    v_b_cmd[:] = 0.0
                    transition = True
                elif rot_angle > self.max_rot_error:
                    self.get_logger().warn(f"Object turned {np.rad2deg(rot_angle):.1f} deg in the grasp. Transitioning to release.")
                    v_b_cmd[:] = 0.0
                    transition = True
                elif elapsed > 30.:
                    transition = True

                self.state_move_arms_task_velocity(pdot_des=v_b_cmd, transition=transition, next_state="release", state_number=30)

            case "release":
                self.state_move_arms_joint_position(q_des=self.land_arm_position, next_state="done")

            case "done":
                self.state_done(next_state="entrypoint")

            # --- Do not remove these states ---
            case "emergency":
                self.state_emergency()

            case _:
                self.get_logger().error(f"Unknown state: {self.FSM_state}")
                self.transition_to_state(new_state="emergency")

    def contact_line(self, arm):
        """Grasp line of an arm in contact: contact point and inward unit normal, in body frame."""
        pose = self.tactip_pose_[arm]
        P_BC = self.evaluate_P_BC(
            *self.servo_state.position[arm*3 : arm*3+3],
            np.deg2rad(pose.angular.x), np.deg2rad(pose.angular.y),
            pose.linear.x/1000., pose.linear.y/1000., pose.linear.z/1000.)
        return P_BC[:3, 3].copy(), -P_BC[:3, 2]  # inward normal is -z of the contact frame

    def guidance_field(self, p, c, n):
        """Velocity at p towards the line c + t*n and along -n. Returns (velocity, lateral error)."""
        e = p - c
        e_perp = e - np.dot(n, e) * n
        gate = np.exp(-np.dot(e_perp, e_perp) / self.w**2)
        return self.saturate(-self.k_lat * e_perp - self.v_app * gate * n), e_perp

    def saturate(self, v):
        """Cap the speed at v_max, keeping the direction."""
        return v * min(1.0, self.v_max / max(np.linalg.norm(v), 1e-9))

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

    def publish_rot_error(self, rot_err):
        msg = Vector3Stamped()
        msg.vector.x, msg.vector.y, msg.vector.z = (float(v) for v in rot_err)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.pub_log_rot.publish(msg)


def main():
    run_mission(PinchGraspMission)


if __name__ == '__main__':
    main()
