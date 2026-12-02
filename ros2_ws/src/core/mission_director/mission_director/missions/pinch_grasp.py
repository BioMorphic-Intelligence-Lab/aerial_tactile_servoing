import numpy as np
import datetime

from geometry_msgs.msg import TwistStamped, PoseStamped

from mission_director.base_classes.tactile_mission_director import TactileMissionDirector, run_mission


class PinchGraspMission(TactileMissionDirector):
    """Tactile pinch grasping mission.

    Same consolidated pattern as vbats: only the mission-specific FSM lives here.
    It adds a mocap subscription to the door pose and disengages once the door
    has swung past a configurable open angle. All tuning is in
    config/missions/pinch_grasp.yaml.
    """

    def __init__(self):
        super().__init__('mission_director')

        # --- Mission-graph constants (from the per-mission YAML) ---
        self.declare_parameter('im.takeoff_altitude', 1.5)  # [m]
        self.declare_parameter('im.pre_contact_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad] q1,q2,q3
        self.declare_parameter('im.pre_grasp_arm_position', [2.0943, 0.0, -1.0, -2.0943, 0.0, 1.0])
        self.declare_parameter('im.land_arm_position', [1.57, 0.0, -1.57, -1.57, 0.0, 1.57])  # [rad]

        self.takeoff_altitude = self.get_parameter('im.takeoff_altitude').get_parameter_value().double_value
        self.pre_contact_arm_position = list(self.get_parameter('im.pre_contact_arm_position').get_parameter_value().double_array_value)
        self.pre_grasp_arm_position = list(self.get_parameter('im.pre_grasp_arm_position').get_parameter_value().double_array_value)
        self.land_arm_position = list(self.get_parameter('im.land_arm_position').get_parameter_value().double_array_value)

        self.pub_log_vcmd = self.create_publisher(TwistStamped, "/log/vcmd", 10)

        self.sub_grasp_object = self.create_subscription(PoseStamped, "/mocap/grasp_object/pose", self.grasp_object_callback, 1)

        # Make into parameters
        self.kp_shear = 0.02
        self.kp_drift = 0.01
        self.kp_force = 0.005
        self.squeeze_force_ref = 4.0
        self.min_separation = 0.005  # [m] contact points closer than this: nothing between the tips, stop squeezing
        self.approach_speed = 0.2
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
        self.contact_loss_time = 0.2  # [s] leader contact-loss debounce

        self.grasp_object_pose = None

        # Leader is the arm that touches first; the other arm follows
        self.leader = 0
        self.line_c = None          # grasp line: leader contact point...
        self.line_n = None          # ...and inward contact normal (unit)
        self.lost_ticks = 0
        self.loaded_ticks = 0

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
                self.state_hover(duration_sec=2.0, next_state="arms_pregrasp")

            case "go_to_object":
                # Behaviour: If there is a grasp object position on Mocap, go there and proceed. Else, stay in place and prepare for landing.
                next_state = "release"
                if self.grasp_object_pose == None:
                    self.get_logger().info("No grasp object pose known. Proceeding to state release.")
                    self.grasp_object_position = [self.vehicle_local_position.x, self.vehicle_local_position.y, self.vehicle_local_position.z, self.vehicle_local_position.heading]
                else:
                    self.grasp_object_position = [self.grasp_object_pose.position.x, self.grasp_object_pose.position.y, self.grasp_object_pose.position.z]
                    next_state = "arms_pregrasp"
                self.state_move_uam_to_position(target_position=self.grasp_object_position, next_state=next_state)

            case "arms_pregrasp":
                self.state_move_arms_joint_position(q_des=self.pre_grasp_arm_position, next_state="approach_grasp")

            case "approach_grasp":
                # self.get_logger().info(f"{self.tactip_contact_}")
                next_state="emergency" # Placeholder, gets reassigned below
                if abs(self.arm_task_positions_[0][1]) < 0.01 or abs(self.arm_task_positions_[1][1]) < 0.01:
                    self.get_logger().info("Transition by approach of center")
                    next_state="control_grasp"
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
                                                               compensate_z=self.approach_compensate_z, transition=transition, next_state=next_state, state_number=25)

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
                # Squeeze along the line between the two contact points, with equal and opposite velocities.
                # The pushes are collinear (no couple) and cannot translate the object together.
                c0, n0 = self.contact_line(0)
                c1, n1 = self.contact_line(1)
                line = c0 - c1  # contact line, arm 1 -> arm 0
                separation = np.linalg.norm(line)
                mean_force = (self.tactip_wrench_[0].force.z + self.tactip_wrench_[1].force.z)/2.

                v_b_cmd = np.zeros(6)
                if separation > self.min_separation:
                    u = line/separation
                    s = self.kp_force * (self.squeeze_force_ref - mean_force)  # >0 closes the grasp
                    v_b_cmd[0:3] = -s * u
                    v_b_cmd[3:6] = s * u
                self.publish_vcmd(v_b_cmd)

                midpoint = (c0 + c1)/2.
                self.get_logger().info(
                    f"Contact line to normals: {np.rad2deg(self.calculate_angle(line, -n0)):.1f} | {np.rad2deg(self.calculate_angle(line, n1)):.1f} deg, "
                    f"separation {separation*1000:.1f} mm, midpoint [{midpoint[0]:.3f}, {midpoint[1]:.3f}, {midpoint[2]:.3f}]", throttle_duration_sec=1.0)

                transition = False
                self.get_logger().info(f"[30] Grasp force: {self.tactip_wrench_[0].force.z:.2f} N | {self.tactip_wrench_[1].force.z:.2f} N, {(datetime.datetime.now()-self.state_start_time).seconds:.1f}/30 sec", throttle_duration_sec=1.0)
                if (datetime.datetime.now()-self.state_start_time).seconds > 30.:
                    transition = True
                # elif not all(self.tactip_contact_):
                #     transition = True
                #     self.get_logger().info(f"Contact lost, payload out of grasp? Transitioning to release.")

                self.state_move_arms_task_velocity(pdot_des=v_b_cmd, transition=transition, next_state="release", state_number=30)

            case "release":
                self.state_move_arms_joint_position(q_des=self.land_arm_position, next_state="go_to_home")

            case "go_to_home":
                self.state_move_uam_to_position(target_position=self.home_position, next_state="land")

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

    def grasp_object_callback(self, msg):
        self.grasp_object_pose = msg.pose


def main():
    run_mission(PinchGraspMission)


if __name__ == '__main__':
    main()
