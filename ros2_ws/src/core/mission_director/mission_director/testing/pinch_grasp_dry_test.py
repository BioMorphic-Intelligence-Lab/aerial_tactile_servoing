import datetime
import numpy as np


from geometry_msgs.msg import TwistStamped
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
        self.approach_speed = 0.45
        self.initial_angles = [(0., 0.), (0., 0.)]
        self.dir = None

        self.takeoff_altitude = self.get_parameter('im.takeoff_altitude').get_parameter_value().double_value
        self.pre_contact_arm_position = list(self.get_parameter('im.pre_contact_arm_position').get_parameter_value().double_array_value)
        self.pre_grasp_arm_position = list(self.get_parameter('im.pre_grasp_arm_position').get_parameter_value().double_array_value)
        self.land_arm_position = list(self.get_parameter('im.land_arm_position').get_parameter_value().double_array_value)

        self.pub_log_vcmd = self.create_publisher(TwistStamped, "/log/vcmd", 10)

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

            case "approach_grasp":
                # self.get_logger().info(f"{self.tactip_contact_}")
                next_state="hold_grasp"
                if abs(self.arm_task_positions_[0][1]) < 0.01 or abs(self.arm_task_positions_[1][1]) < 0.01:
                    self.get_logger().info("Transition by approach of center")
                    next_state="control_grasp"
                    transition = True
                elif self.tactip_contact_[0] and not self.tactip_contact_[1]:
                    self.get_logger().info("Transition by contact on 0")
                    next_state="approach_grasp_0"
                    transition = True
                    self.initial_angles[0] = (self.tactip_pose_[0].angular.x, self.tactip_pose_[0].angular.y)
                elif not self.tactip_contact_[0] and self.tactip_contact_[1]:
                    self.get_logger().info("Transition by contact on 1")
                    next_state="approach_grasp_1"
                    transition = True
                    self.initial_angles[1] = (self.tactip_pose_[1].angular.x, self.tactip_pose_[1].angular.y)
                else:
                    transition = False
                self.state_move_arms_task_velocity(pdot_des=[0.0, -self.approach_speed, 0.0, 0.0, self.approach_speed, 0.0], transition=transition, next_state=next_state, state_number=25)

            case "approach_grasp_0": # arm 0 is in contact
                if all(self.tactip_contact_):
                    next_state = "control_grasp"
                    transition = True
                    target_point = self.arm_task_positions_[1]
                else:
                    # Calculate the direction vector and have the other arm move to and along it:
                    P_BC_0 = self.evaluate_P_BC(
                        *self.servo_state.position[0:3], 
                        np.deg2rad(self.tactip_pose_[0].angular.x), 
                        np.deg2rad(self.tactip_pose_[0].angular.y), 
                        self.tactip_pose_[0].linear.x/1000.,
                        self.tactip_pose_[0].linear.y/1000.,
                        self.tactip_pose_[0].linear.z/1000.)
                    P_BC_1 = self.evaluate_P_BC(
                        *self.servo_state.position[3:6], 
                        np.deg2rad(self.tactip_pose_[1].angular.x), 
                        np.deg2rad(self.tactip_pose_[1].angular.y), 
                        self.tactip_pose_[1].linear.x/1000.,
                        self.tactip_pose_[1].linear.y/1000.,
                        self.tactip_pose_[1].linear.z/1000.)

                    R_BC_0 = P_BC_0[:3, :3]
                    self.dir = R_BC_0 @ np.array([0.0, 0.0, -1.0])

                    target_point, t = self.closest_point_on_line(A=P_BC_0[0:3,3], d=self.dir, P=P_BC_1[:3, 3])
                    
                    transition = False

                self.state_move_arms_task_position(p_des=[*self.arm_task_positions_[0], *target_point], next_state="approach_grasp_0_1", transition=transition, state_number=26)

            case "approach_grasp_0_1":
                # Move arms along the direction until contact
                if all(self.tactip_contact_):
                    transition = True
                else:
                    transition = False
                self.state_move_arms_task_velocity(pdot_des=[0.0, 0.0, 0.0, *(-0.1*self.dir)], transition=transition, next_state="control_grasp", state_number=27)

            case "approach_grasp_1": # arm 1 is in contact
                if all(self.tactip_contact_):
                    next_state = "control_grasp"
                    transition = True
                    self.get_logger().info("State approach_grasp_1 triggered transition because both tactips in contact.")
                else:
                    # Calculate the direction vector and have the other arm move to and along it:
                    P_BC_0 = self.evaluate_P_BC(
                        *self.servo_state.position[0:3], 
                        np.deg2rad(self.tactip_pose_[0].angular.x), 
                        np.deg2rad(self.tactip_pose_[0].angular.y), 
                        self.tactip_pose_[0].linear.x/1000.,
                        self.tactip_pose_[0].linear.y/1000.,
                        self.tactip_pose_[0].linear.z/1000.)
                    P_BC_1 = self.evaluate_P_BC(
                        *self.servo_state.position[3:6], 
                        np.deg2rad(self.tactip_pose_[1].angular.x), 
                        np.deg2rad(self.tactip_pose_[1].angular.y), 
                        self.tactip_pose_[1].linear.x/1000.,
                        self.tactip_pose_[1].linear.y/1000.,
                        self.tactip_pose_[1].linear.z/1000.)

                    R_BC_1 = P_BC_1[:3, :3]
                    self.dir = R_BC_1 @ np.array([0.0, 0.0, -1.0])

                    target_point, t = self.closest_point_on_line(A=P_BC_1[0:3,3], d=self.dir, P=P_BC_0[:3, 3])
                    
                    transition = False

                self.state_move_arms_task_position(p_des=[*target_point, *self.arm_task_positions_[1]], next_state="hold_1_1", transition=transition, state_number=28)

            case "hold_1_1":
                self.state_do_nothing(next_state="approach_grasp_1_1")

            case "approach_grasp_1_1":
                # Move arms along the direction until contact
                if all(self.tactip_contact_):
                    transition = True
                else:
                    transition = False
                self.state_move_arms_task_velocity(pdot_des=[*(-0.3*self.dir), 0.0, 0.0, 0.0], transition=transition, next_state="control_grasp", state_number=29)

            case "control_grasp":
                # Test: calculate the 

                # Step 1: calculate 
                v_c_cmd = np.zeros((self.n_arms, 3))
                p_BC = np.zeros((self.n_arms, 3))
                R_CS_block = np.zeros((self.n_arms*3, self.n_arms*3))
                R_BS_block = np.zeros((self.n_arms*3, self.n_arms*3))
                for n in range(self.n_arms):
                    P_BC = self.evaluate_P_BC(
                        *self.servo_state.position[n*3 : n*3+3], 
                        np.deg2rad(self.tactip_pose_[n].angular.x), 
                        np.deg2rad(self.tactip_pose_[n].angular.y), 
                        self.tactip_pose_[n].linear.x/1000., 
                        self.tactip_pose_[n].linear.y/1000., 
                        self.tactip_pose_[n].linear.z/1000.)

                    p_BC[n*3 : n*3+3] = P_BC[0:3, 3]

                    force_x_ref = self.kp_shear * np.deg2rad(self.tactip_pose_[n].angular.y)

                    v_c_cmd[n*3 : n*3+3] = np.array([
                        0.0,#0.05*(self.kp_shear * np.deg2rad(self.tactip_pose_[n].angular.y) - self.tactip_wrench_[n].force.x),
                        0.0, #-self.kp_shear * np.deg2rad(self.tactip_pose_[n].angular.x), #+ self.kp_drift * np.deg2rad(self.tactip_pose_[0].angular.x+self.tactip_pose_[1].angular.x),
                        -self.kp_force * (self.squeeze_force_ref - self.tactip_wrench_[n].force.z)
                    ])
                    R_CS_block[n*3:n*3+3, n*3:n*3+3] = self.evaluate_R_CS(np.deg2rad(self.tactip_pose_[n].angular.x), np.deg2rad(self.tactip_pose_[n].angular.y))
                    R_BS_block[n*3:n*3+3, n*3:n*3+3] = self.evaluate_R_BS(*self.servo_state.position[n*3:n*3+3])
                self.publish_vcmd(v_c_cmd)

                # Print direction vector
                direction = p_BC[0:3] - p_BC[3:6]
                angle = self.calculate_angle(direction, np.array([0.0, 1.0, 0.0]))
                midpoint = (p_BC[0:3] + p_BC[3:6])/2.
                self.get_logger().info(f"Dir between fingertips: [{direction[0]:.2f}, {direction[1]:.2f}, {direction[2]:.2f}], angle: {angle:.2f} rad/{angle*180./np.pi:.2f} deg, midpoint [{midpoint[0]:.2f}, {midpoint[1]:.2f}, {midpoint[2]:.2f}]", throttle_duration_sec=1.0)
                
                # Get contact face estimate

                
                # Invert rotation
                R_SC_block = R_CS_block.T
                R_BC_block = R_BS_block@R_SC_block
                v_b_cmd = R_BC_block@v_c_cmd # Rotate from contact frame into sensor frame

                # contact normal vector in body frame (contact normal inward is -z in the contact frame)
                n_B = R_BC_block @ np.array([0., 0., -1., 0., 0., -1.]) # Should be 6x1
                n_obj = n_B[0:3]-n_B[3:6] # this is the direction vector of the object orientation
                n_B_ref = np.array([0., 1., 0.])



                transition = False
                self.get_logger().info(f"[29] Grasp force: {self.tactip_wrench_[0].force.z:.2f} N | {self.tactip_wrench_[1].force.z:.2f} N, {(datetime.datetime.now()-self.state_start_time).seconds:.1f}/30 sec", throttle_duration_sec=1.0)
                if (datetime.datetime.now()-self.state_start_time).seconds > 30.:
                    transition = True

                self.state_move_arms_task_velocity(pdot_des=v_b_cmd, transition=transition, next_state="release", state_number=30)

            case "hold_grasp":
                transition = False
                self.get_logger().info(f"[28] Grasp force: {self.tactip_wrench_[0].force.z:.2f} N | {self.tactip_wrench_[1].force.z:.2f} N, {(datetime.datetime.now()-self.state_start_time).seconds:.1f}/40 sec", throttle_duration_sec=1.0)
                
                if (datetime.datetime.now()-self.state_start_time).seconds > 40.:
                    transition = True
                elif self.input_state == 1:
                    transition = True
                self.state_move_arms_task_velocity(pdot_des=[0.0, -0.0, 0.0, 0.0, 0.0, 0.0], transition=transition, next_state="release", state_number=18)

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

    def closest_point_on_line(self, A, d, P):
        """Return the point Q on the line A + t*d closest to P, and the parameter t."""
        A, d, P = (np.asarray(v, dtype=float) for v in (A, d, P))
        dd = np.dot(d, d)
        if dd == 0:
            raise ValueError("Direction vector d must be non-zero.")
        t = np.dot(P - A, d) / dd
        return A + t * d, t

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


def main():
    run_mission(PinchGraspMission)


if __name__ == '__main__':
    main()
