import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from rclpy.parameter import Parameter

class ArmTester(Node):
    def __init__(self):
        # فعال‌سازی زمان شبیه‌سازی (use_sim_time) داخل نود
        super().__init__('arm_tester', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)
        ])
        self._action_client = ActionClient(self, MoveGroup, 'move_action')

    def send_arm_goal(self, joint_positions):
        self.get_logger().info('Waiting for MoveGroup action server...')
        self._action_client.wait_for_server()

        goal_msg = MoveGroup.Goal()
        goal_msg.request.group_name = 'arm'
        
        joint_names = ['joint1', 'joint2', 'joint3', 'joint4']

        constraints = Constraints()
        for name, pos in zip(joint_names, joint_positions):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = pos
            jc.tolerance_above = 0.05
            jc.tolerance_below = 0.05
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        goal_msg.request.goal_constraints.append(constraints)

        self.get_logger().info(f'Sending goal to MoveIt: {joint_positions}')
        self._send_goal_future = self._action_client.send_goal_async(goal_msg)
        self._send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().info('Goal rejected by MoveIt!')
            return
        self.get_logger().info('Goal accepted! Executing arm motion...')
        
        self._get_result_future = goal_handle.get_result_async()
        self._get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        result = future.result().result
        if result.error_code.val == 1:
            self.get_logger().info('SUCCESS! Arm moved successfully to target pose!')
        else:
            self.get_logger().info(f'Finished with error code: {result.error_code.val}')
        rclpy.shutdown()

def main():
    rclpy.init()
    tester = ArmTester()
    target_joints = [0.0, -1.1, 0.6, -0.2]
    tester.send_arm_goal(target_joints)
    rclpy.spin(tester)

if __name__ == '__main__':
    main()