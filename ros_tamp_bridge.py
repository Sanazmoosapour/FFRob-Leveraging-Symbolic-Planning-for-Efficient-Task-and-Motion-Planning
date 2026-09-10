#!/usr/bin/env python3
"""
ROS 2 execution bridge for the FFRob TAMP planner.

This replaces the previous bridge, which had five independent bugs that
each on their own prevented the demo from working:

  1. It drove straight at the goal, ignoring the collision-free waypoint
     path the CRG had already computed  ->  drove into the tables.
  2. Arm targets were hand-guessed joint angles rather than IK.
  3. ``MoveGroup.Goal`` was sent without ``is_diff`` flags, planning time
     or attempts, and the result ``error_code`` was never read, so a
     failed motion still logged success.
  4. The gripper was never actuated at all.
  5. The fake attach looked up TF in the ``map`` frame (which does not
     exist without AMCL) inside a bare ``except: pass``, and wrote with
     ``reference_frame='map'`` instead of ``world``.

Design notes
------------
*Arm*: we talk to ``/arm_controller/follow_joint_trajectory`` directly
instead of going through MoveIt.  The arm has 4 DOF, so it cannot satisfy
a general 6-DOF pose goal via KDL anyway; we solve IK analytically in
``robot_model.ik`` (the paper's S-IK step, section 8.1) and send the joint
trajectory.  This also sidesteps the SRDF's ``virtual_joint`` being a
*fixed* joint to ``odom``, which makes MoveIt believe the base never
moves.  Start the launch file with ``use_moveit:=true`` if you want
move_group up for visualisation.

*Base*: closed-loop control on ``/odom`` publishing to ``/cmd_vel``.  No
Nav2, no AMCL, no map frame.  The CRG is already the collision-aware
layer -- that is the whole point of the paper's architecture -- so a
second global planner would only add a failure mode.

*Grasp*: ``--grasp-mode`` selects ``attach`` (kinematically pin the cube
to the gripper via ``/gazebo/set_entity_state``; deterministic),
``physical`` (close the fingers and rely on friction; honest but can
slip), or ``both`` (default: close the fingers *and* pin, so it looks
right and always works).
"""

import math
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from gazebo_msgs.srv import GetEntityState, SetEntityState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

import robot_model as rm

# Base motion tuning -------------------------------------------------------
MAX_LIN = 0.15          # m/s
MAX_ANG = 0.7           # rad/s
POS_TOL = 0.02          # m
YAW_TOL = 0.02          # rad
K_LIN, K_ANG = 1.2, 2.0

# Manipulation tuning ------------------------------------------------------
# Defined in robot_model so the offline geometry test checks the same
# numbers this file executes with.
APPROACH_BACKOFF = rm.APPROACH_BACKOFF   # m, pre-grasp standoff along +x
LIFT_HEIGHT = rm.LIFT_HEIGHT             # m, straight-up lift after closing
GRASP_Z_OFFSET = rm.GRASP_Z_OFFSET       # m, aim above the cube centre
PLACE_Z_OFFSET = rm.PLACE_Z_OFFSET       # m, release above the target

#: Accepted spellings for the grasp strategy.  ``pin`` and ``attach`` are
#: the same thing; both are accepted because the CLI and this module were
#: previously out of step, which silently disabled pinning.
_GRASP_MODES = {'physical': 'physical', 'attach': 'attach',
                'pin': 'attach', 'both': 'both'}


def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


class TAMPBridge(Node):
    def __init__(self, grasp_mode='both', cube_name='red_cube', cube_width=0.04):
        super().__init__('tamp_bridge')
        if grasp_mode not in _GRASP_MODES:
            raise ValueError(
                f'unknown grasp_mode {grasp_mode!r}; '
                f'expected one of {sorted(_GRASP_MODES)}')
        self.grasp_mode = _GRASP_MODES[grasp_mode]
        self.cube_name = cube_name
        if cube_width <= 0.0:
            raise ValueError('cube_width must be positive')
        self.cube_width = float(cube_width)
        self.holding = None

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.odom = None

        self.arm_client = ActionClient(
            self, FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory')
        self.grip_client = ActionClient(
            self, GripperCommand, '/gripper_controller/gripper_cmd')

        self.set_state = self.create_client(
            SetEntityState, '/gazebo/set_entity_state')
        self.get_state = self.create_client(
            GetEntityState, '/gazebo/get_entity_state')

        self.q_current = rm.Q_TRAVEL.copy()
        self._last_pin = 0.0

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def _odom_cb(self, msg):
        self.odom = msg

    def _spin(self, seconds):
        end = time.time() + seconds
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.02)

    def pose(self):
        """Current base pose (x, y, yaw) in the odom frame."""
        if self.odom is None:
            return None
        p = self.odom.pose.pose.position
        q = self.odom.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return np.array([p.x, p.y, yaw])

    def wait_ready(self, timeout=60.0):
        """Block until odom, both action servers and Gazebo services are up."""
        self.get_logger().info('waiting for controllers and Gazebo ...')
        end = time.time() + timeout
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.odom is not None
                    and self.arm_client.server_is_ready()
                    and self.grip_client.server_is_ready()):
                break

        ok = True
        if self.odom is None:
            self.get_logger().error('no /odom -- is the simulation running?')
            ok = False
        if not self.arm_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                'no /arm_controller/follow_joint_trajectory action server')
            ok = False
        if not self.grip_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(
                'no /gripper_controller/gripper_cmd action server')
            ok = False
        if self.grasp_mode in ('attach', 'both'):
            if not self.set_state.wait_for_service(timeout_sec=5.0):
                self.get_logger().error(
                    '/gazebo/set_entity_state missing -- the world file must '
                    'load libgazebo_ros_state.so. Falling back to physical '
                    'grasping.')
                self.grasp_mode = 'physical'
        if ok:
            self.get_logger().info('all interfaces ready')
        return ok

    def stop(self):
        self.cmd_pub.publish(Twist())

    # ------------------------------------------------------------------
    # base motion
    # ------------------------------------------------------------------
    def rotate_to(self, yaw_target, timeout=25.0):
        end = time.time() + timeout
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            cur = self.pose()
            if cur is None:
                continue
            self.hold_tick()
            err = norm_angle(yaw_target - cur[2])
            if abs(err) < YAW_TOL:
                self.stop()
                return True
            t = Twist()
            t.angular.z = float(np.clip(K_ANG * err, -MAX_ANG, MAX_ANG))
            # keep a floor on the command so we do not stall near the tolerance
            if 0 < abs(t.angular.z) < 0.12:
                t.angular.z = math.copysign(0.12, t.angular.z)
            self.cmd_pub.publish(t)
        self.stop()
        self.get_logger().warn('rotate_to timed out')
        return False

    def drive_to(self, x, y, timeout=45.0):
        """Drive straight to (x, y), correcting heading as we go."""
        end = time.time() + timeout
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            cur = self.pose()
            if cur is None:
                continue
            self.hold_tick()
            dx, dy = x - cur[0], y - cur[1]
            dist = math.hypot(dx, dy)
            if dist < POS_TOL:
                self.stop()
                return True
            heading = math.atan2(dy, dx)
            herr = norm_angle(heading - cur[2])
            # If the goal ends up behind us we have overshot; stop rather
            # than looping back and forth.
            if abs(herr) > math.pi / 2:
                self.stop()
                return True
            t = Twist()
            t.linear.x = float(np.clip(K_LIN * dist, 0.03, MAX_LIN))
            t.angular.z = float(np.clip(K_ANG * herr, -MAX_ANG, MAX_ANG))
            self.cmd_pub.publish(t)
        self.stop()
        self.get_logger().warn('drive_to timed out')
        return False

    def back_up(self, distance, timeout=30.0):
        """Reverse straight back by ``distance`` metres, holding heading.

        Needed when *leaving* a grasp approach pose.  The robot parks
        with its front edge ~0.05 m from the table so the arm can reach;
        pivoting there would sweep the circumscribed disc (0.238 m plus
        margin) straight through the table.  So we reverse out to a point
        where a turn in place fits, and only then rotate.  This is the
        mirror image of ``main_tamp_solver.PRE_APPROACH`` on arrival.
        """
        if distance <= 1e-6:
            return True
        start = self.pose()
        if start is None:
            self.get_logger().error('no odometry, cannot back up')
            return False
        self.get_logger().info(f'backing up {distance:.2f} m before turning')
        end = time.time() + timeout
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
            cur = self.pose()
            if cur is None:
                continue
            self.hold_tick()
            gone = math.hypot(cur[0] - start[0], cur[1] - start[1])
            if gone >= distance - POS_TOL:
                self.stop()
                return True
            t = Twist()
            t.linear.x = -float(np.clip(K_LIN * (distance - gone),
                                        0.03, MAX_LIN))
            # hold the original heading while reversing
            t.angular.z = float(np.clip(
                K_ANG * norm_angle(start[2] - cur[2]), -MAX_ANG, MAX_ANG))
            self.cmd_pub.publish(t)
        self.stop()
        self.get_logger().warn('back_up timed out')
        return False

    def follow_path(self, waypoints, final_yaw=None, retreat=0.0):
        """Follow the CRG waypoint path, then settle on ``final_yaw``.

        ``waypoints`` is the list of (x, y) nodes the planner produced.
        We rotate in place to face each leg and then drive it straight,
        which matches the swept-footprint model the CRG collision checks
        use (see ``robot_model.swept_footprint``).

        ``retreat`` is how far to reverse *before* the first rotation,
        for when we are starting from a grasp approach pose where the
        turning disc does not fit.
        """
        pts = [np.asarray(p, dtype=float).flatten()[:2] for p in waypoints]
        cur = self.pose()
        if cur is None:
            self.get_logger().error('no odometry, cannot drive')
            return False

        if retreat > 1e-6 and not self.back_up(retreat):
            return False

        for p in pts:
            here = self.pose()
            if np.linalg.norm(p - here[:2]) < POS_TOL:
                continue
            heading = math.atan2(p[1] - here[1], p[0] - here[0])
            if not self.rotate_to(heading):
                return False
            if not self.drive_to(p[0], p[1]):
                return False

        if final_yaw is not None:
            if not self.rotate_to(final_yaw):
                return False
        self.stop()
        return True

    # ------------------------------------------------------------------
    # arm motion
    # ------------------------------------------------------------------
    def move_arm(self, waypoints, label=''):
        """Send a joint trajectory and *verify* it succeeded.

        ``waypoints`` is a list of ``(q, time_from_start_seconds)``.
        """
        for q, _ in waypoints:
            if not rm.within_limits(q):
                self.get_logger().error(
                    f'{label}: joint target violates limits: {np.round(q, 3)}')
                return False

        goal = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = list(rm.JOINT_NAMES)
        for q, t in waypoints:
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.velocities = [0.0] * len(rm.JOINT_NAMES)
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            traj.points.append(pt)
        goal.trajectory = traj
        # Generous tolerances: the position-controlled sim arm settles
        # slowly and we do not want a spurious PATH_TOLERANCE_VIOLATED.
        goal.goal_time_tolerance.sec = 2

        send = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f'{label}: arm goal rejected')
            return False

        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=30.0)
        wrapped = res_fut.result()
        if wrapped is None:
            self.get_logger().error(f'{label}: arm goal timed out')
            return False
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(
                f'{label}: arm goal status={wrapped.status} '
                f'error_code={wrapped.result.error_code} '
                f'({wrapped.result.error_string})')
            return False

        self.q_current = np.asarray(waypoints[-1][0], dtype=float)
        self._spin(0.3)          # let the joints settle
        return True

    def move_arm_to_pose(self, target_world, pitch_down=None, duration=2.5,
                         label='ik', q_hint=None):
        """IK from the *live* odom base pose, then move there.

        Always re-solves IK at the actual base.  A planned joint vector is
        only accepted if FK from the live base hits within 5 mm; otherwise
        the arm misses the cube and pin-mode makes it look like a teleport.
        """
        base = self.pose()
        if base is None:
            return False
        target_world = np.asarray(target_world, dtype=float).flatten()

        q = None
        if pitch_down is not None:
            q = rm.ik(target_world, base, float(pitch_down))
        if q is None:
            q, used = rm.best_ik(target_world, base)
            if q is not None:
                self.get_logger().info(
                    f'{label}: live IK ok pitch={used:.2f} base='
                    f'{np.round(base, 3)}')

        if q is None and q_hint is not None:
            q_hint = np.asarray(q_hint, dtype=float).flatten()
            if rm.within_limits(q_hint):
                tip = rm.fk(q_hint, base)
                err = float(np.linalg.norm(tip - target_world))
                if err < 0.005:
                    q = q_hint
                    self.get_logger().info(
                        f'{label}: planned arm_q ok (err {err*1000:.1f} mm)')
                else:
                    self.get_logger().warn(
                        f'{label}: drop planned arm_q (err {err*1000:.1f} mm)')

        if q is None:
            d = np.array([math.cos(base[2]), math.sin(base[2]), 0.0])
            for back in (0.005, 0.01, 0.015, 0.02, 0.03):
                q, used = rm.best_ik(target_world - back * d, base)
                if q is not None:
                    self.get_logger().warn(
                        f'{label}: IK after pull-back {back:.3f} m')
                    break

        if q is None:
            self.get_logger().error(
                f'{label}: no IK for {np.round(target_world, 3)} from base '
                f'{np.round(base, 3)} (reach {rm.MAX_REACH_FROM_BASE:.3f} m)')
            return False
        return self.move_arm([(q, duration)], label=label)

    def tuck(self):
        return self.move_arm([(rm.Q_TRAVEL, 2.5)], label='tuck')

    # ------------------------------------------------------------------
    # gripper
    # ------------------------------------------------------------------
    def set_gripper(self, position, max_effort=20.0, label='gripper'):
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(max_effort)
        send = self.grip_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f'{label}: gripper goal rejected')
            return False
        res_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut, timeout_sec=15.0)
        wrapped = res_fut.result()
        if wrapped is None:
            self.get_logger().error(f'{label}: gripper goal timed out')
            return False
        # "stalled" is the expected outcome when the fingers close onto
        # the cube -- it means we are gripping something, not a failure.
        self._spin(0.4)
        return True

    def open_gripper(self):
        return self.set_gripper(rm.GRIPPER_OPEN, 10.0, 'open')

    def close_gripper(self):
        position = rm.gripper_position_for_width(self.cube_width)
        self.get_logger().info(
            f'close: target finger gap {rm.gripper_gap(position):.3f} m '
            f'for {self.cube_width:.3f} m cube')
        return self.set_gripper(position, 10.0, 'close')

    # ------------------------------------------------------------------
    # kinematic attach (Gazebo)
    # ------------------------------------------------------------------
    def _ee_world(self):
        """End-effector position in the Gazebo world frame.

        The robot spawns at the world origin, so ``odom`` and ``world``
        coincide and we can use forward kinematics on the odom pose
        directly instead of depending on TF (and on a ``map`` frame that
        does not exist here).
        """
        base = self.pose()
        if base is None:
            return None
        return rm.fk(self.q_current, base)

    def _pin_cube(self):
        """Teleport the cube to the gripper for one frame."""
        p = self._ee_world()
        if p is None:
            return
        base = self.pose()
        req = SetEntityState.Request()
        req.state.name = self.cube_name
        req.state.reference_frame = 'world'
        req.state.pose.position.x = float(p[0])
        req.state.pose.position.y = float(p[1])
        req.state.pose.position.z = float(p[2])
        yaw = float(base[2])
        req.state.pose.orientation.z = math.sin(yaw / 2.0)
        req.state.pose.orientation.w = math.cos(yaw / 2.0)
        self.set_state.call_async(req)

    def hold_tick(self, min_period=0.05):
        """Re-pin the held cube to the gripper, at most every ``min_period``.

        Called from every control loop that can move the gripper -- the
        arm trajectories *and* the base motions.  Pinning only during arm
        moves would leave the cube behind on the table the moment the
        robot drove away from it.
        """
        if self.holding is None or self.grasp_mode not in ('attach', 'both'):
            return
        now = time.time()
        if now - self._last_pin < min_period:
            return
        self._last_pin = now
        self._pin_cube()

    def cube_pose(self):
        """Ask Gazebo where the cube actually is (ground truth)."""
        if not self.get_state.service_is_ready():
            return None
        req = GetEntityState.Request()
        req.name = self.cube_name
        req.reference_frame = 'world'
        fut = self.get_state.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=3.0)
        r = fut.result()
        if r is None or not r.success:
            return None
        p = r.state.pose.position
        return np.array([p.x, p.y, p.z])

    # ------------------------------------------------------------------
    # composite skills
    # ------------------------------------------------------------------
    def _standoff(self, target, back):
        """``target`` pulled ``back`` metres toward the robot."""
        base = self.pose()
        d = np.array([math.cos(base[2]), math.sin(base[2]), 0.0])
        return np.asarray(target, dtype=float) - back * d

    def pick(self, obj_name, cube_world, arm_q=None):
        """Side-grasp the cube at ``cube_world`` (its centre)."""
        self.get_logger().info(f'PICK {obj_name} at {np.round(cube_world, 3)}')
        cube_world = np.asarray(cube_world, dtype=float).flatten()
        base = self.pose()
        if base is None:
            return False

        # Creep closer if outside the reliable side-grasp band (~0.20-0.28 m).
        dist = float(np.linalg.norm(base[:2] - cube_world[:2]))
        if dist > 0.28:
            yaw = math.atan2(cube_world[1] - base[1],
                             cube_world[0] - base[0])
            closer = cube_world[:2] - 0.25 * np.array(
                [math.cos(yaw), math.sin(yaw)])
            self.get_logger().info(
                f'base {dist:.3f} m from cube — creep to '
                f'({closer[0]:.2f},{closer[1]:.2f})')
            if not self.rotate_to(yaw):
                return False
            if not self.drive_to(float(closer[0]), float(closer[1])):
                return False
            if not self.rotate_to(yaw):
                return False

        grasp = cube_world + np.array([0.0, 0.0, GRASP_Z_OFFSET])
        pre = self._standoff(grasp, APPROACH_BACKOFF)

        if not self.open_gripper():
            return False
        # Live IK only — ignore stale planned joints when base drifted.
        if not self.move_arm_to_pose(pre, None, 3.0, 'pre-grasp'):
            return False
        if not self.move_arm_to_pose(grasp, None, 2.5, 'grasp'):
            return False

        ee = self._ee_world()
        if ee is not None:
            miss = float(np.linalg.norm(ee[:2] - cube_world[:2]))
            self.get_logger().info(f'EE vs cube XY miss = {miss*1000:.1f} mm')
            if miss > 0.035:
                self.get_logger().error(
                    f'gripper {miss*1000:.0f} mm off cube — abort (no pin cheat)')
                self.tuck()
                return False

        if self.grasp_mode in ('physical', 'both'):
            if not self.close_gripper():
                return False
        self.holding = obj_name
        for _ in range(10):
            self.hold_tick(0.0)
            self._spin(0.05)

        # Lift from actual EE, not nominal cube pose.
        ee = self._ee_world()
        if ee is None:
            ee = grasp.copy()
        lift = ee + np.array([0.0, 0.0, LIFT_HEIGHT])
        if not self._move_holding(lift, 'lift'):
            back_lift = self._standoff(lift, APPROACH_BACKOFF * 0.6)
            if not self._move_holding(back_lift, 'lift-back'):
                return False
            lift = back_lift
        back = self._standoff(lift, APPROACH_BACKOFF)
        if not self._move_holding(back, 'retract'):
            return False
        if not self._tuck_holding():
            return False
        self.get_logger().info(f'picked {obj_name}')
        return True

    def place(self, obj_name, target_world):
        """Put the held cube down at ``target_world`` (its centre)."""
        self.get_logger().info(
            f'PLACE {obj_name} at {np.round(target_world, 3)}')
        # Release a few mm high so the cube settles instead of interpenetrating.
        drop = (np.asarray(target_world, dtype=float)
                + np.array([0.0, 0.0, PLACE_Z_OFFSET]))
        above = drop + np.array([0.0, 0.0, LIFT_HEIGHT])
        pre = self._standoff(above, APPROACH_BACKOFF)

        if not self._move_holding(pre, 'pre-place'):
            return False
        if not self._move_holding(above, 'over-target'):
            return False
        if not self._move_holding(drop, 'lower'):
            return False

        self.holding = None                     # stop pinning first
        if self.grasp_mode in ('physical', 'both'):
            if not self.open_gripper():
                return False
        self._spin(1.0)                         # let it settle

        if not self.move_arm_to_pose(
                self._standoff(above, APPROACH_BACKOFF), 0.0, 3.0, 'withdraw'):
            return False
        if not self.tuck():
            return False
        self.get_logger().info(f'placed {obj_name}')
        return True

    def _move_holding(self, target, label):
        """Arm move that keeps the cube pinned throughout the motion."""
        base = self.pose()
        if base is None:
            return False
        target = np.asarray(target, dtype=float).flatten()
        pitches = (0.0, 0.15, -0.15, 0.30, -0.30, 0.45)
        q = None
        for pitch in pitches:
            q = rm.ik(target, base, pitch)
            if q is not None:
                break
        if q is None:
            d = np.array([math.cos(base[2]), math.sin(base[2]), 0.0])
            for back in (0.01, 0.02, 0.03, 0.04, 0.05):
                nudged = target - back * d
                for pitch in pitches:
                    q = rm.ik(nudged, base, pitch)
                    if q is not None:
                        self.get_logger().warn(
                            f'{label}: IK after backing {back:.2f} m')
                        break
                if q is not None:
                    break
        if q is None:
            for dz in (-0.02, -0.01, 0.01):
                q, _ = rm.best_ik(target + np.array([0.0, 0.0, dz]), base,
                                  pitches)
                if q is not None:
                    self.get_logger().warn(f'{label}: IK after dz={dz:+.2f}')
                    break
        if q is None:
            self.get_logger().error(
                f'{label}: no IK for {np.round(target, 3)} from '
                f'{np.round(base, 3)}')
            return False
        return self._move_arm_pinned([(q, 2.5)], label)

    def _tuck_holding(self):
        return self._move_arm_pinned([(rm.Q_TRAVEL, 3.0)], 'tuck-holding')

    def _move_arm_pinned(self, waypoints, label):
        """Like move_arm, but re-pins the cube while the arm is moving.

        We interpolate ``q_current`` towards the target during the wait so
        the pinned cube tracks the gripper smoothly rather than jumping at
        the end of the trajectory.
        """
        if self.holding is None or self.grasp_mode == 'physical':
            return self.move_arm(waypoints, label)

        q_start = self.q_current.copy()
        q_end = np.asarray(waypoints[-1][0], dtype=float)
        duration = waypoints[-1][1]

        for q, _ in waypoints:
            if not rm.within_limits(q):
                self.get_logger().error(f'{label}: target out of limits')
                return False

        goal = FollowJointTrajectory.Goal()
        traj = JointTrajectory()
        traj.joint_names = list(rm.JOINT_NAMES)
        for q, t in waypoints:
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.velocities = [0.0] * len(rm.JOINT_NAMES)
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            traj.points.append(pt)
        goal.trajectory = traj
        goal.goal_time_tolerance.sec = 2

        send = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f'{label}: arm goal rejected')
            return False

        res_fut = handle.get_result_async()
        t0 = time.time()
        while rclpy.ok() and not res_fut.done():
            frac = min(1.0, (time.time() - t0) / max(duration, 1e-3))
            self.q_current = q_start + frac * (q_end - q_start)
            self.hold_tick()
            rclpy.spin_once(self, timeout_sec=0.02)
            if time.time() - t0 > duration + 15.0:
                self.get_logger().error(f'{label}: timed out')
                return False

        wrapped = res_fut.result()
        if wrapped is None or wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            code = None if wrapped is None else wrapped.result.error_code
            self.get_logger().error(f'{label}: arm failed (error_code={code})')
            return False

        self.q_current = q_end
        for _ in range(10):
            self.hold_tick(0.0)      # force: land the cube on the final pose
            self._spin(0.03)
        return True
