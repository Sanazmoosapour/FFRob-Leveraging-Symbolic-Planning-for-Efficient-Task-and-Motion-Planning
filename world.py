"""
Semi-3D World model for FFRob TAMP (Option A).

- Base: SE(2)  →  (x, y, θ)
- Objects / Tables: have real height (z)
- Arm: approximate OpenManipulator-X (4 revolute joints)
  We still project most collision checks to the XY plane for speed,
  but reachability and grasp height respect table/object z.
"""

import numpy as np
from shapely.geometry import Point, Polygon, box, LineString


class Table:
    def __init__(self, name, x, y, w, h, height=0.20, color=(220, 200, 255)):
        self.name = name
        self.pos = np.array([x, y], dtype=float)      # center (x, y)
        self.w = float(w)
        self.h = float(h)
        self.height = float(height)                   # top surface z
        self.color = color
        self.polygon = box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    @property
    def top_z(self):
        return self.height

    def __repr__(self):
        return (f"Table({self.name}, pos={self.pos}, "
                f"{self.w}x{self.h}, h={self.height})")


class Arm:
    """
    Approximate OpenManipulator-X kinematics (4 DOF).

    Joint order matching TurtleBot3 Manipulation:
        joint1 (yaw at base of arm)
        joint2 (shoulder)
        joint3 (elbow)
        joint4 (wrist pitch)

    For the planner we keep a simplified 2-link projection in XY for
    fast collision checking, but also expose a 4-DOF joint vector that
    the ROS bridge can send to MoveIt.
    """

    # Approximate link lengths (metres) – tuned to OpenManipulator-X
    L1 = 0.130   # from joint1/joint2 to joint3 (shoulder → elbow)
    L2 = 0.124   # elbow → wrist
    L3 = 0.126   # wrist → gripper tip (approx)

    def __init__(self):
        # Current joint state (4 DOF)
        self.q = np.array([0.0, -1.1, 0.6, -0.2])   # folded-ish default
        # Compact travel posture used while the base is driving
        self.travel = np.array([0.0, -1.1, 0.6, -0.2])

        # 2-link projection for the planner – slightly optimistic so that
        # approach bases ~0.32–0.50 m from the object remain reachable
        self.l1 = 0.28
        self.l2 = 0.30

    # ------------------------------------------------------------------
    # Compatibility properties (old 2-joint interface)
    # ------------------------------------------------------------------
    @property
    def q1(self):
        return float(self.q[0])

    @q1.setter
    def q1(self, v):
        self.q[0] = v

    @property
    def q2(self):
        # map the old "elbow" angle roughly to joint2+joint3
        return float(self.q[1] + self.q[2])

    @q2.setter
    def q2(self, v):
        # keep a simple split
        self.q[1] = v * 0.6
        self.q[2] = v * 0.4

    @property
    def reach(self):
        """Horizontal reach in the XY plane (conservative)."""
        return self.l1 + self.l2

    # ------------------------------------------------------------------
    # Forward kinematics (XY projection – fast)
    # ------------------------------------------------------------------
    def fk(self, base_pos, q1=None, q2=None):
        """
        Return (elbow_xy, wrist_xy) in the world XY plane.
        base_pos can be (x,y) or (x,y,θ).
        """
        base_pos = np.asarray(base_pos).flatten()
        bx, by = base_pos[0], base_pos[1]
        yaw = base_pos[2] if len(base_pos) > 2 else 0.0

        if q1 is None:
            q1 = self.q[0]
        if q2 is None:
            q2 = self.q[1] + self.q[2]

        # Arm is mounted roughly above the base; we ignore the small offset
        # for the planner.
        c1, s1 = np.cos(yaw + q1), np.sin(yaw + q1)
        elbow = np.array([bx, by]) + self.l1 * np.array([c1, s1])
        c12, s12 = np.cos(yaw + q1 + q2), np.sin(yaw + q1 + q2)
        wrist = elbow + self.l2 * np.array([c12, s12])
        return elbow, wrist

    def fk_3d(self, base_pos, q=None):
        """
        Very approximate 3-D wrist position.
        Returns (x, y, z) of the gripper tip.
        """
        base_pos = np.asarray(base_pos).flatten()
        bx, by = base_pos[0], base_pos[1]
        yaw = base_pos[2] if len(base_pos) > 2 else 0.0
        if q is None:
            q = self.q

        # Simplified vertical FK (good enough for height checks)
        # joint2 & joint3 control height
        shoulder_h = 0.20          # height of arm base above ground
        z = shoulder_h + self.L1 * np.sin(q[1]) + self.L2 * np.sin(q[1] + q[2])
        z = max(0.02, z)

        # Horizontal projection
        reach_xy = (self.L1 * np.cos(q[1]) +
                    self.L2 * np.cos(q[1] + q[2]) +
                    self.L3 * 0.5)
        reach_xy = max(0.05, reach_xy)
        wx = bx + reach_xy * np.cos(yaw + q[0])
        wy = by + reach_xy * np.sin(yaw + q[0])
        return np.array([wx, wy, z])

    # ------------------------------------------------------------------
    # Inverse kinematics (XY + height-aware)
    # ------------------------------------------------------------------
    def can_reach(self, base_pos, target, target_z=None):
        base_pos = np.asarray(base_pos).flatten()
        target = np.asarray(target).flatten()
        d = np.linalg.norm(target[:2] - base_pos[:2])
        if d > self.reach + 1e-6 or d < 1e-3:
            return False
        # Height check (very conservative)
        if target_z is not None:
            if target_z > 0.45 or target_z < 0.05:
                return False
        return True

    def ik(self, base_pos, target, target_z=None):
        """
        Closed-form IK in the horizontal plane (elbow-up).
        Returns (q1, q2) for the 2-link projection, or None.
        """
        base_pos = np.asarray(base_pos).flatten()
        target = np.asarray(target).flatten()
        yaw = base_pos[2] if len(base_pos) > 2 else 0.0

        # Transform target into the arm's local frame (rotate by -yaw)
        dx = target[0] - base_pos[0]
        dy = target[1] - base_pos[1]
        # rotate into robot frame
        c, s = np.cos(-yaw), np.sin(-yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy

        d = np.hypot(lx, ly)
        if d > self.l1 + self.l2 or d < abs(self.l1 - self.l2):
            return None

        cos_q2 = (d * d - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        q2 = np.arccos(cos_q2)          # elbow-up

        a = np.arctan2(ly, lx)
        b = np.arctan2(self.l2 * np.sin(q2), self.l1 + self.l2 * np.cos(q2))
        q1 = a - b
        return (q1, q2)

    def ik_4dof(self, base_pos, target_xy, target_z=0.22):
        """
        Produce a 4-DOF joint vector suitable for MoveIt.
        Uses the 2-link solution for joint1 and distributes the rest.
        """
        sol = self.ik(base_pos, target_xy)
        if sol is None:
            return None
        q1, q2_2link = sol

        # Simple mapping from 2-link angle to shoulder/elbow
        # (tuned empirically for the real OpenManipulator)
        q2 = -0.6 + 0.3 * q2_2link          # shoulder
        q3 = 0.4 + 0.5 * q2_2link           # elbow
        q4 = -0.3 - 0.2 * q2_2link          # wrist

        # Height correction (very rough)
        if target_z is not None:
            if target_z < 0.15:
                q2 += 0.25
                q3 -= 0.15
            elif target_z > 0.30:
                q2 -= 0.15
                q3 += 0.10

        return np.array([q1, q2, q3, q4])

    def ik_sol(self, base_pos, target, target_z=None):
        """IK + grasp approach angle (for the old sampling interface)."""
        sol = self.ik(base_pos, target, target_z)
        if sol is None:
            return None
        q1, q2 = sol
        return q1, q2, q1 + q2

    def set_pose_to(self, base_pos, target, target_z=None):
        sol = self.ik(base_pos, target, target_z)
        if sol is None:
            return False
        self.q1, self.q2 = sol
        return True

    # ------------------------------------------------------------------
    # Collision (still mostly XY for speed)
    # ------------------------------------------------------------------
    def links_collide(self, world, base_pos, q1, q2, exclude=(),
                      link_buffer=0.05):
        base_pos = np.asarray(base_pos).flatten()
        elbow, wrist = self.fk(base_pos, q1, q2)
        seg1 = LineString([base_pos[:2], elbow]).buffer(link_buffer)
        seg2 = LineString([elbow, wrist]).buffer(link_buffer)
        for name, obj in world.objects.items():
            if name in exclude:
                continue
            if seg1.intersects(obj['polygon']) or seg2.intersects(obj['polygon']):
                return True
        return False

    def trajectory_clear(self, world, base_pos, q_from, q_to, exclude=(),
                         n=16, link_buffer=0.05):
        qf1, qf2 = q_from[0], q_from[1] if len(q_from) > 1 else q_from[0]
        qt1, qt2 = q_to[0], q_to[1] if len(q_to) > 1 else q_to[0]
        for t in np.linspace(0.0, 1.0, n):
            q1 = qf1 + t * (qt1 - qf1)
            q2 = qf2 + t * (qt2 - qf2)
            if self.links_collide(world, base_pos, q1, q2, exclude, link_buffer):
                return False
        return True

    def step_trajectory(self, world, base_pos, q_from, q_to, n=16):
        qf1 = q_from[0]
        qf2 = q_from[1] if len(q_from) > 1 else 0.0
        qt1 = q_to[0]
        qt2 = q_to[1] if len(q_to) > 1 else 0.0
        for t in np.linspace(0.0, 1.0, n):
            self.q1 = qf1 + t * (qt1 - qf1)
            self.q2 = qf2 + t * (qt2 - qf2)

    def go_to(self, world, base_pos, q_to, exclude=()):
        start = (self.q1, self.q2)
        q_to_2 = (q_to[0], q_to[1] if len(q_to) > 1 else 0.0)
        if not self.trajectory_clear(world, base_pos, start, q_to_2, exclude):
            return False
        self.step_trajectory(world, base_pos, start, q_to_2)
        if len(q_to) >= 4:
            self.q = np.asarray(q_to, dtype=float)
        return True

    def fold(self, world, base_pos, exclude=()):
        return self.go_to(world, base_pos, self.travel, exclude)

    def held_object_polygon(self, base_pos, obj_size=(0.08, 0.08)):
        """Axis-aligned box centered at the current wrist (XY)."""
        base_pos = np.asarray(base_pos).flatten()
        _, wrist = self.fk(base_pos)
        w, h = obj_size
        return box(wrist[0] - w / 2, wrist[1] - h / 2,
                   wrist[0] + w / 2, wrist[1] + h / 2)


class World:
    def __init__(self, width=4.0, height=4.0):
        """
        Default world size is smaller and closer to the real Gazebo
        scene (tables at ~1 m scale).
        """
        self.width = float(width)
        self.height = float(height)
        self.objects = {}
        self.tables = {}
        self.holding = None
        self.holding_color = None
        # robot_pos is now SE(2): [x, y, θ]
        self.robot_pos = np.array([0.0, 0.0, 0.0])
        self.arm = Arm()

        self.goals = {}   # name → np.array([x, y, z])

    def add_table(self, name, x, y, w, h, height=0.20, color=(220, 180, 255)):
        self.tables[name] = Table(name, x, y, w, h, height, color)
        return self.tables[name]

    def add_object(self, name, x, y, w=0.04, h=0.04, color=(255, 0, 0),
                   on_table=None, z=None):
        """
        Object size defaults to the real red_cube (4 cm).
        If z is None we place it on the table surface (or ground).
        """
        if z is None:
            if on_table and on_table in self.tables:
                z = self.tables[on_table].top_z + 0.02
            else:
                z = 0.02
        self.objects[name] = {
            'pos': np.array([x, y], dtype=float),
            'z': float(z),
            'size': (float(w), float(h)),
            'color': color,
            'polygon': box(x - w / 2, y - h / 2, x + w / 2, y + h / 2),
            'on_table': on_table,
        }

    def is_collision(self, pos, size=(0.25, 0.25)):
        """Base footprint collision (XY only)."""
        pos = np.asarray(pos).flatten()
        robot_box = box(pos[0] - size[0] / 2, pos[1] - size[1] / 2,
                        pos[0] + size[0] / 2, pos[1] + size[1] / 2)
        for obj in self.objects.values():
            if robot_box.intersection(obj['polygon']).area > 1e-9:
                return True
        for table in self.tables.values():
            if robot_box.intersection(table.polygon).area > 1e-9:
                return True
        return False

    def object_xyz(self, name):
        """Return (x, y, z) of a placed object."""
        obj = self.objects[name]
        return np.array([obj['pos'][0], obj['pos'][1], obj['z']])
