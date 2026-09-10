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

import robot_model as rm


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

    # Real link lengths, taken from the URDF via robot_model.
    L1 = rm.L1   # shoulder → elbow (0.130231, includes the 0.024 offset)
    L2 = rm.L2   # elbow → wrist
    L3 = rm.L3   # wrist → end_effector_link

    def __init__(self):
        # Current joint state (4 DOF), and the tucked posture used while
        # the base is driving.
        self.q = rm.Q_TRAVEL.copy()
        self.travel = rm.Q_TRAVEL.copy()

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
        """Max horizontal distance from the arm's yaw axis (0.380 m).

        Note this is measured from the joint1 axis, which sits 0.080 m
        *behind* base_link, so the reach measured from the robot centre
        is only 0.300 m.  Use :func:`robot_model.ik` for real checks.
        """
        return rm.MAX_REACH

    @property
    def reach_from_base(self):
        """Max horizontal reach measured from base_link (0.300 m)."""
        return rm.MAX_REACH_FROM_BASE

    # ------------------------------------------------------------------
    # Forward kinematics
    # ------------------------------------------------------------------
    def link_points_xy(self, base_pos, q=None):
        """World XY of (arm base, elbow, wrist, tip) for collision checks."""
        base_pos = np.asarray(base_pos).flatten()
        bx, by = base_pos[0], base_pos[1]
        yaw = base_pos[2] if len(base_pos) > 2 else 0.0
        if q is None:
            q = self.q
        q = np.asarray(q, dtype=float)

        _, elbow, wrist, tip = rm.fk_planar(q)
        pts = []
        for r in (0.0, float(elbow[0]), float(wrist[0]), float(tip[0])):
            lx = rm.ARM_X + r * np.cos(q[0])
            ly = r * np.sin(q[0])
            c, s = np.cos(yaw), np.sin(yaw)
            pts.append(np.array([bx + c * lx - s * ly, by + s * lx + c * ly]))
        return pts

    def fk(self, base_pos, q1=None, q2=None):
        """Legacy 2-link interface: returns (elbow_xy, wrist_xy).

        Kept for the 2-D visualiser.  The values now come from the real
        kinematics rather than from invented 0.28/0.30 m links.
        """
        q = self.q.copy()
        if q1 is not None:
            q[0] = q1
        if q2 is not None:
            # legacy callers pass the combined shoulder+elbow angle
            q[1], q[2] = q2 * 0.6, q2 * 0.4
        pts = self.link_points_xy(base_pos, q)
        return pts[1], pts[3]

    def fk_3d(self, base_pos, q=None):
        """World (x, y, z) of end_effector_link. Exact."""
        base_pos = np.asarray(base_pos).flatten()
        base = (base_pos[0], base_pos[1],
                base_pos[2] if len(base_pos) > 2 else 0.0)
        return rm.fk(self.q if q is None else q, base)

    # ------------------------------------------------------------------
    # Inverse kinematics (XY + height-aware)
    # ------------------------------------------------------------------
    def can_reach(self, base_pos, target, target_z=None):
        """True iff the real 4-DOF arm can put its tip on the target."""
        base_pos = np.asarray(base_pos).flatten()
        target = np.asarray(target).flatten()
        base = (base_pos[0], base_pos[1],
                base_pos[2] if len(base_pos) > 2 else 0.0)
        z = float(target[2]) if len(target) > 2 else (
            0.22 if target_z is None else float(target_z))
        tgt = np.array([target[0], target[1], z])
        q, _ = rm.best_ik(tgt, base)
        return q is not None

    def ik_full(self, base_pos, target, target_z=None, pitch_down=None):
        """Exact 4-DOF IK. Returns (q, pitch_down) or (None, None)."""
        base_pos = np.asarray(base_pos).flatten()
        target = np.asarray(target).flatten()
        base = (base_pos[0], base_pos[1],
                base_pos[2] if len(base_pos) > 2 else 0.0)
        z = float(target[2]) if len(target) > 2 else (
            0.22 if target_z is None else float(target_z))
        tgt = np.array([target[0], target[1], z])
        if pitch_down is not None:
            q = rm.ik(tgt, base, pitch_down)
            return (q, pitch_down) if q is not None else (None, None)
        return rm.best_ik(tgt, base)

    def ik(self, base_pos, target, target_z=None):
        """Legacy 2-value interface, derived from the exact solution."""
        q, _ = self.ik_full(base_pos, target, target_z)
        if q is None:
            return None
        return (float(q[0]), float(q[1] + q[2]))

    def ik_4dof(self, base_pos, target_xy, target_z=0.22):
        """The joint vector to send to the robot. Exact, limit-checked."""
        q, _ = self.ik_full(base_pos, target_xy, target_z)
        return q

    def ik_sol(self, base_pos, target, target_z=None):
        """Used by the approach sampler.

        Returns ``(q, pitch_down, approach_angle)`` where ``q`` is the
        full 4-DOF solution and ``approach_angle`` is the world heading
        from the object to the base -- i.e. the grasp direction, which
        section 8.1 of the paper discretises into grasp sectors.
        """
        q, pitch = self.ik_full(base_pos, target, target_z)
        if q is None:
            return None
        base_pos = np.asarray(base_pos).flatten()
        target = np.asarray(target).flatten()
        approach = np.arctan2(base_pos[1] - target[1],
                              base_pos[0] - target[0])
        return q, pitch, approach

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
    def __init__(self, width=4.0, height=4.0,
                 bounds=(-1.0, 1.8, -1.0, 1.8)):
        """
        Default world size is smaller and closer to the real Gazebo
        scene (tables at ~1 m scale).

        ``bounds`` is the (x_min, x_max, y_min, y_max) region the base may
        occupy.  It is given explicitly because the Gazebo scene is
        centred on the origin -- the roadmap must be allowed to sample
        negative coordinates, including the robot's own start pose.
        """
        self.width = float(width)
        self.height = float(height)
        self.bounds = tuple(float(b) for b in bounds)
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

    def is_collision(self, pos, margin=rm.SAFETY_MARGIN):
        """Base footprint collision, using the true oriented footprint.

        ``pos`` may be (x, y) or (x, y, yaw).  Without a yaw we fall back
        to the circumscribed disc, which is what a turn-in-place would
        sweep anyway.
        """
        pos = np.asarray(pos).flatten()
        if len(pos) > 2:
            fp = rm.footprint_polygon(pos[0], pos[1], pos[2], margin)
        else:
            fp = rm.turn_in_place_disc(pos[0], pos[1], margin)
        for obj in self.objects.values():
            if fp.intersection(obj['polygon']).area > 1e-9:
                return True
        for table in self.tables.values():
            if fp.intersection(table.polygon).area > 1e-9:
                return True
        return False

    def is_swept_collision(self, p_from, p_to, margin=rm.SAFETY_MARGIN,
                           yaw=None):
        """Does driving straight from ``p_from`` to ``p_to`` hit anything?

        Uses the same swept oriented footprint the CRG uses to validate
        roadmap edges (``robot_model.swept_footprint``), so the executor
        and the planner agree about what a legal straight leg is.  Pass
        ``yaw`` for a reverse move, where the heading is not the
        direction of travel.
        """
        fp = rm.swept_footprint(np.asarray(p_from).flatten()[:2],
                                np.asarray(p_to).flatten()[:2], margin, yaw)
        for obj in self.objects.values():
            if fp.intersection(obj['polygon']).area > 1e-9:
                return True
        for table in self.tables.values():
            if fp.intersection(table.polygon).area > 1e-9:
                return True
        return False

    def object_xyz(self, name):
        """Return (x, y, z) of a placed object."""
        obj = self.objects[name]
        return np.array([obj['pos'][0], obj['pos'][1], obj['z']])
