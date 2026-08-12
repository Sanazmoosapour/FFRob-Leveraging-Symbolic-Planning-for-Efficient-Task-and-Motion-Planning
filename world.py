import numpy as np
from shapely.geometry import Point, Polygon, box, LineString


class Table:
    def __init__(self, name, x, y, w, h, height=1.0, color=(220, 200, 255)):
        self.name = name
        self.pos = np.array([x, y])
        self.w = w
        self.h = h
        self.height = height
        self.color = color
        self.polygon = box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    def __repr__(self):
        return f"Table({self.name}, pos={self.pos}, {self.w}x{self.h})"


class Arm:
    """2D planar arm (2 revolute joints) mounted on the mobile base."""

    def __init__(self, l1=0.95, l2=0.85):
        self.l1 = l1
        self.l2 = l2
        self.q1 = 0.0
        self.q2 = 0.0
        # Folded "travel" configuration used while the base is driving:
        # first link along +x, second link doubled back so the wrist sits
        # next to the base (keeps the arm compact while navigating).
        self.travel = (0.0, np.pi)

    @property
    def reach(self):
        return self.l1 + self.l2

    def fk(self, base_pos, q1=None, q2=None):
        q1 = self.q1 if q1 is None else q1
        q2 = self.q2 if q2 is None else q2
        base_pos = np.array(base_pos).flatten()
        elbow = base_pos + self.l1 * np.array([np.cos(q1), np.sin(q1)])
        wrist = elbow + self.l2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
        return elbow, wrist

    def can_reach(self, base_pos, target):
        base_pos = np.array(base_pos).flatten()
        target = np.array(target).flatten()
        d = np.linalg.norm(target - base_pos)
        return d <= self.reach + 1e-6 and d >= 1e-3

    def ik(self, base_pos, target):
        """Closed-form inverse kinematics (elbow-up). Returns (q1, q2) or None."""
        base_pos = np.array(base_pos).flatten()
        target = np.array(target).flatten()
        dx = target[0] - base_pos[0]
        dy = target[1] - base_pos[1]
        d = np.hypot(dx, dy)
        if d > self.l1 + self.l2 or d < abs(self.l1 - self.l2):
            return None
        c2 = (d * d - self.l1 * self.l1 - self.l2 * self.l2) / (2 * self.l1 * self.l2)
        c2 = np.clip(c2, -1.0, 1.0)
        q2 = np.arccos(c2)
        a = np.arctan2(dy, dx)
        b = np.arctan2(self.l2 * np.sin(q2), self.l1 + self.l2 * np.cos(q2))
        q1 = a - b
        return (q1, q2)

    def set_pose_to(self, base_pos, target):
        sol = self.ik(base_pos, target)
        if sol is None:
            return False
        self.q1, self.q2 = sol
        return True

    def ik_sol(self, base_pos, target):
        """IK plus the resulting grasp approach angle (gripper
        orientation phi = q1 + q2, the direction the gripper faces)."""
        sol = self.ik(base_pos, target)
        if sol is None:
            return None
        q1, q2 = sol
        return q1, q2, q1 + q2

    # ------------------------------------------------------------------
    # Link collision + joint-space trajectories (Stage C).
    # ------------------------------------------------------------------
    def links_collide(self, world, base_pos, q1, q2, exclude=(),
                      link_buffer=0.05):
        """True if either arm link (grown by link_buffer) collides with a
        placed object (objects in 'exclude' are ignored).

        Tables are not checked: the manipulator operates above table
        height and must reach over tables to pick objects on them; the
        mobile base footprint is what keeps the robot off tables.
        """
        base_pos = np.array(base_pos).flatten()
        elbow, wrist = self.fk(base_pos, q1, q2)
        seg1 = LineString([base_pos, elbow]).buffer(link_buffer)
        seg2 = LineString([elbow, wrist]).buffer(link_buffer)
        for name, obj in world.objects.items():
            if name in exclude:
                continue
            if seg1.intersects(obj['polygon']) or seg2.intersects(obj['polygon']):
                return True
        return False

    def trajectory_clear(self, world, base_pos, q_from, q_to, exclude=(),
                         n=16, link_buffer=0.05):
        """True if linear interpolation in joint space from q_from to q_to
        is collision free (sampled at n configurations)."""
        qf1, qf2 = q_from
        qt1, qt2 = q_to
        for t in np.linspace(0.0, 1.0, n):
            q1 = qf1 + t * (qt1 - qf1)
            q2 = qf2 + t * (qt2 - qf2)
            if self.links_collide(world, base_pos, q1, q2, exclude,
                                  link_buffer):
                return False
        return True

    def step_trajectory(self, world, base_pos, q_from, q_to, n=16):
        """Drive the arm joints along the joint-space interpolation."""
        qf1, qf2 = q_from
        qt1, qt2 = q_to
        for t in np.linspace(0.0, 1.0, n):
            self.q1 = qf1 + t * (qt1 - qf1)
            self.q2 = qf2 + t * (qt2 - qf2)

    def go_to(self, world, base_pos, q_to, exclude=()):
        """Plan a collision-free trajectory to q_to and execute it.
        Returns False if no valid trajectory exists."""
        start = (self.q1, self.q2)
        if not self.trajectory_clear(world, base_pos, start, q_to, exclude):
            return False
        self.step_trajectory(world, base_pos, start, q_to)
        return True

    def fold(self, world, base_pos, exclude=()):
        """Move the arm to the compact travel posture (Stage E)."""
        return self.go_to(world, base_pos, self.travel, exclude)
    
    def held_object_polygon(self, base_pos, obj_size=(0.8, 0.8)):
        """Axis-aligned box centered at the current wrist (gripper)."""
        base_pos = np.array(base_pos).flatten()
        _, wrist = self.fk(base_pos)
        w, h = obj_size
        return box(wrist[0] - w / 2, wrist[1] - h / 2,
                wrist[0] + w / 2, wrist[1] + h / 2)


class World:
    def __init__(self, width=10, height=10):
        self.width = width
        self.height = height
        self.objects = {}
        self.tables = {}
        self.holding = None
        self.holding_color = None
        self.robot_pos = np.array([2.0, 2.0])
        self.arm = Arm()

        self.goals = {
            "red":   np.array([8.0, 5.0]),
            "green": np.array([8.0, 7.0]),
            "blue":  np.array([8.0, 3.0])
        }

    def add_table(self, name, x, y, w, h, height=1.0, color=(220, 180, 255)):
        self.tables[name] = Table(name, x, y, w, h, height, color)
        return self.tables[name]

    def add_object(self, name, x, y, w=0.8, h=0.8, color=(255, 0, 0),
                   on_table=None):
        self.objects[name] = {
            'pos': np.array([x, y]),
            'size': (w, h),
            'color': color,
            'polygon': box(x - w / 2, y - h / 2, x + w / 2, y + h / 2),
            'on_table': on_table,
        }

    def is_collision(self, pos, size=(0.6, 0.6)):
        robot_box = box(pos[0] - size[0] / 2, pos[1] - size[1] / 2,
                        pos[0] + size[0] / 2, pos[1] + size[1] / 2)
        for name, obj in self.objects.items():
            if robot_box.intersection(obj['polygon']).area > 1e-9:
                return True
        for name, table in self.tables.items():
            if robot_box.intersection(table.polygon).area > 1e-9:
                return True
        return False