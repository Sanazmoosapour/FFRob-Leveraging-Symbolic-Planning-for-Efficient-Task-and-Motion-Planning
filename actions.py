import numpy as np
from shapely.geometry import box
from state import State
from utils import is_path_clear


class Action:
    def __init__(self, name, params):
        self.name = name
        self.params = params

    def __str__(self):
        return f"{self.name}{self.params}"


class Move(Action):
    def __init__(self, target_pos, crg=None, path=None):
        super().__init__("Move", (target_pos,))
        self.target_pos = np.asarray(target_pos).flatten()
        self.crg = crg
        self.path = path

    def apply(self, world):
        held = world.holding is not None
        buffer = 0.08 if held else 0.0
        base = np.asarray(world.robot_pos).flatten()

        if not held:
            world.arm.fold(world, base)

        path = self.path
        if path is None and self.crg is not None:
            state = State.from_world(world.robot_pos, world.holding,
                                     world.objects)
            path = self.crg.find_path(world.robot_pos, self.target_pos, state)
            if path is None:
                ignore = [n for n, o in world.objects.items()
                          if np.linalg.norm(o['pos'][:2] -
                                            self.target_pos[:2]) < 0.6]
                if ignore:
                    path = self.crg.find_path(
                        world.robot_pos, self.target_pos, state,
                        ignore_objects=ignore)

        if path is not None:
            for node in path[1:]:
                node = np.asarray(node).flatten()
                if not self._step_to(world, node, buffer):
                    print(f"  → Move step blocked toward {np.round(node[:2], 2)}")
                    return False
            # final orientation if provided
            if len(self.target_pos) >= 3:
                world.robot_pos = np.array([
                    world.robot_pos[0], world.robot_pos[1], self.target_pos[2]
                ])
            return True

        if not self._step_to(world, self.target_pos, buffer):
            print(f"  → Direct move blocked toward {np.round(self.target_pos[:2], 2)}")
            return False
        return True

    def _step_to(self, world, to_pos, buffer, step=0.08):
        from_pos = np.asarray(world.robot_pos).flatten()
        to_pos = np.asarray(to_pos).flatten()
        seg = to_pos[:2] - from_pos[:2]
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            # only update yaw if present
            if len(to_pos) >= 3:
                world.robot_pos = np.array([from_pos[0], from_pos[1], to_pos[2]])
            return True

        n = max(1, int(np.ceil(seg_len / step)))
        for k in range(1, n + 1):
            p = from_pos[:2] + seg * (k / n)
            # keep current yaw while moving
            yaw = from_pos[2] if len(from_pos) > 2 else 0.0
            if len(to_pos) >= 3 and k == n:
                yaw = to_pos[2]
            candidate = np.array([p[0], p[1], yaw])
            if not is_path_clear(world, world.robot_pos, candidate, buffer=buffer):
                if k == n and is_path_clear(world, from_pos, to_pos, buffer=buffer):
                    world.robot_pos = candidate
                    return True
                return False
            world.robot_pos = candidate
        return True


class Pick(Action):
    def __init__(self, obj_name, arm_q=None):
        super().__init__("Pick", (obj_name,))
        self.obj_name = obj_name
        self.arm_q = arm_q          # optional (q1, q2) or 4-DOF

    def apply(self, world):
        if world.holding is not None:
            print("  → Already holding something!")
            return False
        if self.obj_name not in world.objects:
            print("  → Object not found!")
            return False

        obj = world.objects[self.obj_name]
        target_xy = obj['pos']
        target_z = obj.get('z', 0.22)
        dist = np.linalg.norm(np.asarray(world.robot_pos)[:2] - target_xy)
        print(f"  → Distance to {self.obj_name}: {dist:.2f}  (z={target_z:.2f})")

        base = np.asarray(world.robot_pos).flatten()
        if self.arm_q is not None:
            target_q = tuple(self.arm_q)
        else:
            if dist > world.arm.reach:
                print("  → Object out of manipulator reach!")
                return False
            sol = world.arm.ik(base, target_xy, target_z)
            if sol is None:
                print("  → No IK solution for pickup pose!")
                return False
            target_q = sol

        start = (world.arm.q1, world.arm.q2)
        travel_2 = (world.arm.travel[0], world.arm.travel[1] + world.arm.travel[2])

        if not np.allclose(start, travel_2, atol=0.2):
            if world.arm.trajectory_clear(world, base, start, travel_2,
                                          exclude=(self.obj_name,)):
                world.arm.step_trajectory(world, base, start, travel_2)
                start = travel_2

        if world.arm.trajectory_clear(world, base, start, target_q,
                                      exclude=(self.obj_name,)):
            world.arm.step_trajectory(world, base, start, target_q)
        elif not world.arm.links_collide(world, base, target_q[0],
                                         target_q[1] if len(target_q) > 1 else 0.0,
                                         exclude=(self.obj_name,)):
            world.arm.q1, world.arm.q2 = target_q[0], target_q[1] if len(target_q) > 1 else 0.0
        else:
            print("  → Arm trajectory to grasp blocked!")
            return False

        # Store 4-DOF if we can compute it (for the ROS bridge)
        q4 = world.arm.ik_4dof(base, target_xy, target_z)
        if q4 is not None:
            world.arm.q = q4

        world.holding_color = world.objects[self.obj_name]['color']
        world.holding = self.obj_name
        del world.objects[self.obj_name]
        world.arm.fold(world, base)
        print(f"  → Picked {self.obj_name} successfully!")
        return True


class Place(Action):
    def __init__(self, obj_name, target_pos, arm_q=None):
        super().__init__("Place", (obj_name, target_pos))
        self.obj_name = obj_name
        self.target_pos = np.asarray(target_pos).flatten()  # may be (x,y) or (x,y,z)
        self.arm_q = arm_q

    def apply(self, world):
        if world.holding != self.obj_name:
            print("  → Not holding this object!")
            return False

        target_xy = self.target_pos[:2]
        target_z = self.target_pos[2] if len(self.target_pos) > 2 else 0.22

        dist = np.linalg.norm(np.asarray(world.robot_pos)[:2] - target_xy)
        base = np.asarray(world.robot_pos).flatten()

        if self.arm_q is not None:
            target_q = tuple(self.arm_q)
        else:
            if dist > world.arm.reach:
                print("  → Target out of manipulator reach!")
                return False
            sol = world.arm.ik(base, target_xy, target_z)
            if sol is None:
                print("  → No IK solution for place pose!")
                return False
            target_q = sol

        start = (world.arm.q1, world.arm.q2)
        if world.arm.trajectory_clear(world, base, start, target_q,
                                      exclude=(self.obj_name,)):
            world.arm.step_trajectory(world, base, start, target_q)
        elif not world.arm.links_collide(world, base, target_q[0],
                                         target_q[1] if len(target_q) > 1 else 0.0,
                                         exclude=(self.obj_name,)):
            world.arm.q1 = target_q[0]
            world.arm.q2 = target_q[1] if len(target_q) > 1 else 0.0
        else:
            print("  → Arm trajectory to place blocked!")
            return False

        half = 0.05
        target_box = box(target_xy[0] - half, target_xy[1] - half,
                         target_xy[0] + half, target_xy[1] + half)
        for name, other in world.objects.items():
            if name == self.obj_name:
                continue
            if target_box.intersects(other['polygon']):
                print("  → Collision with another object at target position!")
                return False

        # Place on the table surface if possible
        place_z = target_z
        for t in world.tables.values():
            if t.polygon.contains(box(target_xy[0]-0.01, target_xy[1]-0.01,
                                      target_xy[0]+0.01, target_xy[1]+0.01)):
                place_z = t.top_z + 0.02
                break

        world.objects[self.obj_name] = {
            'pos': target_xy.copy(),
            'z': place_z,
            'size': (0.04, 0.04),
            'color': world.holding_color,
            'polygon': box(target_xy[0] - 0.02, target_xy[1] - 0.02,
                           target_xy[0] + 0.02, target_xy[1] + 0.02),
            'on_table': None,
        }
        world.holding = None
        world.arm.fold(world, base)
        print(f"  → Placed {self.obj_name} successfully at z={place_z:.2f}!")
        return True
