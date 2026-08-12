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
        self.target_pos = np.array(target_pos)
        self.crg = crg
        self.path = path  # optional precomputed CRG path from planner

    def apply(self, world):
        held = world.holding is not None
        buffer = 0.2 if held else 0.0
        base = np.array(world.robot_pos).flatten()

        if not held:
            world.arm.fold(world, base)

        path = self.path
        if path is None and self.crg is not None:
            state = State.from_world(world.robot_pos, world.holding,
                                     world.objects)
            path = self.crg.find_path(world.robot_pos, self.target_pos, state)
            if path is None:
                ignore = [n for n, o in world.objects.items()
                          if np.linalg.norm(o['pos'] - self.target_pos) < 1.8]
                if ignore:
                    path = self.crg.find_path(
                        world.robot_pos, self.target_pos, state,
                        ignore_objects=ignore)

        if path is not None:
            for node in path[1:]:
                node = np.array(node).flatten()
                if not self._step_to(world, node, buffer):
                    print(f"  → Move step blocked toward {np.round(node, 2)}")
                    return False
            return True

        if not self._step_to(world, np.array(self.target_pos).flatten(), buffer):
            print(f"  → Direct move blocked toward {np.round(self.target_pos, 2)}")
            return False
        return True

    def _step_to(self, world, to_pos, buffer, step=0.25):
        from_pos = np.array(world.robot_pos).flatten()
        seg = to_pos - from_pos
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-9:
            world.robot_pos = to_pos.copy()
            return True

        n = max(1, int(np.ceil(seg_len / step)))
        for k in range(1, n + 1):
            p = from_pos + seg * (k / n)
            if not is_path_clear(world, world.robot_pos, p, buffer=buffer):
                if k == n and is_path_clear(world, from_pos, to_pos, buffer=buffer):
                    world.robot_pos = to_pos.copy()
                    return True
                return False
            world.robot_pos = p.copy()
        return True

class Pick(Action):
    def __init__(self, obj_name, arm_q=None):
        super().__init__("Pick", (obj_name,))
        self.obj_name = obj_name
        self.arm_q = arm_q          # optional (q1, q2)

    def apply(self, world):
        if world.holding is not None:
            print("  → Already holding something!")
            return False
        if self.obj_name not in world.objects:
            print("  → Object not found!")
            return False

        obj = world.objects[self.obj_name]
        dist = np.linalg.norm(world.robot_pos - obj['pos'])
        print(f"  → Distance to {self.obj_name}: {dist:.2f}")

        base = np.array(world.robot_pos).flatten()
        if self.arm_q is not None:
            target_q = tuple(self.arm_q)   # reuse the planner's IK solution
        else:
            if dist > world.arm.reach:
                print("  → Object out of manipulator reach!")
                return False
            sol = world.arm.ik(base, obj['pos'])
            if sol is None:
                print("  → No IK solution for pickup pose!")
                return False
            target_q = sol

        start = (world.arm.q1, world.arm.q2)
        if not np.allclose(start, world.arm.travel, atol=0.15):
            if world.arm.trajectory_clear(world, base, start, world.arm.travel,
                                          exclude=(self.obj_name,)):
                world.arm.step_trajectory(world, base, start, world.arm.travel)
                start = world.arm.travel

        if world.arm.trajectory_clear(world, base, start, target_q,
                                      exclude=(self.obj_name,)):
            world.arm.step_trajectory(world, base, start, target_q)
        elif not world.arm.links_collide(world, base, target_q[0], target_q[1],
                                         exclude=(self.obj_name,)):
            # Sampler only guaranteed the final pose; accept it.
            world.arm.q1, world.arm.q2 = target_q
        else:
            print("  → Arm trajectory to grasp blocked!")
            return False


        world.holding_color = world.objects[self.obj_name]['color']
        world.holding = self.obj_name
        del world.objects[self.obj_name]
        world.arm.fold(world, base)
        world.holding_grasp = self.arm_q 
        print(f"  → Picked {self.obj_name} successfully!")
        return True


class Place(Action):
    def __init__(self, obj_name, target_pos, arm_q=None):
        super().__init__("Place", (obj_name, target_pos))
        self.obj_name = obj_name
        self.target_pos = np.array(target_pos)
        self.arm_q = arm_q

    def apply(self, world):
        if world.holding != self.obj_name:
            print("  → Not holding this object!")
            return False

        dist = np.linalg.norm(world.robot_pos - self.target_pos)
        base = np.array(world.robot_pos).flatten()

        if self.arm_q is not None:
            target_q = tuple(self.arm_q)
        else:
            if dist > world.arm.reach:
                print("  → Target out of manipulator reach!")
                return False
            sol = world.arm.ik(base, self.target_pos)
            if sol is None:
                print("  → No IK solution for place pose!")
                return False
            target_q = sol

        # Trajectory from current (usually folded) pose to place config.
        # Sampler only guaranteed the final pose; accept a clear final pose
        # even if the continuous joint path is blocked (same policy as Pick).
        start = (world.arm.q1, world.arm.q2)
        if world.arm.trajectory_clear(world, base, start, target_q,
                                      exclude=(self.obj_name,)):
            world.arm.step_trajectory(world, base, start, target_q)
        elif not world.arm.links_collide(world, base, target_q[0], target_q[1],
                                         exclude=(self.obj_name,)):
            world.arm.q1, world.arm.q2 = target_q
        else:
            print("  → Arm trajectory to place blocked!")
            return False

        target_box = box(self.target_pos[0] - 0.4, self.target_pos[1] - 0.4,
                         self.target_pos[0] + 0.4, self.target_pos[1] + 0.4)
        for name, other in world.objects.items():
            if name == self.obj_name:
                continue
            if target_box.intersects(other['polygon']):
                print("  → Collision with another object at target position!")
                return False

        world.objects[self.obj_name] = {
            'pos': self.target_pos.copy(),
            'size': (0.8, 0.8),
            'color': world.holding_color,
            'polygon': box(self.target_pos[0] - 0.4, self.target_pos[1] - 0.4,
                           self.target_pos[0] + 0.4, self.target_pos[1] + 0.4),
            'on_table': None,
        }
        world.holding = None
        world.arm.fold(world, base)
        print(f"  → Placed {self.obj_name} successfully!")
        return True