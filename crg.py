import numpy as np
from collections import defaultdict, deque
from shapely.geometry import LineString, box, Point
import itertools


def _overlaps(a, b):
    """Strict overlap test: boundary-only touching does not count as a
    collision.  Used for the inflated robot/object footprint checks so
    that parked configurations lying exactly on a table boundary (a
    common case for sampled approach bases) are not spuriously blocked.
    """
    return a.intersection(b).area > 1e-9


class CRGEdge:
    __slots__ = ('i', 'j', '_block_cache')

    def __init__(self, i, j):
        self.i = i
        self.j = j
        self._block_cache = {}

    def is_blocked(self, nodes, world, holding, obj_name, obj_pose, held_poly=None):
        """True if this edge is blocked by obj at obj_pose under current holding."""
        held = holding is not None
        key = (
            holding if held else None,
            obj_name,
            tuple(np.round(np.asarray(obj_pose).flatten(), 2)),
        )
        if key in self._block_cache:
            return self._block_cache[key]

        p_i = nodes[self.i]
        p_j = nodes[self.j]
        obj_poly = box(obj_pose[0] - 0.4, obj_pose[1] - 0.4,
                    obj_pose[0] + 0.4, obj_pose[1] + 0.4)

        # Base swept footprint (always)
        robot_r = 0.3 + (0.15 if held else 0.0)
        sweep = LineString([p_i, p_j]).buffer(robot_r)
        blocked = sweep.intersects(obj_poly)

        # Held object geometry (paper-style second check)
        if not blocked and held and held_poly is not None:
            if held_poly.intersects(obj_poly):
                blocked = True

        self._block_cache[key] = blocked
        return blocked

    def swept_blocked_by_table(self, world, nodes, radius):
        """True if the swept footprint of the robot (radius) travelling
        along this edge overlaps a table.  Static, so cached."""
        key = ("swept_table", radius)
        if key in self._block_cache:
            return self._block_cache[key]
        p_i = nodes[self.i]
        p_j = nodes[self.j]
        sweep = LineString([p_i, p_j]).buffer(radius)
        blocked = any(_overlaps(sweep, t.polygon)
                      for t in world.tables.values())
        self._block_cache[key] = blocked
        return blocked

    def clear_cache_for(self, obj_name):
        keys_to_delete = [k for k in self._block_cache if k[1] == obj_name]
        for k in keys_to_delete:
            del self._block_cache[k]


class CRG:
    def __init__(self, world, num_samples=80):
        self.world = world
        self.nodes = []
        self.edges = defaultdict(list)
        self._node_pos_to_idx = {}
        self._generate_nodes(num_samples)
        self.connect_nearby()

    def _in_table(self, pos):
        for table in self.world.tables.values():
            if table.polygon.covers(Point(pos)):
                return True
        return False

    # In class CRG, replace the method:

    def footprint_ok(self, pos, radius=0.3):
        """True if a robot footprint of 'radius' fits at pos (not inside a
        table or overlapping an object).  Approach configurations use a
        larger radius so that the robot plus a carried object can also
        stop there."""
        pos = np.array(pos).flatten()
        fb = box(pos[0] - radius, pos[1] - radius,
                 pos[0] + radius, pos[1] + radius)
        for table in self.world.tables.values():
            if _overlaps(fb, table.polygon):
                return False
        for obj in self.world.objects.values():
            if _overlaps(fb, obj['polygon']):
                return False
        return True

    def _generate_nodes(self, num_samples):
        base = [[2, 2], [4, 4], [6, 4], [8, 4], [8, 7], [8, 2], [3, 8], [5, 8], [7, 8]]
        base.append(list(self.world.robot_pos))
        for p in base:
            if self.footprint_ok(p):
                self.add_node(p)

        for goal_pos in self.world.goals.values():
            for dx in [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]:
                for dy in [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]:
                    p = goal_pos + np.array([dx, dy])
                    if self.footprint_ok(p):
                        self.add_node(p)

        for _ in range(num_samples):
            x = np.random.uniform(0.8, 9.2)
            y = np.random.uniform(0.8, 9.2)
            if self.footprint_ok([x, y]):
                self.add_node([x, y])

        for name, obj in self.world.objects.items():
            pos = obj['pos']
            offsets = [[1.2, 0], [-1.2, 0], [0, 1.2], [0, -1.2], [1.1, 1.1], [-1.1, -1.1]]
            for off in offsets:
                p = pos + np.array(off)
                if self.footprint_ok(p):
                    self.add_node(p)

        # Sample approach configurations (S-APPROACHES): for every object
        # pose and goal pose, a ring of configurations within arm reach of
        # the pose, so PICK/PLACE always admit a grounded approach config.
        for pos in list(self.world.objects.values()) + list(self.world.goals.values()):
            pos = pos['pos'] if isinstance(pos, dict) else np.asarray(pos).flatten()
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                for dist in (1.3, 1.6, 1.9):          # was only 1.5
                    p = pos + dist * np.array([np.cos(ang), np.sin(ang)])
                    if self.footprint_ok(p):
                        self.add_node(p)

    def add_node(self, pos):
        pos = np.array(pos).flatten()
        key = tuple(np.round(pos, 2))
        if key in self._node_pos_to_idx:
            return self._node_pos_to_idx[key]
        for i, p in enumerate(self.nodes):
            if np.linalg.norm(p - pos) < 0.4:
                self._node_pos_to_idx[key] = i
                return i
        idx = len(self.nodes)
        self.nodes.append(pos)
        self._node_pos_to_idx[key] = idx
        return idx

    def connect_nearby(self, radius=2.0, max_k=8):
        self.edges.clear()
        self._edge_cache = {}
        for i in range(len(self.nodes)):
            dists = []
            for j in range(len(self.nodes)):
                if i == j:
                    continue
                d = np.linalg.norm(self.nodes[i] - self.nodes[j])
                if d < radius:
                    dists.append((d, j))
            dists.sort()
            for d, j in dists[:max_k]:
                if j not in self.edges[i]:
                    e = CRGEdge(i, j)
                    self.edges[i].append(j)
                    self.edges[j].append(i)
                    self._edge_cache[(i, j)] = e
                    self._edge_cache[(j, i)] = e

    def get_edge(self, i, j):
        return self._edge_cache.get((i, j))

    def edge_blocked_by_table(self, nodes, i, j):
        p_i = nodes[i]
        p_j = nodes[j]
        line = LineString([p_i, p_j])
        for table in self.world.tables.values():
            if table.polygon.intersection(line).length > 0:
                return True
        return False

    def edge_blocked_endpoint_table(self, nodes, j, buffer=0.2):
        """True if the robot footprint (inflated by 'buffer' while it is
        carrying an object) parked at node j overlaps a table."""
        p = nodes[j]
        r = 0.3 + buffer
        fb = box(p[0] - r, p[1] - r, p[0] + r, p[1] + r)
        for table in self.world.tables.values():
            if _overlaps(fb, table.polygon):
                return True
        return False

    def nearest_node(self, pos):
        pos = np.array(pos).flatten()
        best_idx = 0
        best_dist = np.linalg.norm(self.nodes[0] - pos)
        for i in range(1, len(self.nodes)):
            d = np.linalg.norm(self.nodes[i] - pos)
            if d < best_dist:
                best_dist = d
                best_idx = i
        return best_idx

    def is_connected(self, from_pos, to_pos, state):
        from_pos = np.array(from_pos).flatten()
        to_pos = np.array(to_pos).flatten()
        if np.linalg.norm(from_pos - to_pos) < 0.3:
            return True

        held = state.holding is not None
        robot_r = 0.3 + (0.2 if held else 0.0)

        # Round swept-footprint model (mirrors is_path_clear / find_path).
        direct_line = LineString([from_pos, to_pos])
        sweep = direct_line.buffer(robot_r)
        robot_end = box(to_pos[0] - robot_r, to_pos[1] - robot_r,
                        to_pos[0] + robot_r, to_pos[1] + robot_r)
        # The mobile base cannot drive through a table, and cannot end
        # its move parked on a table.
        for table in self.world.tables.values():
            if table.polygon.intersection(direct_line).length > 0 or \
               _overlaps(table.polygon, robot_end):
                return False
        for obj_name, obj_pos in state.object_poses.items():
            if obj_name == state.holding:
                continue
            if obj_pos is None:
                continue
            obj_pos_arr = np.array(obj_pos).flatten()
            obj_poly = box(obj_pos_arr[0] - 0.4, obj_pos_arr[1] - 0.4,
                           obj_pos_arr[0] + 0.4, obj_pos_arr[1] + 0.4)
            if sweep.intersects(obj_poly):
                return False
        return True

    def find_path(self, from_pos, to_pos, state, ignore_objects=None):
        if ignore_objects is None:
            ignore_objects = set()
        else:
            ignore_objects = set(ignore_objects)

        if np.linalg.norm(np.array(from_pos).flatten() - np.array(to_pos).flatten()) < 0.3:
            return [from_pos]

        from_idx = self.add_node(from_pos)
        to_idx = self.add_node(to_pos)

        if from_idx == to_idx:
            return [from_pos]

        parent = {from_idx: None}
        q = deque([from_idx])
        found = False
        
        held = state.holding is not None
        held_poly = None
        if held:
            # Approximate: wrist of travel (folded) pose at start base
            arm = self.world.arm
            q1, q2 = arm.travel
            _, wrist = arm.fk(from_pos, q1, q2)
            held_poly = box(wrist[0] - 0.4, wrist[1] - 0.4,
                            wrist[0] + 0.4, wrist[1] + 0.4)


        while q:
            cur = q.popleft()
            if cur == to_idx:
                found = True
                break
            for nb_idx in self.edges.get(cur, []):
                if nb_idx in parent:
                    continue
                edge = self._edge_cache.get((cur, nb_idx))
                if edge is None:
                    continue
                blocked = False
                if edge.swept_blocked_by_table(self.world, self.nodes,
                                            0.5 if held else 0.3):
                    blocked = True
                if not blocked and held and self.edge_blocked_endpoint_table(
                        self.nodes, nb_idx):
                    blocked = True
                if not blocked:
                    for obj_name, obj_pos in state.object_poses.items():
                        
                        if obj_name == state.holding or obj_name in ignore_objects:
                            continue
                        if obj_pos is None:
                            continue
                        if edge.is_blocked(self.nodes, self.world, state.holding,
                                                obj_name, obj_pos, held_poly=held_poly):
                            blocked = True
                            break
                if not blocked:
                    parent[nb_idx] = cur
                    q.append(nb_idx)

        if not found:
            return None

        path = []
        cur = to_idx
        while cur is not None:
            path.append(self.nodes[cur])
            cur = parent[cur]
        path.reverse()
        return path

    def get_blocking_objects_for_edge(self, from_node_idx, to_node_idx, state):
        edge = self._edge_cache.get((from_node_idx, to_node_idx))
        if edge is None:
            return []
        blockers = []
        for obj_name, obj_pos in state.object_poses.items():
            if obj_name == state.holding:
                continue
            if obj_pos is None:
                continue
            if edge.is_blocked(self.nodes, self.world, state.holding, obj_name, obj_pos):
                blockers.append(obj_name)
        return blockers
