"""
Conditional Roadmap Graph (CRG) – semi-3D version.

The roadmap lives in the XY plane (base SE(2) is handled by storing
yaw only at the approach configurations).  Height is used only for
reachability, not for the roadmap connectivity itself.
"""

import numpy as np
from collections import defaultdict, deque
from shapely.geometry import LineString, box, Point


def _overlaps(a, b):
    return a.intersection(b).area > 1e-9


class CRGEdge:
    __slots__ = ('i', 'j', '_block_cache')

    def __init__(self, i, j):
        self.i = i
        self.j = j
        self._block_cache = {}

    def is_blocked(self, nodes, world, holding, obj_name, obj_pose, held_poly=None):
        held = holding is not None
        key = (
            holding if held else None,
            obj_name,
            tuple(np.round(np.asarray(obj_pose).flatten()[:2], 2)),
        )
        if key in self._block_cache:
            return self._block_cache[key]

        p_i = nodes[self.i][:2]
        p_j = nodes[self.j][:2]
        half = 0.05
        obj_poly = box(obj_pose[0] - half, obj_pose[1] - half,
                       obj_pose[0] + half, obj_pose[1] + half)

        robot_r = 0.18 + (0.06 if held else 0.0)
        sweep = LineString([p_i, p_j]).buffer(robot_r)
        blocked = sweep.intersects(obj_poly)

        if not blocked and held and held_poly is not None:
            if held_poly.intersects(obj_poly):
                blocked = True

        self._block_cache[key] = blocked
        return blocked

    def swept_blocked_by_table(self, world, nodes, radius):
        key = ("swept_table", radius)
        if key in self._block_cache:
            return self._block_cache[key]
        p_i = nodes[self.i][:2]
        p_j = nodes[self.j][:2]
        sweep = LineString([p_i, p_j]).buffer(radius)
        blocked = any(_overlaps(sweep, t.polygon)
                      for t in world.tables.values())
        self._block_cache[key] = blocked
        return blocked

    def clear_cache_for(self, obj_name):
        keys_to_delete = [k for k in self._block_cache
                          if isinstance(k, tuple) and len(k) > 1 and k[1] == obj_name]
        for k in keys_to_delete:
            del self._block_cache[k]


class CRG:
    def __init__(self, world, num_samples=80):
        self.world = world
        self.nodes = []          # each node is np.array([x, y]) or [x,y,θ]
        self.edges = defaultdict(list)
        self._node_pos_to_idx = {}
        self._edge_cache = {}
        self._generate_nodes(num_samples)
        self.connect_nearby()

    def _in_table(self, pos):
        for table in self.world.tables.values():
            if table.polygon.covers(Point(pos[:2])):
                return True
        return False

    def footprint_ok(self, pos, radius=0.18):
        pos = np.asarray(pos).flatten()
        fb = box(pos[0] - radius, pos[1] - radius,
                 pos[0] + radius, pos[1] + radius)
        for table in self.world.tables.values():
            if _overlaps(fb, table.polygon):
                return False
        for obj in self.world.objects.values():
            if _overlaps(fb, obj['polygon']):
                return False
        # world bounds
        if (pos[0] < 0.15 or pos[0] > self.world.width - 0.15 or
                pos[1] < 0.15 or pos[1] > self.world.height - 0.15):
            return False
        return True

    def _generate_nodes(self, num_samples):
        # Seed points around the real Gazebo layout
        seeds = [
            [0.0, 0.0], [0.5, 0.0], [0.0, 0.5],
            [0.65, 0.0], [0.0, 0.65],
            [-0.5, 0.0], [0.0, -0.5],
            [1.2, 0.0], [0.0, 1.2],
            [0.5, 0.5], [-0.3, 0.5], [0.5, -0.3],
        ]
        seeds.append(list(np.asarray(self.world.robot_pos).flatten()[:2]))

        for p in seeds:
            if self.footprint_ok(p):
                self.add_node(p)

        # Around goals
        for goal_pos in self.world.goals.values():
            g = np.asarray(goal_pos).flatten()[:2]
            for dx in np.linspace(-0.6, 0.6, 5):
                for dy in np.linspace(-0.6, 0.6, 5):
                    p = g + np.array([dx, dy])
                    if self.footprint_ok(p):
                        self.add_node(p)

        # Random samples
        for _ in range(num_samples):
            x = np.random.uniform(0.2, self.world.width - 0.2)
            y = np.random.uniform(0.2, self.world.height - 0.2)
            if self.footprint_ok([x, y]):
                self.add_node([x, y])

        # Around objects
        for name, obj in self.world.objects.items():
            pos = obj['pos']
            for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                for dist in (0.35, 0.45, 0.55):
                    p = pos + dist * np.array([np.cos(ang), np.sin(ang)])
                    if self.footprint_ok(p):
                        self.add_node(p)

        # Approach rings for goals
        for goal_pos in self.world.goals.values():
            pos = np.asarray(goal_pos).flatten()[:2]
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                for dist in (0.35, 0.45, 0.55):
                    p = pos + dist * np.array([np.cos(ang), np.sin(ang)])
                    if self.footprint_ok(p):
                        self.add_node(p)

    def add_node(self, pos):
        pos = np.asarray(pos).flatten()[:2]   # store only XY in the roadmap
        key = tuple(np.round(pos, 2))
        if key in self._node_pos_to_idx:
            return self._node_pos_to_idx[key]
        for i, p in enumerate(self.nodes):
            if np.linalg.norm(p[:2] - pos) < 0.12:
                self._node_pos_to_idx[key] = i
                return i
        idx = len(self.nodes)
        self.nodes.append(pos.copy())
        self._node_pos_to_idx[key] = idx
        return idx

    def connect_nearby(self, radius=0.70, max_k=10):
        self.edges.clear()
        self._edge_cache = {}
        n = len(self.nodes)
        for i in range(n):
            dists = []
            for j in range(n):
                if i == j:
                    continue
                d = np.linalg.norm(self.nodes[i][:2] - self.nodes[j][:2])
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
        p_i = nodes[i][:2]
        p_j = nodes[j][:2]
        line = LineString([p_i, p_j])
        for table in self.world.tables.values():
            if table.polygon.intersection(line).length > 0:
                return True
        return False

    def edge_blocked_endpoint_table(self, nodes, j, buffer=0.08):
        p = nodes[j][:2]
        r = 0.18 + buffer
        fb = box(p[0] - r, p[1] - r, p[0] + r, p[1] + r)
        for table in self.world.tables.values():
            if _overlaps(fb, table.polygon):
                return True
        return False

    def nearest_node(self, pos):
        pos = np.asarray(pos).flatten()[:2]
        best_idx = 0
        best_dist = np.linalg.norm(self.nodes[0][:2] - pos)
        for i in range(1, len(self.nodes)):
            d = np.linalg.norm(self.nodes[i][:2] - pos)
            if d < best_dist:
                best_dist = d
                best_idx = i
        return best_idx

    def is_connected(self, from_pos, to_pos, state):
        from_pos = np.asarray(from_pos).flatten()[:2]
        to_pos = np.asarray(to_pos).flatten()[:2]
        if np.linalg.norm(from_pos - to_pos) < 0.10:
            return True

        held = state.holding is not None
        robot_r = 0.16 + (0.03 if held else 0.0)

        direct_line = LineString([from_pos, to_pos])
        sweep = direct_line.buffer(robot_r)
        robot_end = box(to_pos[0] - robot_r, to_pos[1] - robot_r,
                        to_pos[0] + robot_r, to_pos[1] + robot_r)

        for table in self.world.tables.values():
            if table.polygon.intersection(direct_line).length > 0 or \
               _overlaps(table.polygon, robot_end):
                return False

        for obj_name, obj_pos in state.object_poses.items():
            if obj_name == state.holding:
                continue
            if obj_pos is None:
                continue
            obj_pos_arr = np.asarray(obj_pos).flatten()[:2]
            half = 0.05
            obj_poly = box(obj_pos_arr[0] - half, obj_pos_arr[1] - half,
                           obj_pos_arr[0] + half, obj_pos_arr[1] + half)
            if sweep.intersects(obj_poly):
                return False
        return True

    def _link_node(self, idx, radius=0.80, max_k=12):
        """Connect a (possibly newly added) node to its nearest neighbors."""
        if idx >= len(self.nodes):
            return
        pi = self.nodes[idx][:2]
        dists = []
        for j in range(len(self.nodes)):
            if j == idx:
                continue
            d = np.linalg.norm(self.nodes[j][:2] - pi)
            if d < radius:
                dists.append((d, j))
        dists.sort()
        for d, j in dists[:max_k]:
            if j not in self.edges[idx]:
                e = CRGEdge(idx, j)
                self.edges[idx].append(j)
                self.edges[j].append(idx)
                self._edge_cache[(idx, j)] = e
                self._edge_cache[(j, idx)] = e

    def find_path(self, from_pos, to_pos, state, ignore_objects=None):
        if ignore_objects is None:
            ignore_objects = set()
        else:
            ignore_objects = set(ignore_objects)

        from_xy = np.asarray(from_pos).flatten()[:2]
        to_xy = np.asarray(to_pos).flatten()[:2]

        if np.linalg.norm(from_xy - to_xy) < 0.10:
            return [from_pos]

        # Fast path: if the direct segment is clear, just go straight
        if self.is_connected(from_pos, to_pos, state):
            return [np.asarray(from_pos).flatten()[:2].copy(),
                    np.asarray(to_pos).flatten()[:2].copy()]

        from_idx = self.add_node(from_xy)
        to_idx = self.add_node(to_xy)
        # ensure newly inserted nodes are wired into the roadmap
        self._link_node(from_idx)
        self._link_node(to_idx)

        if from_idx == to_idx:
            return [from_pos]

        parent = {from_idx: None}
        q = deque([from_idx])
        found = False

        held = state.holding is not None
        held_poly = None
        if held:
            arm = self.world.arm
            q1, q2 = arm.travel[0], arm.travel[1] + arm.travel[2]
            _, wrist = arm.fk(from_pos, q1, q2)
            half = 0.04
            held_poly = box(wrist[0] - half, wrist[1] - half,
                            wrist[0] + half, wrist[1] + half)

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
                                               0.22 if held else 0.18):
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
            path.append(self.nodes[cur].copy())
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
            if edge.is_blocked(self.nodes, self.world, state.holding,
                               obj_name, obj_pos):
                blockers.append(obj_name)
        return blockers
