"""
Conditional Roadmap Graph (CRG) – semi-3D version.

The roadmap lives in the XY plane (base SE(2) is handled by storing
yaw only at the approach configurations).  Height is used only for
reachability, not for the roadmap connectivity itself.
"""

import numpy as np
from collections import Counter, defaultdict, deque
from shapely.geometry import LineString, box, Point

import robot_model as rm
from sampling import APPROACH_DISTS

#: Radius of the "stand-off" ring of roadmap nodes around each target.
#: The executor turns in place here and then drives straight in, so it
#: must sit far enough out that the turning disc (BASE_RADIUS + margin)
#: clears the table.  ``max(APPROACH_DISTS)`` + the executor's
#: ``PRE_APPROACH`` back-off.
TURN_RING_DIST = max(APPROACH_DISTS) + 0.20      # 0.48


def _overlaps(a, b):
    return a.intersection(b).area > 1e-9


class CRGEdge:
    __slots__ = ('i', 'j', '_block_cache')

    def __init__(self, i, j):
        self.i = i
        self.j = j
        self._block_cache = {}

    def is_blocked(self, nodes, world, holding, obj_name, obj_pose, held_poly=None):
        if obj_pose is None:
            return False
        held = holding is not None
        key = (
            holding if held else None,
            obj_name,
            tuple(np.round(np.asarray(obj_pose).flatten()[:2], 2)),
            # The held object's footprint is part of what makes an edge
            # unsafe, so it has to be part of the cache key -- otherwise a
            # stale verdict from a different carry pose gets reused.
            None if held_poly is None else
            tuple(np.round(np.asarray(held_poly.bounds), 2)),
        )
        if key in self._block_cache:
            return self._block_cache[key]

        p_i = nodes[self.i][:2]
        p_j = nodes[self.j][:2]
        half = 0.05
        obj_poly = box(obj_pose[0] - half, obj_pose[1] - half,
                       obj_pose[0] + half, obj_pose[1] + half)

        # True swept footprint of a straight drive, not a disc buffer.
        # Check both directions: shared edge is undirected but footprint is not.
        sweep = rm.swept_footprint(p_i, p_j)
        sweep_rev = rm.swept_footprint(p_j, p_i)
        blocked = sweep.intersects(obj_poly) or sweep_rev.intersects(obj_poly)

        if not blocked and held and held_poly is not None:
            if held_poly.intersects(obj_poly):
                blocked = True

        self._block_cache[key] = blocked
        return blocked

    def swept_blocked_by_table(self, world, nodes, margin=rm.SAFETY_MARGIN,
                               from_idx=None, to_idx=None):
        """Directional table sweep. Pass from_idx/to_idx for travel direction."""
        if from_idx is not None and to_idx is not None:
            key = ("swept_table", round(float(margin), 3), int(from_idx), int(to_idx))
            if key in self._block_cache:
                return self._block_cache[key]
            p_a = nodes[from_idx][:2]
            p_b = nodes[to_idx][:2]
            sweep = rm.swept_footprint(p_a, p_b, margin)
            blocked = any(_overlaps(sweep, t.polygon) for t in world.tables.values())
            self._block_cache[key] = blocked
            return blocked

        key = ("swept_table", round(float(margin), 3))
        if key in self._block_cache:
            return self._block_cache[key]
        p_i = nodes[self.i][:2]
        p_j = nodes[self.j][:2]
        s1 = rm.swept_footprint(p_i, p_j, margin)
        s2 = rm.swept_footprint(p_j, p_i, margin)
        blocked = (
            any(_overlaps(s1, t.polygon) for t in world.tables.values())
            and any(_overlaps(s2, t.polygon) for t in world.tables.values())
        )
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
        #: Bumped whenever nodes or edges change, so the static-component
        #: labelling can be cached without ever going stale.
        self._topo_version = 0
        self._static_comp_cache = None
        #: (i, j) -> does the centre line cut a table?  Pure function of
        #: the node coordinates, which never move, so this never expires.
        self._table_edge_cache = {}
        self._generate_nodes(num_samples)
        self.connect_nearby()

    def _in_table(self, pos):
        for table in self.world.tables.values():
            if table.polygon.covers(Point(pos[:2])):
                return True
        return False

    def footprint_ok(self, pos, margin=rm.SAFETY_MARGIN):
        """Can the base occupy ``pos`` without touching anything?

        ``pos`` may carry a yaw, in which case the true oriented
        rectangle is used; otherwise we use the circumscribed disc, which
        is what the robot sweeps when it turns on the spot.

        The old version hard-coded world bounds of ``[0.15, width-0.15]``,
        which silently rejected every sample with a negative coordinate --
        including the robot's own start pose at the origin.
        """
        pos = np.asarray(pos).flatten()
        if len(pos) > 2:
            fp = rm.footprint_polygon(pos[0], pos[1], pos[2], margin)
        else:
            fp = rm.turn_in_place_disc(pos[0], pos[1], margin)
        for table in self.world.tables.values():
            if _overlaps(fp, table.polygon):
                return False
        for obj in self.world.objects.values():
            if _overlaps(fp, obj['polygon']):
                return False
        x_min, x_max, y_min, y_max = self.world.bounds
        if not (x_min <= pos[0] <= x_max and y_min <= pos[1] <= y_max):
            return False
        return True

    def _generate_nodes(self, num_samples):
        x_min, x_max, y_min, y_max = self.world.bounds

        # Seed points around the real Gazebo layout
        seeds = [
            [0.0, 0.0], [0.4, 0.0], [0.0, 0.4],
            [0.62, 0.0], [0.0, 0.62],
            [-0.4, 0.0], [0.0, -0.4],
            [0.5, 0.5], [-0.3, 0.5], [0.5, -0.3],
        ]
        seeds.append(list(np.asarray(self.world.robot_pos).flatten()[:2]))

        for p in seeds:
            if self.footprint_ok(p):
                self.add_node(p)

        # Random samples over the whole (possibly negative) work area.
        for _ in range(num_samples):
            x = np.random.uniform(x_min, x_max)
            y = np.random.uniform(y_min, y_max)
            if self.footprint_ok([x, y]):
                self.add_node([x, y])

        # Approach rings around objects and goals.  The radii bracket the
        # arm's real working distance: the base centre has to sit roughly
        # 0.05-0.30 m from the target (see robot_model.MAX_REACH_FROM_BASE).
        ring_targets = [np.asarray(o['pos']).flatten()[:2]
                        for o in self.world.objects.values()]
        ring_targets += [np.asarray(g).flatten()[:2]
                         for g in self.world.goals.values()]
        for pos in ring_targets:
            for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                for dist in APPROACH_DISTS:
                    p = pos + dist * np.array([np.cos(ang), np.sin(ang)])
                    # Approach nodes carry the yaw that faces the target,
                    # so the tight oriented footprint is what gets tested.
                    yaw = np.arctan2(pos[1] - p[1], pos[0] - p[0])
                    if self.footprint_ok([p[0], p[1], yaw]):
                        self.add_node(p)
                # A stand-off ring the robot can safely turn on.  This is
                # where the executor does its final in-place rotation
                # (main_tamp_solver.PRE_APPROACH back from the approach
                # pose), so putting roadmap nodes here keeps the planned
                # path and the executed motion in agreement.
                p = pos + TURN_RING_DIST * np.array([np.cos(ang), np.sin(ang)])
                if self.footprint_ok(p):
                    self.add_node(p)

    def add_node(self, pos):
        pos = np.asarray(pos).flatten()[:2]   # store only XY in the roadmap
        key = tuple(np.round(pos, 2))
        if key in self._node_pos_to_idx:
            return self._node_pos_to_idx[key]
        for i, p in enumerate(self.nodes):
            if np.linalg.norm(p[:2] - pos) < 0.05:
                self._node_pos_to_idx[key] = i
                return i
        idx = len(self.nodes)
        self.nodes.append(pos.copy())
        self._node_pos_to_idx[key] = idx
        self._topo_version += 1
        return idx

    def _add_edge(self, i, j):
        """Insert the undirected edge (i, j) if it is not already there."""
        if i == j or j in self.edges[i]:
            return False
        e = CRGEdge(i, j)
        self.edges[i].append(j)
        self.edges[j].append(i)
        self._edge_cache[(i, j)] = e
        self._edge_cache[(j, i)] = e
        self._topo_version += 1
        return True

    def connect_nearby(self, radius=0.70, max_k=10):
        self.edges.clear()
        self._edge_cache = {}
        self._topo_version += 1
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
                self._add_edge(i, j)
        # A k-nearest roadmap is not a connected roadmap.  See
        # bridge_components() for why this call is not optional.
        self.bridge_components(radius)

    # ------------------------------------------------------------------
    # Connectivity repair
    # ------------------------------------------------------------------

    def _swept_table_clear(self, i, j, margin=rm.SAFETY_MARGIN):
        """Is a straight drive between nodes i and j clear of every table?

        Uses the true swept oriented footprint, in both travel
        directions, and accepts the edge if *either* direction is
        drivable -- which is precisely the per-direction test
        ``find_path`` applies later via ``swept_blocked_by_table``.  So an
        edge accepted here is one the motion search can really use; this
        is deliberately stricter than ``edge_blocked_by_table``, which
        only tests the centre line and has no footprint width.
        """
        p_i = self.nodes[i][:2]
        p_j = self.nodes[j][:2]
        tables = self.world.tables.values()
        for a, b in ((p_i, p_j), (p_j, p_i)):
            sweep = rm.swept_footprint(a, b, margin)
            if not any(_overlaps(sweep, t.polygon) for t in tables):
                return True
        return False

    def static_components(self):
        """Component label per node using only *static* (table) blocking.

        This is the same graph ``rpg._static_components`` walks -- movable
        objects are ignored, as in S-MOVE -- and it is what gates which
        MOVE actions get grounded at all.  Cached against
        ``_topo_version`` so repeated queries during grounding are free.
        """
        cached = self._static_comp_cache
        if cached is not None and cached[0] == self._topo_version:
            return cached[1]
        comp = {}
        cid = 0
        for start in range(len(self.nodes)):
            if start in comp:
                continue
            comp[start] = cid
            q = deque([start])
            while q:
                cur = q.popleft()
                for nb in self.edges.get(cur, []):
                    if nb in comp:
                        continue
                    if self.edge_blocked_by_table(self.nodes, cur, nb):
                        continue
                    comp[nb] = cid
                    q.append(nb)
            cid += 1
        self._static_comp_cache = (self._topo_version, comp,
                                   Counter(comp.values()))
        return comp

    def static_component_sizes(self):
        """Node count per static component (see :meth:`static_components`)."""
        self.static_components()
        return self._static_comp_cache[2]

    def bridge_components(self, radius=0.70):
        """Reconnect static components that the degree cap tore apart.

        ``connect_nearby`` keeps only each node's ``max_k`` nearest
        neighbours.  Wherever the roadmap is locally dense -- and it is
        densest exactly around objects, because every object contributes
        an approach ring of 3 radii x 24 angles -- those ten slots are
        consumed by ring neighbours a few centimetres away, and the one
        *long* edge that threads a narrow gap is discarded.  The gap then
        does not exist as far as the roadmap is concerned.

        That is not a cosmetic loss.  ``rpg.ground_actions`` refuses to
        ground MOVE between two configurations in different static
        components, so a torn roadmap makes the goal *symbolically*
        unreachable: the relaxed planning graph returns h = inf and the
        search never expands a node.  It also makes reachability
        **non-monotone in the sample count** -- adding samples pulls each
        node's ten nearest neighbours closer, so longer critical edges are
        pruned and a roadmap that worked at 80 samples can fail at 160.

        The repair is a Kruskal pass over the component graph: consider
        every candidate pair under ``radius`` that joins two different
        components, shortest first, and keep the ones whose swept
        footprint is genuinely drivable (``_swept_table_clear``).  Because
        it only ever *adds* geometrically validated edges it cannot
        invalidate an existing plan, and ``find_path`` re-checks every
        edge against the live state anyway, so a bridge that later turns
        out to be blocked by a movable object is simply not taken.

        Returns the number of edges added.
        """
        comp = self.static_components()
        labels = set(comp.values())
        if len(labels) <= 1:
            return 0

        parent = {c: c for c in labels}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        n = len(self.nodes)
        # Vectorised per-row so the candidate sweep stays cheap: one numpy
        # call per node instead of a Python-level O(n^2) distance loop.
        pts = np.asarray([nd[:2] for nd in self.nodes], dtype=float)
        lab = np.asarray([comp[i] for i in range(n)])
        cands = []
        for i in range(n - 1):
            d = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
            mask = (d < radius) & (lab[i + 1:] != lab[i])
            for off in np.nonzero(mask)[0]:
                cands.append((float(d[off]), i, i + 1 + int(off)))
        cands.sort()

        added = 0
        for _d, i, j in cands:
            ra, rb = find(comp[i]), find(comp[j])
            if ra == rb:
                continue
            if not self._swept_table_clear(i, j):
                continue
            parent[rb] = ra
            if self._add_edge(i, j):
                added += 1
        return added

    def get_edge(self, i, j):
        return self._edge_cache.get((i, j))

    def edge_blocked_by_table(self, nodes, i, j):
        """Does the straight centre line between nodes i and j cut a table?

        Memoised on the unordered node pair.  Roadmap nodes are
        append-only and are never moved in place (``add_node`` stores a
        copy; ``find_path`` hands out copies), and tables are fixed for
        the lifetime of the world, so the answer for a pair cannot
        change.  Worth caching because this is called once per roadmap
        edge inside *every* heuristic evaluation -- by
        :meth:`static_components` and by ``rpg.ReachOracle`` -- which
        makes it the hottest Shapely call in the search.
        """
        key = (i, j) if i <= j else (j, i)
        hit = self._table_edge_cache.get(key)
        if hit is not None:
            return hit
        p_i = nodes[i][:2]
        p_j = nodes[j][:2]
        line = LineString([p_i, p_j])
        blocked = False
        for table in self.world.tables.values():
            if table.polygon.intersection(line).length > 0:
                blocked = True
                break
        self._table_edge_cache[key] = blocked
        return blocked

    def edge_blocked_endpoint_table(self, nodes, j, buffer=0.04):
        """Would the robot clash with a table if it stopped/turned at j?"""
        p = nodes[j][:2]
        fb = rm.turn_in_place_disc(p[0], p[1], rm.SAFETY_MARGIN + buffer)
        for table in self.world.tables.values():
            if _overlaps(fb, table.polygon):
                return True
        return False

    def nearest_node(self, pos, min_component_size=2, tolerance=0.80):
        """Index of the roadmap node closest to ``pos``.

        A plain geometric nearest-neighbour lookup is not enough here.
        Both callers -- ``rpg.ground_actions`` and ``rpg.ReachOracle`` --
        use the returned index purely as a *proxy for connectivity*: they
        ask which static component the configuration belongs to.  If the
        geometrically nearest node happens to be one the roadmap left
        stranded (every one of its edges blocked by a table), the
        configuration inherits a singleton component, not one MOVE is
        grounded to or from it, and the goal is declared unreachable.
        Which node wins is a function of the random samples, so that
        failure appears and disappears with the sample count.

        So prefer the nearest node lying in a static component of at
        least ``min_component_size`` nodes, as long as one exists within
        ``tolerance`` metres of the geometric nearest.  Fall back to the
        plain geometric nearest otherwise.  When the closest node is
        already well connected -- which is the normal case, and always the
        case after :meth:`bridge_components` on a healthy roadmap -- the
        two agree and the behaviour is bit-for-bit the old one.
        """
        pos = np.asarray(pos).flatten()[:2]
        comp = self.static_components()
        sizes = self.static_component_sizes()

        best_idx, best_dist = 0, float('inf')
        conn_idx, conn_dist = None, float('inf')
        for i, node in enumerate(self.nodes):
            d = float(np.linalg.norm(node[:2] - pos))
            if d < best_dist:
                best_dist, best_idx = d, i
            if (d < conn_dist
                    and sizes.get(comp.get(i), 0) >= min_component_size):
                conn_dist, conn_idx = d, i

        if conn_idx is not None and conn_dist <= best_dist + tolerance:
            return conn_idx
        return best_idx

    def is_connected(self, from_pos, to_pos, state):
        from_pos = np.asarray(from_pos).flatten()[:2]
        to_pos = np.asarray(to_pos).flatten()[:2]
        if np.linalg.norm(from_pos - to_pos) < 0.10:
            return True

        margin = rm.SAFETY_MARGIN

        direct_line = LineString([from_pos, to_pos])   # noqa: F841 (debug aid)
        sweep = rm.swept_footprint(from_pos, to_pos, margin)
        # NOTE: the destination is deliberately *not* tested with the
        # turn-in-place disc.  Stopping somewhere is not the same as
        # turning there, and the useful destinations -- the grasp
        # approach poses -- are by construction close enough to a table
        # that the circumscribed disc overlaps it.  Requiring the disc
        # here made every Move to a *place* approach unreachable, so no
        # plan could ever put the cube down.  Turning is modelled where
        # it actually happens: at intermediate roadmap nodes (see
        # ``edge_blocked_endpoint_table`` in ``find_path``) and, on the
        # executor side, by reversing out of an approach pose before
        # pivoting (``main_tamp_solver.retreat_for``).
        # ``swept_footprint`` already includes the oriented footprint at
        # the arrival pose, which is the correct stopping test.

        for table in self.world.tables.values():
            if _overlaps(table.polygon, sweep):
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
            self._add_edge(idx, j)

    def _retreat_point(self, from_pos, max_back=0.35, step=0.05):
        """If from_pos cannot pivot, reverse along heading to a clear point."""
        frm = np.asarray(from_pos).flatten()
        if len(frm) < 3:
            return None
        if not self.world.is_collision(frm[:2]):
            return None
        d = np.array([np.cos(frm[2]), np.sin(frm[2])])
        back = step
        while back <= max_back + 1e-9:
            p = frm[:2] - back * d
            if (not self.world.is_collision(p)
                    and not self.world.is_swept_collision(
                        frm[:2], p, yaw=float(frm[2]))):
                return p
            back += step
        return None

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

        # Leave approach poses by reversing first (same as the executor).
        retreat_xy = self._retreat_point(from_pos)
        start_xy = from_xy if retreat_xy is None else retreat_xy

        from_idx = self.add_node(start_xy)
        to_idx = self.add_node(to_xy)
        self._link_node(from_idx)
        self._link_node(to_idx)

        if from_idx == to_idx:
            return [start_xy.copy()]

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
                if edge.swept_blocked_by_table(
                        self.world, self.nodes, rm.SAFETY_MARGIN,
                        from_idx=cur, to_idx=nb_idx):
                    blocked = True
                if (not blocked and nb_idx != to_idx
                        and self.edge_blocked_endpoint_table(
                            self.nodes, nb_idx, buffer=0.0)):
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
