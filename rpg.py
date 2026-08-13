import heapq
import itertools
from collections import deque
from sampling import sample_approach_configs, pose_key
import numpy as np

from action_schema import (
    PICK_SCHEMA, PLACE_SCHEMA, MOVE_SCHEMA, GroundAction, _norm_val
)

GOAL_KEY = object()

# PositionFree / Near matching tolerances (mirror predicates.py).
FREE_TOL = 0.12   # semi-3D: real cube ~4 cm

# Memoisation of grounded action sets per state: ground_actions is the
# most expensive per-state step (IK + approach-trajectory checks), and
# it is invoked both by the heuristic and by successor generation.
_ground_cache = {}


# ======================================================================
# Node types for the relaxed-plan graph (COMPUTE-COSTS, figure 6).
# ======================================================================

class EffectNode:
    """EFFN: an effect (var <- value) with the cost at which it is first
    achieved and a back pointer to the achieving action (None for facts
    true in the current state)."""
    __slots__ = ("var", "value", "cost", "achiever")

    def __init__(self, var, value, cost, achiever):
        self.var = var
        self.value = value
        self.cost = cost
        self.achiever = achiever

    @property
    def e(self):
        return (self.var, self.value)


class ConditionNode:
    """CONDN: a condition together with the set of effects (a satisfying
    assignment from ACHIEVERS+) and its relaxed cost."""
    __slots__ = ("condition", "cost", "achievers")

    def __init__(self, condition, cost, achievers):
        self.condition = condition
        self.cost = cost
        self.achievers = frozenset(achievers)


class ActionNode:
    """ACTN: an action with the cost at which its conditions were first
    satisfied and the combined set of effects achieving them (COMB)."""
    __slots__ = ("action", "cost", "comb")

    def __init__(self, action, cost, comb):
        self.action = action
        self.cost = cost
        self.comb = frozenset(comb)


class _RPAction:
    """A grounded action together with its symbolic conditions and
    add-effects, as required by COMPUTE-COSTS / EXTRACT-RELAVED-PLAN."""
    __slots__ = ("action", "conditions", "effects")

    def __init__(self, action, conditions, effects):
        self.action = action
        self.conditions = tuple(conditions)
        self.effects = tuple(effects)

    def __hash__(self):
        return id(self)


def _dist(a, b):
    """XY distance only (ignore z / extra dims)."""
    a = np.asarray(a).flatten()[:2]
    b = np.asarray(b).flatten()[:2]
    return float(np.linalg.norm(a - b))

def clear_ground_cache():
    _ground_cache.clear()

def _away(value, pos):
    """True if 'value' does not occupy 'pos' (None means not placed)."""
    if value is None:
        return True
    return _dist(value, pos) > FREE_TOL


def _static_components(crg):
    """Connected components of the CRG considering only fixed obstacles
    (tables); movable objects are ignored, as in S-MOVE."""
    nodes = crg.nodes
    comp = {}
    cid = 0
    for start in range(len(nodes)):
        if start in comp:
            continue
        comp[start] = cid
        q = deque([start])
        while q:
            cur = q.popleft()
            for nb in crg.edges.get(cur, []):
                if nb in comp:
                    continue
                if crg.edge_blocked_by_table(nodes, cur, nb):
                    continue
                comp[nb] = cid
                q.append(nb)
        cid += 1
    return comp


def ground_actions(crg, world, state, goals, pickup_radius=0.60,
                   place_radius=0.55):
    def _pose_sig(state):
        items = []
        for k in sorted(state.object_poses):
            v = state.object_poses[k]
            items.append((k, None if v is None else tuple(np.round(v, 2))))
        return (tuple(items), state.holding)

    pose_key = (id(crg), _pose_sig(state))
    cached_approaches = _ground_cache.get(pose_key)

    robot = np.asarray(state.robot_pos).flatten()

    if cached_approaches is not None:
        pick_approaches, place_approaches = cached_approaches
    else:
        pick_approaches = {}
        place_approaches = {}
        for obj, pose in state.object_poses.items():
            if pose is None:
                continue
            # try to get z from world if available
            tz = 0.22
            if hasattr(world, 'objects') and obj in getattr(world, 'objects', {}):
                tz = world.objects[obj].get('z', 0.22)
            approaches = sample_approach_configs(crg, world, pose,
                                                exclude=(obj,),
                                                object_poses=state.object_poses,
                                                target_z=tz)
            if approaches:
                pick_approaches[obj] = approaches
        for obj, goal in goals.items():
            goal = np.asarray(goal).flatten()
            exclude = tuple(o for o, p in state.object_poses.items()
                            if p is not None and _dist(p, goal) < 0.25)
            tz = float(goal[2]) if len(goal) > 2 else 0.22
            approaches = sample_approach_configs(crg, world, goal,
                                                exclude=exclude,
                                                object_poses=state.object_poses,
                                                target_z=tz)
            if approaches:
                place_approaches[obj] = approaches
        _ground_cache[pose_key] = (pick_approaches, place_approaches)

    # ----- always rebuild Q* + MOVE from the *current* robot -----
    seen = {}
    def add_cfg(cfg):
        k = _norm_val(cfg)
        if k not in seen:
            seen[k] = np.asarray(cfg).flatten()

    add_cfg(robot)
    for approaches in pick_approaches.values():
        for base, _, _ in approaches:
            add_cfg(base)
    for approaches in place_approaches.values():
        for base, _, _ in approaches:
            add_cfg(base)
    qstar = list(seen.values())

    comp = _static_components(crg)
    qidx = [crg.nearest_node(q) for q in qstar]
    qcomp = [comp.get(i) for i in qidx]

    actions = []
    for i in range(len(qstar)):
        for j in range(len(qstar)):
            if i == j or qcomp[i] != qcomp[j]:
                continue
            actions.append(GroundAction(MOVE_SCHEMA, {
                "from_config": qstar[i].copy(),
                "to_config": qstar[j].copy(),
            }))

    for obj, approaches in pick_approaches.items():
        pose = np.asarray(state.object_poses[obj]).flatten()
        for base, arm_q, grasp in approaches:
            actions.append(GroundAction(PICK_SCHEMA, {
                "obj": obj, "pose": pose.copy(), "config": base.copy(),
                "arm_q": arm_q, "grasp": grasp,
            }))

    for obj, approaches in place_approaches.items():
        goal = np.asarray(goals[obj]).flatten()[:2]  # XY only for symbolic pose
        for base, arm_q, grasp in approaches:
            actions.append(GroundAction(PLACE_SCHEMA, {
                "obj": obj, "pose": goal.copy(), "config": base.copy(),
                "arm_q": arm_q, "grasp": grasp,
            }))
    
    # if len(pick_approaches) + len(place_approaches) > 0:
    #     print("  [ground] picks:",
    #           {o: len(a) for o, a in pick_approaches.items()},
    #           "places:",
    #           {o: len(a) for o, a in place_approaches.items()})

    return actions, qstar, pick_approaches, place_approaches


# ======================================================================
# TEST-REACHABLE (figure 18): condition evaluation on relaxed states.
#
# In 2D we ground MOVE(q, q') only over the roadmap (V, E).  An object o
# is "removed from the universe" exactly when None in s+(vo) (it has been
# picked up and, by delete relaxation, never put back).  For a given
# removed subset S, a roadmap edge is traversable iff it does not cross a
# table and no object outside S blocks it at its current pose.  The
# achievers of REACHABLE(q, q') are precisely the removals {vo <- None}
# in S.  This is the 2D analogue of TEST-OBJ / TEST-GRASP.
# ======================================================================

def _reach_tables(crg, world, state, objects, qstar, masks):
    """reach[mask][(i, j)] == True iff qstar[i] ~ qstar[j] are connected
    in the CRG when exactly the objects in 'mask' are removed."""
    nodes = crg.nodes
    edges = crg.edges

    obj_block = {}
    for oi, obj in enumerate(objects):
        pose = state.object_poses.get(obj)
        if pose is None:
            continue
        blocked = set()
        for i, nbs in edges.items():
            for j in nbs:
                edge = crg.get_edge(i, j)
                if edge is None:
                    continue
                if edge.is_blocked(nodes, world, state.holding, obj, pose):
                    blocked.add((i, j))
        obj_block[oi] = blocked

    table_block = set()
    for i, nbs in edges.items():
        for j in nbs:
            if crg.edge_blocked_by_table(nodes, i, j):
                table_block.add((i, j))

    qstar_idx = [crg.nearest_node(q) for q in qstar]
    reach = {}
    for mask in masks:
        blocked = set(table_block)
        for oi, b in obj_block.items():
            if not (mask >> oi) & 1:
                blocked |= b

        comp = {}
        cid = 0
        for seed in qstar_idx:
            if seed in comp:
                continue
            comp[seed] = cid
            q = deque([seed])
            while q:
                cur = q.popleft()
                for nb in edges.get(cur, []):
                    if nb in comp or (cur, nb) in blocked:
                        continue
                    comp[nb] = cid
                    q.append(nb)
            cid += 1

        mat = {}
        for i, qi in enumerate(qstar_idx):
            for j, qj in enumerate(qstar_idx):
                mat[(i, j)] = comp.get(qi) == comp.get(qj)
        reach[mask] = mat
    return reach


class RelaxedPlanningGraph:
    """Delete-relaxed planning graph (RPG) over the EAS + CRG, following
    FFRob (COMPUTE-COSTS, figure 6; EXTRACT-RELAVED-PLAN, figure 8).

    The relaxed state s+ maps each variable to the *set* of values it may
    simultaneously take.  Conditions are evaluated in s+ (HOLDS+ /
    ACHIEVERS+), including the complex REACHABLE and PositionFree tests,
    and the heuristic is the number of actions of an extracted relaxed
    plan (H_FFRob).  Helpful actions for the search (H_FFRob,HA) are the
    first-layer effects of that relaxed plan.
    """

    def __init__(self, crg, world, goals, pickup_radius=0.60,
                 place_radius=0.55):
        self.crg = crg
        self.world = world
        self.goals = goals
        self.pickup_radius = pickup_radius
        self.place_radius = place_radius
        self._cache = {}

    def compute(self, state):
        """Returns (h, helpful_effects).  h is the relaxed-plan cost (the
        number of actions of the extracted relaxed plan) or inf if the
        goal is unreachable in the relaxation."""
        key = hash(state)
        if key in self._cache:
            return self._cache[key]
        result = self._compute(state)
        self._cache[key] = result
        return result

    # ------------------------------------------------------------------
    def _compute(self, state):
        actions, qstar, pick_cfg, place_cfg = ground_actions(
            self.crg, self.world, state, self.goals,
            self.pickup_radius, self.place_radius)

        objects = [n for n in state.object_poses]
        m = len(objects)
        masks = list(range(1 << m))
        reach = _reach_tables(self.crg, self.world, state, objects,
                              qstar, masks)

        goal_conds = [("eq", "vh", None)]
        for obj, goal in self.goals.items():
            if obj in state.vars:
                # goals may be (x,y,z); symbolic state stores only (x,y)
                goal_conds.append(("eq", obj, _norm_val(np.asarray(goal).flatten()[:2])))

        qnorm = {_norm_val(q): i for i, q in enumerate(qstar)}
        rp_actions = []
        for a in actions:
            conds = a.conditions_relaxed()
            mapped = []
            ok = True
            for c in conds:
                if c[0] == "reach":
                    i = qnorm.get(c[1])
                    j = qnorm.get(c[2])
                    if i is None or j is None:
                        ok = False
                        break
                    mapped.append(("reach", i, j))
                else:
                    mapped.append(c)
            if not ok:
                continue
            rp_actions.append(_RPAction(a, mapped, a.add_effects()))

        res = self._compute_costs(state, rp_actions, goal_conds,
                                  reach, objects)
        if res is None:
            return float("inf"), set()

        effs, conds, acts = res
        plan, first_layer = self._extract(effs, conds, acts, goal_conds)
        h = len(plan)

        helpful = set(first_layer)
        for a in plan:
            if a.applicable(state, crg=self.crg):
                for e in a.add_effects():
                    helpful.add(e)
        return h, helpful

    # ------------------------------------------------------------------
    # COMPUTE-COSTS (figure 6): Dijkstra over effects in the relaxed
    # state.  Unit action costs, as in the paper.
    # ------------------------------------------------------------------
    def _compute_costs(self, state, rp_actions, goal_conds, reach,
                       objects):
        splus = {"vr": set(), "vh": set()}
        for o in objects:
            splus[o] = set()

        effs, conds, acts = {}, {}, {}
        pending = list(rp_actions)
        unachieved = set(goal_conds)
        for a in rp_actions:
            unachieved.update(a.conditions)

        heap = []
        tie = itertools.count()
        initial = [("vr", _norm_val(state.robot_pos)),
                   ("vh", _norm_val(state.holding))]
        initial += [(o, _norm_val(state.object_poses[o])) for o in objects]
        for var, val in initial:
            heapq.heappush(heap, (0, next(tie), EffectNode(var, val, 0,
                                                           None)))

        while heap:
            cost, _, node = heapq.heappop(heap)
            if node.e in effs:
                continue
            effs[node.e] = node
            splus[node.var].add(node.value)

            for c in list(unachieved):
                if self._holds_plus(c, splus, reach, objects):
                    ach = self._achievers_plus(c, splus, reach, objects)
                    conds[c] = ConditionNode(
                        c, sum(effs[e].cost for e in ach), ach)
                    unachieved.discard(c)

            if all(c in conds for c in goal_conds):
                comb = set()
                for c in goal_conds:
                    comb |= set(conds[c].achievers)
                acts[GOAL_KEY] = ActionNode(
                    GOAL_KEY, sum(effs[e].cost for e in comb), comb)
                return effs, conds, acts

            for a in list(pending):
                if all(c in conds for c in a.conditions):
                    comb = set()
                    for c in a.conditions:
                        comb |= set(conds[c].achievers)
                    acost = sum(effs[e].cost for e in comb)
                    acts[a] = ActionNode(a, acost, comb)
                    pending.remove(a)
                    for var, val in a.effects:
                        e = (var, val)
                        if e not in effs:
                            heapq.heappush(
                                heap, (acost + 1, next(tie),
                                       EffectNode(var, val, acost + 1, a)))
        return None

    # ------------------------------------------------------------------
    # HOLDS+ / ACHIEVERS+ (section 5.2) for each condition type.
    # ------------------------------------------------------------------
    def _holds_plus(self, c, splus, reach, objects):
        kind = c[0]
        if kind == "eq":
            return c[2] in splus.get(c[1], ())
        if kind == "near":
            return True
        if kind == "free":
            pos, skip = c[1], c[2]
            for obj in objects:
                if obj == skip:
                    continue
                values = splus.get(obj, ())
                if not any(_away(v, pos) for v in values):
                    return False
            return True
        if kind == "reach":
            mask = self._mask_for(splus, objects)
            return reach[mask][(c[1], c[2])]
        return False

    def _achievers_plus(self, c, splus, reach, objects):
        kind = c[0]
        if kind == "eq":
            return {(c[1], c[2])}
        if kind == "near":
            return set()
        if kind == "free":
            pos, skip = c[1], c[2]
            ach = set()
            for obj in objects:
                if obj == skip:
                    continue
                values = splus.get(obj, ())
                if None in values:
                    ach.add((obj, None))
                else:
                    for v in values:
                        if _away(v, pos):
                            ach.add((obj, v))
                            break
            return ach
        if kind == "reach":
            removed = [o for o in objects if None in splus.get(o, ())]
            return {(o, None) for o in removed}
        return set()

    @staticmethod
    def _mask_for(splus, objects):
        mask = 0
        for oi, obj in enumerate(objects):
            if None in splus.get(obj, ()):
                mask |= 1 << oi
        return mask

    # ------------------------------------------------------------------
    # EXTRACT-RELAVED-PLAN (figure 8): backward pass over the cost layers
    # that greedily assembles a relaxed plan; h_ff = |plan|.  Also returns
    # the first-layer (cost-1) effects for helpful actions.
    # ------------------------------------------------------------------
    def _extract(self, effs, conds, acts, goal_conds):
        goal_node = acts.get(GOAL_KEY)
        if goal_node is None:
            return [], set()

        goals = {}
        flat = set()
        first_layer = set()

        def add(e):
            c = effs[e].cost
            if c >= 1:
                goals.setdefault(c, set()).add(e)
                flat.add(e)
                if c == 1:
                    first_layer.add(e)

        for c in goal_conds:
            cn = conds.get(c)
            if cn is None:
                continue
            for e in cn.achievers:
                add(e)

        plan = set()
        guard = 0
        while guard < 5000 and any(c >= 1 for c in goals):
            guard += 1
            i = max(c for c in goals if c >= 1)
            if not goals[i]:
                del goals[i]
                continue
            e = next(iter(goals[i]))

            Ae = [an for an in acts.values()
                  if an.action is not GOAL_KEY
                  and e in an.action.effects
                  and abs(an.cost - (effs[e].cost - 1)) < 1e-9]
            if not Ae:
                goals[i].discard(e)
                flat.discard(e)
                continue

            a_star = min(Ae, key=lambda an: self._easiest(
                an.action, conds, effs, flat))
            rpa = a_star.action
            plan.add(rpa.action)

            for c in rpa.conditions:
                cn = conds.get(c)
                if cn is None:
                    continue
                for e2 in cn.achievers:
                    add(e2)

            for e2 in rpa.effects:
                ec = effs[e2].cost
                if ec in goals and e2 in goals[ec]:
                    goals[ec].discard(e2)
                    flat.discard(e2)

        return list(plan), first_layer

    @staticmethod
    def _easiest(rpa, conds, effs, goals_flat):
        """EASIEST (figure 8): sum of the costs of the effects satisfying
        a's conditions, discounting effects already identified as goals."""
        total = 0
        for c in rpa.conditions:
            cn = conds.get(c)
            if cn is None:
                continue
            for e in cn.achievers:
                if e not in goals_flat:
                    total += effs[e].cost
        return total
