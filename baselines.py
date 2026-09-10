"""Comparison planners for the FFRob evaluation.

Two baselines, both producing the *same* output format as
``planner.Planner.solve`` -- a list of ``action_schema.GroundAction``
with ``bindings['path']`` filled in on every Move -- so the same metrics
apply and, on S1, the same Gazebo executor can run them.

``GreedyPlanner``
    Nearest-first, no lookahead, no backtracking.  The classic "just do
    the obvious thing" controller a thesis needs as a floor.

``DecoupledPlanner``
    The classical *task-then-motion* architecture that FFRob is arguing
    against: a purely symbolic task planner enumerates plan skeletons,
    and each skeleton is then handed to a motion planner for refinement.
    The task layer is geometry-blind -- it has HandEmpty, Holding, At
    and PositionFree but **no Reachable** -- so it cannot know that a
    Move is infeasible until refinement fails, at which point the whole
    skeleton is discarded.  This is the interface that FFRob replaces
    with a single search over a conditional reachability graph.

Both share the geometric primitives of the real planner (``CRG``,
``sampling.sample_approach_configs`` via ``rpg.ground_actions``,
``utils.path_clear_state``) so that a difference in the results is a
difference in *search strategy* and not in collision checking or
kinematics.
"""

import time
from collections import deque

import numpy as np

from action_schema import GroundAction, MOVE_SCHEMA
from crg import CRG
from rpg import ground_actions, clear_ground_cache
from utils import path_clear_state

#: Tolerance used everywhere for "the robot is already at this config"
#: and "these two placements are the same spot".  Matches
#: ``planner.Planner`` and ``predicates.PositionFree`` respectively.
AT_TOL = 0.12
FREE_TOL = 0.12


# ======================================================================
# Shared machinery
# ======================================================================

class _BaseComparator:
    """Geometry helpers shared by both baselines."""

    def __init__(self, world, num_samples=80, verbose=False, rng=None):
        self.world = world
        self.num_samples = num_samples
        self.verbose = verbose
        self.rng = rng if rng is not None else np.random.default_rng()
        self.crg = None
        self.stats = {}

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def _new_crg(self):
        self.crg = CRG(self.world, self.num_samples)
        clear_ground_cache()

    def _ground(self, state):
        actions, _, pick_cfg, _ = ground_actions(
            self.crg, self.world, state, self.world.goals)
        return actions, pick_cfg

    def _move_to(self, state, target, ignore=()):
        """Build a validated Move from the robot's pose to ``target``.

        Returns ``None`` when no collision-free roadmap path exists, and
        an "already there" of ``None`` is distinguished by the caller
        checking ``_already_at`` first.  The validation is character for
        character the one in ``Planner._get_successors`` -- roadmap
        search plus a per-leg swept-footprint test -- so a Move accepted
        here is a Move FFRob would also accept.
        """
        target = np.asarray(target).flatten()
        path = self.crg.find_path(state.robot_pos, target, state,
                                  ignore_objects=set(ignore))
        if path is None:
            return None
        for a, b in zip(path[:-1], path[1:]):
            if not path_clear_state(self.world, state, a, b, 0.0):
                return None
        action = make_move(np.asarray(state.robot_pos).flatten(), target,
                           [np.asarray(p).copy() for p in path])
        return action

    @staticmethod
    def _already_at(state, target):
        rp = np.asarray(state.robot_pos).flatten()
        tg = np.asarray(target).flatten()
        if not np.allclose(rp[:2], tg[:2], atol=AT_TOL):
            return False
        if len(rp) > 2 and len(tg) > 2:
            da = abs(rp[2] - tg[2]) % (2 * np.pi)
            return min(da, 2 * np.pi - da) < 0.3
        return True

    def _is_goal(self, state):
        if state.holding is not None:
            return False
        for name, goal in self.world.goals.items():
            val = state.vars.get(name)
            if val is None:
                return False
            if not np.allclose(val[:2],
                               np.asarray(goal).flatten()[:2], atol=AT_TOL):
                return False
        return True


def make_move(from_config, to_config, path):
    """A Move ground action carrying a validated roadmap path."""
    a = GroundAction(MOVE_SCHEMA, {
        'from_config': np.asarray(from_config).flatten().copy(),
        'to_config': np.asarray(to_config).flatten().copy(),
        'path': path,
    })
    a.cost = 1
    return a


# ======================================================================
# Baseline 1 - greedy nearest-first
# ======================================================================

class GreedyPlanner(_BaseComparator):
    """Nearest-first pick-and-place with no lookahead.

    At every decision point it commits to the object whose current pose
    is closest to the robot and never reconsiders.  Ties (which happen
    by construction in S3, where both cubes are 0.88 m away from the
    start) are broken **uniformly at random** using the run's seeded
    RNG, so the success rate over N seeds measures how often the greedy
    ordering happens to be a legal one rather than being an artefact of
    dictionary order.

    Within one object it *does* try every sampled approach pose before
    giving up, because failing to find a base pose is a sampling failure
    rather than a search failure, and charging it to the search strategy
    would flatter FFRob unfairly.  What it never does is revise an
    object ordering, which is the property under test.
    """

    def solve(self, start_state, time_limit=None, max_steps=40):
        t0 = time.time()
        deadline = None if time_limit is None else t0 + time_limit
        self.stats = {'nodes_expanded': 0, 'iterations': 1,
                      'plan_length': None, 'timed_out': False,
                      'final_num_samples': self.num_samples,
                      'objects_committed': 0}
        self._new_crg()

        state = start_state
        plan = []
        for _ in range(max_steps):
            if self._is_goal(state):
                self.stats['plan_length'] = len(plan)
                return plan
            if deadline is not None and time.time() > deadline:
                self.stats['timed_out'] = True
                return None

            self.stats['nodes_expanded'] += 1
            if state.holding is not None:
                step = self._place_step(state, state.holding)
            else:
                obj = self._nearest_unsatisfied(state)
                if obj is None:
                    return None
                self.stats['objects_committed'] += 1
                step = self._pick_step(state, obj)

            if step is None:
                self._log('  greedy: no way to continue, giving up')
                return None
            actions, state = step
            plan.extend(actions)

        return None

    # -- object choice --------------------------------------------------
    def _nearest_unsatisfied(self, state):
        rp = np.asarray(state.robot_pos).flatten()[:2]
        best, best_d = [], None
        for name, goal in self.world.goals.items():
            pos = state.vars.get(name)
            if pos is None:
                continue
            if np.allclose(pos[:2], np.asarray(goal).flatten()[:2],
                           atol=AT_TOL):
                continue                      # already where it belongs
            d = float(np.linalg.norm(pos[:2] - rp))
            if best_d is None or d < best_d - 1e-6:
                best, best_d = [name], d
            elif abs(d - best_d) <= 1e-6:
                best.append(name)
        if not best:
            return None
        return str(self.rng.choice(sorted(best)))

    # -- the two half-steps ---------------------------------------------
    def _pick_step(self, state, obj):
        actions, _ = self._ground(state)
        cands = [a for a in actions
                 if a.name == 'Pick' and a.bindings['obj'] == obj]
        return self._commit(state, cands, ignore={obj})

    def _place_step(self, state, obj):
        goal = np.asarray(self.world.goals[obj]).flatten()[:2]
        actions, _ = self._ground(state)
        cands = [a for a in actions
                 if a.name == 'Place' and a.bindings['obj'] == obj
                 and np.allclose(np.asarray(a.bindings['pose']).flatten()[:2],
                                 goal, atol=1e-6)]
        return self._commit(state, cands, ignore=())

    def _commit(self, state, cands, ignore):
        """Drive to the nearest workable approach pose and act there."""
        rp = np.asarray(state.robot_pos).flatten()[:2]
        cands.sort(key=lambda a: np.linalg.norm(
            np.asarray(a.bindings['config']).flatten()[:2] - rp))
        for a in cands:
            cfg = np.asarray(a.bindings['config']).flatten()
            if self._already_at(state, cfg):
                if not a.applicable(state, crg=self.crg):
                    continue
                return [a], a.apply(state)
            mv = self._move_to(state, cfg, ignore=ignore)
            if mv is None:
                continue
            mid = mv.apply(state)
            if not a.applicable(mid, crg=self.crg):
                continue
            return [mv, a], a.apply(mid)
        return None


# ======================================================================
# Baseline 2 - decoupled task-then-motion
# ======================================================================

class DecoupledPlanner(_BaseComparator):
    """Symbolic plan skeletons refined by a separate motion planner.

    Two layers that do not talk to each other:

    *Task layer* -- breadth-first search over the purely symbolic state
    ``(holding, {object: placement})``.  It has HandEmpty, Holding, At
    and PositionFree, and therefore gets S3's ordering right for free.
    It has **no** Reachable predicate, so it is blind to S2's blocked
    corridor and will happily emit a skeleton that no motion planner can
    refine.  Placements are drawn from the finite set of every object's
    start pose, every goal pose, and every declared placement region --
    the same discretisation the geometric layer uses.

    *Motion layer* -- refines a skeleton left to right with the same CRG,
    the same approach samples and the same swept-footprint validation as
    FFRob.  A single unrefinable step discards the whole skeleton; the
    task layer then supplies the next one.  There is no way to tell the
    task layer *why* the refinement failed, which is precisely the
    limitation FFRob's conditional reachability graph removes.

    ``stats['skeletons_tried']`` is the interesting number: it is how
    much symbolic work was thrown away for want of geometric feedback.
    """

    def solve(self, start_state, time_limit=None, max_skeletons=200,
              max_symbolic_nodes=20000):
        t0 = time.time()
        deadline = None if time_limit is None else t0 + time_limit
        self.stats = {'nodes_expanded': 0, 'iterations': 1,
                      'plan_length': None, 'timed_out': False,
                      'final_num_samples': self.num_samples,
                      'skeletons_tried': 0, 'symbolic_nodes': 0}
        self._new_crg()

        placements = self._placement_set()
        for skeleton in self._skeletons(start_state, placements,
                                        max_skeletons, max_symbolic_nodes,
                                        deadline):
            self.stats['skeletons_tried'] += 1
            plan = self._refine(start_state, skeleton, deadline)
            if plan is not None:
                self.stats['plan_length'] = len(plan)
                return plan
            if deadline is not None and time.time() > deadline:
                self.stats['timed_out'] = True
                return None
        return None

    # -- task layer ------------------------------------------------------
    def _placement_set(self):
        """Every pose an object may symbolically occupy."""
        spots = []

        def add(p):
            p = np.asarray(p).flatten()[:2]
            if not any(np.allclose(p, q, atol=1e-6) for q in spots):
                spots.append(p)

        for o in self.world.objects.values():
            add(o['pos'])
        for g in self.world.goals.values():
            add(g)
        for r in getattr(self.world, 'placement_regions', ()):
            add(r)
        return spots

    def _skeletons(self, start_state, placements, max_skeletons,
                   max_nodes, deadline):
        """Yield symbolic plans, shortest first.

        A symbolic plan is a list of ``('Pick', obj)`` / ``('Place', obj,
        xy)`` pairs; the Moves are the motion layer's problem, which is
        exactly the decoupling being modelled.
        """
        objs = sorted(self.world.goals)
        goals = {o: np.asarray(self.world.goals[o]).flatten()[:2]
                 for o in objs}

        def key(holding, where):
            return (holding, tuple(sorted(
                (o, None if p is None else (round(p[0], 2), round(p[1], 2)))
                for o, p in where.items())))

        # ``vars[o]`` is None while o is in the hand, which none of the
        # four scenarios start in -- but the BFS below already handles a
        # None placement, so keep it rather than crashing on one.
        start_where = {}
        for o in objs:
            v = start_state.vars.get(o)
            start_where[o] = None if v is None else np.asarray(v).flatten()[:2]
        start = (start_state.holding, start_where)
        queue = deque([(start, [])])
        seen = {key(*start)}
        yielded = 0

        while queue and self.stats['symbolic_nodes'] < max_nodes:
            if deadline is not None and time.time() > deadline:
                return
            (holding, where), plan = queue.popleft()
            self.stats['symbolic_nodes'] += 1

            if holding is None and all(
                    where[o] is not None
                    and np.allclose(where[o], goals[o], atol=AT_TOL)
                    for o in objs):
                yield plan
                yielded += 1
                if yielded >= max_skeletons:
                    return
                continue

            if holding is None:
                for o in objs:
                    if where[o] is None:
                        continue
                    w2 = dict(where)
                    w2[o] = None
                    st = (o, w2)
                    k = key(*st)
                    if k not in seen:
                        seen.add(k)
                        queue.append((st, plan + [('Pick', o)]))
            else:
                o = holding
                for p in placements:
                    if any(q is not None and np.linalg.norm(q - p) < FREE_TOL
                           for n, q in where.items() if n != o):
                        continue                      # PositionFree
                    w2 = dict(where)
                    w2[o] = p
                    st = (None, w2)
                    k = key(*st)
                    if k not in seen:
                        seen.add(k)
                        queue.append((st, plan + [('Place', o, p)]))

    # -- motion layer ----------------------------------------------------
    def _refine(self, start_state, skeleton, deadline):
        state = start_state
        plan = []
        for step in skeleton:
            if deadline is not None and time.time() > deadline:
                return None
            self.stats['nodes_expanded'] += 1
            actions, _ = self._ground(state)
            if step[0] == 'Pick':
                obj = step[1]
                cands = [a for a in actions
                         if a.name == 'Pick' and a.bindings['obj'] == obj]
                ignore = {obj}
            else:
                _, obj, pose = step
                cands = [a for a in actions
                         if a.name == 'Place' and a.bindings['obj'] == obj
                         and np.allclose(
                             np.asarray(a.bindings['pose']).flatten()[:2],
                             pose, atol=AT_TOL)]
                ignore = ()
            res = self._refine_step(state, cands, ignore)
            if res is None:
                return None
            acts, state = res
            plan.extend(acts)
        return plan if self._is_goal(state) else None

    def _refine_step(self, state, cands, ignore):
        rp = np.asarray(state.robot_pos).flatten()[:2]
        cands.sort(key=lambda a: np.linalg.norm(
            np.asarray(a.bindings['config']).flatten()[:2] - rp))
        for a in cands:
            cfg = np.asarray(a.bindings['config']).flatten()
            if self._already_at(state, cfg):
                if a.applicable(state, crg=self.crg):
                    return [a], a.apply(state)
                continue
            mv = self._move_to(state, cfg, ignore=ignore)
            if mv is None:
                continue
            mid = mv.apply(state)
            if not a.applicable(mid, crg=self.crg):
                continue
            return [mv, a], a.apply(mid)
        return None


BASELINES = {
    'greedy': GreedyPlanner,
    'decoupled': DecoupledPlanner,
}
