import heapq
import itertools
import time
import numpy as np

from crg import CRG
from heuristic import FFRobHeuristic
from rpg import ground_actions
from rpg import clear_ground_cache
from utils import path_clear_state

class Planner:
    """FFRob-style planner: EAS + CRG + RPG (delete-relaxed) heuristic.

    The search follows the Fast-Forward scheme adapted to TAMP:

      * a *best-first* open list prioritises states by f = g + h, where
        h is the length of the relaxed plan extracted from the RPG
        (H_FFRob);
      * *helpful actions* — successors whose add-effects belong to the
        first layer of the relaxed plan (H_FFRob,HA) — are expanded
        first;
      * successors are the full set of applicable grounded actions
        (MOVE over the CRG between the sampled approach configurations
        Q*, plus PICK and PLACE);
      * if no planning goal is found within the expansion budget, the
        CRG is re-seeded with twice the samples (up to 4 iterations).

    Ablation switches (all default to the behaviour described above, so
    existing callers are unaffected):

    ``use_heuristic``
        ``False`` forces h = 0, turning the search into uniform-cost
        search over g.  Note this also disables dead-end pruning: the
        pruning rule is "h = inf means the goal is unreachable from
        here", and there is no h to say so.  That loss is part of the
        cost of the ablation, not a bug.
    ``use_helpful_actions``
        ``False`` pushes every successor onto the open list in
        generation order instead of putting the relaxed plan's first
        layer first.  The f-values are unchanged; only the order in
        which equal-f nodes are popped changes.
    ``verbose``
        ``False`` silences the per-iteration progress prints, which
        matters when a harness runs hundreds of solves.

    When *both* ``use_heuristic`` and ``use_helpful_actions`` are off the
    relaxed planning graph is never built or evaluated at all, so the
    "h = 0" baseline does not pay for a heuristic it does not use.  Its
    reported planning time is therefore a fair uninformed-search
    baseline rather than FFRob-with-the-answer-thrown-away.

    After ``solve`` returns, ``self.stats`` holds the run's metrics:
    ``nodes_expanded``, ``iterations``, ``heuristic_evals``,
    ``final_num_samples``, ``crg_nodes``, ``timed_out``, ``plan_length``.
    """

    def __init__(self, world, num_samples=40, use_heuristic=True,
                 use_helpful_actions=True, verbose=True):
        self.world = world
        self.num_samples = num_samples
        self.use_heuristic = use_heuristic
        self.use_helpful_actions = use_helpful_actions
        self.verbose = verbose
        self.crg = None
        self.heuristic = None
        self.stats = self._blank_stats()

    def _blank_stats(self):
        return {
            'iterations': 0,
            'nodes_expanded': 0,
            'heuristic_evals': 0,
            'final_num_samples': self.num_samples,
            'crg_nodes': 0,
            'timed_out': False,
            'plan_length': None,
        }

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def solve(self, start_state, max_iterations=4, max_nodes=640,
              time_limit=None):
        """Search with a geometrically refined CRG until a plan is found.

        ``time_limit`` (seconds, ``None`` = unbounded) caps the total
        wall-clock time across all iterations.  It exists so a batch
        evaluation cannot be held hostage by one uninformed run; the
        default keeps the interactive behaviour unchanged.
        """
        self.stats = self._blank_stats()
        deadline = None if time_limit is None else time.time() + time_limit
        params = {'num_samples': self.num_samples}

        for iteration in range(max_iterations):
            self._log(f"  Iteration {iteration + 1}: "
                      f"CRG samples = {params['num_samples']}")
            self.stats['iterations'] = iteration + 1
            self.stats['final_num_samples'] = params['num_samples']

            self.crg = CRG(self.world, params['num_samples'])
            self.stats['crg_nodes'] = len(self.crg.nodes)
            if self.use_heuristic or self.use_helpful_actions:
                self.heuristic = FFRobHeuristic(self.crg, self.world,
                                                self.world.goals)
            else:
                self.heuristic = None
            clear_ground_cache()

            plan = self._best_first_search(start_state, deadline=deadline)
            if plan is not None:
                self.stats['plan_length'] = len(plan)
                return plan
            if self.stats['timed_out']:
                return None

            params['num_samples'] = min(params['num_samples'] * 2,
                                        max_nodes)
        return None

    # ------------------------------------------------------------------
    # Best-first search (deferred-style) guided by the RPG heuristic.
    # ------------------------------------------------------------------
    def _best_first_search(self, start_state, max_expansions=30000,
                           deadline=None):
        counter = itertools.count()
        h_start, _ = self._heuristic_for(start_state, {})
        if h_start == float('inf'):
            self._log("  → Start state has infinite heuristic "
                      "(goal unreachable)")
            return None

        # Priority key = (f, rank, g, tiebreak) with f = g + h.
        #
        # ``rank`` is 0 for a helpful action and 1 for everything else
        # (section 7.4).  It sits *after* f, so it can only ever decide
        # between nodes of equal f and never overrides f = g + h; and
        # *before* g, so among equal-f nodes a helpful one is always
        # popped first.  With ``use_helpful_actions=False`` every rank is
        # 1 and the key degenerates to (f, 1, g, tiebreak), which orders
        # identically to the plain (f, g, tiebreak) it replaces -- so the
        # ablation row reproduces the previous behaviour exactly.
        queue = [(h_start, 0, 0, next(counter), start_state, [])]
        visited = set()
        cache = {hash(start_state): (h_start, set())}
        nodes_expanded = 0

        while queue and nodes_expanded < max_expansions:
            if deadline is not None and time.time() > deadline:
                self.stats['timed_out'] = True
                self.stats['nodes_expanded'] += nodes_expanded
                self._log(f"  → Time limit reached after "
                          f"{nodes_expanded} expansions")
                return None

            f, _rank, g, _, current_state, path = heapq.heappop(queue)
            state_hash = hash(current_state)
            if state_hash in visited:
                continue
            visited.add(state_hash)
            nodes_expanded += 1

            if self._is_goal(current_state):
                self.stats['nodes_expanded'] += nodes_expanded
                self._log(f"  → Plan found after {nodes_expanded} expansions")
                return path

            h_cur, helpful_effects = self._heuristic_for(current_state,
                                                         cache)
            successors = self._get_successors(current_state)

            for action in successors:
                next_state = action.apply(current_state)
                nh = hash(next_state)
                if nh in visited:
                    continue
                h_next, _ = self._heuristic_for(next_state, cache)
                if h_next == float('inf'):
                    continue
                g2 = g + getattr(action, 'cost', 1)
                # A helpful action is one whose add-effects intersect the
                # first layer of the relaxed plan.  See the key comment
                # above for why the rank goes where it goes.
                rank = 0 if (self.use_helpful_actions
                             and any(e in helpful_effects
                                     for e in action.add_effects())) else 1
                heapq.heappush(queue, (g2 + h_next, rank, g2,
                                       next(counter), next_state,
                                       path + [action]))

        self.stats['nodes_expanded'] += nodes_expanded
        self._log(f"  → No plan found after {nodes_expanded} expansions")
        return None

    def _heuristic_for(self, state, cache):
        """Return ``(h, helpful_effects)`` for ``state``.

        With ``use_heuristic=False`` the *reported* h is 0 even when the
        relaxed planning graph proves the state is a dead end, so the
        ``h == inf`` pruning in the search never fires.  That is the
        intended semantics of the ablation: a pure-g search does not
        know about dead ends.
        """
        if self.heuristic is None:
            return 0.0, ()
        nh = hash(state)
        if nh in cache:
            return cache[nh]
        h, helpful = self.heuristic.compute(state)
        self.stats['heuristic_evals'] += 1
        if not self.use_heuristic:
            h = 0.0
        cache[nh] = (h, helpful)
        return cache[nh]

    # ------------------------------------------------------------------
    # Successor generation from the full grounded applicable action set.
    # ------------------------------------------------------------------
    def _get_successors(self, state):
        successors = []
        actions, qstar, pick_cfg, place_cfg = ground_actions(
            self.crg, self.world, state, self.world.goals)

        # Map approach base -> object we are allowed to graze (pick target)
        pick_target = {}
        for obj, approaches in pick_cfg.items():
            for base, _, _ in approaches:
                pick_target[tuple(np.round(base, 2))] = obj

        seen_targets = set()
        for action in actions:
            if action.name == "Move":
                rp = np.asarray(state.robot_pos).flatten()
                fc = np.asarray(action.bindings['from_config']).flatten()
                if not np.allclose(rp[:2], fc[:2], atol=0.12):
                    continue
                target = action.bindings['to_config']
                target_key = tuple(np.round(target, 2))
                if target_key in seen_targets:
                    continue

                ignore = set()
                if target_key in pick_target:
                    ignore.add(pick_target[target_key])

                # Always try the roadmap: is_connected only checks the direct
                # segment, and place approaches almost always need a detour
                # around the tables.
                path = self.crg.find_path(state.robot_pos, target, state,
                                          ignore_objects=ignore)
                if path is None:
                    continue

                # Same footprint model as the CRG (no extra held buffer on
                # table clearance -- the arm is tucked while driving).
                ok = True
                for a, b in zip(path[:-1], path[1:]):
                    if not path_clear_state(self.world, state, a, b, 0.0):
                        ok = False
                        break
                if not ok:
                    continue

                seen_targets.add(target_key)
                action.cost = 1
                action.bindings = dict(action.bindings)
                action.bindings['path'] = [np.asarray(p).copy() for p in path]
                successors.append(action)

            else:
                if action.applicable(state, crg=self.crg):
                    action.cost = 1
                    successors.append(action)

        return successors

    def _is_goal(self, state):
        if state.holding is not None:
            return False
        for name, goal_pos in self.world.goals.items():
            obj_val = state.vars.get(name)
            if obj_val is None:
                return False
            if not np.allclose(obj_val[:2], np.asarray(goal_pos).flatten()[:2], atol=0.12):
                return False
        return True
