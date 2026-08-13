import heapq
import itertools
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
    """

    def __init__(self, world, num_samples=40):
        self.world = world
        self.num_samples = num_samples
        self.crg = None
        self.heuristic = None

    def solve(self, start_state, max_iterations=4, max_nodes=640):
        params = {'num_samples': self.num_samples}
        for iteration in range(max_iterations):
            print(f"  Iteration {iteration + 1}: CRG samples = {params['num_samples']}")
            self.crg = CRG(self.world, params['num_samples'])
            self.heuristic = FFRobHeuristic(self.crg, self.world,
                                            self.world.goals)
            clear_ground_cache()

            plan = self._best_first_search(start_state)
            if plan is not None:
                return plan

            params['num_samples'] = min(params['num_samples'] * 2,
                                        max_nodes)
        return None

    # ------------------------------------------------------------------
    # Best-first search (deferred-style) guided by the RPG heuristic.
    # ------------------------------------------------------------------
    def _best_first_search(self, start_state, max_expansions=30000):
        counter = itertools.count()
        h_start, _ = self.heuristic.compute(start_state)
        if h_start == float('inf'):
            print("  → Start state has infinite heuristic (goal unreachable)")
            return None

        # priority = (f, g, tiebreak) with f = g + h.
        queue = [(h_start, 0, next(counter), start_state, [])]
        visited = set()
        cache = {hash(start_state): (h_start, set())}
        nodes_expanded = 0

        while queue and nodes_expanded < max_expansions:
            f, g, _, current_state, path = heapq.heappop(queue)
            state_hash = hash(current_state)
            if state_hash in visited:
                continue
            visited.add(state_hash)
            nodes_expanded += 1

            if self._is_goal(current_state):
                print(f"  → Plan found after {nodes_expanded} expansions")
                return path

            h_cur, helpful_effects = self._heuristic_for(current_state,
                                                         cache)
            successors = self._get_successors(current_state)

            helpful, other = [], []
            for action in successors:
                next_state = action.apply(current_state)
                nh = hash(next_state)
                if nh in visited:
                    continue
                h_next, _ = self._heuristic_for(next_state, cache)
                if h_next == float('inf'):
                    continue
                g2 = g + getattr(action, 'cost', 1)
                entry = (g2 + h_next, g2, next(counter), next_state,
                         path + [action])
                if any(e in helpful_effects
                       for e in action.add_effects()):
                    helpful.append(entry)
                else:
                    other.append(entry)

            for entry in helpful + other:
                heapq.heappush(queue, entry)

        print(f"  → No plan found after {nodes_expanded} expansions")
        return None

    def _heuristic_for(self, state, cache):
        nh = hash(state)
        if nh in cache:
            return cache[nh]
        res = self.heuristic.compute(state)
        cache[nh] = res
        return res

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

                # Cheap reject first (same model as Reachable)
                if not self.crg.is_connected(state.robot_pos, target, state):
                    # still try with ignore for pick approaches
                    if not ignore:
                        continue
                
                path = self.crg.find_path(state.robot_pos, target, state,
                                          ignore_objects=ignore)
                if path is None:
                    continue

                held = state.holding is not None
                buf = 0.05 if held else 0.0
                ok = True
                for a, b in zip(path[:-1], path[1:]):
                    if not path_clear_state(self.world, state, a, b, buf):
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
