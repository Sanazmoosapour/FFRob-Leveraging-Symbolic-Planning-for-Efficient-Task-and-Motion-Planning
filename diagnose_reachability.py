#!/usr/bin/env python3
"""Is the goal reachable *before* the search starts?

Usage:

    python3 diagnose_reachability.py
    python3 diagnose_reachability.py --scenarios S2 S3
    python3 diagnose_reachability.py --samples 40 80 120 160 240

``planner._best_first_search`` bails out before its first expansion when the
relaxed planning graph reports ``h = inf``.  In ``results/raw_runs.csv`` that
shows up as ``success=0`` with ``nodes_expanded=0`` and one ``heuristic_evals``
per CRG iteration -- a failure that looks exactly like a hard problem but is
nothing of the kind.  This script separates the two by reporting, per scenario
and per sample count:

*   the roadmap size and how many **static components** it has (the graph
    ``rpg.ground_actions`` gates MOVE on: tables only, movable objects ignored);
*   how many of the sampled approach configurations ``Q*`` land in the largest
    of those components, since a config outside it gets **no MOVE grounded to
    or from it at all**;
*   how many MOVE / PICK / PLACE actions are grounded;
*   ``h(start)``.

The last column is the verdict.  A finite ``h`` means the problem is at least
symbolically solvable, so any later failure is a real search or sampling
failure.  ``inf`` means the discretisation is broken and no amount of search
time will help.

Because ``h`` must be finite at *every* sample count -- a delete relaxation
cannot lose reachability when nodes are added -- the script exits non-zero if
any cell is infinite, which makes it usable as a regression check:

    python3 diagnose_reachability.py && echo "reachability OK"

See ``EVALUATION.md`` section 8 for the bug this was written to find.
"""

import argparse
import sys
from collections import Counter

import numpy as np

from crg import CRG
from heuristic import FFRobHeuristic
from rpg import ground_actions
from scenarios import SCENARIOS
from state import State

DEFAULT_SAMPLES = (40, 80, 120, 160, 240)

COLS = '%-5s %5s %6s %5s %6s %5s %7s %8s %6s %6s %10s  %s'
HEADER = COLS % ('scen', 'n', 'nodes', 'comp', 'big', '|Q*|', 'Q*@big', 'Move', 'Pick', 'Place', 'h(start)', 'verdict')


def probe(scenario_key, num_samples, seed):
    """One (scenario, num_samples, seed) cell of the table."""
    np.random.seed(seed)
    world = SCENARIOS[scenario_key].build()
    crg = CRG(world, num_samples=num_samples)
    state = State.from_world(world.robot_pos, world.holding, world.objects)
    comp = crg.static_components()
    sizes = crg.static_component_sizes()
    biggest = max(sizes, key=lambda c: sizes[c]) if sizes else None
    actions, qstar, picks, places = ground_actions(crg, world, state, world.goals)
    counts = Counter(a.name for a in actions)
    in_big = [q for q in qstar if comp.get(crg.nearest_node(q)) == biggest]
    h, _helpful = FFRobHeuristic(crg, world, world.goals).compute(state)
    out = {}
    out['nodes'] = len(crg.nodes)
    out['components'] = len(sizes)
    out['biggest'] = sizes[biggest] if biggest is not None else 0
    out['qstar'] = len(qstar)
    out['q_in_biggest'] = len(in_big)
    out['moves'] = counts.get('Move', 0)
    out['picks'] = counts.get('Pick', 0)
    out['places'] = counts.get('Place', 0)
    out['pick_targets'] = len(picks)
    out['place_targets'] = len(places)
    out['h'] = h
    return out


def verdict_for(r):
    """The rightmost column: what this row means."""
    stranded = r['qstar'] - r['q_in_biggest']
    if not np.isfinite(r['h']):
        return 'UNREACHABLE (h = inf)'
    if stranded:
        return 'ok, but %d of %d Q* outside the largest component' % (stranded, r['qstar'])
    return 'ok'


def render(key, n, r):
    """One formatted table row."""
    h_txt = 'inf' if not np.isfinite(r['h']) else '%.1f' % float(r['h'])
    return COLS % (key, n, r['nodes'], r['components'], r['biggest'], r['qstar'], r['q_in_biggest'], r['moves'], r['picks'], r['places'], h_txt, verdict_for(r))


def report_failure(bad):
    """Print the diagnosis for the infinite cells and return exit code 1."""
    print('FAIL: h(start) = inf for ' + ', '.join('%s@%d' % (k, n) for k, n in bad))
    print('The goal is unreachable in the discretisation, so the search never')
    print('runs -- a roadmap/grounding defect rather than a hard problem.')
    print('See EVALUATION.md section 8.')
    return 1


def report_success():
    """Print the all-clear and return exit code 0."""
    print('OK: h(start) is finite for every scenario at every sample count, so')
    print('reachability is monotone in the sample count, as a delete relaxation')
    print('requires.')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description='Report h(start) and roadmap connectivity per scenario.')
    ap.add_argument('--scenarios', nargs='+', default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument('--samples', nargs='+', type=int, default=list(DEFAULT_SAMPLES))
    ap.add_argument('--seed', type=int, default=1000, help='base seed; every sample count uses it unchanged so the rows are comparable')
    args = ap.parse_args(argv)
    cells = [(k, n) for k in args.scenarios for n in args.samples]
    print(HEADER)
    print('-' * len(HEADER))
    rows = [(k, n, probe(k, n, args.seed)) for k, n in cells]
    for key, n, r in rows:
        print(render(key, n, r))
    print()
    bad = [(k, n) for k, n, r in rows if not np.isfinite(r['h'])]
    return report_failure(bad) if bad else report_success()


if __name__ == '__main__':
    sys.exit(main())
