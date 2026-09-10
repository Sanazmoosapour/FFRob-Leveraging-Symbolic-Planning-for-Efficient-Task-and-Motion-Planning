#!/usr/bin/env python3
"""Batch evaluation of the FFRob planner, its ablations and two baselines.

    python3 evaluate_ffrob.py                 # everything, N = 10
    python3 evaluate_ffrob.py --runs 3        # a quick smoke run
    python3 evaluate_ffrob.py --scenarios S1 S3 --methods ffrob greedy

Every run is planning-only: no ROS, no Gazebo, no rclpy import.  Real
execution is measured separately by ``evaluate_execution.py``.

Outputs (under ``results/`` by default)
---------------------------------------
``raw_runs.csv``            one row per (scenario, method, seed) run
``summary.csv``             aggregated per (scenario, method)
``samples_ablation.csv``    one row per (scenario, num_samples, seed)
``results.json``            everything above as a nested dict

Reproducibility
---------------
The CRG draws its random nodes from NumPy's *global* stream
(``crg._generate_nodes`` calls ``np.random.uniform``), so seeding a run
is exactly ``np.random.seed(seed)`` before ``solve``.  The greedy
baseline additionally needs an independent stream for its tie-breaks and
gets ``np.random.default_rng(seed)``.  Seeds are ``base_seed + i`` for
i in ``0 .. runs-1``, so re-running the script reproduces the table.
"""

import argparse
import contextlib
import csv
import io
import json
import os
import time
import traceback

import numpy as np

from baselines import DecoupledPlanner, GreedyPlanner
from planner import Planner
from scenarios import SCENARIOS
from state import State
from utils import path_clear_state

GOAL_TOL = 0.12

# ----------------------------------------------------------------------
# Methods under test
# ----------------------------------------------------------------------
#
# The three FFRob rows differ *only* in the two keyword arguments added
# to ``planner.Planner``; nothing else in the pipeline changes, so a
# difference between them is attributable to the heuristic and to the
# helpful-action ordering and to nothing else.

METHODS = {
    'ffrob': {
        'kind': 'ffrob',
        'label': 'FFRob (h_FF + helpful actions)',
        'kwargs': {'use_heuristic': True, 'use_helpful_actions': True},
    },
    'ffrob_no_ha': {
        'kind': 'ffrob',
        'label': 'FFRob, no helpful actions',
        'kwargs': {'use_heuristic': True, 'use_helpful_actions': False},
    },
    'ffrob_h0': {
        'kind': 'ffrob',
        'label': 'h = 0 (uniform-cost)',
        'kwargs': {'use_heuristic': False, 'use_helpful_actions': False},
    },
    'greedy': {
        'kind': 'greedy',
        'label': 'Greedy nearest-first',
        'kwargs': {},
    },
    'decoupled': {
        'kind': 'decoupled',
        'label': 'Decoupled task-then-motion',
        'kwargs': {},
    },
}

DEFAULT_METHODS = ['ffrob', 'ffrob_no_ha', 'ffrob_h0', 'greedy', 'decoupled']
DEFAULT_SCENARIOS = ['S1', 'S2', 'S3', 'S4']

#: Sample-count ablation grid (user-requested 40 / 80 / 160).
SAMPLE_GRID = (40, 80, 160)
SAMPLE_SCENARIOS = ('S1', 'S3')

CSV_FIELDS = [
    'scenario', 'method', 'seed', 'num_samples', 'success', 'valid',
    'invalid_reason', 'plan_length', 'planning_time_s', 'nodes_expanded',
    'iterations', 'heuristic_evals', 'crg_nodes', 'final_num_samples',
    'timed_out', 'skeletons_tried', 'symbolic_nodes', 'error',
]


# ----------------------------------------------------------------------
# Plan validation -- a plan only counts if it actually solves the problem
# ----------------------------------------------------------------------

def verify_plan(world, plan):
    """Replay a plan against the symbolic model and the geometry.

    Returns ``(ok, reason)``.  This is deliberately independent of the
    planner that produced the plan: it re-checks every Move leg with the
    swept-footprint test in the state that leg is driven from, then
    checks the terminal state against the goal.  A "success" in the
    tables therefore means *a verified plan*, not merely a non-``None``
    return value -- which matters, because a buggy ablation that returns
    junk fast would otherwise look like the winner.
    """
    state = State.from_world(world.robot_pos, world.holding, world.objects)
    for i, action in enumerate(plan, 1):
        if action.name == 'Move':
            path = action.bindings.get('path')
            if path is None:
                return False, f'step {i}: Move without a path'
            for a, b in zip(path[:-1], path[1:]):
                if not path_clear_state(world, state, a, b, 0.0):
                    return False, f'step {i}: Move leg collides'
        state = action.apply(state)

    if state.holding is not None:
        return False, f'ends holding {state.holding}'
    for name, goal in world.goals.items():
        val = state.vars.get(name)
        if val is None:
            return False, f'{name} is nowhere'
        if not np.allclose(val[:2], np.asarray(goal).flatten()[:2],
                           atol=GOAL_TOL):
            return False, f'{name} not at its goal'
    return True, ''


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------

def run_one(scenario_key, method_key, seed, num_samples=None,
            time_limit=120.0, quiet=True):
    sc = SCENARIOS[scenario_key]
    spec = METHODS[method_key]
    world = sc.build()
    ns = int(num_samples if num_samples is not None else sc.num_samples)

    row = {f: '' for f in CSV_FIELDS}
    row.update(scenario=scenario_key, method=method_key, seed=seed,
               num_samples=ns, success=0, valid=0, timed_out=0)

    # Seed the CRG's node sampler (global NumPy stream) and, for greedy,
    # its independent tie-break stream.
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if spec['kind'] == 'ffrob':
        engine = Planner(world, num_samples=ns, verbose=not quiet,
                         **spec['kwargs'])
    elif spec['kind'] == 'greedy':
        engine = GreedyPlanner(world, num_samples=ns, verbose=not quiet,
                               rng=rng)
    elif spec['kind'] == 'decoupled':
        engine = DecoupledPlanner(world, num_samples=ns, verbose=not quiet,
                                  rng=rng)
    else:
        raise ValueError(spec['kind'])

    start = State.from_world(world.robot_pos, world.holding, world.objects)
    # ``quiet`` swallows the planner's progress text; without it the
    # planner prints straight through, which is what ``--verbose`` is for.
    silence = contextlib.redirect_stdout(io.StringIO()) if quiet \
        else contextlib.nullcontext()
    t0 = time.perf_counter()
    try:
        with silence:
            plan = engine.solve(start, time_limit=time_limit)
    except Exception:                                   # noqa: BLE001
        row['planning_time_s'] = round(time.perf_counter() - t0, 4)
        row['error'] = traceback.format_exc(limit=2).replace('\n', ' | ')
        return row
    dt = time.perf_counter() - t0

    stats = getattr(engine, 'stats', {}) or {}
    row['planning_time_s'] = round(dt, 4)
    row['nodes_expanded'] = stats.get('nodes_expanded', '')
    row['iterations'] = stats.get('iterations', '')
    row['heuristic_evals'] = stats.get('heuristic_evals', '')
    row['crg_nodes'] = stats.get('crg_nodes', '')
    row['final_num_samples'] = stats.get('final_num_samples', '')
    row['timed_out'] = int(bool(stats.get('timed_out', False)))
    row['skeletons_tried'] = stats.get('skeletons_tried', '')
    row['symbolic_nodes'] = stats.get('symbolic_nodes', '')

    if plan is None:
        return row
    row['success'] = 1
    row['plan_length'] = len(plan)
    ok, reason = verify_plan(world, plan)
    row['valid'] = int(ok)
    row['invalid_reason'] = reason
    return row


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------

def _num(rows, field, only_valid=True):
    out = []
    for r in rows:
        if only_valid and not r['valid']:
            continue
        v = r.get(field, '')
        if v == '' or v is None:
            continue
        out.append(float(v))
    return np.array(out, dtype=float)


def summarise(rows, group_fields=('scenario', 'method')):
    """Aggregate raw rows into one record per group.

    Timing, plan length and expansion counts are averaged over the
    **valid** runs only.  Averaging a timeout's planning time into the
    mean would report the time limit rather than the planner's speed,
    and averaging a failed run's plan length is meaningless; the
    success rate carries the failures instead.
    """
    groups = {}
    for r in rows:
        key = tuple(r[f] for f in group_fields)
        groups.setdefault(key, []).append(r)

    out = []
    for key, rs in groups.items():
        n = len(rs)
        n_valid = sum(1 for r in rs if r['valid'])
        t = _num(rs, 'planning_time_s')
        L = _num(rs, 'plan_length')
        e = _num(rs, 'nodes_expanded')
        rec = dict(zip(group_fields, key))
        rec.update({
            'runs': n,
            'n_success': sum(1 for r in rs if r['success']),
            'n_valid': n_valid,
            'success_rate': round(100.0 * n_valid / n, 1) if n else 0.0,
            'n_timeout': sum(1 for r in rs if r['timed_out']),
            'time_mean': round(float(t.mean()), 3) if t.size else '',
            'time_std': round(float(t.std(ddof=1)), 3) if t.size > 1 else
                        (0.0 if t.size == 1 else ''),
            'time_min': round(float(t.min()), 3) if t.size else '',
            'time_max': round(float(t.max()), 3) if t.size else '',
            'len_mean': round(float(L.mean()), 2) if L.size else '',
            'len_std': round(float(L.std(ddof=1)), 2) if L.size > 1 else
                       (0.0 if L.size == 1 else ''),
            'nodes_mean': round(float(e.mean()), 1) if e.size else '',
            'nodes_std': round(float(e.std(ddof=1)), 1) if e.size > 1 else
                         (0.0 if e.size == 1 else ''),
        })
        out.append(rec)
    out.sort(key=lambda r: tuple(str(r[f]) for f in group_fields))
    return out


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'  wrote {path}  ({len(rows)} rows)')


# ----------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------

def sweep_methods(scenarios, methods, runs, base_seed, time_limit, quiet=True):
    rows = []
    total = len(scenarios) * len(methods) * runs
    done = 0
    for key in scenarios:
        for m in methods:
            for i in range(runs):
                seed = base_seed + i
                r = run_one(key, m, seed, time_limit=time_limit, quiet=quiet)
                rows.append(r)
                done += 1
                flag = ('ok ' if r['valid'] else
                        ('TIME' if r['timed_out'] else
                         ('BAD' if r['success'] else 'fail')))
                print(f'  [{done:>3}/{total}] {key} {m:<12} seed={seed} '
                      f'{flag:<4} {r["planning_time_s"]:>7}s '
                      f'len={r["plan_length"] or "-":<3} '
                      f'nodes={r["nodes_expanded"] or "-"}')
    return rows


def sweep_samples(scenarios, grid, runs, base_seed, time_limit,
                  method='ffrob', quiet=True):
    rows = []
    total = len(scenarios) * len(grid) * runs
    done = 0
    for key in scenarios:
        for ns in grid:
            for i in range(runs):
                seed = base_seed + i
                r = run_one(key, method, seed, num_samples=ns,
                            time_limit=time_limit, quiet=quiet)
                rows.append(r)
                done += 1
                flag = 'ok ' if r['valid'] else 'fail'
                print(f'  [{done:>3}/{total}] {key} n={ns:<4} seed={seed} '
                      f'{flag} {r["planning_time_s"]:>7}s '
                      f'nodes={r["nodes_expanded"] or "-"}')
    return rows


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=int, default=10,
                    help='repetitions per (scenario, method) [10]')
    ap.add_argument('--base-seed', type=int, default=1000)
    ap.add_argument('--scenarios', nargs='+', default=DEFAULT_SCENARIOS,
                    choices=list(SCENARIOS))
    ap.add_argument('--methods', nargs='+', default=DEFAULT_METHODS,
                    choices=list(METHODS))
    ap.add_argument('--time-limit', type=float, default=120.0,
                    help='per-run wall-clock cap in seconds [120]')
    ap.add_argument('--out', default='results')
    ap.add_argument('--no-samples-ablation', action='store_true')
    ap.add_argument('--sample-grid', type=int, nargs='+', default=list(SAMPLE_GRID))
    ap.add_argument('--verbose', action='store_true',
                    help='let the planners print their own progress '
                         '(useful when a scenario is failing; makes the '
                         'per-run summary lines hard to read)')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    print('=' * 72)
    print(f'FFRob evaluation: {len(args.scenarios)} scenarios x '
          f'{len(args.methods)} methods x {args.runs} runs')
    print(f'seeds {args.base_seed}..{args.base_seed + args.runs - 1}, '
          f'time limit {args.time_limit:.0f}s per run')
    print('=' * 72)

    print('\n[1/2] method comparison')
    raw = sweep_methods(args.scenarios, args.methods, args.runs,
                        args.base_seed, args.time_limit,
                        quiet=not args.verbose)
    summary = summarise(raw)

    samples_raw, samples_summary = [], []
    if not args.no_samples_ablation:
        scens = [s for s in SAMPLE_SCENARIOS if s in args.scenarios] \
            or list(args.scenarios[:1])
        print(f'\n[2/2] CRG sample-count ablation on {scens}')
        samples_raw = sweep_samples(scens, args.sample_grid, args.runs,
                                    args.base_seed, args.time_limit,
                                    quiet=not args.verbose)
        samples_summary = summarise(samples_raw,
                                    group_fields=('scenario', 'num_samples'))

    print('\nwriting results...')
    write_csv(os.path.join(args.out, 'raw_runs.csv'), raw, CSV_FIELDS)
    write_csv(os.path.join(args.out, 'summary.csv'), summary)
    if samples_raw:
        write_csv(os.path.join(args.out, 'samples_ablation.csv'),
                  samples_raw, CSV_FIELDS)
        write_csv(os.path.join(args.out, 'samples_summary.csv'),
                  samples_summary)

    blob = {
        'config': {
            'runs': args.runs, 'base_seed': args.base_seed,
            'scenarios': args.scenarios, 'methods': args.methods,
            'time_limit': args.time_limit,
            'sample_grid': args.sample_grid,
            'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
            'wall_clock_s': round(time.time() - t_start, 1),
        },
        'method_labels': {k: v['label'] for k, v in METHODS.items()},
        'scenario_titles': {k: SCENARIOS[k].title for k in SCENARIOS},
        'raw': raw,
        'summary': summary,
        'samples_raw': samples_raw,
        'samples_summary': samples_summary,
    }
    jpath = os.path.join(args.out, 'results.json')
    with open(jpath, 'w') as fh:
        json.dump(blob, fh, indent=2, default=str)
    print(f'  wrote {jpath}')

    print('\n' + '=' * 72)
    print(f'{"scenario":<9}{"method":<14}{"succ%":>7}{"time (s)":>18}'
          f'{"len":>8}{"nodes":>10}')
    print('-' * 72)
    for r in summary:
        t = (f'{r["time_mean"]} ± {r["time_std"]}'
             if r['time_mean'] != '' else '-')
        print(f'{r["scenario"]:<9}{r["method"]:<14}{r["success_rate"]:>7}'
              f'{t:>18}{str(r["len_mean"]):>8}{str(r["nodes_mean"]):>10}')
    print('=' * 72)
    print(f'total wall clock {time.time() - t_start:.0f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
