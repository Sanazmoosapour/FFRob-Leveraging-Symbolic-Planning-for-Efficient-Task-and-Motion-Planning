#!/usr/bin/env python3
"""Optional: measure *execution* on the real Gazebo simulation.

    python3 evaluate_execution.py --runs 3
    python3 evaluate_execution.py --runs 5 --grasp-mode pin --samples 80

This is deliberately separate from ``evaluate_ffrob.py``: the planning
study is pure Python and runs in seconds, while this one needs a live
``ros2`` + Gazebo session and takes minutes per trial.  Nothing in the
planning pipeline imports this file.

Scope
-----
Only **S1** is executed.  ``ros_tamp_bridge.TAMPBridge`` tracks a single
cube (``cube_name=`` in its constructor, used by ``cube_pose`` and
``_pin_cube``) and ``worlds/tamp_world.world`` spawns one cube, so the
multi-object scenarios have no simulated counterpart to measure.  S2-S4
are evaluated in simulation-free planning terms only, which is stated in
the report's limitations.  If you later add cubes to the Gazebo world and
teach the bridge to track several, ``--scenario`` will accept them: the
executor below is scenario-agnostic and reads the goal poses from the
scenario's own ``world.goals``.

What is measured, per trial
---------------------------
``planning_time_s``   wall clock for ``Planner.solve``
``execution_time_s``  wall clock for the whole action sequence
``per_action_s``      the same, broken down by step
``final_error_m``     Euclidean distance from each cube to its goal
``success``           every action returned True *and* every error < 0.10 m
                      (the same threshold ``main_tamp_solver.main`` uses)

Prerequisites
-------------
The simulation must already be running, exactly as for
``main_tamp_solver.py``::

    ros2 launch <your bringup> tamp_world.launch.py

Then, in the same shell that has the ROS environment sourced::

    python3 evaluate_execution.py --runs 3

Between trials the cube is *not* respawned automatically -- see
``--reset-cmd``.
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np

import main_tamp_solver as mts
from planner import Planner
from rpg import clear_ground_cache
from scenarios import SCENARIOS
from state import State

#: Same pass/fail threshold as ``main_tamp_solver.main``.
POSE_TOL = 0.10


def plan_for(scenario_key, num_samples, seed):
    """Plan for a scenario, returning ``(plan, world, planning_time)``."""
    sc = SCENARIOS[scenario_key]
    world = sc.build()
    np.random.seed(seed)
    clear_ground_cache()
    planner = Planner(world, num_samples=num_samples)
    start = State.from_world(world.robot_pos, world.holding, world.objects)
    t0 = time.perf_counter()
    plan = planner.solve(start)
    dt = time.perf_counter() - t0
    return plan, world, dt, planner.stats


def execute_timed(plan, world, bridge):
    """``main_tamp_solver.execute`` with a stopwatch on every step.

    The step bodies are not reimplemented -- each action is handed to the
    existing executor one at a time -- so the motion behaviour measured
    here is the behaviour the demo actually runs.
    """
    per_action = []
    ok = True
    for i, action in enumerate(plan, 1):
        t0 = time.perf_counter()
        step_ok = mts.execute([action], world, bridge)
        dt = time.perf_counter() - t0
        per_action.append({'step': i, 'action': action.name,
                           'seconds': round(dt, 3), 'ok': bool(step_ok)})
        print(f'    step {i}/{len(plan)} {action.name:<6} '
              f'{dt:6.2f}s  {"ok" if step_ok else "FAILED"}')
        if not step_ok:
            ok = False
            break
    return ok, per_action


def final_errors(world, bridge):
    """Distance from each goal object to its goal pose, in metres.

    The bridge tracks one cube, so this reports that cube; extra objects
    come back as ``None`` rather than being silently scored as correct.
    """
    out = {}
    tracked = getattr(bridge, 'cube_name', None)
    for name, goal in world.goals.items():
        if name != tracked:
            out[name] = None
            continue
        pose = bridge.cube_pose()
        if pose is None:
            out[name] = None
            continue
        out[name] = float(np.linalg.norm(
            np.asarray(pose).flatten()[:2] - np.asarray(goal).flatten()[:2]))
    return out


def run_trial(scenario_key, seed, num_samples, bridge):
    print(f'\n--- trial seed={seed} ---')
    plan, world, t_plan, stats = plan_for(scenario_key, num_samples, seed)
    row = {
        'scenario': scenario_key, 'seed': seed, 'num_samples': num_samples,
        'planning_time_s': round(t_plan, 3),
        'plan_length': None if plan is None else len(plan),
        'nodes_expanded': stats.get('nodes_expanded'),
        'execution_time_s': None, 'per_action_s': [],
        'final_error_m': {}, 'success': 0,
    }
    if plan is None:
        print('  no plan; skipping execution')
        return row

    mts.print_plan(plan)
    if not bridge.tuck():
        print('  could not reach the travel posture')
        return row

    t0 = time.perf_counter()
    ok, per_action = execute_timed(plan, world, bridge)
    row['execution_time_s'] = round(time.perf_counter() - t0, 3)
    row['per_action_s'] = per_action

    errs = final_errors(world, bridge)
    row['final_error_m'] = {k: (None if v is None else round(v, 4))
                            for k, v in errs.items()}
    measured = [v for v in errs.values() if v is not None]
    row['success'] = int(ok and bool(measured)
                         and all(v < POSE_TOL for v in measured))
    print(f'  execution {row["execution_time_s"]}s, '
          f'errors {row["final_error_m"]}, '
          f'{"SUCCESS" if row["success"] else "FAILED"}')
    return row


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--base-seed', type=int, default=1000)
    ap.add_argument('--scenario', default='S1', choices=list(SCENARIOS))
    ap.add_argument('--samples', type=int, default=80)
    ap.add_argument('--grasp-mode', default='both',
                    choices=('physical', 'pin', 'both'))
    ap.add_argument('--out', default='results')
    ap.add_argument('--reset-cmd', default=None,
                    help='shell command run between trials to put the cube '
                         'back at its start pose, e.g. a "ros2 service call '
                         '/set_entity_state ..." one-liner.  Without it, '
                         'only the first trial starts from a clean scene.')
    args = ap.parse_args()

    if args.scenario != 'S1':
        print(f'warning: {args.scenario} has no Gazebo counterpart in '
              f'worlds/tamp_world.world; the bridge tracks one cube. '
              f'Proceeding anyway -- pose errors for untracked objects '
              f'will be reported as null.')

    import rclpy
    from ros_tamp_bridge import TAMPBridge

    rclpy.init()
    bridge = TAMPBridge(grasp_mode=args.grasp_mode,
                        cube_name=mts.CUBE_NAME,
                        cube_width=mts.CUBE_SIZE)
    rows = []
    try:
        if not bridge.wait_ready():
            print('Bridge never became ready -- is the simulation running?')
            return 1

        for i in range(args.runs):
            if i and args.reset_cmd:
                print(f'  resetting scene: {args.reset_cmd}')
                subprocess.run(args.reset_cmd, shell=True, check=False)
                time.sleep(2.0)
            rows.append(run_trial(args.scenario, args.base_seed + i,
                                  args.samples, bridge))
    finally:
        bridge.stop()
        bridge.destroy_node()
        rclpy.shutdown()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'execution.json')
    n_ok = sum(r['success'] for r in rows)
    exec_t = [r['execution_time_s'] for r in rows
              if r['success'] and r['execution_time_s'] is not None]
    errs = [v for r in rows for v in r['final_error_m'].values()
            if v is not None]
    summary = {
        'scenario': args.scenario, 'runs': len(rows), 'n_success': n_ok,
        'success_rate': round(100.0 * n_ok / len(rows), 1) if rows else 0.0,
        'exec_time_mean': round(float(np.mean(exec_t)), 2) if exec_t else None,
        'exec_time_std': (round(float(np.std(exec_t, ddof=1)), 2)
                          if len(exec_t) > 1 else 0.0),
        'final_error_mean': round(float(np.mean(errs)), 4) if errs else None,
        'final_error_max': round(float(np.max(errs)), 4) if errs else None,
        'grasp_mode': args.grasp_mode, 'num_samples': args.samples,
    }
    with open(path, 'w') as fh:
        json.dump({'summary': summary, 'trials': rows}, fh, indent=2)
    print(f'\nwrote {path}')
    print(json.dumps(summary, indent=2))
    return 0 if n_ok == len(rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
