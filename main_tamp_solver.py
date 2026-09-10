"""
FFRob TAMP -> Gazebo execution driver.

Simple test: move ``red_cube`` from Table A to Table B.

What changed, and why
---------------------
The previous version had two bugs that between them caused both symptoms
the robot showed in simulation.

1. ``map_base_config_to_safe_pose`` threw the planner's answer away and
   substituted hard-coded poses (0.65, 0) and (0, 0.65).  The tables are
   0.4 m squares centred at (1, 0) and (0, 1), so their near faces are at
   0.80 m.  With a 0.05 m safety margin the base front edge (+0.069 m
   from ``base_link``) reaches 0.719 m at x = 0.65 -- i.e. it grazed the
   table, and any yaw error drove the 0.197 m rear overhang into it.

2. ``planner.py`` stores the collision-free CRG waypoint path in
   ``action.bindings['path']``, but the executor read only the final
   ``(x, y)`` and drove a straight line at it with no obstacle awareness.
   *That* is the table collision.  We now hand the whole path to
   ``TAMPBridge.follow_path``.

The world model is also now the real Gazebo scene: 0.4 m tables (was
0.5), a 0.04 m cube (was 0.2), and the cube 0.08 m in from the near table
edge instead of at the table centre.  With a 0.05 m safety margin the
gripper reaches about 0.17 m past a table face (see ``test_geometry.py``,
which measures it), while the centre of a 0.4 m table is 0.20 m past the
face.  So a centred cube cannot be picked from *any* legal base pose --
that is why "when it wants to pick the box it cannot".  Moving it 0.08 m
in from the edge leaves ~0.09 m of reach to spare.
"""

import argparse
import time

import numpy as np

from world import World
from state import State
from planner import Planner
from rpg import clear_ground_cache
import robot_model as rm


# --- the real Gazebo scene (worlds/tamp_world.world) ------------------
TABLE_SIZE = 0.40
TABLE_TOP = 0.20
CUBE_SIZE = 0.04
CUBE_Z = TABLE_TOP + CUBE_SIZE / 2          # 0.22, cube centre height

TABLE_A = (1.0, 0.0)
TABLE_B = (0.0, 1.0)

#: 0.08 m in from the near edge of each table -- inside the arm's
#: envelope (see the module docstring) but clear of the edge.
CUBE_START = np.array([0.88, 0.00, CUBE_Z])
CUBE_GOAL = np.array([0.00, 0.88, CUBE_Z])

CUBE_NAME = 'red_cube'

#: How far short of the final approach pose to do the last rotation.
#: Turning sweeps the circumscribed disc (0.238 m + margin), which does
#: not fit at the approach pose itself, so we face the table from here
#: and then drive straight in.
PRE_APPROACH = 0.20


def build_world():
    world = World(width=4.0, height=4.0, bounds=(-1.0, 1.6, -1.0, 1.6))

    world.add_table('table_a', x=TABLE_A[0], y=TABLE_A[1],
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_b', x=TABLE_B[0], y=TABLE_B[1],
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)

    world.add_object(CUBE_NAME, x=CUBE_START[0], y=CUBE_START[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(255, 0, 0),
                     on_table='table_a', z=CUBE_Z)

    world.goals = {CUBE_NAME: CUBE_GOAL.copy()}
    world.robot_pos = np.array([0.0, 0.0, 0.0])   # SE(2), matches spawn
    return world


def check_scenario(world):
    """Fail loudly *before* Gazebo if the scene is geometrically absurd."""
    ok = True
    for label, target in (('start', CUBE_START), ('goal', CUBE_GOAL)):
        best = None
        for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            for dist in (0.20, 0.22, 0.25, 0.28):
                bx = target[0] + dist * np.cos(ang)
                by = target[1] + dist * np.sin(ang)
                yaw = np.arctan2(target[1] - by, target[0] - bx)
                if world.is_collision([bx, by, yaw]):
                    continue
                q, _ = rm.best_ik(target, (bx, by, yaw))
                if q is not None:
                    best = (bx, by, yaw, q)
                    break
            if best:
                break
        if best is None:
            print(f"  [check] UNREACHABLE: no collision-free base pose can "
                  f"reach the {label} pose {np.round(target, 3)}")
            ok = False
        else:
            bx, by, yaw, q = best
            print(f"  [check] {label} {np.round(target, 3)} reachable from "
                  f"base ({bx:.3f}, {by:.3f}, {np.degrees(yaw):.0f} deg), "
                  f"q = {np.round(q, 3)}")
    return ok


def print_plan(plan):
    print('=' * 62)
    print(f'FFRob plan: {len(plan)} steps')
    print('=' * 62)
    for i, a in enumerate(plan, 1):
        if a.name == 'Move':
            cfg = np.asarray(a.bindings['to_config']).flatten()
            n = len(a.bindings.get('path', []))
            deg = np.degrees(cfg[2]) if len(cfg) > 2 else 0.0
            print(f'  {i:02d}. Move to ({cfg[0]:.2f}, {cfg[1]:.2f}, '
                  f'{deg:.0f} deg)   [{n} CRG waypoints]')
        elif a.name == 'Pick':
            print(f"  {i:02d}. Pick {a.bindings['obj']}")
        elif a.name == 'Place':
            pos = np.asarray(a.bindings['pose']).flatten()
            print(f"  {i:02d}. Place {a.bindings['obj']} at "
                  f'({pos[0]:.2f}, {pos[1]:.2f})')
    print('=' * 62)


def solve(world, num_samples):
    clear_ground_cache()
    planner = Planner(world, num_samples=num_samples)
    start = State.from_world(world.robot_pos, world.holding, world.objects)
    t0 = time.time()
    plan = planner.solve(start)
    print(f'  solve time: {time.time() - t0:.2f}s')
    return plan


# ----------------------------------------------------------------------
# execution
# ----------------------------------------------------------------------
#: Cap on how far the robot will reverse out of an approach pose before
#: turning.  See ``retreat_for``.
MAX_RETREAT = 0.35


def retreat_for(action, world, step=0.05):
    """How far to reverse before the first in-place rotation of a Move.

    The mirror image of ``PRE_APPROACH``.  We arrive at a grasp approach
    pose by driving straight in, precisely because the turning disc does
    not fit there -- so we cannot simply pivot to leave again either.
    This returns the shortest reverse distance along the current heading
    that puts the robot somewhere it *can* pivot, or 0.0 if it already
    can (or if no such point exists within ``MAX_RETREAT``).
    """
    frm = np.asarray(action.bindings['from_config']).flatten()
    if len(frm) < 3 or not world.is_collision(frm[:2]):
        return 0.0
    d = np.array([np.cos(frm[2]), np.sin(frm[2])])
    back = step
    while back <= MAX_RETREAT + 1e-9:
        p = frm[:2] - back * d
        # The heading stays put while reversing, so the swept footprint
        # has to be evaluated at frm[2] rather than at the direction of
        # travel -- otherwise the rear overhang and the front swap places.
        if (not world.is_collision(p)
                and not world.is_swept_collision(frm[:2], p, yaw=frm[2])):
            return float(back)
        back += step
    return 0.0


def waypoints_for(action, world):
    """CRG path -> drivable waypoints, plus the reverse-out distance.

    Returns ``(retreat, pts, final_yaw)``.

    Four things happen here, and each of them matters for not hitting a
    table.

    1. The planner's collision-free path is used.  The old executor threw
       it away and drove a straight line at the goal.

    2. ``retreat_for`` decides how far to reverse before the first
       rotation, for when the Move starts at a grasp approach pose.

    3. A pre-approach point is appended ``PRE_APPROACH`` metres back
       along the final heading.  The executor's motion primitive is
       rotate-in-place then drive straight, and rotating in place sweeps
       the *circumscribed disc* (0.238 m + margin), which does not fit at
       the approach pose itself.  So the last rotation happens here and
       the final leg is driven straight in.  Because the pre-approach
       point lies exactly on the final heading, the executor's closing
       ``rotate_to(final_yaw)`` is a no-op.

    4. Every remaining turn point is checked against the turn-in-place
       disc, and every leg against the swept oriented footprint -- the
       same two models ``crg.py`` uses.  An intermediate CRG node can be
       an *approach* node belonging to some other target, which is safe
       to drive through but not safe to pivot on; those get dropped when
       the leg that skips them is still clear.
    """
    cfg = np.asarray(action.bindings['to_config']).flatten()
    goal_xy = cfg[:2]
    yaw = float(cfg[2]) if len(cfg) > 2 else 0.0

    raw = [np.asarray(p).flatten()[:2]
           for p in action.bindings.get('path', [])]
    if raw:
        start = raw[0]
        body = list(raw[1:-1]) if len(raw) > 2 else []
    else:
        start = np.asarray(action.bindings['from_config']).flatten()[:2]
        body = []

    retreat = retreat_for(action, world)
    if retreat > 0.0:
        frm = np.asarray(action.bindings['from_config']).flatten()
        start = frm[:2] - retreat * np.array([np.cos(frm[2]), np.sin(frm[2])])

    pre = goal_xy - PRE_APPROACH * np.array([np.cos(yaw), np.sin(yaw)])
    tail = [pre, goal_xy] if not world.is_collision(pre[:2]) else [goal_xy]

    # --- 4. drop pivot points the robot cannot actually pivot on -------
    i = 0
    while i < len(body):
        prev = body[i - 1] if i > 0 else start
        nxt = body[i + 1] if i + 1 < len(body) else tail[0]
        if (world.is_collision(body[i])
                and not world.is_swept_collision(prev, nxt)):
            del body[i]
            continue
        i += 1

    chain = [start] + body + tail
    for a, b in zip(chain, chain[1:]):
        if world.is_swept_collision(a, b):
            print(f'    warning: leg ({a[0]:.2f},{a[1]:.2f}) -> '
                  f'({b[0]:.2f},{b[1]:.2f}) is not swept-clear')
    for p in chain[:-1]:
        if world.is_collision(p):
            print(f'    warning: pivot ({p[0]:.2f},{p[1]:.2f}) is tight '
                  f'for a turn in place')

    return retreat, chain[1:], yaw


def execute(plan, world, bridge):
    for i, action in enumerate(plan, 1):
        print(f'\n>>> step {i}/{len(plan)}: {action.name}')

        if action.name == 'Move':
            retreat, pts, yaw = waypoints_for(action, world)
            if retreat > 0.0:
                print(f'    reverse out {retreat:.2f} m before turning')
            print('    waypoints: ' +
                  ' -> '.join(f'({p[0]:.2f},{p[1]:.2f})' for p in pts) +
                  f'  final yaw {np.degrees(yaw):.0f} deg')
            ok = bridge.follow_path(pts, final_yaw=yaw, retreat=retreat)

        elif action.name == 'Pick':
            obj = action.bindings['obj']
            # Prefer Gazebo ground truth over the symbolic pose: the cube
            # may have settled a millimetre or two off its spawn point.
            cube = bridge.cube_pose()
            if cube is None:
                p = np.asarray(action.bindings['pose']).flatten()
                cube = np.array([p[0], p[1], CUBE_Z])
            arm_q = action.bindings.get('arm_q', None)
            ok = bridge.pick(obj, cube, arm_q=arm_q)

        elif action.name == 'Place':
            obj = action.bindings['obj']
            p = np.asarray(action.bindings['pose']).flatten()
            z = float(p[2]) if len(p) > 2 else CUBE_Z
            ok = bridge.place(obj, np.array([p[0], p[1], z]))

        else:
            print(f'    unknown action {action.name}, skipping')
            ok = True

        if not ok:
            print(f'\n!!! execution FAILED at step {i} ({action.name})')
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan-only', action='store_true',
                    help='plan and print, do not touch ROS/Gazebo')
    ap.add_argument('--samples', type=int, default=80,
                    help='initial CRG sample count')
    ap.add_argument('--grasp-mode', default='both',
                    choices=('physical', 'pin', 'both'),
                    help='physical: close the fingers only; pin: teleport '
                         'the cube with the gripper; both: do both')
    args = ap.parse_args()

    print('=' * 62)
    print('FFRob TAMP - move one cube from table A to table B')
    print('=' * 62)

    world = build_world()
    print(f'  tables : {list(world.tables)}')
    print(f'  cube   : {np.round(CUBE_START, 3)}  ->  '
          f'{np.round(CUBE_GOAL, 3)}')
    print(f'  robot  : {np.round(world.robot_pos, 3)}')
    print(f'  reach  : {rm.MAX_REACH_FROM_BASE:.3f} m from base_link, '
          f'front edge at {rm.FOOT_X_MAX:+.3f} m')
    if not check_scenario(world):
        print('\nAborting: the scene is not solvable as configured.')
        return 1

    print('\nplanning...')
    plan = solve(world, args.samples)
    if not plan:
        print('No plan found.')
        return 1
    print()
    print_plan(plan)

    if args.plan_only:
        return 0

    import rclpy
    from ros_tamp_bridge import TAMPBridge

    print('\nconnecting to Gazebo...')
    rclpy.init()
    bridge = TAMPBridge(grasp_mode=args.grasp_mode, cube_name=CUBE_NAME,
                        cube_width=CUBE_SIZE)
    try:
        if not bridge.wait_ready():
            print('Bridge never became ready -- is the simulation running?')
            return 1
        if not bridge.tuck():
            print('Could not reach the travel posture.')
            return 1

        ok = execute(plan, world, bridge)

        final = bridge.cube_pose()
        if final is not None:
            err = np.linalg.norm(final[:2] - CUBE_GOAL[:2])
            print(f'\ncube ended at {np.round(final, 3)} '
                  f'(goal {np.round(CUBE_GOAL, 3)}, error {err:.3f} m)')
            ok = ok and err < 0.10
        print('\n' + ('=' * 62))
        print('RESULT: ' + ('SUCCESS' if ok else 'FAILED'))
        print('=' * 62)
        return 0 if ok else 1
    finally:
        bridge.stop()
        bridge.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
