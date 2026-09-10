"""
Offline geometry self-check.  No ROS, no Gazebo -- just numpy + shapely.

Run this first::

    python3 test_geometry.py

If it passes, the numbers the planner and the ROS bridge share are
internally consistent and the scene in ``worlds/tamp_world.world`` is
actually solvable.  If it fails, nothing you do in Gazebo will work,
because the failure is in the geometry rather than in the controllers.

Each check below corresponds to one of the bugs that made the original
code drive into a table or fail to grasp.
"""

import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

import robot_model as rm
from main_tamp_solver import (build_world, CUBE_NAME, CUBE_START, CUBE_GOAL,
                              CUBE_SIZE, CUBE_Z, TABLE_SIZE, TABLE_TOP,
                              TABLE_A, TABLE_B)

FAILURES = []


def check(name, ok, detail=''):
    status = 'PASS' if ok else 'FAIL'
    print(f'  [{status}] {name}' + (f'   {detail}' if detail else ''))
    if not ok:
        FAILURES.append(name)
    return ok


def section(title):
    print(f'\n{title}\n' + '-' * len(title))


# ----------------------------------------------------------------------
def test_constants():
    section('1. Robot constants (from the URDF in the container)')
    check('base front edge at +0.069 m',
          abs(rm.FOOT_X_MAX - 0.069) < 1e-3, f'{rm.FOOT_X_MAX:+.4f}')
    check('base rear edge at -0.197 m',
          abs(rm.FOOT_X_MIN + 0.197) < 1e-3, f'{rm.FOOT_X_MIN:+.4f}')
    check('arm yaw axis 0.080 m behind base_link',
          abs(rm.ARM_X + 0.080) < 1e-3, f'{rm.ARM_X:+.4f}')
    check('max reach from yaw axis 0.380 m',
          abs(rm.MAX_REACH - 0.380231) < 1e-4, f'{rm.MAX_REACH:.4f}')
    check('max reach from base_link 0.300 m',
          abs(rm.MAX_REACH_FROM_BASE - 0.300231) < 1e-4,
          f'{rm.MAX_REACH_FROM_BASE:.4f}')
    check('travel posture is inside the joint limits',
          rm.within_limits(rm.Q_TRAVEL), str(np.round(rm.Q_TRAVEL, 3)))
    check('open gripper clears the 40 mm cube',
          rm.gripper_gap(rm.GRIPPER_OPEN) > CUBE_SIZE,
          f'{rm.gripper_gap(rm.GRIPPER_OPEN):.3f} m gap')
    check('closed gripper can contact the 40 mm cube',
          rm.gripper_gap(rm.GRIPPER_CLOSED) < CUBE_SIZE,
          f'{rm.gripper_gap(rm.GRIPPER_CLOSED):.3f} m gap')
    grasp_position = rm.gripper_position_for_width(CUBE_SIZE)
    grasp_gap = rm.gripper_gap(grasp_position)
    check('cube grasp uses only a small preload',
          0.0 < CUBE_SIZE - grasp_gap <= 0.002,
          f'{grasp_gap:.3f} m gap for {CUBE_SIZE:.3f} m cube')
    check('cube grasp does not use the empty-hand close limit',
          grasp_position > rm.GRIPPER_CLOSED,
          f'{grasp_position:+.4f} m joint target')


def test_gazebo_world_matches_planner():
    section('1b. Gazebo world matches the planner scene')
    world_file = Path(__file__).parent / 'worlds' / 'tamp_world.world'
    check('Gazebo world file exists', world_file.is_file(), str(world_file))
    if not world_file.is_file():
        return

    root = ET.parse(world_file).getroot()
    models = {m.attrib['name']: m for m in root.findall('.//model')}
    for name in ('table_a', 'table_b', CUBE_NAME):
        check(f'world contains model {name}', name in models)
    if not all(name in models for name in ('table_a', 'table_b', CUBE_NAME)):
        return

    def pose(name):
        return np.fromstring(models[name].findtext('pose'), sep=' ')

    check('table A pose matches planner',
          np.allclose(pose('table_a')[:3], [*TABLE_A, TABLE_TOP / 2]))
    check('table B pose matches planner',
          np.allclose(pose('table_b')[:3], [*TABLE_B, TABLE_TOP / 2]))
    check('red cube starts at the planned pose',
          np.allclose(pose(CUBE_NAME)[:3], CUBE_START))

    cube_size = np.fromstring(
        models[CUBE_NAME].findtext('./link/collision/geometry/box/size'),
        sep=' ')
    check('red cube is 40 mm on every side',
          np.allclose(cube_size, [CUBE_SIZE] * 3), str(cube_size))

    contact_ode = models[CUBE_NAME].find('./link/collision/surface/contact/ode')
    check('cube contact correction speed is capped',
          contact_ode is not None
          and float(contact_ode.findtext('max_vel')) <= 0.01)
    check('cube contact is damped',
          contact_ode is not None
          and float(contact_ode.findtext('kd')) >= 100.0)

    plugins = {p.attrib.get('name'): p.attrib.get('filename')
               for p in root.findall('.//plugin')}
    check('Gazebo state service is enabled for grasp pinning',
          plugins.get('gazebo_ros_state') == 'libgazebo_ros_state.so')


def test_fk_ik_roundtrip():
    section('2. FK / IK round trip')
    rng = np.random.default_rng(0)
    tested = failed = 0
    worst = 0.0
    for _ in range(4000):
        q = np.array([rng.uniform(*rm.JOINT_LIMITS[j])
                      for j in rm.JOINT_NAMES])
        if not rm.within_limits(q):
            continue
        base = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)),
                float(rng.uniform(-math.pi, math.pi)))
        p = rm.fk(q, base)
        pitch = q[1] + q[2] + q[3]             # the solver's pitch convention
        q2 = rm.ik(p, base, pitch)
        tested += 1
        if q2 is None:
            failed += 1
            continue
        err = float(np.linalg.norm(rm.fk(q2, base) - p))
        worst = max(worst, err)
        if err > 1e-6:
            failed += 1
    check(f'{tested} random configs re-solve exactly', failed == 0,
          f'{failed} failures, worst position error {worst:.2e} m')

    home = rm.fk(rm.Q_HOME, (0.0, 0.0, 0.0))
    check('home posture FK is sane (in front, above the base)',
          home[0] > 0 and 0.2 < home[2] < 0.45, str(np.round(home, 4)))


def max_reach_at(z, pitch=0.0):
    """Bisect for the furthest point in front of base_link the tip reaches.

    ``MAX_REACH_FROM_BASE`` is the *theoretical* bound: fully extended, at
    shoulder height, ignoring joint limits.  The usable number is smaller,
    because joint3 cannot straighten past -0.94 rad and a table-top grasp
    is 0.04 m above the shoulder.  Everything downstream should be sized
    off this, not off the theoretical bound.
    """
    lo, hi = 0.02, rm.MAX_REACH_FROM_BASE + 0.05
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if rm.ik(np.array([mid, 0.0, z]), (0.0, 0.0, 0.0), pitch) is not None:
            lo = mid
        else:
            hi = mid
    return lo


def test_table_centre_is_unreachable():
    """The original bug: a cube at the table centre cannot be picked."""
    section('3. A cube at the table centre is genuinely unreachable')
    world = build_world()
    centre = np.array([TABLE_A[0], TABLE_A[1], CUBE_Z])

    usable = max_reach_at(CUBE_Z, 0.0)
    front = rm.FOOT_X_MAX + rm.SAFETY_MARGIN
    depth = usable - front              # how far past a table face we reach
    print(f'      usable reach at z={CUBE_Z:.2f} (side grasp): {usable:.4f} m'
          f'   [theoretical bound {rm.MAX_REACH_FROM_BASE:.4f}]')
    print(f'      base front edge + margin:               {front:.4f} m')
    print(f'      => reach past a table face:             {depth:.4f} m')

    check('the reachable depth is less than the table half-depth',
          depth < TABLE_SIZE / 2,
          f'{depth:.4f} m vs {TABLE_SIZE / 2:.4f} m '
          f'(short by {TABLE_SIZE / 2 - depth:.4f} m)')

    found = None
    for ang in np.linspace(0, 2 * math.pi, 180, endpoint=False):
        for dist in np.arange(0.10, 0.32, 0.005):
            bx = centre[0] + dist * math.cos(ang)
            by = centre[1] + dist * math.sin(ang)
            yaw = math.atan2(centre[1] - by, centre[0] - bx)
            if world.is_collision([bx, by, yaw]):
                continue
            q, _ = rm.best_ik(centre, (bx, by, yaw))
            if q is not None:
                found = (bx, by, yaw)
                break
        if found:
            break

    check('no collision-free base pose reaches the table centre',
          found is None,
          '' if found is None else f'unexpectedly reachable from {found}')

    spare = depth - (TABLE_SIZE / 2 - (TABLE_A[0] - CUBE_START[0]))
    check('the chosen cube inset leaves reach to spare', spare > 0.02,
          f'cube {TABLE_SIZE / 2 - (TABLE_A[0] - CUBE_START[0]):.3f} m past '
          f'the face, {spare:.3f} m of reach to spare')


def test_chosen_cube_positions_are_reachable():
    section('4. The chosen cube positions ARE reachable')
    world = build_world()
    for label, target in (('start', CUBE_START), ('goal', CUBE_GOAL)):
        best = None
        for ang in np.linspace(0, 2 * math.pi, 180, endpoint=False):
            for dist in (0.20, 0.22, 0.25, 0.28):
                bx = target[0] + dist * math.cos(ang)
                by = target[1] + dist * math.sin(ang)
                yaw = math.atan2(target[1] - by, target[0] - bx)
                if world.is_collision([bx, by, yaw]):
                    continue
                q, _ = rm.best_ik(target, (bx, by, yaw))
                if q is None:
                    continue
                margin = rm.limit_margin(q)
                if best is None or margin > best[0]:
                    best = (margin, bx, by, yaw, q)
        if best is None:
            check(f'{label} pose reachable', False)
            continue
        margin, bx, by, yaw, q = best
        check(f'{label} pose reachable from a collision-free base', True,
              f'base ({bx:.3f}, {by:.3f}, {math.degrees(yaw):.0f} deg), '
              f'joint margin {margin:.3f} rad')

        # the whole grasp sequence has to be reachable, not just the grasp,
        # and with the *executor's* offsets, not made-up ones
        grasp = target + np.array([0.0, 0.0, rm.GRASP_Z_OFFSET])
        d = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        lift = grasp + np.array([0.0, 0.0, rm.LIFT_HEIGHT])
        seq = {
            'pre-grasp': grasp - rm.APPROACH_BACKOFF * d,
            'grasp': grasp,
            'lift': lift,
            'retract': lift - rm.APPROACH_BACKOFF * d,
        }
        for step, p in seq.items():
            check(f'  {label}: "{step}" has an IK solution',
                  rm.ik(p, (bx, by, yaw), 0.0) is not None,
                  str(np.round(p, 3)))


def test_base_clears_the_table():
    section('5. The approach base pose clears the table')
    world = build_world()
    table = world.tables['table_a']
    # the pose the planner should choose: face table A head on
    for x in (0.55, 0.60, 0.63, 0.65, 0.70):
        fp = rm.footprint_polygon(x, 0.0, 0.0, 0.0)
        clearance = fp.distance(table.polygon)
        hits = world.is_collision([x, 0.0, 0.0])
        flag = 'COLLIDES' if hits else f'clearance {clearance:.3f} m'
        print(f'      base x={x:.2f} facing table A: {flag}')

    # x = 0.65 is the value the old hard-coded mapper used
    old = rm.footprint_polygon(0.65, 0.0, 0.0, rm.SAFETY_MARGIN)
    check('the old hard-coded pose x=0.65 was unsafe',
          old.intersects(table.polygon),
          'front edge + margin reaches '
          f'{0.65 + rm.FOOT_X_MAX + rm.SAFETY_MARGIN:.3f} m, '
          f'table face at {TABLE_A[0] - TABLE_SIZE / 2:.3f} m')

    check('the robot start pose (0,0) is collision free',
          not world.is_collision([0.0, 0.0, 0.0]))


def test_arm_links_clear_the_table_top():
    section('6. Arm links stay above the table top during the grasp')
    world = build_world()
    # Grasp at the height the executor actually commands.
    target = CUBE_START + np.array([0.0, 0.0, rm.GRASP_Z_OFFSET])
    base = None
    for dist in (0.22, 0.25, 0.28):
        b = (target[0] - dist, 0.0, 0.0)
        if world.is_collision([b[0], b[1], b[2]]):
            continue
        if rm.best_ik(target, b)[0] is not None:
            base = b
            break
    if base is None:
        check('found a head-on approach base pose', False)
        return
    q, _ = rm.best_ik(target, base)
    check('head-on approach base pose exists', True,
          f'x={base[0]:.3f}, q={np.round(q, 3)}')

    # Every joint origin has to sit above the table surface.  ``fk_planar``
    # already returns heights above ``base_link`` (the shoulder is at
    # SHOULDER_Z), so only BASE_LINK_Z is added here.
    _, elbow, wrist, tip = rm.fk_planar(q)
    zs = {'elbow': elbow[1], 'wrist': wrist[1], 'tip': tip[1]}
    table_top = world.tables['table_a'].top_z
    check('  FK tip height matches the commanded grasp height',
          abs(rm.BASE_LINK_Z + tip[1] - target[2]) < 1e-6,
          f'{rm.BASE_LINK_Z + tip[1]:.4f} vs {target[2]:.4f}')
    for name, z_local in zs.items():
        z_world = rm.BASE_LINK_Z + z_local
        check(f'  {name} above the table top', z_world >= table_top - 1e-6,
              f'z = {z_world:.4f} vs table {table_top:.3f} '
              f'(clearance {z_world - table_top:+.4f} m)')


def test_swept_footprint():
    section('7. Swept footprint catches the straight-line table collision')
    world = build_world()
    # a straight drive from the origin to the far side of table A must be
    # rejected -- this is the motion the old executor performed
    sweep = rm.swept_footprint((0.0, 0.0), (1.3, 0.0), rm.SAFETY_MARGIN)
    check('straight drive through table A is detected as blocked',
          sweep.intersects(world.tables['table_a'].polygon))

    # the detour the CRG should find (out and around) must be accepted
    detour = [(0.0, 0.0), (0.55, -0.55), (0.63, 0.0)]
    clear = all(not rm.swept_footprint(a, b, rm.SAFETY_MARGIN)
                .intersects(t.polygon)
                for a, b in zip(detour[:-1], detour[1:])
                for t in world.tables.values())
    check('a detour around the table is accepted', clear)


def test_predicate_agreement():
    section('8. Near predicate agrees with the IK solver')
    from predicates import Near
    near = Near()

    class _S:
        pass

    base_ok = np.array([0.63, 0.0, 0.0])
    base_far = np.array([0.20, 0.0, 0.0])
    check('Near is true at a reachable base pose',
          near.holds(_S(), (base_ok, CUBE_START)))
    check('Near is false 0.68 m away',
          not near.holds(_S(), (base_far, CUBE_START)))
    check('Near threshold equals the real reach',
          abs(near.threshold - rm.MAX_REACH_FROM_BASE) < 1e-9,
          f'{near.threshold:.4f} m')


class _FakeAction:
    """Just enough of a GroundAction for ``waypoints_for``."""

    def __init__(self, bindings, name='Move'):
        self.name = name
        self.bindings = bindings


def test_executor_waypoints():
    section('9. Executor waypoints are collision free')
    from main_tamp_solver import waypoints_for, PRE_APPROACH
    world = build_world()

    approach = np.array([0.63, 0.0, 0.0])       # facing table A head on
    start = np.array([0.0, 0.0])
    action = _FakeAction({
        'from_config': np.array([0.0, 0.0, 0.0]),
        'to_config': approach,
        'path': [start, np.array([0.40, -0.40]), approach[:2]],
    })
    retreat, pts, yaw = waypoints_for(action, world)
    print('      waypoints: ' +
          ' -> '.join(f'({p[0]:.2f},{p[1]:.2f})' for p in pts))

    check('no reverse needed when starting in open space', retreat == 0.0)

    expect_pre = approach[:2] - PRE_APPROACH * np.array([1.0, 0.0])
    check('a pre-approach point is inserted before the goal',
          len(pts) >= 2 and np.allclose(pts[-2], expect_pre, atol=1e-9),
          f'({expect_pre[0]:.2f}, {expect_pre[1]:.2f})')

    chain = [start] + list(pts)
    check('every leg is swept-clear',
          all(not world.is_swept_collision(a, b)
              for a, b in zip(chain, chain[1:])))
    check('every turn point clears the turn-in-place disc',
          all(not world.is_collision(p) for p in chain[:-1]))

    check('the approach pose is legal facing the table',
          not world.is_collision(approach))
    check('but the approach pose cannot be turned on in place',
          world.is_collision(approach[:2]),
          'which is exactly why PRE_APPROACH exists')

    # A table-A approach node used as a *through* point on the way to
    # table B: safe to drive past, not safe to pivot on, so it must be
    # pruned rather than executed.
    ring = np.array([0.63, 0.0])
    action2 = _FakeAction({
        'from_config': np.array([0.0, 0.0, 0.0]),
        'to_config': np.array([0.0, 0.63, math.pi / 2]),
        'path': [start, ring, np.array([0.0, 0.63])],
    })
    _, pts2, _ = waypoints_for(action2, world)
    check('an un-pivotable through-node is pruned',
          not any(np.allclose(p, ring, atol=1e-9) for p in pts2),
          ' -> '.join(f'({p[0]:.2f},{p[1]:.2f})' for p in pts2))


def test_leaving_the_approach_pose():
    section('10. Leaving a grasp approach pose requires reversing first')
    from main_tamp_solver import waypoints_for, retreat_for, MAX_RETREAT
    world = build_world()

    # This is the Move issued straight after the Pick: we are parked in
    # front of table A and have to get to table B.
    approach_a = np.array([0.63, 0.0, 0.0])
    goal_b = np.array([0.0, 0.63, math.pi / 2])
    action = _FakeAction({
        'from_config': approach_a,
        'to_config': goal_b,
        'path': [approach_a[:2], np.array([0.0, 0.63])],
    })

    back = retreat_for(action, world)
    check('a reverse distance is required', back > 0.0, f'{back:.2f} m')
    check('and it stays within the cap', back <= MAX_RETREAT + 1e-9)

    after = approach_a[:2] - back * np.array([1.0, 0.0])
    check('the robot can pivot once it has reversed',
          not world.is_collision(after),
          f'({after[0]:.2f}, {after[1]:.2f})')
    check('the reverse itself is clear at the *held* heading',
          not world.is_swept_collision(approach_a[:2], after,
                                       yaw=float(approach_a[2])),
          'heading stays at 0 deg while backing up')

    # ...and the naive check, which infers the heading from the travel
    # direction, would wrongly reject it -- that is the bug this guards.
    check('inferring the heading from travel direction would be wrong',
          world.is_swept_collision(approach_a[:2], after),
          'rear overhang would be swung into the table')

    retreat, pts, _ = waypoints_for(action, world)
    chain = [after] + list(pts)
    check('every leg after the reverse is swept-clear',
          all(not world.is_swept_collision(a, b)
              for a, b in zip(chain, chain[1:])),
          ' -> '.join(f'({p[0]:.2f},{p[1]:.2f})' for p in chain))
    check('waypoints_for reports the same reverse distance',
          abs(retreat - back) < 1e-9, f'{retreat:.2f} m')


def main():
    print('=' * 62)
    print('FFRob geometry self-check')
    print('=' * 62)
    test_constants()
    test_gazebo_world_matches_planner()
    test_fk_ik_roundtrip()
    test_table_centre_is_unreachable()
    test_chosen_cube_positions_are_reachable()
    test_base_clears_the_table()
    test_arm_links_clear_the_table_top()
    test_swept_footprint()
    test_predicate_agreement()
    test_executor_waypoints()
    test_leaving_the_approach_pose()

    print('\n' + '=' * 62)
    if FAILURES:
        print(f'{len(FAILURES)} CHECK(S) FAILED:')
        for f in FAILURES:
            print(f'  - {f}')
        print('=' * 62)
        return 1
    print('All geometry checks passed.')
    print('=' * 62)
    return 0


if __name__ == '__main__':
    sys.exit(main())
