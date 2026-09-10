"""Numeric validation of the scenario definitions.

Run this *before* trusting any scenario:

    python3 -m scenarios.validate

It answers, per scenario, the five questions that decide whether a
problem instance is solvable at all -- independently of the planner, so a
failure here is a scenario bug and not a planner bug:

  1. Is the robot's start pose collision free?
  2. Is every object and every goal *physically supported* -- on the
     table it claims to be on, or on the floor if it claims neither?
     The collision model is 2-D, so a cube hovering off the edge of a
     table plans and "executes" perfectly while being impossible.
  3. Can every object be grasped from at least one collision-free base
     pose?  (``sampling.sample_approach_configs``, i.e. the paper's
     S-PICK-PLACE sampler, is the oracle -- the same one the planner
     uses, so a "yes" here is exactly the planner's "yes".)
  4. Can every goal pose (and every buffer pose) be *placed* into from at
     least one collision-free base pose?
  5. Are distinct placements far enough apart that ``PositionFree``
     (``atol = 0.12`` m) does not spuriously consider them the same
     spot -- and are the placements that are *meant* to conflict
     actually within that tolerance?

It also prints a reach envelope probe (section 0) that answers the one
geometric question the S2 design depends on: at what heights can the
4-DOF arm actually grasp something?
"""

import numpy as np
from shapely.geometry import Point

import robot_model as rm
from crg import CRG
from sampling import sample_approach_configs, APPROACH_DISTS, GRASP_PITCHES
from scenarios.definitions import SCENARIOS, OBSTACLE_Z, CUBE_SIZE

_OK, _BAD = 0, 0


def _check(label, ok, detail=''):
    global _OK, _BAD
    mark = 'ok  ' if ok else 'FAIL'
    if ok:
        _OK += 1
    else:
        _BAD += 1
    print(f'  [{mark}] {label}' + (f'   ({detail})' if detail else ''))
    return ok


def _section(title):
    print(f'\n{title}\n' + '-' * len(title))


# ----------------------------------------------------------------------
# 0. Reach envelope: which grasp heights are actually feasible?
# ----------------------------------------------------------------------

def probe_reach_envelope():
    """Sweep target height x radial distance through the analytic IK.

    The shoulder sits at z = ``BASE_LINK_Z + SHOULDER_Z`` = 0.1775 m and
    the arm is 0.380 m long, so *geometrically* a floor-standing object
    is inside the sphere.  Whether it is inside the **joint limits** is a
    different question, and it is the one that decides whether S2's
    corridor blocker can be a floor cube or has to be a pillar tall
    enough to grasp near table height.

    The answer, re-derived numerically every run, is that a floor cube is
    fine: joint2 is the binding limit and at the 0.22 m ring with
    ``pitch_down = 0.30`` it comes out at 1.437 rad against a 1.571 rad
    bound.  The flat ``pitch_down = 0`` grasps the planner prefers at
    table height are the ones that fail down there.
    """
    _section('0. Reach envelope (analytic IK + joint limits)')
    shoulder_z = rm.BASE_LINK_Z + rm.SHOULDER_Z
    print(f'      shoulder at z = {shoulder_z:.4f} m, '
          f'max reach {rm.MAX_REACH:.3f} m from the shoulder '
          f'({rm.MAX_REACH_FROM_BASE:.3f} m from base_link)')
    print(f'      pitch sweep = the planner\'s GRASP_PITCHES plus '
          f'steeper ones\n')

    base = np.array([0.0, 0.0, 0.0])
    heights = [0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.20, 0.22, 0.25, 0.28]
    pitches = (0.0, 0.15, 0.30, 0.5, 0.8, 1.1, 1.4)

    print('      z [m] |' + ''.join(f'{d:>7.2f}' for d in APPROACH_DISTS)
          + '   <- distance from base_link')
    print('      ------+' + '-------' * len(APPROACH_DISTS))
    reachable_heights = []
    for z in heights:
        cells, any_ok = [], False
        for dist in APPROACH_DISTS:
            target = np.array([dist, 0.0, z])
            hit = None
            for pitch in pitches:
                if rm.ik(target, base, pitch) is not None:
                    hit = pitch
                    break
            cells.append(f'{hit:>7.2f}' if hit is not None else '      -')
            any_ok |= hit is not None
        if any_ok:
            reachable_heights.append(z)
        print(f'      {z:5.2f} |' + ''.join(cells))
    print('\n      (a number is the smallest pitch that solves; '
          '"-" means no IK solution)')

    lo, hi = (min(reachable_heights), max(reachable_heights)) \
        if reachable_heights else (None, None)
    _check('table-height grasps (z = 0.22 m) are feasible',
           0.22 in reachable_heights)

    # The pitches the *planner* will actually try, not the wider sweep
    # above -- a height that only solves at pitch 1.4 is useless to us.
    floor_ok = any(rm.ik(np.array([d, 0.0, OBSTACLE_Z]), base, p) is not None
                   for d in APPROACH_DISTS for p in GRASP_PITCHES)
    _check(f'floor grasps (z = {OBSTACLE_Z:.2f} m) solve within '
           f'sampling.GRASP_PITCHES', floor_ok,
           "S2's blocker may be a floor cube" if floor_ok
           else 'S2 must use a pillar grasped near table height')
    if lo is not None:
        print(f'      usable grasp band on the {APPROACH_DISTS} rings: '
              f'{lo:.2f} .. {hi:.2f} m')
    return reachable_heights


# ----------------------------------------------------------------------
# 1-4. Per-scenario checks
# ----------------------------------------------------------------------

def validate_scenario(key, num_samples=None):
    sc = SCENARIOS[key]
    world = sc.build()
    _section(f'{key} - {sc.title}')

    crg = CRG(world, num_samples or sc.num_samples)

    # --- 1. start pose ------------------------------------------------
    start = np.asarray(world.robot_pos).flatten()
    _check('robot start pose is collision free',
           not world.is_collision(start),
           f'({start[0]:.2f}, {start[1]:.2f}, {np.degrees(start[2]):.0f} deg)')
    _check('robot can also turn in place at the start',
           not world.is_collision(start[:2]))

    # --- 2. every placement is physically supported -------------------
    # This exists because the first draft of definitions.py got the sign
    # of the edge inset wrong and left three cubes hovering 0.08 m off
    # the side of their tables.  Nothing downstream notices: the
    # footprint model is 2-D, so an off-table cube plans and "executes"
    # perfectly while being physically impossible.
    for name, obj in world.objects.items():
        p = np.asarray(obj['pos']).flatten()[:2]
        z = obj.get('z', 0.22)
        on = obj.get('on_table')
        if on is None:
            inside = [t for t, tab in world.tables.items()
                      if tab.polygon.contains(Point(p[0], p[1]))]
            _check(f'{name} rests on the floor, clear of every table',
                   not inside and z < 0.10,
                   f'z={z:.2f}' + (f', over {inside}' if inside else ''))
        else:
            tab = world.tables[on]
            _check(f'{name} is inside the footprint of {on}',
                   tab.polygon.contains(Point(p[0], p[1])),
                   f'({p[0]:.2f}, {p[1]:.2f}) vs '
                   f'x[{tab.pos[0] - tab.w / 2:.2f}, {tab.pos[0] + tab.w / 2:.2f}] '
                   f'y[{tab.pos[1] - tab.h / 2:.2f}, {tab.pos[1] + tab.h / 2:.2f}]')
            _check(f'{name} sits at {on}\'s top height',
                   abs(z - (tab.top_z + CUBE_SIZE / 2)) < 1e-6,
                   f'z={z:.2f}, table top {tab.top_z:.2f}')

    for name, goal in world.goals.items():
        g = np.asarray(goal).flatten()
        gz = float(g[2]) if len(g) > 2 else 0.22
        inside = [t for t, tab in world.tables.items()
                  if tab.polygon.contains(Point(g[0], g[1]))]
        supported = bool(inside) if gz >= 0.10 else not inside
        _check(f'{name} goal is supported',
               supported,
               f'z={gz:.2f}, ' + (f'over {inside}' if inside
                                  else 'over the floor'))

    # --- 3. every object is graspable ---------------------------------
    for name, obj in world.objects.items():
        pose = np.asarray(obj['pos']).flatten()
        z = obj.get('z', 0.22)
        approaches = sample_approach_configs(
            crg, world, pose, exclude=(name,),
            object_poses={n: np.asarray(o['pos']).flatten()
                          for n, o in world.objects.items()},
            target_z=z)
        _check(f'{name} is graspable at ({pose[0]:.2f}, {pose[1]:.2f}, '
               f'z={z:.2f})',
               len(approaches) > 0, f'{len(approaches)} base poses')

    # --- 4. every goal (and buffer) is placeable ----------------------
    targets = dict(world.goals)
    for i, p in enumerate(getattr(world, 'placement_regions', ())):
        targets[f'<buffer {i}>'] = p
    for name, goal in targets.items():
        goal = np.asarray(goal).flatten()
        z = float(goal[2]) if len(goal) > 2 else 0.22
        # Placing ignores whatever currently sits on the target pose --
        # by the time we place, it has been moved away.  This mirrors the
        # `exclude` logic in rpg.ground_actions.
        exclude = tuple(o for o, d in world.objects.items()
                        if np.linalg.norm(
                            np.asarray(d['pos']).flatten()[:2] - goal[:2]) < 0.25)
        approaches = sample_approach_configs(
            crg, world, goal, exclude=exclude,
            object_poses={n: np.asarray(o['pos']).flatten()
                          for n, o in world.objects.items()
                          if n not in exclude},
            target_z=z)
        _check(f'{name} goal is placeable at ({goal[0]:.2f}, {goal[1]:.2f}, '
               f'z={z:.2f})',
               len(approaches) > 0, f'{len(approaches)} base poses')

    # --- 5. PositionFree separation -----------------------------------
    spots = {}
    for n, o in world.objects.items():
        spots[f'{n}@start'] = np.asarray(o['pos']).flatten()[:2]
    for n, g in world.goals.items():
        spots[f'{n}@goal'] = np.asarray(g).flatten()[:2]
    for i, p in enumerate(getattr(world, 'placement_regions', ())):
        spots[f'buffer{i}'] = np.asarray(p).flatten()[:2]

    names = sorted(spots)
    conflicts = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = float(np.linalg.norm(spots[a] - spots[b]))
            if d < 0.12:
                conflicts.append((a, b, d))
    if conflicts:
        print('      poses within PositionFree tolerance (0.12 m):')
        for a, b, d in conflicts:
            print(f'        {a} <-> {b}: {d:.3f} m')
    intended = _intended_conflicts(key)
    got = {frozenset((a.split('@')[0], b.split('@')[0]))
           for a, b, _ in conflicts if a.split('@')[0] != b.split('@')[0]}
    _check('exactly the intended blocking pairs are within tolerance',
           got == intended,
           f'expected {sorted(map(sorted, intended))}, '
           f'got {sorted(map(sorted, got))}')

    return world, crg


def _intended_conflicts(key):
    """Which object pairs are *supposed* to block each other."""
    return {
        # S1: nothing blocks anything.
        'S1': set(),
        # S2: the obstacle blocks the corridor, not a goal pose.
        'S2': set(),
        # S3: blue starts on red's goal.
        'S3': {frozenset(('red_cube', 'blue_cube'))},
        # S4: a 3-cycle -- every goal starts occupied by the next object.
        'S4': {frozenset(('red_cube', 'blue_cube')),
               frozenset(('blue_cube', 'green_cube')),
               frozenset(('green_cube', 'red_cube'))},
    }[key]


# ----------------------------------------------------------------------
# 5. S2-specific: is the doorway really blocked, and really open after?
# ----------------------------------------------------------------------

def validate_s2_corridor(world, crg):
    from state import State
    _section('S2 - corridor blocking behaves as designed')

    obstacle = np.asarray(world.objects['obstacle']['pos']).flatten()[:2]
    park = np.asarray(world.goals['obstacle']).flatten()[:2]
    east = np.array([0.60, 0.0])
    west = np.array([-0.60, 0.0])

    blocked = State.from_world(world.robot_pos, None,
                               {n: np.asarray(o['pos']).flatten()
                                for n, o in world.objects.items()})
    # Same world, but with the obstacle already parked out of the way.
    poses = {n: np.asarray(o['pos']).flatten()
             for n, o in world.objects.items()}
    poses['obstacle'] = park
    cleared = State.from_world(world.robot_pos, None, poses)

    _check('with the obstacle in place, no path crosses the doorway',
           crg.find_path(east, west, blocked) is None,
           f'obstacle at ({obstacle[0]:.2f}, {obstacle[1]:.2f})')
    path = crg.find_path(east, west, cleared)
    _check('once it is parked, a path exists',
           path is not None,
           f'{len(path)} waypoints' if path else 'still blocked!')

    # And the geometry that makes it so, stated numerically.  Every
    # number is read out of the world rather than retyped, so a change to
    # the wall spacing or the blocker size cannot silently invalidate the
    # claim printed here.
    #
    # Note the two half-widths.  ``utils.path_clear_state`` -- the check
    # the *planner* runs -- inflates every movable object to a 0.10 m box
    # regardless of its declared size, while ``utils.is_path_clear`` --
    # the check the *executor* runs -- uses the true polygon.  The
    # blocking verdict has to hold under both, so both are printed.
    half = rm.FOOT_Y_MAX + rm.SAFETY_MARGIN
    wall = world.tables['wall_n']
    door_half = float(wall.pos[1] - wall.h / 2)         # inner face, 0.350
    true_half = float(world.objects['obstacle']['size'][1]) / 2
    planner_half = 0.05                                 # path_clear_state
    gap_true = door_half - true_half
    gap_planner = door_half - planner_half
    print(f'      base half-width incl. margin : {half:.3f} m '
          f'(needs {2 * half:.3f} m of clear width)')
    print(f'      doorway half-width           : {door_half:.3f} m '
          f'({2 * door_half:.3f} m clear -> passable)')
    print(f'      gap beside the obstacle      : {gap_planner:.3f} m '
          f'as the planner models it (0.10 m box), '
          f'{gap_true:.3f} m true')
    _check('the doorway is wide enough when empty', 2 * door_half > 2 * half,
           f'{2 * door_half:.3f} > {2 * half:.3f} m')
    _check('but each side gap is too narrow when occupied, for the planner',
           gap_planner < 2 * half, f'{gap_planner:.3f} < {2 * half:.3f} m')
    _check('...and for the executor, using the true footprint',
           gap_true < 2 * half, f'{gap_true:.3f} < {2 * half:.3f} m')
    _check('the empty doorway also admits a yaw-less roadmap node',
           2 * door_half > 2 * (rm.BASE_RADIUS + rm.SAFETY_MARGIN),
           f'{2 * door_half:.3f} > '
           f'{2 * (rm.BASE_RADIUS + rm.SAFETY_MARGIN):.3f} m')


def main():
    print('=' * 66)
    print('Scenario validation')
    print('=' * 66)
    probe_reach_envelope()

    worlds = {}
    for key in ('S1', 'S2', 'S3', 'S4'):
        worlds[key] = validate_scenario(key)
    validate_s2_corridor(*worlds['S2'])

    print('\n' + '=' * 66)
    print(f'{_OK} passed, {_BAD} failed')
    print('=' * 66)
    return 1 if _BAD else 0


if __name__ == '__main__':
    raise SystemExit(main())
