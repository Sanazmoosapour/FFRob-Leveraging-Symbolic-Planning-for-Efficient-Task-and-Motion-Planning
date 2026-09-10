"""Scenario definitions S1-S4 for the FFRob evaluation.

Design constraints inherited from the implementation
----------------------------------------------------
These are not stylistic choices; violating any of them makes a scenario
silently unsolvable, so they are documented where a reader of the thesis
will look for them.

1. **Reach.** The OpenManipulator-X reaches ~0.300 m in front of
   ``base_link`` in theory and ~0.29 m usefully at table height, while
   the base front edge plus the safety margin already consumes 0.119 m.
   The gripper therefore clears a table face by only ~0.17 m, so every
   object and every goal is placed **0.08 m in from a reachable table
   edge**, never at a table centre.  (``test_geometry.py`` §3 asserts
   that a centred cube on a 0.40 m table is unreachable from *any*
   collision-free base pose.)

2. **Placement separation.** ``predicates.PositionFree`` treats two poses
   within ``atol=0.12`` m as the same spot.  Distinct placements are kept
   at least 0.20 m apart so a legal placement is never rejected as
   occupied.

3. **Corridor width.** The base half-width plus margin is 0.183 m, so a
   gap must exceed 0.366 m to be drivable and 0.576 m to be turnable in
   (``robot_model.BASE_RADIUS`` + margin = 0.288 m).

4. **Every movable object needs a goal.**  ``rpg.ground_actions`` only
   samples PLACE approaches for objects appearing in ``world.goals``, and
   the only placement target it ever emits is that object's goal.  An
   object without a goal can be picked but never put down, and
   ``Planner._is_goal`` requires an empty hand — so such an object makes
   the problem unsolvable.  S2's obstacle therefore has an explicit
   "park here" goal rather than being goal-free.

5. **Temporary relocation needs the placement-region extension.**  Point 4
   also means an object can never be put anywhere except its goal, so a
   cyclic dependency (S4) is inexpressible in the stock grounder.  S4
   sets ``world.placement_regions``, an opt-in list of extra placement
   poses that ``rpg.ground_actions`` grounds additional PLACE actions
   over.  Worlds that do not set the attribute are grounded exactly as
   before — see ``EVALUATION.md`` for the patch and its justification.
"""

import numpy as np

from world import World

# Geometry shared with the Gazebo scene (worlds/tamp_world.world).
TABLE_SIZE = 0.40
TABLE_TOP = 0.20
CUBE_SIZE = 0.04
CUBE_Z = TABLE_TOP + CUBE_SIZE / 2          # 0.22 m, cube centre height

#: How far in from a table's near face objects and goals are placed.
EDGE_INSET = 0.08

#: Distance from a table's centre to that pose, along one axis.
#: ``main_tamp_solver`` uses exactly this: table A is at x = 1.00 and the
#: working cube is at x = 0.88.
NEAR_EDGE = TABLE_SIZE / 2 - EDGE_INSET     # 0.12 m

#: The obstacle in S2 is the *same* 0.04 m cube as everywhere else,
#: resting on the floor (centre 0.02 m up).  Two reasons, both hard
#: constraints rather than preferences:
#:
#: * The OpenManipulator-X gripper opens to roughly 0.06 m
#:   (``robot_model.GRIPPER_OPEN`` with finger origins at y = +/-0.021),
#:   so a wider blocker could be driven around but never picked up.
#: * The doorway therefore has to do the blocking, not the object -- see
#:   ``build_scenario_S2`` for the arithmetic.
#:
#: A floor grasp *is* kinematically available: at the 0.22 m approach
#: ring with ``pitch_down = 0.30`` (both in ``sampling.GRASP_PITCHES``
#: and ``sampling.APPROACH_DISTS``) the analytic IK returns
#: q2 = 1.437 rad against a 1.571 rad limit.  ``scenarios.validate``
#: section 0 re-derives this numerically.
OBSTACLE_SIZE = CUBE_SIZE
OBSTACLE_Z = OBSTACLE_SIZE / 2              # 0.02 m, resting on the floor


def near_edge(cx, cy, toward=(0.0, 0.0), z=CUBE_Z):
    """A pose ``EDGE_INSET`` inside the table face nearest ``toward``.

    The signs are computed rather than written out, because writing them
    out by hand is how the first draft of this file put three cubes
    0.08 m *outside* their tables.  Per axis: step ``NEAR_EDGE`` from the
    centre in the direction of ``toward``, or stay centred when the table
    is already aligned with it on that axis.
    """
    def axis(c, t):
        if abs(c - t) < 1e-9:
            return float(c)
        return float(c - NEAR_EDGE) if c > t else float(c + NEAR_EDGE)

    return np.array([axis(cx, toward[0]), axis(cy, toward[1]), float(z)])


class Scenario:
    """A named evaluation problem plus the prose the report needs."""

    def __init__(self, key, title, build, num_samples, difficulty,
                 why_harder, expected_steps, executable):
        self.key = key
        self.title = title
        self.build = build
        self.num_samples = num_samples
        self.difficulty = difficulty
        self.why_harder = why_harder
        self.expected_steps = expected_steps
        self.executable = executable

    def __repr__(self):
        return f'Scenario({self.key}: {self.title})'


# ======================================================================
# S1 - Baseline
# ======================================================================

def build_scenario_S1():
    """One cube, table A -> table B, nothing in the way.

    This is *literally* the working Gazebo demo: it delegates to
    ``main_tamp_solver.build_world`` rather than re-declaring the
    coordinates, so S1 can never drift away from the configuration that
    is known to execute successfully on the robot.

        tables  : A (1.00, 0.00), B (0.00, 1.00), 0.40 m squares, top 0.20 m
        red_cube: (0.88, 0.00, 0.22)  ->  (0.00, 0.88, 0.22)
        robot   : (0.00, 0.00, 0 deg)
    """
    from main_tamp_solver import build_world
    return build_world()


# ======================================================================
# S2 - Path blocking
# ======================================================================

def build_scenario_S2():
    """A movable obstacle sits in the only doorway between the tables.

    Two static walls split the workspace in half, leaving a 0.70 m
    doorway on the x axis.  A single 0.04 m cube parked in the middle of
    it is enough to close the door, and the arithmetic is worth spelling
    out because it is the whole scenario:

        doorway                       0.70 m   (walls' faces at y = +/-0.35)
        swept base corridor           0.366 m  (2 x [0.133 half-width
                                                + 0.05 safety margin])
        free gap beside the obstacle  0.30 m   (``path_clear_state``
                                                inflates every movable
                                                object to a 0.10 m box)
                                      0.33 m   (true 0.04 m footprint, the
                                                figure the executor uses)

    Both are below 0.366, so ``utils.path_clear_state`` rejects *every*
    straight leg through the doorway while the cube is there -- shifting
    the leg sideways to clear the cube pushes the swept rectangle into a
    wall.  With the cube gone the corridor is centred and has 0.167 m of
    slack on each side, and 0.70 m also exceeds the 0.576 m a yaw-less
    roadmap node needs (``BASE_RADIUS`` 0.238 + 0.05, doubled), so the CRG
    can put a node in the doorway and route through it.

    The walls run out to the world bounds and ``is_path_clear`` keeps
    base poses 0.05 m inside those bounds, so there is no way around.

    This is the mechanism FFRob's conditional reachability graph exists
    for: the roadmap edge through the doorway is *conditionally* valid,
    its validity condition is "the obstacle is not at its current pose",
    and the relaxed planning graph discovers the Pick that discharges it
    (TEST-REACHABLE, section 8.4).  Note that both sides remain in the
    same *static* component -- the walls do not separate them -- so
    ``rpg.ground_actions`` still grounds Moves across the doorway and the
    infeasibility is discovered geometrically, not pruned symbolically.

    Two honest caveats for the write-up:

    * The obstacle has to be *given* a goal (point 4 of the module
      docstring), so it would have to be moved even if it were not in the
      way.  What the scenario really tests is the forced **ordering**:
      the obstacle must be parked *before* the cube can be delivered,
      because there is no way west while it sits in the doorway.  That
      ordering is invisible to a symbolic task layer and to a greedy
      policy -- from the start pose the cube is the nearer object
      (0.43 m vs 0.60 m), so nearest-first commits to it and then finds
      itself holding a cube it cannot deliver.
    * The park pose is on the *east* side, so parking cannot itself
      require crossing the doorway.

        tables   : A (1.15, 0.00), B (-1.15, 0.00)
        walls    : (0.00, +0.975) and (0.00, -0.975), 0.24 x 1.25 m
        red_cube : ( 1.03, 0.00, 0.22)  ->  (-1.03, 0.00, 0.22)
        obstacle : ( 0.00, 0.00, 0.02)  ->  ( 0.75, 0.95, 0.02)
        robot    : ( 0.60, 0.00, 0 deg)
    """
    world = World(width=4.0, height=4.0, bounds=(-1.70, 1.70, -1.60, 1.60))

    world.add_table('table_a', x=1.15, y=0.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_b', x=-1.15, y=0.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    # Walls are modelled as tables: static, footprint-blocking, and the
    # CRG already knows how to test the oriented footprint against them.
    world.add_table('wall_n', x=0.0, y=0.975, w=0.24, h=1.25, height=0.60)
    world.add_table('wall_s', x=0.0, y=-0.975, w=0.24, h=1.25, height=0.60)

    # Approached from the doorway, i.e. from the origin side of each table.
    src = near_edge(1.15, 0.0)                  # (1.03, 0.00, 0.22)
    dst = near_edge(-1.15, 0.0)                 # (-1.03, 0.00, 0.22)
    world.add_object('red_cube', x=src[0], y=src[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(255, 0, 0),
                     on_table='table_a', z=CUBE_Z)

    obstacle = np.array([0.0, 0.0, OBSTACLE_Z])
    # Parked well clear of the doorway, both tables and both walls, and
    # 1.2 m from every other placement so ``PositionFree`` is unambiguous.
    park = np.array([0.75, 0.95, OBSTACLE_Z])
    world.add_object('obstacle', x=obstacle[0], y=obstacle[1],
                     w=OBSTACLE_SIZE, h=OBSTACLE_SIZE, color=(120, 120, 120),
                     on_table=None, z=OBSTACLE_Z)

    world.goals = {'red_cube': dst, 'obstacle': park}
    world.robot_pos = np.array([0.60, 0.0, 0.0])
    return world


# ======================================================================
# S3 - Goal blocking
# ======================================================================

def build_scenario_S3():
    """A second cube occupies the first cube's goal pose.

    ``red_cube`` cannot be placed until ``blue_cube`` has vacated
    (0.00, 0.88): PLACE carries a ``PositionFree`` precondition, so the
    ordering is forced by the symbolic model rather than by geometry.
    A third table gives ``blue_cube`` somewhere legal to go.

    Unlike S2, nothing here blocks the *base*; the dependency is purely
    symbolic, which is what separates a TAMP problem from a pure motion
    planning problem.  A greedy nearest-first policy fails on this
    scenario whenever the red cube happens to be the nearer of the two.

        tables    : A (1.00, 0.00), B (0.00, 1.00), C (1.00, 1.00)
        red_cube  : (0.88, 0.00, 0.22)  ->  (0.00, 0.88, 0.22)
        blue_cube : (0.00, 0.88, 0.22)  ->  (0.88, 0.88, 0.22)
        robot     : (0.00, 0.00, 0 deg)
    """
    world = World(width=4.0, height=4.0, bounds=(-1.00, 1.60, -1.00, 1.60))

    world.add_table('table_a', x=1.0, y=0.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_b', x=0.0, y=1.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_c', x=1.0, y=1.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)

    p_a = near_edge(1.0, 0.0)                   # (0.88, 0.00, 0.22)
    p_b = near_edge(0.0, 1.0)                   # (0.00, 0.88, 0.22)
    p_c = near_edge(1.0, 1.0)                   # (0.88, 0.88, 0.22)

    world.add_object('red_cube', x=p_a[0], y=p_a[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(255, 0, 0),
                     on_table='table_a', z=CUBE_Z)
    world.add_object('blue_cube', x=p_b[0], y=p_b[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(0, 0, 255),
                     on_table='table_b', z=CUBE_Z)

    world.goals = {'red_cube': p_b.copy(), 'blue_cube': p_c.copy()}
    world.robot_pos = np.array([0.0, 0.0, 0.0])
    return world


# ======================================================================
# S4 - Multi / double blocking (cyclic)
# ======================================================================

def build_scenario_S4():
    """Three cubes in a goal cycle: every goal starts occupied.

    ``red -> blue's pose``, ``blue -> green's pose``, ``green -> red's
    pose``.  No object can be placed first, so the cycle can only be
    broken by relocating one cube to a pose that is nobody's goal --
    the "temporary relocation" that distinguishes this from S3's forced
    ordering.  Table D exists solely as that buffer.

    This scenario needs ``world.placement_regions`` (see the module
    docstring, point 5); with the stock grounder it is provably
    unsolvable, and the evaluation reports it as such if the extension is
    absent.

        tables    : A (1.00, 0.00), B (0.00, 1.00), C (1.00, 1.00),
                    D (0.00, -1.00)  [buffer]
        red_cube  : (0.88,  0.00) -> (0.00,  0.88)
        blue_cube : (0.00,  0.88) -> (0.88,  0.88)
        green_cube: (0.88,  0.88) -> (0.88,  0.00)
        buffer    : (0.00, -0.88)
        robot     : (0.00,  0.00, 0 deg)
    """
    world = World(width=4.0, height=4.0, bounds=(-1.00, 1.60, -1.40, 1.60))

    world.add_table('table_a', x=1.0, y=0.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_b', x=0.0, y=1.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_c', x=1.0, y=1.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)
    world.add_table('table_d', x=0.0, y=-1.0,
                    w=TABLE_SIZE, h=TABLE_SIZE, height=TABLE_TOP)

    p_a = near_edge(1.0, 0.0)                   # (0.88,  0.00, 0.22)
    p_b = near_edge(0.0, 1.0)                   # (0.00,  0.88, 0.22)
    p_c = near_edge(1.0, 1.0)                   # (0.88,  0.88, 0.22)
    p_d = near_edge(0.0, -1.0)                  # (0.00, -0.88, 0.22)

    world.add_object('red_cube', x=p_a[0], y=p_a[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(255, 0, 0),
                     on_table='table_a', z=CUBE_Z)
    world.add_object('blue_cube', x=p_b[0], y=p_b[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(0, 0, 255),
                     on_table='table_b', z=CUBE_Z)
    world.add_object('green_cube', x=p_c[0], y=p_c[1],
                     w=CUBE_SIZE, h=CUBE_SIZE, color=(0, 180, 0),
                     on_table='table_c', z=CUBE_Z)

    world.goals = {
        'red_cube': p_b.copy(),
        'blue_cube': p_c.copy(),
        'green_cube': p_a.copy(),
    }
    #: Opt-in extra placement poses (see module docstring point 5).
    world.placement_regions = [p_d.copy()]
    world.robot_pos = np.array([0.0, 0.0, 0.0])
    return world


# ======================================================================
# Registry
# ======================================================================

SCENARIOS = {
    'S1': Scenario(
        key='S1', title='Baseline', build=build_scenario_S1,
        num_samples=80, difficulty=1,
        why_harder='Reference point: a single Pick-and-Place with a free '
                   'corridor. Tests only that the CRG finds any path and '
                   'that the grasp/place poses are kinematically feasible.',
        expected_steps=4, executable=True),
    'S2': Scenario(
        key='S2', title='Path blocking', build=build_scenario_S2,
        num_samples=120, difficulty=2,
        why_harder='Harder than S1 because the roadmap is *disconnected* '
                   'until an object moves. The planner must discover that a '
                   'Pick unblocks a Move, which requires the conditional '
                   'reachability test; a planner that treats motion '
                   'feasibility as static cannot solve it at all.',
        expected_steps=8, executable=True),
    'S3': Scenario(
        key='S3', title='Goal blocking', build=build_scenario_S3,
        num_samples=120, difficulty=3,
        why_harder='Harder than S2 because the dependency is symbolic '
                   'rather than geometric: both objects are always '
                   'reachable, but one PLACE is inapplicable until the '
                   'other object has been moved. This punishes greedy '
                   'object ordering, which S2 does not.',
        expected_steps=8, executable=True),
    'S4': Scenario(
        key='S4', title='Cyclic double blocking', build=build_scenario_S4,
        num_samples=200, difficulty=4,
        why_harder='Harder than S3 because the blocking relation is a '
                   'cycle, so *no* object can be moved to its goal first. '
                   'Solving it requires a placement that is not any '
                   "object's goal, i.e. genuine sub-goal serialisation "
                   'with a temporary relocation.',
        expected_steps=16, executable=False),
}


def describe(key):
    """One-line human summary of a scenario's problem instance."""
    sc = SCENARIOS[key]
    world = sc.build()
    objs = ', '.join(f'{n} {tuple(np.round(o["pos"], 2))}'
                     for n, o in world.objects.items())
    goals = ', '.join(f'{n} -> {tuple(np.round(np.asarray(g).flatten()[:2], 2))}'
                      for n, g in world.goals.items())
    return (f'{sc.key} ({sc.title}): {len(world.tables)} tables, '
            f'{len(world.objects)} objects [{objs}]; goals [{goals}]')
