from world import World
from actions import Move, Pick, Place
from state import State
from planner import Planner
from rpg import clear_ground_cache
import numpy as np
import time


def execute_plan(plan, world, planner):
    for action in plan:
        success = False
        if action.name == "Move":
            path = action.bindings.get('path', None)
            act = Move(action.bindings['to_config'], crg=planner.crg, path=path)
            success = act.apply(world)
        elif action.name == "Pick":
            arm_q = action.bindings.get('arm_q', None)
            act = Pick(action.bindings['obj'], arm_q=arm_q)
            success = act.apply(world)
        elif action.name == "Place":
            arm_q = action.bindings.get('arm_q', None)
            act = Place(action.bindings['obj'], action.bindings['pose'],
                        arm_q=arm_q)
            success = act.apply(world)
        if not success:
            return False, action
    return True, None


def check_goal(world):
    all_ok = True
    for name, goal_pos in world.goals.items():
        if name in world.objects:
            dist = np.linalg.norm(world.objects[name]['pos'] - goal_pos)
            ok = dist <= 0.5
            print(f"    {name}: at {np.round(world.objects[name]['pos'], 1)} "
                  f"goal {np.round(goal_pos, 1)} dist={dist:.2f} {'✓' if ok else '✗'}")
            if not ok:
                all_ok = False
        else:
            print(f"    {name}: MISSING {'✗'}")
            all_ok = False
    return all_ok


def print_banner(title):
    print()
    print("=" * 55)
    print(f"  {title}")
    print("=" * 55)


def print_plan(plan):
    if not plan:
        print("  No plan found")
        return
    print(f"  Plan: {len(plan)} steps")
    for i, a in enumerate(plan):
        if a.name == "Move":
            pos = np.round(a.bindings['to_config'], 2)
            print(f"    Step {i+1:02d}: Move to {pos}")
        elif a.name == "Pick":
            print(f"    Step {i+1:02d}: Pick {a.bindings['obj']}")
        elif a.name == "Place":
            obj = a.bindings['obj']
            pos = np.round(a.bindings['pose'], 2)
            print(f"    Step {i+1:02d}: Place {obj} at {pos}")


def build_world(robot_start, goals, tables, objects):
    world = World()
    world.robot_pos = np.array(robot_start)
    world.goals = goals
    for tname, (x, y, w, h) in tables.items():
        world.add_table(tname, x, y, w, h)
    for obj_data in objects:
        world.add_object(*obj_data)
    return world


def run_scenario(name, tables, objects, robot_start, goals, num_samples=80):
    clear_ground_cache()
    print_banner(f"Scenario: {name}")
    world = build_world(robot_start, goals, tables, objects)

    print(f"  Tables: {list(world.tables.keys())}")
    print(f"  Objects: {list(world.objects.keys())}")
    print(f"  Robot: {world.robot_pos}")
    print(f"  Goals: {world.goals}")
    print()

    for obj_name, goal_pos in goals.items():
        for other_name, other_obj in world.objects.items():
            if other_name == obj_name:
                continue
            dist = np.linalg.norm(other_obj['pos'] - goal_pos)
            if dist < 1.5:
                print(f"  ⚠ {other_name} at {np.round(other_obj['pos'], 1)} "
                      f"is near {obj_name}'s goal at {np.round(goal_pos, 1)} "
                      f"(dist={dist:.2f})")
        for other_name, other_obj in world.objects.items():
            if other_name == obj_name:
                continue
            dist = np.linalg.norm(other_obj['pos'] - goal_pos)
            if dist < 0.8:
                print(f"  ⛔ {other_name} BLOCKS {obj_name}'s goal position!")

    print()

    planner = Planner(world, num_samples=num_samples)
    start_state = State.from_world(world.robot_pos, world.holding, world.objects)

    t0 = time.time()
    plan = planner.solve(start_state)
    elapsed = time.time() - t0

    if plan:
        print_plan(plan)
        print(f"  Time: {elapsed:.2f}s")
        print()

        world2 = build_world(robot_start, goals, tables, objects)
        ok, failed_action = execute_plan(plan, world2, planner)
        if ok:
            print("  Execution: ✓ ALL STEPS SUCCEEDED")
            all_at_goal = check_goal(world2)
            if all_at_goal:
                print("  🎯 ALL GOALS ACHIEVED!")
            else:
                print("  ❌ Some goals NOT achieved")
        else:
            print(f"  ❌ Execution FAILED at: {failed_action}")
    else:
        print(f"  No plan found ({elapsed:.2f}s)")

    return plan is not None


if __name__ == "__main__":
    np.random.seed(42)

    # Table layout: Table A top-left (pickup), Table B right (drop).
    TABLES = {
        "Table A": (3.0, 5.0, 2.0, 4.0),
        "Table B": (8.0, 5.0, 2.0, 4.0),
    }

    # =========================================================
    # SCENARIO 1: Baseline — no blocking, pick from A, drop on B
    # =========================================================
    run_scenario(
        "1 — Baseline (no blocking)",
        tables=TABLES,
        objects=[
            ("red",   3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 3, 5, 0.8, 0.8, (80, 255, 80), "Table A"),
            ("blue",  3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        robot_start=(2.0, 8.0),
        goals={
            "red":   np.array([8.0, 4.0]),
            "green": np.array([8.0, 5.0]),
            "blue":  np.array([8.0, 6.0]),
        },
        num_samples=60,
    )

    # =========================================================
    # SCENARIO 2: Goal blocking — green sits on red's goal on Table B
    # =========================================================
    run_scenario(
        "2 — Goal blocking: Green sits on Red's goal on Table B",
        tables=TABLES,
        objects=[
            ("red",   3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 8, 4, 0.8, 0.8, (80, 255, 80), "Table B"),
            ("blue",  3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        robot_start=(2.0, 8.0),
        goals={
            "red":   np.array([8.0, 4.0]),
            "green": np.array([8.0, 6.0]),
            "blue":  np.array([8.0, 5.0]),
        },
        num_samples=100,
    )

    # =========================================================
    # SCENARIO 3: Path blocking — an object blocks the corridor
    # =========================================================
    run_scenario(
        "3 — Path blocking: Green blocks the central corridor",
        tables=TABLES,
        objects=[
            ("red",   3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 5, 5, 0.8, 0.8, (80, 255, 80), None),
            ("blue",  3, 6, 0.8, 0.8, (80, 80, 255), "Table A"),
        ],
        robot_start=(2.0, 8.0),
        goals={
            "red":   np.array([8.0, 4.0]),
            "green": np.array([8.0, 6.0]),
            "blue":  np.array([8.0, 5.0]),
        },
        num_samples=100,
    )

    # =========================================================
    # SCENARIO 4: Double blocking on Table B
    # =========================================================
    run_scenario(
        "4 — Double blocking: two objects occupy Table B goals",
        tables=TABLES,
        objects=[
            ("red",   3, 4, 0.8, 0.8, (255, 80, 80), "Table A"),
            ("green", 8, 4, 0.8, 0.8, (80, 255, 80), "Table B"),
            ("blue",  8, 6, 0.8, 0.8, (80, 80, 255), "Table B"),
        ],
        robot_start=(2.0, 8.0),
        goals={
            "red":   np.array([8.0, 4.0]),
            "green": np.array([8.0, 5.0]),
            "blue":  np.array([8.0, 6.0]),
        },
        num_samples=120,
    )

    print()
    print("=" * 55)
    print("  All scenarios completed!")
    print("=" * 55)