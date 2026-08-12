from world import World
from visualizer import Visualizer
from actions import Move, Pick, Place
from planner import Planner
from state import State
import time
import numpy as np

def main():
    world = World()
    vis = Visualizer(world)

    world.add_table("Table A", 3, 5, 2.0, 4.0, color=(220, 180, 255))
    world.add_table("Table B", 8, 5, 2.0, 4.0, color=(180, 220, 255))

    world.add_object("red",   3, 4, color=(255, 80, 80), on_table="Table A")
    world.add_object("green", 3, 5, color=(80, 255, 80), on_table="Table A")
    world.add_object("blue",  3, 6, color=(80, 80, 255), on_table="Table A")

    world.goals = {
        "red":   np.array([8.0, 4.0]),
        "green": np.array([8.0, 5.0]),
        "blue":  np.array([8.0, 6.0]),
    }
    world.robot_pos = np.array([2.0, 8.0])

    planner = Planner(world, num_samples=60)
    start_state = State.from_world(world.robot_pos, world.holding, world.objects)

    print("=" * 40)
    print("FFRob: FFRob Planner with EAS + CRG + RPG Heuristic")
    print("=" * 40)
    print(f"Objects: {list(world.objects.keys())}")
    print(f"Robot start: {world.robot_pos}")
    print(f"Goals: {world.goals}")
    print(f"CRG samples: {planner.num_samples}")
    print(f"Iterations: up to 4x doubling")
    print("=" * 40)

    plan = planner.solve(start_state)

    if plan:
        print("\n" + "=" * 40)
        print(f"🔥 PLAN FOUND! Steps: {len(plan)}")
        print("=" * 40)

        for i, action in enumerate(plan):
            if action.name == "Move":
                pos = np.round(action.bindings['to_config'], 2)
                print(f"  Step {i+1:02d}: Move to {pos}")
            elif action.name == "Pick":
                print(f"  Step {i+1:02d}: Pick {action.bindings['obj']}")
            elif action.name == "Place":
                obj = action.bindings['obj']
                pos = np.round(action.bindings['pose'], 2)
                print(f"  Step {i+1:02d}: Place {obj} at {pos}")

        print("=" * 40)
        input("\nPress Enter to start execution...")

        for action in plan:
            print(f"Action: {action}")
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
                act = Place(action.bindings['obj'], action.bindings['pose'], arm_q=arm_q)
                success = act.apply(world)

            if not success:
                print(f"!!! FAILED at {action.name}")
                break

            vis.draw(planner)
            time.sleep(0.6)
    else:
        print("\nNo plan found. Try increasing CRG samples or iterations.")

    input("\nPress Enter to exit...")
    vis.close()


if __name__ == "__main__":
    main()
