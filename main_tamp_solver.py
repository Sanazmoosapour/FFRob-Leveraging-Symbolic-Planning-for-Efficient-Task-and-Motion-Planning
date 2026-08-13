"""
FFRob TAMP Solver – Semi-3D version (Option A)
Matches the real Gazebo world (tamp_world.world):
  Table A at (1.0, 0.0), height 0.20
  Table B at (0.0, 1.0), height 0.20
  red_cube on Table A at (1.0, 0.0, 0.22)
"""

import time
import math
import numpy as np
import rclpy

from world import World
from state import State
from planner import Planner
from rpg import clear_ground_cache
from ros_tamp_bridge import ROSTAMPBridge


def map_base_config_to_safe_pose(config):
    """
    Map a planner base pose (x, y [, θ]) to a safe Gazebo pose
    that keeps the robot a comfortable distance from the tables.
    """
    cfg = np.asarray(config).flatten()
    x, y = cfg[0], cfg[1]
    yaw = cfg[2] if len(cfg) > 2 else 0.0

    # Near Table A (1.0, 0.0) → stand at (0.55, 0.0) facing +x
    if math.hypot(x - 1.0, y - 0.0) < 0.55:
        return 0.55, 0.0, 0.0

    # Near Table B (0.0, 1.0) → stand at (0.0, 0.55) facing +y
    if math.hypot(x - 0.0, y - 1.0) < 0.55:
        return 0.0, 0.55, 1.57

    return float(x), float(y), float(yaw)


def main():
    print("=" * 60)
    print("🧠 FFRob Semi-3D TAMP Solver  (Option A)")
    print("=" * 60)

    clear_ground_cache()

    # -------------------------------------------------------------
    # World that mirrors the Gazebo tamp_world.world
    # -------------------------------------------------------------
    world = World(width=3.5, height=3.5)

    # Tables – same footprint & height as the SDF
    world.add_table("Table A", x=1.0, y=0.0, w=0.40, h=0.40, height=0.20,
                    color=(200, 140, 80))
    world.add_table("Table B", x=0.0, y=1.0, w=0.40, h=0.40, height=0.20,
                    color=(80, 140, 200))

    # Red cube (4 cm) sitting on Table A
    world.add_object("red", x=1.0, y=0.0, w=0.04, h=0.04,
                     color=(255, 40, 40), on_table="Table A", z=0.22)

    # Goal: place the cube on Table B
    world.goals = {
        "red": np.array([0.0, 1.0, 0.22])
    }
    # Robot starts near the origin
    world.robot_pos = np.array([0.0, 0.0, 0.0])

    print(f"  Tables : {list(world.tables.keys())}")
    print(f"  Objects: {list(world.objects.keys())}")
    print(f"  Robot  : {world.robot_pos}")
    print(f"  Goals  : {world.goals}")
    print("-" * 60)

    # -------------------------------------------------------------
    # Solve with FFRob
    # -------------------------------------------------------------
    print("\n🔍 Solving TAMP problem with FFRob (semi-3D)...")
    t0 = time.time()

    planner = Planner(world, num_samples=80)
    start_state = State.from_world(world.robot_pos, world.holding, world.objects)
    plan = planner.solve(start_state)
    elapsed = time.time() - t0

    if not plan:
        print(f"❌ No plan found ({elapsed:.2f}s)")
        return

    print("\n" + "=" * 60)
    print(f"🔥 PLAN FOUND  –  {len(plan)} steps  ({elapsed:.2f}s)")
    print("=" * 60)
    for i, action in enumerate(plan):
        if action.name == "Move":
            pos = np.round(np.asarray(action.bindings['to_config']).flatten()[:3], 2)
            print(f"  Step {i+1:02d}: Move to {pos}")
        elif action.name == "Pick":
            print(f"  Step {i+1:02d}: Pick {action.bindings['obj']}")
        elif action.name == "Place":
            obj = action.bindings['obj']
            pos = np.round(np.asarray(action.bindings['pose']).flatten()[:3], 2)
            print(f"  Step {i+1:02d}: Place {obj} at {pos}")
    print("=" * 60 + "\n")

    # -------------------------------------------------------------
    # Execute on Gazebo via ROS bridge
    # -------------------------------------------------------------
    print("🎬 Starting ROS 2 Bridge → Gazebo execution...")
    rclpy.init()
    bridge = ROSTAMPBridge()
    time.sleep(1.0)

    for i, action in enumerate(plan):
        print(f"\n▶ Step {i+1}/{len(plan)}: {action.name}")

        if action.name == "Move":
            to_cfg = action.bindings['to_config']
            gx, gy, gyaw = map_base_config_to_safe_pose(to_cfg)
            success = bridge.execute_move(target_x=gx, target_y=gy,
                                          target_yaw=gyaw)

        elif action.name == "Pick":
            # Prefer the 4-DOF solution if the arm computed one
            success = bridge.execute_pick()

        elif action.name == "Place":
            success = bridge.execute_place()

        else:
            success = True

        if not success:
            print(f"❌ Execution FAILED at step {i+1}")
            break
        time.sleep(0.4)

    print("\n" + "=" * 60)
    print("🎉 Semi-3D FFRob plan executed in Gazebo!")
    print("=" * 60 + "\n")
    rclpy.shutdown()


if __name__ == '__main__':
    main()
