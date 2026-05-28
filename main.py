from world import World
from visualizer import Visualizer
from actions import Pick, Place, Move
from planner import Planner, State
import pygame
import time
import numpy as np

world = World()
vis = Visualizer(world)

world.add_object("red",   6, 5, color=(255, 80, 80))
world.add_object("green", 8, 3, color=(80, 255, 80))
world.add_object("blue",  3, 7, color=(80, 80, 255))

planner = Planner(world)

start_state = State(world.robot_pos, world.holding, world.objects)
print("Planning...")
plan = planner.solve(start_state)

if plan:

    print("\n" + "="*30)
    print(f"🔥 PLAN FOUND! Total steps: {len(plan)}")
    print("="*30)
    
    for i, (action_type, params) in enumerate(plan):
        if action_type == "Move":
            pos = np.round(params[0], 2)
            print(f"Step {i+1:02d}: 🏃 Move to {pos}")
        elif action_type == "Pick":
            print(f"Step {i+1:02d}: 🖐️  Pick {params[0]}")
        elif action_type == "Place":
            pos = np.round(params[1], 2)
            print(f"Step {i+1:02d}: 📍 Place {params[0]} at {pos}")
    
    print("="*30)
    input("Press Enter to start execution...")
    
    print(f"Executing Plan: {len(plan)} steps")
    for action_type, params in plan:
        print(f"Action: {action_type} | Params: {params}")
        
        success = False
        if action_type == "Move":
            act = Move(params[0])
            success = act.apply(world)
        elif action_type == "Pick":
            act = Pick(params[0])
            success = act.apply(world)
        elif action_type == "Place":
            act = Place(params[0], params[1])
            success = act.apply(world)
            
        if not success:
            print(f"!!! Failed to execute {action_type}. Breaking plan.")
            break
            
        vis.draw(planner)
        time.sleep(0.6)
else:
    print("No plan found. Try increasing CRG samples.")