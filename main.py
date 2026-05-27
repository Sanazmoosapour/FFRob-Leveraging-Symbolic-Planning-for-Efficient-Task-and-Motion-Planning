from world import World
from visualizer import Visualizer
from actions import Pick, Place, Move
from planner import Planner, State
import pygame
import time

world = World()
vis = Visualizer(world)

world.add_object("red",   6, 5, color=(255, 80, 80))
world.add_object("green", 8, 3, color=(80, 255, 80))
world.add_object("blue",  3, 7, color=(80, 80, 255))

planner = Planner(world)
planner.reset_visited()        
current_state = State(world.robot_pos, world.holding, world.objects)
visited = set()


for step in range(120):
    if planner.is_goal(current_state):
        break
    
    visited.add(hash(current_state))
    planner.visited.add(hash(current_state)) 
    
    successors = planner.get_successors(current_state)
    
    best_action = None
    best_h = float('inf')
    
    for act in successors:
        temp_poses = current_state.object_poses.copy()
        temp_holding = current_state.holding
        temp_pos = current_state.robot_pos.copy()
        
        if act[0] == "Move":
            temp_pos = act[1].copy()
        elif act[0] == "Pick":
            obj = act[1]
            if obj in temp_poses:
                temp_holding = obj
                del temp_poses[obj]
        elif act[0] == "Place":
            obj = act[1]
            target = act[2]
            temp_holding = None
            temp_poses[obj] = target.copy()
        
        temp_state = State(temp_pos, temp_holding, temp_poses)
        h = planner.heuristic(temp_state)
        
        if h < best_h:
            best_h = h
            best_action = act
    
    if best_action is None:
        print("no action")
        break
    
    print(f"Step {step}: {best_action} | h = {best_h}")
    
    if best_action[0] == "Move":
        Move(best_action[1]).apply(world)
    elif best_action[0] == "Pick":
        Pick(best_action[1]).apply(world)
    elif best_action[0] == "Place":
        Place(best_action[1], best_action[2]).apply(world)
    
    current_state = State(world.robot_pos, world.holding, world.objects)
    vis.draw(planner)
    time.sleep(0.4)

pygame.quit()