from collections import defaultdict
from crg import CRG
import heapq
import numpy as np
import itertools 

class State:
    def __init__(self, robot_pos, holding, object_poses_dict):
        self.robot_pos = np.array(robot_pos).flatten()
        self.holding = holding
        self.object_poses = {}
        for name, obj in object_poses_dict.items():
            if isinstance(obj, dict) and 'pos' in obj:
                self.object_poses[name] = np.array(obj['pos']).flatten()
            else:
                self.object_poses[name] = np.array(obj).flatten()
    
    def __hash__(self):
        poses = tuple(sorted((name, tuple(np.round(pos, 2))) 
                           for name, pos in self.object_poses.items()))
        return hash((tuple(np.round(self.robot_pos, 2)), self.holding, poses))
    
    def __eq__(self, other):
        if not isinstance(other, State):
            return False
        return (np.allclose(self.robot_pos, other.robot_pos, atol=0.1) and 
                self.holding == other.holding and 
                self.object_poses == other.object_poses)


class Planner:
    def __init__(self, world):
        self.world = world
        self.crg = CRG(world, 40)
        
    def get_relaxed_cost(self, state):
        
        cost = 0
        current_pos = state.robot_pos
        temp_holding = state.holding
        remaining_objs = {n: p for n, p in state.object_poses.items() 
                         if np.linalg.norm(p - self.world.goals[n]) > 0.5}
        
        if temp_holding:
            goal_pos = self.world.goals[temp_holding]
            cost += np.linalg.norm(current_pos - goal_pos) + 1
            current_pos = goal_pos
        
        for name, pos in remaining_objs.items():
            cost += np.linalg.norm(current_pos - pos) + 1 # Pick
            cost += np.linalg.norm(pos - self.world.goals[name]) + 1 # Place
            current_pos = self.world.goals[name]
            
        return cost

    def solve(self, start_state):
        counter = itertools.count() 
        
        queue = [(self.get_relaxed_cost(start_state), next(counter), 0, start_state, [])]
        visited = set()

        while queue:
            _, _, g, current_state, path = heapq.heappop(queue)
            
            state_hash = hash(current_state)
            if state_hash in visited:
                continue
            visited.add(state_hash)

            if self.is_goal(current_state):
                return path

            for action_type, *params in self.get_successors(current_state):
                next_state = self.apply_action_to_state(current_state, action_type, params)
                if next_state and hash(next_state) not in visited:
                    new_g = g + 1
                    h = self.get_relaxed_cost(next_state)
                    new_path = path + [(action_type, params)]
                    heapq.heappush(queue, (new_g + h, next(counter), new_g, next_state, new_path))
        return None

    def apply_action_to_state(self, state, action_type, params):
        new_pos = state.robot_pos
        new_holding = state.holding
        new_poses = state.object_poses.copy()

        if action_type == "Move":
            new_pos = params[0]
        elif action_type == "Pick":
            if new_holding is not None: return None
            obj_name = params[0]
            new_holding = obj_name
            del new_poses[obj_name]
        elif action_type == "Place":
            if new_holding is None: return None
            obj_name, target_pos = params[0], params[1]
            new_holding = None
            new_poses[obj_name] = target_pos
            
        return State(new_pos, new_holding, new_poses)

    def is_goal(self, state):
        if state.holding is not None: return False
        for name, goal_pos in self.world.goals.items():
            if name not in state.object_poses: return False
            if np.linalg.norm(state.object_poses[name] - goal_pos) > 0.5:
                return False
        return True

    def get_successors(self, state):
        successors = []
        curr_pos = state.robot_pos
        
        curr_idx = self.crg.add_node(curr_pos)
        for neigh_idx in self.crg.edges[curr_idx]:
            target_pos = self.crg.nodes[neigh_idx]
            if self.world_is_path_clear(curr_pos, target_pos, state.object_poses, state.holding):
                successors.append(("Move", target_pos))

        if state.holding is None:
            for name, pos in state.object_poses.items():
                if np.linalg.norm(curr_pos - pos) < 1.4:
                    successors.append(("Pick", name))

        if state.holding is not None:
            goal_pos = self.world.goals[state.holding]
            if np.linalg.norm(curr_pos - goal_pos) < 1.4:
                successors.append(("Place", state.holding, goal_pos))
        return successors


    def world_is_path_clear(self, start, end, object_poses, state_holding=None):
        from shapely.geometry import LineString, box
        
        robot_at_end = box(end[0]-0.35, end[1]-0.35, end[0]+0.35, end[1]+0.35)
        
        for name, pos in object_poses.items():
            if name == state_holding: continue
            
            obj_poly = box(pos[0]-0.4, pos[1]-0.4, pos[0]+0.4, pos[1]+0.4)
            
            if robot_at_end.intersects(obj_poly):
                return False
                
            line = LineString([start, end])
            if line.intersects(obj_poly):
                return False
                
        return True