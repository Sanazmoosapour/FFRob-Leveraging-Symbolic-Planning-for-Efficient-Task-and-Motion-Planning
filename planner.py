import numpy as np
from crg import CRG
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
        self.goal_x = 7.5
        self.visited = set()
        self.crg = CRG(world)
        self.crg.connect_nearby()
    
    def heuristic(self, state):
        h = 0
        if state.holding is not None:
            h += 1
            goal_pos = self.world.goals.get(state.holding, np.array([8,5]))
            dist = np.linalg.norm(state.robot_pos - goal_pos)
            h += int(dist)     
        else:
            h += 8
        
        for name, pos in state.object_poses.items():
            goal_pos = self.world.goals.get(name, np.array([8,5]))
            dist = np.linalg.norm(pos - goal_pos)
            if dist > 1.0:
                h += 12 + int(dist)
        
        return h

    def reset_visited(self):
        self.visited.clear()
    
    def is_goal(self, state):
        if state.holding is not None:
            return False
        return all(pos[0] >= self.goal_x - 0.4 for pos in state.object_poses.values())
    
    def get_successors(self, state):
        successors = []
        directions = [(0,1.5),(0,-1.5),(1.5,0),(-1.5,0),(1.2,1.2),(1.2,-1.2),(-1.2,1.2),(-1.2,-1.2)]
        
        for d in directions:
            new_pos = state.robot_pos + np.array(d)
            if not (0.5 <= new_pos[0] <= 9.5 and 0.5 <= new_pos[1] <= 9.5):
                continue
            
            if self.crg.is_reachable(state.robot_pos, new_pos, state.holding):
                temp_state = State(new_pos, state.holding, state.object_poses)
                if hash(temp_state) not in self.visited:
                    successors.append(("Move", new_pos))
        
        if state.holding is None:
            for name, pos in state.object_poses.items():
                if np.linalg.norm(state.robot_pos - pos) < 1.8:
                    temp_state = State(state.robot_pos, name, state.object_poses)
                    if hash(temp_state) not in self.visited:
                        successors.append(("Pick", name))
        
        if state.holding is not None:
            goal_pos = self.world.goals.get(state.holding, state.robot_pos)
            
            for dx in [-1.0, -0.5, 0, 0.5, 1.0]:
                for dy in [-1.0, -0.5, 0, 0.5, 1.0]:
                    target = goal_pos + np.array([dx, dy])
                    if not (0.5 <= target[0] <= 9.5 and 0.5 <= target[1] <= 9.5):
                        continue
                    
                    if self.crg.is_reachable(state.robot_pos, target, state.holding):
                        temp_poses = state.object_poses.copy()
                        temp_poses[state.holding] = target.copy()
                        temp_state = State(state.robot_pos, None, temp_poses)
                        
                        if hash(temp_state) not in self.visited:
                            successors.append(("Place", state.holding, target))
        
        return successors