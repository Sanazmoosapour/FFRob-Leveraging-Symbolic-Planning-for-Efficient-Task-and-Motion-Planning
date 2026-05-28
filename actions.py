import numpy as np
from shapely.geometry import box
from utils import is_path_clear 

class Action:
    def __init__(self, name, params):
        self.name = name
        self.params = params
    
    def __str__(self):
        return f"{self.name}{self.params}"



class Move(Action):
    def __init__(self, target_pos):
        super().__init__("Move", (target_pos,))
        self.target_pos = np.array(target_pos)
    
    def apply(self, world):
        if not is_path_clear(world, world.robot_pos, self.target_pos):
            return False
        
        if world.is_collision(self.target_pos, size=(0.6, 0.6)):
            return False
        
        world.robot_pos = self.target_pos.copy()
        return True

class Pick(Action):
    def __init__(self, obj_name):
        super().__init__("Pick", (obj_name,))
        self.obj_name = obj_name
    
    def apply(self, world):
        if world.holding is not None:
            print("  → Already holding something!")
            return False
        if self.obj_name not in world.objects:
            print("  → Object not found!")
            return False
        
        
        
        obj = world.objects[self.obj_name]
        dist = np.linalg.norm(world.robot_pos - obj['pos'])
        print(f"  → Distance to {self.obj_name}: {dist:.2f}")
        
        if dist > 1.8:  
            print("  → Too far to pick!")
            return False
        
        world.holding_color = world.objects[self.obj_name]['color']
        
        world.holding = self.obj_name
        del world.objects[self.obj_name]
        print(f"  → Picked {self.obj_name} successfully!")
        return True


class Place(Action):
    def __init__(self, obj_name, target_pos):
        super().__init__("Place", (obj_name, target_pos))
        self.obj_name = obj_name
        self.target_pos = np.array(target_pos)
    
    def apply(self, world):
        if world.holding != self.obj_name:
            print("  → Not holding this object!")
            return False
        
        if world.is_collision(self.target_pos, size=(0.8, 0.8)):
            print("  → Collision at target position!")
            return False
        
        world.objects[self.obj_name] = {
            'pos': self.target_pos.copy(),
            'size': (0.8, 0.8),
            'color': world.holding_color,
            'polygon': box(self.target_pos[0]-0.4, self.target_pos[1]-0.4,
                          self.target_pos[0]+0.4, self.target_pos[1]+0.4)
        }
        world.holding = None
        print(f"  → Placed {self.obj_name} successfully!")
        return True