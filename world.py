import numpy as np
from shapely.geometry import Point, Polygon, box

class World:
    def __init__(self, width=10, height=10):
        self.width = width
        self.height = height
        self.objects = {}
        self.holding = None
        self.holding_color = None
        self.robot_pos = np.array([2.0, 2.0])
        
        self.goals = {
            "red":   np.array([8.0, 5.0]),
            "green": np.array([8.0, 7.0]),
            "blue":  np.array([8.0, 3.0])
        }
    
    def add_object(self, name, x, y, w=0.8, h=0.8, color=(255,0,0)):
        self.objects[name] = {
            'pos': np.array([x, y]),
            'size': (w, h),
            'color': color,
            'polygon': box(x-w/2, y-h/2, x+w/2, y+h/2)
        }
    
    def is_collision(self, pos, size=(0.6, 0.6)):
        robot_box = box(pos[0]-size[0]/2, pos[1]-size[1]/2, 
                    pos[0]+size[0]/2, pos[1]+size[1]/2)
        for name, obj in self.objects.items():
   
            if robot_box.intersects(obj['polygon']):
                return True
        return False