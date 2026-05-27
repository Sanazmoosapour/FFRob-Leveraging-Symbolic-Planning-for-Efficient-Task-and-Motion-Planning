from shapely.geometry import LineString
import numpy as np

def is_path_clear(world, start_pos, end_pos):
    if np.linalg.norm(start_pos - end_pos) < 0.3:
        return True
    
    line = LineString([start_pos, end_pos])
    
    for obj in world.objects.values():
        if line.intersects(obj['polygon']):
            return False
    
    if (end_pos[0] < 0.5 or end_pos[0] > 9.5 or 
        end_pos[1] < 0.5 or end_pos[1] > 9.5):
        return False
    
    return True