from shapely.geometry import LineString, box
import numpy as np


def _strict_overlap(a, b):
    return a.intersection(b).area > 1e-9


def is_path_clear(world, start_pos, end_pos, buffer=0.0):
    start_pos = np.asarray(start_pos).flatten()
    end_pos = np.asarray(end_pos).flatten()
    if np.linalg.norm(start_pos - end_pos) < 0.3:
        return True

    line = LineString([start_pos, end_pos])
    sweep = line.buffer(0.3 + buffer)

    for obj in world.objects.values():
        if sweep.intersects(obj['polygon']):
            return False

    # Held object at current wrist must not sweep through placed objects
    if world.holding is not None:
        held = world.arm.held_object_polygon(start_pos)
        for obj in world.objects.values():
            if held.intersects(obj['polygon']):
                return False

    for table in world.tables.values():
        if _strict_overlap(sweep, table.polygon):
            return False

    if (end_pos[0] < 0.5 or end_pos[0] > 9.5 or
            end_pos[1] < 0.5 or end_pos[1] > 9.5):
        return False

    return True

def path_clear_state(world, state, start, end, buffer=0.0):
    start = np.asarray(start).flatten()
    end = np.asarray(end).flatten()
    if np.linalg.norm(start - end) < 0.3:
        return True
    line = LineString([start, end])
    sweep = line.buffer(0.3 + buffer)
    for name, pos in state.object_poses.items():
        if name == state.holding or pos is None:
            continue
        p = np.asarray(pos).flatten()
        poly = box(p[0] - 0.4, p[1] - 0.4, p[0] + 0.4, p[1] + 0.4)
        if sweep.intersects(poly):
            return False
    for table in world.tables.values():
        if _strict_overlap(sweep, table.polygon):
            return False
    return True