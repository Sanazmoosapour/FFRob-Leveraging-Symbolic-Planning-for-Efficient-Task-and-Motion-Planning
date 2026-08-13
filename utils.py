from shapely.geometry import LineString, box
import numpy as np


def _strict_overlap(a, b):
    return a.intersection(b).area > 1e-9


def is_path_clear(world, start_pos, end_pos, buffer=0.0):
    """
    Check that a straight-line base motion from start to end does not
    collide with objects or tables.  Positions may be (x,y) or (x,y,θ).
    """
    start_pos = np.asarray(start_pos).flatten()[:2]
    end_pos = np.asarray(end_pos).flatten()[:2]
    if np.linalg.norm(start_pos - end_pos) < 0.08:
        return True

    line = LineString([start_pos, end_pos])
    # TurtleBot3 base radius ~ 0.15–0.18 m; add a little margin
    sweep = line.buffer(0.18 + buffer)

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

    # Keep a small margin from world borders
    margin = 0.15
    if (end_pos[0] < margin or end_pos[0] > world.width - margin or
            end_pos[1] < margin or end_pos[1] > world.height - margin):
        return False

    return True


def path_clear_state(world, state, start, end, buffer=0.0):
    """Same check but using object poses from a State (for the planner)."""
    start = np.asarray(start).flatten()[:2]
    end = np.asarray(end).flatten()[:2]
    if np.linalg.norm(start - end) < 0.08:
        return True
    line = LineString([start, end])
    sweep = line.buffer(0.18 + buffer)

    for name, pos in state.object_poses.items():
        if name == state.holding or pos is None:
            continue
        p = np.asarray(pos).flatten()
        half = 0.05
        poly = box(p[0] - half, p[1] - half, p[0] + half, p[1] + half)
        if sweep.intersects(poly):
            return False

    for table in world.tables.values():
        if _strict_overlap(sweep, table.polygon):
            return False
    return True
