from shapely.geometry import box
import numpy as np

import robot_model as rm


def _strict_overlap(a, b):
    return a.intersection(b).area > 1e-9


def is_path_clear(world, start_pos, end_pos, buffer=0.0):
    """
    Check that a straight-line base motion from start to end does not
    collide with objects or tables.  Positions may be (x,y) or (x,y,θ).

    Uses the same oriented swept footprint as the CRG / robot_model so the
    planner and the executor agree about which legs are legal.
    """
    start_pos = np.asarray(start_pos).flatten()
    end_pos = np.asarray(end_pos).flatten()
    if np.linalg.norm(start_pos[:2] - end_pos[:2]) < 0.08:
        return True

    margin = rm.SAFETY_MARGIN + float(buffer)
    sweep = rm.swept_footprint(start_pos[:2], end_pos[:2], margin)

    for obj in world.objects.values():
        if sweep.intersects(obj['polygon']):
            return False

    if world.holding is not None:
        held = world.arm.held_object_polygon(start_pos)
        for obj in world.objects.values():
            if held.intersects(obj['polygon']):
                return False

    for table in world.tables.values():
        if _strict_overlap(sweep, table.polygon):
            return False

    if hasattr(world, 'bounds') and world.bounds is not None:
        x_min, x_max, y_min, y_max = world.bounds
        m = 0.05
        if not (x_min + m <= end_pos[0] <= x_max - m and
                y_min + m <= end_pos[1] <= y_max - m):
            return False
    else:
        m = 0.15
        if (end_pos[0] < m or end_pos[0] > world.width - m or
                end_pos[1] < m or end_pos[1] > world.height - m):
            return False

    return True


def path_clear_state(world, state, start, end, buffer=0.0):
    """Same check but using object poses from a State (for the planner).

    Must use the oriented swept footprint (not a disc buffer) so approach
    poses near a table face are not falsely rejected.
    """
    start = np.asarray(start).flatten()[:2]
    end = np.asarray(end).flatten()[:2]
    if np.linalg.norm(start - end) < 0.08:
        return True

    margin = rm.SAFETY_MARGIN + float(buffer)
    sweep = rm.swept_footprint(start, end, margin)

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
