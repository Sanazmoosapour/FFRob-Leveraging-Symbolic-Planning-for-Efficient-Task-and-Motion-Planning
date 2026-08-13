"""
Approach configuration sampling (semi-3D).

We sample base poses (x, y, θ) around objects / goals.
Height (z) of the target is used only for reachability checks.
"""

import numpy as np
from shapely.geometry import box, LineString

APPROACH_DISTS = (0.32, 0.40, 0.48)   # metres – within planner arm reach
APPROACH_ANGLES = 16
GRASP_SECTORS = 8
GRASP_OFFSETS = (0.0,)


def pose_key(pos):
    p = np.asarray(pos).flatten()
    if len(p) >= 3:
        return (round(p[0], 2), round(p[1], 2), round(p[2], 1))
    return tuple(np.round(p, 2))


def grasp_sector(angle):
    return int(round(angle / (2 * np.pi / GRASP_SECTORS))) % GRASP_SECTORS


def sample_approach_configs(crg, world, target_pos, n_angles=APPROACH_ANGLES,
                            exclude=(), object_poses=None, target_z=0.22):
    """
    Sample base configurations from which the arm can reach target_pos.

    Returns list of (base_se2, arm_q_2link, (sector, offset))
    where base_se2 = [x, y, θ].
    """
    target = np.asarray(target_pos).flatten()[:2]
    results = []
    arm = world.arm
    seen = set()

    if object_poses is not None:
        coll_objects = {}
        for name, pos in object_poses.items():
            if pos is None or name in exclude:
                continue
            p = np.asarray(pos).flatten()
            # object half-size ~ 0.03–0.04 for the real cube
            half = 0.05
            coll_objects[name] = {
                'polygon': box(p[0] - half, p[1] - half,
                               p[0] + half, p[1] + half)
            }
    else:
        coll_objects = {n: o for n, o in world.objects.items()
                        if n not in exclude}

    for ang in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
        for dist in APPROACH_DISTS:
            # Base position
            bx = target[0] + dist * np.cos(ang)
            by = target[1] + dist * np.sin(ang)
            # Face the target
            theta = np.arctan2(target[1] - by, target[0] - bx)
            base = np.array([bx, by, theta])

            key = (round(bx, 2), round(by, 2), round(theta, 1))
            if key in seen:
                continue
            seen.add(key)

            # smaller footprint so the robot can stand close to the table edge
            if not _tables_only_ok(crg, base, 0.14):
                continue

            sol = arm.ik_sol(base, target, target_z=target_z)
            if sol is None:
                continue
            q1, q2, phi = sol

            if _links_collide_with(arm, base, q1, q2, coll_objects):
                continue

            sector = grasp_sector(phi)
            for off in GRASP_OFFSETS:
                results.append((base.copy(), (q1, q2), (sector, off)))
    return results


def _links_collide_with(arm, base_pos, q1, q2, coll_objects, link_buffer=0.04):
    base_pos = np.asarray(base_pos).flatten()
    elbow, wrist = arm.fk(base_pos, q1, q2)
    seg1 = LineString([base_pos[:2], elbow]).buffer(link_buffer)
    seg2 = LineString([elbow, wrist]).buffer(link_buffer)
    for obj in coll_objects.values():
        if seg1.intersects(obj['polygon']) or seg2.intersects(obj['polygon']):
            return True
    return False


def _tables_only_ok(crg, pos, radius=0.22):
    """Base footprint must not overlap a table."""
    pos = np.asarray(pos).flatten()
    fb = box(pos[0] - radius, pos[1] - radius,
             pos[0] + radius, pos[1] + radius)
    for table in crg.world.tables.values():
        if fb.intersection(table.polygon).area > 1e-9:
            return False
    return True
