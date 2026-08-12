import numpy as np
from shapely.geometry import box, LineString

APPROACH_DISTS = (1.4, 1.6)
APPROACH_ANGLES = 8
GRASP_SECTORS = 8
GRASP_OFFSETS = (0.0,)


def pose_key(pos):
    return tuple(np.round(np.asarray(pos).flatten(), 2))


def grasp_sector(angle):
    return int(round(angle / (2 * np.pi / GRASP_SECTORS))) % GRASP_SECTORS


def sample_approach_configs(crg, world, target_pos, n_angles=APPROACH_ANGLES,
                            exclude=(), object_poses=None):
    target = np.asarray(target_pos).flatten()
    results = []
    arm = world.arm
    seen = set()

    if object_poses is not None:
        coll_objects = {}
        for name, pos in object_poses.items():
            if pos is None or name in exclude:
                continue
            p = np.asarray(pos).flatten()
            coll_objects[name] = {
                'polygon': box(p[0] - 0.4, p[1] - 0.4, p[0] + 0.4, p[1] + 0.4)
            }
    else:
        coll_objects = {n: o for n, o in world.objects.items()
                        if n not in exclude}

    for ang in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
        for dist in APPROACH_DISTS:
            base = target + dist * np.array([np.cos(ang), np.sin(ang)])
            key = tuple(np.round(base, 1))
            if key in seen:
                continue
            seen.add(key)
            if not _tables_only_ok(crg, base, 0.30):
                continue
            sol = arm.ik_sol(base, target)
            if sol is None:
                continue
            q1, q2, phi = sol
            if _links_collide_with(arm, base, q1, q2, coll_objects):
                continue
            sector = grasp_sector(phi)
            for off in GRASP_OFFSETS:
                results.append((base.copy(), (q1, q2), (sector, off)))
    return results


def _links_collide_with(arm, base_pos, q1, q2, coll_objects, link_buffer=0.05):
    base_pos = np.asarray(base_pos).flatten()
    elbow, wrist = arm.fk(base_pos, q1, q2)
    seg1 = LineString([base_pos, elbow]).buffer(link_buffer)
    seg2 = LineString([elbow, wrist]).buffer(link_buffer)
    for obj in coll_objects.values():
        if seg1.intersects(obj['polygon']) or seg2.intersects(obj['polygon']):
            return True
    return False


def _tables_only_ok(crg, pos, radius=0.3):
    pos = np.asarray(pos).flatten()
    fb = box(pos[0] - radius, pos[1] - radius,
             pos[0] + radius, pos[1] + radius)
    for table in crg.world.tables.values():
        if fb.intersection(table.polygon).area > 1e-9:
            return False
    return True