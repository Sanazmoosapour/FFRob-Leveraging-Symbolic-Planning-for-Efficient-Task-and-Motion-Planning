"""
Approach-configuration and grasp sampling.

This is the paper's S-PICK-PLACE sampler (FFRob section 8.1 / figure 9):
for a target pose it produces triples of

    (base configuration q, grasp gamma, arm trajectory endpoint)

that are simultaneously kinematically feasible and collision free.

Two things changed from the previous version, and both were bugs:

  * ``APPROACH_DISTS`` was ``(0.32, 0.40, 0.48)`` m.  The OpenManipulator-X
    reaches at most 0.300 m in front of ``base_link``, so two of those
    three rings were unreachable and the third only marginally reachable.
    The distances below bracket the arm's real working range.
  * ``_tables_only_ok`` tested a 0.14 m axis-aligned box.  The real
    footprint is a 0.266 x 0.266 rectangle centred 0.064 m behind
    ``base_link``, so the check accepted base poses that overlapped the
    table -- the robot then drove into it.  We now use the true oriented
    footprint from ``robot_model``.

Grasp sampling is also real now.  Previously ``GRASP_OFFSETS = (0.0,)``
made grasps a stub and ``vh`` carried only an object name; the EAS
variable is supposed to hold the pair ``(o, gamma)``.
"""

import numpy as np
from shapely.geometry import LineString, box

import robot_model as rm

#: Distance from base_link to the target, in metres.  The arm's working
#: envelope for a table-height side grasp is roughly 0.05-0.295 m; these
#: sit in the well-conditioned middle of it.
APPROACH_DISTS = (0.22, 0.25, 0.28)
APPROACH_ANGLES = 16

#: Grasp discretisation.  A 4-DOF arm cannot choose the gripper roll, so
#: a grasp is fully described by the approach heading (which sector of
#: the object we come at) plus the gripper pitch.
GRASP_SECTORS = 8
GRASP_PITCHES = (0.0, 0.15, 0.30)


def pose_key(pos):
    p = np.asarray(pos).flatten()
    if len(p) >= 3:
        return (round(p[0], 2), round(p[1], 2), round(p[2], 1))
    return tuple(np.round(p, 2))


def grasp_sector(angle):
    return int(round(angle / (2 * np.pi / GRASP_SECTORS))) % GRASP_SECTORS


def sample_approach_configs(crg, world, target_pos, n_angles=APPROACH_ANGLES,
                            exclude=(), object_poses=None, target_z=0.22):
    """Sample base poses from which the arm can reach ``target_pos``.

    Returns a list of ``(base_se2, q, grasp)`` where ``base_se2`` is
    ``[x, y, theta]``, ``q`` is the full 4-DOF joint solution, and
    ``grasp`` is the hashable ``(sector, pitch)`` pair that the EAS
    variable ``vh`` carries alongside the object name.
    """
    target = np.asarray(target_pos).flatten()[:2]
    target_xyz = np.array([target[0], target[1], float(target_z)])
    results = []
    arm = world.arm
    seen = set()

    if object_poses is not None:
        coll_objects = {}
        for name, pos in object_poses.items():
            if pos is None or name in exclude:
                continue
            p = np.asarray(pos).flatten()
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
            bx = target[0] + dist * np.cos(ang)
            by = target[1] + dist * np.sin(ang)
            theta = np.arctan2(target[1] - by, target[0] - bx)
            base = np.array([bx, by, theta])

            key = (round(bx, 2), round(by, 2), round(theta, 1))
            if key in seen:
                continue
            seen.add(key)

            # True oriented footprint against the tables.
            if not _tables_only_ok(crg, base):
                continue

            sector = grasp_sector(ang)
            for pitch in GRASP_PITCHES:
                q = rm.ik(target_xyz, base, pitch)
                if q is None:
                    continue
                if _links_collide_with(arm, base, q, coll_objects):
                    continue
                results.append((base.copy(), q, (sector, round(pitch, 2))))
                break   # one grasp per base pose is enough for the planner
    return results


def _links_collide_with(arm, base_pos, q, coll_objects, link_buffer=0.03):
    """Check the arm's own links against other objects, in XY."""
    pts = arm.link_points_xy(base_pos, q)
    segs = [LineString([pts[i], pts[i + 1]]).buffer(link_buffer)
            for i in range(len(pts) - 1)]
    for obj in coll_objects.values():
        for s in segs:
            if s.intersects(obj['polygon']):
                return True
    return False


def _tables_only_ok(crg, pose, margin=rm.SAFETY_MARGIN):
    """Base footprint must not overlap a table.

    ``pose`` is (x, y, yaw); the oriented rectangle matters here because
    the base is only 0.069 m deep in front of ``base_link`` but 0.197 m
    behind it.  Approaching a table front-on is fine; the old
    disc-shaped test rejected exactly the poses we need.
    """
    pose = np.asarray(pose).flatten()
    fp = rm.footprint_polygon(pose[0], pose[1],
                              pose[2] if len(pose) > 2 else 0.0, margin)
    for table in crg.world.tables.values():
        if fp.intersection(table.polygon).area > 1e-9:
            return False
    return True
