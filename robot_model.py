"""
Exact TurtleBot3 Waffle Pi + OpenManipulator-X model.

Every constant here is transcribed from the robot description shipped in
``turtlebot3_manipulation_description`` (ROS 2 Humble):

    urdf/turtlebot3_manipulation.urdf.xacro
    urdf/turtlebot3_waffle_pi.urdf.xacro
    urdf/open_manipulator_x.urdf.xacro

This module is the single source of truth for geometry.  ``world.py``,
``crg.py``, ``sampling.py``, ``predicates.py`` and ``ros_tamp_bridge.py``
all import from here, so the planner and the executor can never disagree
about what the robot can reach or where its footprint is.

Discovering these numbers is what fixes the two reported bugs:

  * The arm is bolted **0.092 m behind** ``base_link`` and the shoulder
    yaw axis ends up at x = -0.080.  Maximum reach from that axis is
    0.380 m, so the furthest point in front of the robot centre the
    gripper can ever touch is x = +0.300 m.  That is a *bound*, not the
    usable figure: joint3 cannot straighten fully and a table-top grasp
    sits above shoulder height, so the real side-grasp reach at
    z = 0.22 m is smaller.  ``test_geometry.max_reach_at`` measures it.
  * The base collision box reaches only x = +0.069 in front of
    ``base_link`` but x = -0.197 behind it -- the footprint is strongly
    asymmetric, which a single "robot radius" cannot express.

Together these mean the gripper reaches only ~0.17 m past the face of a
table it is parked in front of (with the 0.05 m safety margin), so a cube
at the centre of a 0.40 m table -- 0.20 m past the face -- is unreachable
from *any* legal base pose.  See ``test_geometry.py``, which asserts all
of this numerically rather than trusting the arithmetic in this comment.

Frames
------
``base_footprint``  ground contact point, z = 0, this is the SE(2) pose
                    the planner reasons about.
``base_link``       = base_footprint + (0, 0, 0.010).
Arm maths below is expressed in ``base_link`` unless stated otherwise.
"""

import math

import numpy as np
from shapely.geometry import Polygon

# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

#: base_footprint -> base_link (turtlebot3_waffle_pi.urdf.xacro, base_joint)
BASE_LINK_Z = 0.010

#: base_link collision box: size 0.266 x 0.266 x 0.094 at origin
#: (-0.064, 0, 0.047).  Extents in base_link coordinates:
FOOT_X_MIN = -0.064 - 0.266 / 2.0      # -0.197
FOOT_X_MAX = -0.064 + 0.266 / 2.0      # +0.069
FOOT_Y_MIN = -0.266 / 2.0              # -0.133
FOOT_Y_MAX = +0.266 / 2.0              # +0.133
FOOT_Z_TOP = 0.094 + BASE_LINK_Z       # top of the base box above ground

#: Radius of the smallest disc centred on base_link that contains the
#: footprint.  Dominated by the *rear* corners.  Used for turn-in-place
#: and for conservative roadmap sampling.
BASE_RADIUS = math.hypot(max(abs(FOOT_X_MIN), FOOT_X_MAX),
                         FOOT_Y_MAX)                       # 0.2377

#: Default clearance added to the footprint everywhere.
SAFETY_MARGIN = 0.05

# ---------------------------------------------------------------------------
# Arm (open_manipulator_x.urdf.xacro)
# ---------------------------------------------------------------------------

# base_link -> link1 (base_fixed):        (-0.092, 0, 0.091)
# joint1  link1 -> link2:  (0.012, 0, 0.017)    axis z   yaw
# joint2  link2 -> link3:  (0, 0, 0.0595)       axis y   shoulder pitch
# joint3  link3 -> link4:  (0.024, 0, 0.128)    axis y   elbow
# joint4  link4 -> link5:  (0.124, 0, 0)        axis y   wrist pitch
# end_effector_joint link5 -> end_effector_link: (0.126, 0, 0)  fixed

#: The joint1 (yaw) axis is a vertical line at this base_link x.
ARM_X = -0.092 + 0.012                                     # -0.080
#: Height of the joint2 (shoulder pitch) axis above base_link.
SHOULDER_Z = 0.091 + 0.017 + 0.0595                        # 0.1675

#: Shoulder -> elbow.  The (0.024, 0, 0.128) offset is not axis aligned,
#: so it contributes both a length and a constant angular offset.
L1 = math.hypot(0.024, 0.128)                              # 0.130231
ALPHA = math.atan2(0.024, 0.128)                           # 0.185348 rad
#: Elbow -> wrist, and wrist -> end_effector_link.
L2 = 0.124
L3 = 0.126

#: Greatest distance from the yaw axis the end effector can reach.
MAX_REACH = L1 + L2 + L3                                   # 0.380231
#: Greatest distance in front of base_link the end effector can reach.
MAX_REACH_FROM_BASE = ARM_X + MAX_REACH                    # 0.300231

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4']

#: (lower, upper) in radians, exactly as declared in the xacro.
JOINT_LIMITS = {
    'joint1': (-math.pi * 0.90, math.pi * 0.90),
    'joint2': (-math.pi * 0.57, math.pi * 0.50),
    'joint3': (-math.pi * 0.30, math.pi * 0.44),
    'joint4': (-math.pi * 0.57, math.pi * 0.65),
}
JOINT_LOWER = np.array([JOINT_LIMITS[n][0] for n in JOINT_NAMES])
JOINT_UPPER = np.array([JOINT_LIMITS[n][1] for n in JOINT_NAMES])

# ---------------------------------------------------------------------------
# Gripper
# ---------------------------------------------------------------------------

GRIPPER_JOINT = 'gripper_left_joint'
#: prismatic, limits (-0.010, 0.019); finger origins at y = +/-0.021.
GRIPPER_OPEN = 0.010
GRIPPER_CLOSED = -0.010
#: Half-gap between the fingers as a function of the joint value.
GRIPPER_FINGER_Y0 = 0.021
#: Total compression requested when closing around an object.
GRIPPER_PRELOAD = 0.001


def gripper_gap(joint_value):
    """Distance between the two finger pads, in metres."""
    return 2.0 * (GRIPPER_FINGER_Y0 + joint_value)


def gripper_position_for_width(width, preload=GRIPPER_PRELOAD):
    """Return a safe joint target for gripping an object of the given width.

    Closing to the empty-hand limit while an object is between the fingers
    creates deep collision penetration in Gazebo.  The contact solver then
    releases that stored energy by throwing the object.  Stop at the object
    width with a small preload instead.
    """
    width = float(width)
    preload = float(preload)
    if width <= 0.0:
        raise ValueError('grasp width must be positive')
    if preload < 0.0 or preload >= width:
        raise ValueError('gripper preload must be non-negative and less than width')
    joint_value = (width - preload) / 2.0 - GRIPPER_FINGER_Y0
    return float(np.clip(joint_value, GRIPPER_CLOSED, GRIPPER_OPEN))


#: Named postures from the MoveIt SRDF.
Q_HOME = np.array([0.0, -1.0, 0.7, 0.3])
#: Posture held while the base drives: tucked in, well inside the
#: footprint and high enough to clear a table top.
Q_TRAVEL = np.array([0.0, -1.05, 0.75, 0.30])


# ---------------------------------------------------------------------------
# Manipulation offsets
# ---------------------------------------------------------------------------
# These live here rather than in ``ros_tamp_bridge`` so that
# ``test_geometry.py`` checks the *same* numbers the executor uses.  The
# bridge imports ROS, which the offline test cannot; duplicating the
# constants is how the planner and the executor drifted apart in the
# first place.

#: Pre-grasp standoff along the robot's +x, and the matching retreat.
APPROACH_BACKOFF = 0.08
#: Straight-up lift after the fingers close (and the height the cube is
#: carried at above its place target).
LIFT_HEIGHT = 0.06
#: Aim this far above the cube's centre when grasping.  The cube is
#: 0.04 m tall on a 0.20 m table, so its centre is at 0.22 and its top at
#: 0.24; the wrist and the last link are horizontal in a side grasp, so
#: without an offset the finger pads run at exactly the cube-centre
#: height, only 0.02 m above the table.  Raise this if they scrape.
GRASP_Z_OFFSET = 0.008
#: Release this far above the target so the cube settles rather than
#: interpenetrating the table.
PLACE_Z_OFFSET = 0.008


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------
#
# Work in the vertical plane that joint1 rotates.  Let r be the radial
# distance from the yaw axis and z the height above base_link.  A unit
# vector at angle b measured from +z towards +r is (sin b, cos b).
#
# Rotating about +y by q maps a child vector (vx, 0, vz) to
# (vx cos q + vz sin q, -vx sin q + vz cos q), which gives the three
# link directions:
#
#     A = q2 + ALPHA                shoulder -> elbow   (length L1)
#     B = q2 + q3 + pi/2            elbow -> wrist      (length L2)
#     C = q2 + q3 + q4 + pi/2       wrist -> tip        (length L3)
#
# C is also the pointing direction of the gripper: C = pi/2 is a
# horizontal grasp, C = pi is straight down.

def _link_angles(q):
    a = q[1] + ALPHA
    b = q[1] + q[2] + math.pi / 2.0
    c = q[1] + q[2] + q[3] + math.pi / 2.0
    return a, b, c


def fk_planar(q):
    """Return ((r, z) of shoulder, elbow, wrist, tip) in base_link.

    ``r`` is distance from the joint1 yaw axis, ``z`` is height above
    ``base_link``.  Useful for checking the arm against a table profile
    without worrying about which way it is pointing.
    """
    a, b, c = _link_angles(q)
    shoulder = np.array([0.0, SHOULDER_Z])
    elbow = shoulder + L1 * np.array([math.sin(a), math.cos(a)])
    wrist = elbow + L2 * np.array([math.sin(b), math.cos(b)])
    tip = wrist + L3 * np.array([math.sin(c), math.cos(c)])
    return shoulder, elbow, wrist, tip


def fk(q, base=(0.0, 0.0, 0.0)):
    """World (x, y, z) of ``end_effector_link``.

    ``base`` is the ``base_footprint`` pose (x, y, yaw).
    """
    q = np.asarray(q, dtype=float)
    _, _, _, tip = fk_planar(q)
    r, z = float(tip[0]), float(tip[1])
    bx, by, byaw = float(base[0]), float(base[1]), float(base[2])

    # Position in base_link: the yaw axis sits at x = ARM_X and joint1
    # swings the arm around it.
    lx = ARM_X + r * math.cos(q[0])
    ly = r * math.sin(q[0])

    cy, sy = math.cos(byaw), math.sin(byaw)
    return np.array([bx + cy * lx - sy * ly,
                     by + sy * lx + cy * ly,
                     BASE_LINK_Z + z])


def within_limits(q, tol=1e-6):
    q = np.asarray(q, dtype=float)
    return bool(np.all(q >= JOINT_LOWER - tol) and
                np.all(q <= JOINT_UPPER + tol))


def limit_margin(q):
    """Smallest distance to any joint limit (negative if violated)."""
    q = np.asarray(q, dtype=float)
    return float(min(np.min(q - JOINT_LOWER), np.min(JOINT_UPPER - q)))


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------

def ik(target_world, base=(0.0, 0.0, 0.0), pitch_down=0.0):
    """Analytic 4-DOF IK for ``end_effector_link``.

    A 4-DOF arm cannot hit an arbitrary 6-DOF pose, so we ask for a
    position plus one orientation degree of freedom:

    ``pitch_down``  0.0        gripper axis horizontal (side grasp)
                    pi/2       gripper axis pointing straight down

    The remaining orientation is fixed by joint1, which always aligns the
    arm's plane with the target.  This is exactly the S-IK step of the
    FFRob paper (section 8.1), just solved in closed form instead of via
    a precomputed ikfast table.

    Returns a length-4 ``np.ndarray`` obeying the joint limits, or
    ``None`` if the target is out of reach.
    """
    target_world = np.asarray(target_world, dtype=float).flatten()
    bx, by, byaw = float(base[0]), float(base[1]), float(base[2])

    # World -> base_link.
    dx, dy = target_world[0] - bx, target_world[1] - by
    cy, sy = math.cos(-byaw), math.sin(-byaw)
    lx = cy * dx - sy * dy
    ly = sy * dx + cy * dy
    lz = target_world[2] - BASE_LINK_Z

    # Radial coordinates about the yaw axis.
    ax = lx - ARM_X
    q1 = math.atan2(ly, ax)
    r = math.hypot(ax, ly)

    c_ang = math.pi / 2.0 + pitch_down

    # Subtract the final link to get the wrist (link5 origin).
    wr = r - L3 * math.sin(c_ang)
    wz = lz - SHOULDER_Z - L3 * math.cos(c_ang)

    d2 = wr * wr + wz * wz
    d = math.sqrt(d2)
    if d > L1 + L2 or d < abs(L1 - L2):
        return None

    cos_delta = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    cos_delta = max(-1.0, min(1.0, cos_delta))
    base_delta = math.acos(cos_delta)

    psi = math.atan2(wr, wz)

    best = None
    # Both elbow branches; in practice only delta > 0 satisfies joint3's
    # limits, but solving for both keeps this correct if the URDF changes.
    for delta in (base_delta, -base_delta):
        a = psi - math.atan2(L2 * math.sin(delta), L1 + L2 * math.cos(delta))
        q2 = a - ALPHA
        q3 = delta + ALPHA - math.pi / 2.0
        q4 = c_ang - math.pi / 2.0 - q2 - q3
        cand = np.array([q1, q2, q3, q4])
        if not within_limits(cand):
            continue
        # Prefer the solution furthest from a joint limit.
        score = limit_margin(cand)
        if best is None or score > best[0]:
            best = (score, cand)

    return None if best is None else best[1]


def ik_reachable(target_world, base, pitch_down=0.0):
    return ik(target_world, base, pitch_down) is not None


def best_ik(target_world, base, pitch_candidates=(0.0, 0.15, -0.15, 0.35)):
    """Try several gripper pitches and return the first that solves.

    Returns ``(q, pitch_down)`` or ``(None, None)``.
    """
    for p in pitch_candidates:
        q = ik(target_world, base, p)
        if q is not None:
            return q, p
    return None, None


# ---------------------------------------------------------------------------
# Footprint
# ---------------------------------------------------------------------------

def footprint_polygon(x, y, yaw, margin=SAFETY_MARGIN):
    """Oriented base footprint as a shapely polygon.

    Using the true oriented rectangle instead of a disc is what lets the
    robot park close enough to a table to actually reach across it: the
    front of the base is only 0.069 m ahead of ``base_link`` while the
    circumscribed radius is 0.238 m.
    """
    xmin, xmax = FOOT_X_MIN - margin, FOOT_X_MAX + margin
    ymin, ymax = FOOT_Y_MIN - margin, FOOT_Y_MAX + margin
    corners = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    c, s = math.cos(yaw), math.sin(yaw)
    return Polygon([(x + c * cx - s * cy, y + s * cx + c * cy)
                    for cx, cy in corners])


def swept_footprint(p_from, p_to, margin=SAFETY_MARGIN, yaw=None):
    """Footprint swept by driving straight from ``p_from`` to ``p_to``.

    The robot is differential drive, so it normally travels along its own
    +x axis and the swept volume is the convex hull of the oriented
    footprint at both ends -- much tighter, and much more accurate, than
    buffering the segment by a disc radius.

    Pass ``yaw`` explicitly for a motion where the heading is *not* the
    direction of travel: reversing out of a grasp approach pose keeps the
    original heading, and deriving the yaw from the travel direction
    there would rotate the asymmetric footprint by 180 degrees and put
    the 0.197 m rear overhang where the 0.069 m front is.
    """
    p_from = np.asarray(p_from, dtype=float).flatten()
    p_to = np.asarray(p_to, dtype=float).flatten()
    dx, dy = p_to[0] - p_from[0], p_to[1] - p_from[1]
    if yaw is None:
        if math.hypot(dx, dy) < 1e-9:
            yaw = p_from[2] if len(p_from) > 2 else 0.0
        else:
            yaw = math.atan2(dy, dx)
    yaw = float(yaw)
    if math.hypot(dx, dy) < 1e-9:
        return footprint_polygon(p_from[0], p_from[1], yaw, margin)
    a = footprint_polygon(p_from[0], p_from[1], yaw, margin)
    b = footprint_polygon(p_to[0], p_to[1], yaw, margin)
    return a.union(b).convex_hull


def turn_in_place_disc(x, y, margin=SAFETY_MARGIN):
    """Area swept when rotating on the spot -- the circumscribed disc."""
    from shapely.geometry import Point
    return Point(x, y).buffer(BASE_RADIUS + margin)
