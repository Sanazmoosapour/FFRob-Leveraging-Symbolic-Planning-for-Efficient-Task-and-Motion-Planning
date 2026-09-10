import numpy as np

import robot_model

class Predicate:
    def __init__(self, name):
        self.name = name

    def holds(self, state, params, crg=None):
        raise NotImplementedError

    def __repr__(self):
        return self.name


class AtRobot(Predicate):
    def __init__(self):
        super().__init__("AtRobot")

    def holds(self, state, params, crg=None):
        pos = np.array(params[0]).flatten()
        vr = np.asarray(state.vars['vr']).flatten()
        if not np.allclose(vr[:2], pos[:2], atol=0.12):
            return False
        if len(vr) > 2 and len(pos) > 2:
            da = abs(vr[2] - pos[2])
            da = min(da, 2 * np.pi - da)
            if da > 0.5:
                return False
        return True


class At(Predicate):
    def __init__(self):
        super().__init__("At")

    def holds(self, state, params, crg=None):
        obj_name = params[0]
        pos = np.array(params[1]).flatten()
        if obj_name not in state.vars:
            return False
        obj_val = state.vars[obj_name]
        if obj_val is None:
            return False
        return np.allclose(obj_val, pos, atol=0.1)


class HandEmpty(Predicate):
    def __init__(self):
        super().__init__("HandEmpty")

    def holds(self, state, params=None, crg=None):
        return state.vars['vh'] is None


class Holding(Predicate):
    def __init__(self):
        super().__init__("Holding")

    def holds(self, state, params, crg=None):
        obj_name = params[0]
        return state.vars['vh'] == obj_name


class Reachable(Predicate):
    def __init__(self):
        super().__init__("Reachable")

    def holds(self, state, params, crg=None):
        from_pos = np.array(params[0]).flatten()
        to_pos = np.array(params[1]).flatten()
        if crg is None:
            return False
        return crg.is_connected(from_pos, to_pos, state)


class PositionFree(Predicate):
    def __init__(self):
        super().__init__("PositionFree")

    def holds(self, state, params, crg=None):
        pos = np.array(params[0]).flatten()
        skip_obj = params[1] if len(params) > 1 else None
        for var_name, var_val in state.vars.items():
            if var_name in ('vr', 'vh'):
                continue
            if var_name == skip_obj:
                continue
            if var_val is None:
                continue
            if np.allclose(var_val[:2], np.asarray(pos).flatten()[:2], atol=0.12):
                return False
        return True


class Near(Predicate):
    """True iff the arm can actually reach the pose from the base config.

    The old version tested ``distance < 0.60``, more than twice the
    OpenManipulator-X's real 0.300 m reach from ``base_link``.  That made
    Pick and Place look applicable at base poses where the gripper could
    never touch the object, so the planner happily returned plans the
    robot could not execute.

    When the base config carries a yaw and the pose carries a height we
    run the true 4-DOF IK; otherwise we fall back to a radial bound.
    """

    #: Distance from base_link within which a target may be reachable.
    MAX_DIST = robot_model.MAX_REACH_FROM_BASE

    def __init__(self, threshold=None):
        super().__init__("Near")
        self.threshold = self.MAX_DIST if threshold is None else threshold

    def holds(self, state, params, crg=None):
        frm = np.asarray(params[0]).flatten()
        to = np.asarray(params[1]).flatten()

        if np.linalg.norm(frm[:2] - to[:2]) > self.threshold:
            return False

        if len(frm) > 2 and len(to) > 2:
            base = (float(frm[0]), float(frm[1]), float(frm[2]))
            target = np.array([to[0], to[1], to[2]])
            q, _ = robot_model.best_ik(target, base)
            return q is not None
        return True
