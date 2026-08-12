import numpy as np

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
        return np.allclose(state.vars['vr'], pos, atol=0.1)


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
            if np.allclose(var_val, pos, atol=0.8):
                return False
        return True


class Near(Predicate):
    def __init__(self, threshold=1.8):
        super().__init__("Near")
        self.threshold = threshold

    def holds(self, state, params, crg=None):
        from_pos = np.array(params[0]).flatten()
        to_pos = np.array(params[1]).flatten()
        return np.linalg.norm(from_pos - to_pos) < self.threshold
