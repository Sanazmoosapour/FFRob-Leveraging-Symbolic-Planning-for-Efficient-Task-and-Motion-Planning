import numpy as np
from collections import OrderedDict


class State:
    def __init__(self, vars_dict):
        self.vars = {}
        for k, v in vars_dict.items():
            if isinstance(v, (list, tuple, np.ndarray)):
                self.vars[k] = np.array(v).flatten()
            else:
                self.vars[k] = v
        self._hash = None

    @classmethod
    def from_world(cls, robot_pos, holding, object_poses):
        vars_dict = {'vr': np.array(robot_pos).flatten(), 'vh': holding}
        for name, obj in object_poses.items():
            if isinstance(obj, dict) and 'pos' in obj:
                vars_dict[name] = np.array(obj['pos']).flatten()
            else:
                vars_dict[name] = np.array(obj).flatten()
        return cls(vars_dict)

    @property
    def robot_pos(self):
        return self.vars.get('vr')

    @property
    def holding(self):
        return self.vars.get('vh')

    @property
    def object_poses(self):
        return {k: v for k, v in self.vars.items() if k not in ('vr', 'vh')}

    def copy(self):
        new_vars = {}
        for k, v in self.vars.items():
            if isinstance(v, np.ndarray):
                new_vars[k] = v.copy()
            elif isinstance(v, (list, tuple)):
                new_vars[k] = list(v)
            else:
                new_vars[k] = v
        return State(new_vars)

    def __hash__(self):
        if self._hash is not None:
            return self._hash
        pieces = []
        for k in sorted(self.vars.keys()):
            v = self.vars[k]
            if isinstance(v, np.ndarray):
                pieces.append((k, tuple(np.round(v, 2))))
            else:
                pieces.append((k, v))
        self._hash = hash(tuple(pieces))
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, State):
            return False
        if set(self.vars.keys()) != set(other.vars.keys()):
            return False
        for k in self.vars:
            v1 = self.vars[k]
            v2 = other.vars[k]
            if isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray):
                if not np.allclose(v1, v2, atol=0.1):
                    return False
            elif v1 != v2:
                return False
        return True

    def __repr__(self):
        parts = []
        for k, v in sorted(self.vars.items()):
            if isinstance(v, np.ndarray):
                parts.append(f"{k}={tuple(np.round(v, 2))}")
            else:
                parts.append(f"{k}={v}")
        return f"State({', '.join(parts)})"
