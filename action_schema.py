import numpy as np
from state import State
from predicates import AtRobot, At, HandEmpty, Holding, Reachable, PositionFree, Near

_at_robot = AtRobot()
_at = At()
_hand_empty = HandEmpty()
_holding = Holding()
_reachable = Reachable()
_position_free = PositionFree()
_near = Near()


def _norm_val(v):
    """Normalize a value so it can be used as a hashable effect value."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(np.round(np.asarray(v).flatten(), 2))
    return v


class ActionSchema:
    def __init__(self, name, param_names, precondition_fns, effect_fns):
        self.name = name
        self.param_names = param_names
        self.precondition_fns = precondition_fns
        self.effect_fns = effect_fns

    def __repr__(self):
        return f"Schema({self.name}, params={self.param_names})"


class GroundAction:
    def __init__(self, schema, bindings, cost=1):
        self.schema = schema
        self.bindings = bindings
        self.cost = cost

    @property
    def name(self):
        return self.schema.name

    @property
    def params(self):
        return tuple(self.bindings.get(p, p) for p in self.schema.param_names)

    def applicable(self, state, predicates=None, crg=None):
        for pred_fn, param_names in self.schema.precondition_fns:
            resolved = [self.bindings.get(n, n) for n in param_names]
            if not pred_fn.holds(state, resolved, crg=crg):
                return False
        return True

    def apply(self, state):
        new_vars = dict(state.vars)
        for eff_fn, param_names in self.schema.effect_fns:
            resolved = [self.bindings.get(n, n) for n in param_names]
            eff_fn(new_vars, resolved)
        return State(new_vars)

    def add_effects(self):
        """The delete-relaxed add-effects of this action as (var, value) pairs.

        Applies the schema's effect functions to an empty template and
        collects every assignment; this is the SAS+/EAS simple-effect set
        E of the action used by the relaxed planning graph.
        """
        template = {}
        for eff_fn, param_names in self.schema.effect_fns:
            resolved = [self.bindings.get(n, n) for n in param_names]
            eff_fn(template, resolved)
        return [(var, _norm_val(val)) for var, val in template.items()]

    def conditions_relaxed(self):
        """The EAS conditions of this action in a symbolic, hashable form.

        Maps each schema predicate to a condition tuple that COMPUTE-COSTS
        can evaluate against a relaxed state:

          * AtRobot(q)       -> ('eq', 'vr', q)
          * At(obj, pose)    -> ('eq', obj, pose)
          * HandEmpty()      -> ('eq', 'vh', None)
          * Holding(obj)     -> ('eq', 'vh', obj)
          * Near(q, pose)    -> ('near', q, pose)     (static)
          * Reachable(q,q')  -> ('reach', q, q')      (test-driven)
          * PositionFree(p)  -> ('free', p, skip_obj) (test-driven)
        """
        conds = []
        for pred_fn, param_names in self.schema.precondition_fns:
            resolved = [self.bindings.get(n, n) for n in param_names]
            name = pred_fn.name
            if name == "AtRobot":
                conds.append(("eq", "vr", _norm_val(resolved[0])))
            elif name == "At":
                conds.append(("eq", resolved[0], _norm_val(resolved[1])))
            elif name == "HandEmpty":
                conds.append(("eq", "vh", None))
            elif name == "Holding":
                conds.append(("eq", "vh", resolved[0]))
            elif name == "Near":
                conds.append(("near", _norm_val(resolved[0]),
                              _norm_val(resolved[1])))
            elif name == "Reachable":
                conds.append(("reach", _norm_val(resolved[0]),
                              _norm_val(resolved[1])))
            elif name == "PositionFree":
                conds.append(("free", _norm_val(resolved[0]),
                              resolved[1] if len(resolved) > 1 else None))
            else:
                conds.append((name, tuple(_norm_val(r) for r in resolved)))
        return conds

    def __repr__(self):
        return f"{self.schema.name}{self.params}"

    def __str__(self):
        return self.__repr__()


# --- Effect functions ---

def _set_var(new_vars, params):
    var_name, value = params[0], params[1]
    new_vars[var_name] = _to_array(value)


def _set_none(new_vars, params):
    var_name = params[0]
    new_vars[var_name] = None


def _holding_to_none(new_vars, params):
    new_vars['vh'] = None


def _set_holding(new_vars, params):
    obj_name = params[0]
    new_vars['vh'] = obj_name


def _to_array(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return np.array(v).flatten()
    return v


# ========== Precondition builders ==========

def _pre_at_robot(q_name):
    return (_at_robot, [q_name])

def _pre_hand_empty():
    return (_hand_empty, [])

def _pre_holding(obj_name):
    return (_holding, [obj_name])

def _pre_at(obj_name, pose_name):
    return (_at, [obj_name, pose_name])

def _pre_reachable(from_name, to_name):
    return (_reachable, [from_name, to_name])

def _pre_position_free(pose_name, skip_obj_name):
    return (_position_free, [pose_name, skip_obj_name])

def _pre_near(from_name, to_name):
    return (_near, [from_name, to_name])


# ========== Effect builders ==========

def _eff_set_var(var_name, val_name):
    return (_set_var, [var_name, val_name])

def _eff_set_holding(obj_name):
    return (_set_holding, [obj_name])

def _eff_set_none(var_name):
    return (_set_none, [var_name])

def _eff_clear_holding():
    return (_holding_to_none, [])


# ========== Schema definitions (EAS) ==========

PICK_SCHEMA = ActionSchema(
    "Pick",
    ["obj", "pose", "config", "grasp"],
    [
        _pre_at_robot("config"),
        _pre_hand_empty(),
        _pre_at("obj", "pose"),
        _pre_near("config", "pose"),
    ],
    [
        _eff_set_holding("obj"),
        _eff_set_none("obj"),
    ]
)

PLACE_SCHEMA = ActionSchema(
    "Place",
    ["obj", "pose", "config", "grasp"],
    [
        _pre_at_robot("config"),
        _pre_holding("obj"),
        _pre_near("config", "pose"),
        _pre_position_free("pose", "obj"),
    ],
    [
        _eff_set_var("obj", "pose"),
        _eff_clear_holding(),
    ]
)

MOVE_SCHEMA = ActionSchema(
    "Move",
    ["from_config", "to_config"],
    [
        _pre_at_robot("from_config"),
        _pre_reachable("from_config", "to_config"),
    ],
    [
        _eff_set_var("vr", "to_config"),
    ]
)
