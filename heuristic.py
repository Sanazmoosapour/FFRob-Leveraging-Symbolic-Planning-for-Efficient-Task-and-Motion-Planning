from rpg import RelaxedPlanningGraph


class FFRobHeuristic:
    """FF-style RPG heuristic over the EAS (delete-relaxed).

    Delegates to :class:`RelaxedPlanningGraph`, which implements the
    FFRob relaxed planning algorithms COMPUTE-COSTS (figure 6) and
    EXTRACT-RELAVED-PLAN (figure 8) over the conditional roadmap.

    compute() returns (h_ff, helpful_effects) where helpful_effects is
    the set of first-layer effects used to order helpful actions
    (H_FFRob,HA, section 7.4).
    """

    def __init__(self, crg, world, goals, pickup_radius=0.60,
                 place_radius=0.55):
        self.crg = crg
        self.world = world
        self.goals = goals
        self.pickup_radius = pickup_radius
        self.place_radius = place_radius
        self.rpg = RelaxedPlanningGraph(crg, world, goals,
                                        pickup_radius, place_radius)

    def compute(self, state):
        return self.rpg.compute(state)

    def h(self, state):
        return self.compute(state)[0]
