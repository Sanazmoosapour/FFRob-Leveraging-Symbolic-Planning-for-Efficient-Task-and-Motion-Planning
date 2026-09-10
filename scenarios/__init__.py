"""Evaluation scenarios for the FFRob TAMP implementation.

Four scenarios of increasing difficulty, all built against the existing
``world.World`` / ``state.State`` / ``planner.Planner`` interfaces.

    from scenarios import SCENARIOS, build_scenario_S1
    world = build_scenario_S1()

``SCENARIOS`` is an ordered registry mapping ``'S1'`` .. ``'S4'`` to
:class:`Scenario` records carrying the builder, the recommended sample
count and the prose rationale used by the report generator.
"""

from .definitions import (            # noqa: F401
    Scenario,
    SCENARIOS,
    build_scenario_S1,
    build_scenario_S2,
    build_scenario_S3,
    build_scenario_S4,
    describe,
)

__all__ = [
    'Scenario', 'SCENARIOS', 'describe',
    'build_scenario_S1', 'build_scenario_S2',
    'build_scenario_S3', 'build_scenario_S4',
]
