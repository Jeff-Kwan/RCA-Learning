"""Exercise discovery, abstraction and subsequent reuse in the unified learner."""

from dataclasses import replace

import numpy as np

from ..src.policies import LearningPolicies
from ..src.primitives.real import real
from ..src.representation import Application
from ..src.scheduler import Budget
from ..src.workflow import RCA
from .squaring import squaring_task


class DevelopUntilReuse(LearningPolicies):
    """This experiment asks for language reuse as well as objective satisfaction."""
    def should_stop(self, state, task):
        acquired = {definition.name for definition in state.language.acquired}
        used = any(isinstance(term, Application) and term.definition in acquired
                   for _, term in state.frontier.computation.occurrences(state.program))
        return used and super().should_stop(state, task)


def reuse_task():
    task = squaring_task()
    fit_x, verify_x = np.array([.5, 1., 1.5]), np.array([.75, 1.25, 1.75])
    return replace(task, language=(replace(real, definitions=real.definitions[:1]),),
                   fit=replace(task.fit, inputs=fit_x, targets=(fit_x * fit_x)**2),
                   verification=replace(task.verification, inputs=verify_x, targets=(verify_x * verify_x)**2),
                   budget=Budget(work=300, cpu=5))


def main():
    task = reuse_task()
    engine = RCA(task, policies=DevelopUntilReuse())
    state = engine.run()
    assert engine.policies.should_stop(state, task)
    print(f"Learned {state.program!r}")
    for observations in (task.fit, task.verification):
        outputs = engine.observe(state.program, observations.scope).values
        print(f"{observations.scope.partition}: MSE {task.objective.loss(outputs, observations.targets).mean():.6g}")
    print(f"{len(state.language.acquired)} admitted definitions; {engine.budget.services} services; "
          f"{task.costs.description(state.program, engine.computation):g} structural units.")


if __name__ == "__main__":
    main()
