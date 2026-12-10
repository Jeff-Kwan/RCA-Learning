"""Run the first RCA scaffold task with python -B -m v9_py.task.negation."""

import numpy as np

from ..src.objectives.exact_boolean import ExactBoolean
from ..src.primitives.boolean import BOOLEAN, boolean
from ..src.representation import Application, Assessment, Input, Observations, ObservationScope
from ..src.scheduler import Budget
from ..src.workflow import RCA, Task
from .costs import StructuralCosts


def negation_task(budget: Budget = Budget(work=2)) -> Task:
    fit = np.array([False, True, True, False])
    verification = np.array([True, False, False, True, False, True])
    return Task(
        input_type=BOOLEAN,
        target_type=BOOLEAN,
        output_type=BOOLEAN,
        fit=Observations(ObservationScope("fit"), fit, np.logical_not(fit)),
        verification=Observations(ObservationScope("verification"), verification,
                                  np.logical_not(verification)),
        language=(boolean,),
        objective=ExactBoolean(),
        budget=budget,
        costs=StructuralCosts(),
        initial_program=Input(BOOLEAN),
    )


def main() -> None:
    task = negation_task()
    engine = RCA(task)
    state = engine.run()
    assert isinstance(state.program, Application) and state.program.definition == "not"
    assert isinstance(state.program.arguments[0], Input)
    assessment, = (item for item in state.evidence if isinstance(item, Assessment))
    assert assessment.scope == task.verification.scope and assessment.root is state.program
    assert state.revision == 1
    print(f"Learned not(input) at revision {state.revision} in {engine.budget.services} services.")
    for observations in (task.fit, task.verification):
        predicted = engine.observe(state.program, observations.scope).values
        assert np.array_equal(predicted, observations.targets)
        baseline = np.count_nonzero(observations.inputs == observations.targets)
        print(f"{observations.scope.partition}: {baseline}/{predicted.size} to {predicted.size}/{predicted.size} exact.")

    expired = negation_task(Budget(cpu=0))
    engine = RCA(expired)
    state = engine.run()
    assert state.program is expired.initial_program and state.revision == 0
    assert engine.budget.services == 0
    print("Expired CPU budget: returned the input incumbent at revision 0.")


if __name__ == "__main__":
    main()
