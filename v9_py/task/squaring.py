"""Learn a square from noisy observations with python -B -m v9_py.task.squaring."""

import numpy as np

from ..src.objectives.squared_error import SquaredError
from ..src.primitives.real import REAL, real
from ..src.representation import Application, Assessment, Input, Observations, ObservationScope
from ..src.scheduler import Budget
from ..src.workflow import RCA, Task
from .costs import StructuralCosts


def squaring_task() -> Task:
    rng = np.random.default_rng(59)

    def observations(partition: str) -> Observations:
        inputs = rng.uniform(-2, 2, size=64)
        targets = np.square(inputs) + rng.normal(0, 0.02, size=inputs.size)
        return Observations(ObservationScope(partition), inputs, targets)

    return Task(
        input_type=REAL,
        target_type=REAL,
        output_type=REAL,
        fit=observations("fit"),
        verification=observations("verification"),
        language=(real,),
        objective=SquaredError(target_mse=0.001),
        budget=Budget(work=2),
        costs=StructuralCosts(),
        initial_program=Input(REAL),
    )


def main() -> None:
    task = squaring_task()
    engine = RCA(task)
    state = engine.run()
    assert isinstance(state.program, Application) and state.program.definition == "mul"
    assert len(state.program.arguments) == 2 and all(isinstance(arg, Input) for arg in state.program.arguments)
    assessment, = (item for item in state.evidence if isinstance(item, Assessment))
    assert assessment.scope == task.verification.scope and assessment.root is state.program
    assert state.revision == 1 and task.objective.satisfied(state.rank)
    print(f"Learned mul(input, input) at revision {state.revision} in {engine.budget.services} services.")
    for observations in (task.fit, task.verification):
        predicted = engine.observe(state.program, observations.scope).values
        before = task.objective.loss(observations.inputs, observations.targets).mean()
        after = task.objective.loss(predicted, observations.targets).mean()
        print(f"{observations.scope.partition}: MSE {before:.6f} to {after:.6f} ({len(predicted)} rows).")


if __name__ == "__main__":
    main()
