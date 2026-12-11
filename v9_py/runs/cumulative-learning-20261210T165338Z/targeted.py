"""Run from RCA Learning with python -B - < path/to/targeted.py."""
from dataclasses import replace
import json

import numpy as np

from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.representation import Assessment, LanguageModification
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.reuse import reuse_task
from v9_py.task.squaring import squaring_task
from v9_py.tasks.__main__ import inherited_knowledge


def power(task, shift=0.):
    x, v = task.fit.inputs + shift, task.verification.inputs - shift
    return replace(task, budget=Budget(work=100),
                   fit=replace(task.fit, inputs=x, targets=x**8),
                   verification=replace(task.verification, inputs=v, targets=v**8))


def affine(slope, inherited=None, noisy=False):
    task = squaring_task()
    x, v = np.array([-2., -1., 0., 1., 2.]), np.array([-3., -1., 0., 1., 3.])
    targets = slope*v + slope + 3.
    if noisy:
        targets[2] += .125
    return replace(task, inherited_language=inherited, objective=SquaredError(0.), budget=Budget(work=70),
                   fit=replace(task.fit, inputs=x, targets=slope*x + slope + 3.),
                   verification=replace(task.verification, inputs=v, targets=targets))


def acquire(source):
    for slope in (2., 3., 4.):
        source = RCA(affine(slope, source)).run().language
    return RCA(affine(5., source, noisy=True)).run().language, source


def measure(family, mode, task, repetition):
    telemetry = Telemetry()
    engine = RCA(task, telemetry=telemetry)
    state = engine.run()
    report = telemetry.report()
    def definition_metadata(assessment):
        definition = assessment.modification.definition
        return {"name": definition.name, "net_compression": assessment.utility,
                "witnesses": len(assessment.modification.witnesses),
                "supporting_tasks": len({w.origin.task for w in assessment.modification.witnesses if w.origin}),
                "relationships": [relation.identity for relation in definition.relations]}

    result = {
        "experiment": family, "mode": mode, "repetition": repetition,
        "rank": state.rank, "program": state.program.definition, "telemetry": report,
        "valid_proposals": [definition_metadata(a) for a in state.evidence
                            if isinstance(a, Assessment) and isinstance(a.modification, LanguageModification)],
    }
    print(json.dumps(result), flush=True)


for repetition in range(3):
    power_task = reuse_task()
    concrete = RCA(power(power_task)).run().language
    learned, witnesses = acquire(None)
    modes = ["fresh", "concrete", "abstract", "all"]
    if repetition % 2:
        modes.reverse()
    for mode in modes:
        measure("concrete_power", mode,
                replace(power(power_task, .0625), inherited_language=inherited_knowledge(concrete, mode)), repetition)
        measure("affine_admission", mode, affine(5., inherited_knowledge(witnesses, mode), noisy=True), repetition)
        measure("affine_transfer", mode, affine(6., inherited_knowledge(learned, mode), noisy=True), repetition)
