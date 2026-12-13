"""Compare discovery of a novel affine binding with and without inherited relations."""
from dataclasses import replace
import json

import numpy as np

from v9_py.src.objectives.squared_error import SquaredError
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.squaring import squaring_task
from v9_py.tasks.__main__ import inherited_knowledge


def task(slope, *, inherited=None, noisy=False):
    base = squaring_task()
    x, v = np.array([-2., -1., 0., 1., 2.]), np.array([-3., -1., 0., 1., 3.])
    intercept = slope + 3.
    targets = slope*v + intercept
    if noisy:
        targets[2] += .125
    return replace(base, inherited_language=inherited, objective=SquaredError(0.), budget=Budget(work=70),
                   fit=replace(base.fit, inputs=x, targets=slope*x + intercept),
                   verification=replace(base.verification, inputs=v, targets=targets))


language = None
for slope in (2., 3., 4.):
    language = RCA(task(slope, inherited=language)).run().language
related = RCA(task(5., inherited=inherited_knowledge(language, "abstract"), noisy=True)).run().language
for i in range(3):
    modes = ("fresh", "abstract") if i % 2 == 0 else ("abstract", "fresh")
    for mode in modes:
        telemetry = Telemetry()
        engine = RCA(task(6., inherited=inherited_knowledge(related, mode), noisy=True), telemetry=telemetry)
        state = engine.run()
        print(json.dumps({"trial": i+1, "mode": mode, "program": repr(state.program), "rank": state.rank,
                          "telemetry": telemetry.report()}))
