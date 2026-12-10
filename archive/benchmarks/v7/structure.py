"""Frozen nested conditional generator reused by RCA v8."""

import numpy as np

from benchmarks.v65 import problems


def nested(split):
    rng = np.random.default_rng(np.random.SeedSequence([59, 97, split]))
    x = rng.integers(-5, 6, (problems.SIZES[split], 14), dtype=np.int32)
    second = np.where(x[:, 3] > 1, 1.5 * x[:, 5] - .5 * x[:, 2], -x[:, 5] + .25 * x[:, 2])
    other = .75 * np.abs(x[:, 5] - x[:, 2]) + .5 * x[:, 11]
    y = np.where(x[:, 9] > 0, second, other)
    return x, y + rng.normal(0, .65, len(x))

