"""Frozen generators for the conditional and transfer comparisons."""

import numpy as np

SEED = 59
SIZES = (4096, 1024, 1024, 4096)
DONORS = ((0, 4), (2, 4), (4, 4), (6, 4))
CLIENTS = ((1, 4), (5, 4), (7, 4), (1, 2), (6, 6))


def structural(index, split):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 50, index, split]))
    x = rng.integers(-5, 6, (SIZES[split], 8), dtype=np.int32)
    y = np.where(x[:, 5] > 1, 1.7 * x[:, 2], -.65 * x[:, 2]) + .32 * x[:, 7]
    return x, y + rng.normal(0, .65, len(x))


def transfer(index, split, donor):
    begin, difference = (DONORS if donor else CLIENTS)[index]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 70 + donor, index, split]))
    x = rng.integers(-6, 7, (SIZES[split], 14), dtype=np.int32)
    y = 1.5 * np.abs(x[:, begin + difference] - x[:, begin])
    return x, y + rng.normal(0, .5, len(x))
