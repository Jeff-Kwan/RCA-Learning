"""Trusted local continuation state, separate from portable executable JSON."""

from hashlib import sha256
from pathlib import Path
import pickle

import numpy as np


def partition_keys(xs, ys, fit_rows=None):
    """Identify observations associated with persistent statistical evidence."""
    keys = []
    for split, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if split == 0 and fit_rows is not None:
            x, y = x[:fit_rows], y[:fit_rows]
        digest = sha256()
        for arr in (x, y):
            digest.update(repr((arr.shape, arr.dtype.str)).encode())
            digest.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
        keys.append(digest.hexdigest())
    return tuple(keys)


class LearningSession:
    """A resumable RCA session. Only load checkpoints from trusted local runs."""

    def __init__(self):
        self.search = None
        self.configuration = None
        self.observations = None
        self.fit_rows = 0

    def rollback(self):
        """Restore the protected executable with the current search frontier."""
        if self.search is not None and self.search.current is not None:
            self.search.rollback()

    def save(self, path):
        if self.search is None or self.search.current is None:
            raise ValueError("Cannot checkpoint an uninitialized session")
        path = Path(path)
        staging = path.with_name(path.name + ".tmp")
        with staging.open("wb") as handle:
            pickle.dump((1, self), handle, protocol=pickle.HIGHEST_PROTOCOL)
        staging.replace(path)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as handle:
            version, state = pickle.load(handle)
        if version != 1 or not isinstance(state, cls):
            raise ValueError("Unsupported RCA session checkpoint")
        return state
