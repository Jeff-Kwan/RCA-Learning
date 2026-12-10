"""Causal search continuation and protected executable recovery."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rca.approximate import LearningSession, learn_approx


class Sessions(unittest.TestCase):
    def test_fixed_work_roundtrip_preserves_progress_and_allows_a_fit_append(self):
        rng = np.random.default_rng(59)
        x = rng.integers(-8, 9, (96, 5), dtype=np.int32)
        target = (3 * x[:, 2] - x[:, 3]).astype(float)
        xs = (x[:40], x[40:64], x[64:80], x[80:])
        ys = (target[:40], target[40:64], target[64:80], target[80:])
        opts = dict(task="mse", consolidation=False, seconds=15.)

        complete = LearningSession()
        expected = learn_approx(xs, ys, work_units=24, session=complete, **opts)
        partial = LearningSession()
        learn_approx(xs, ys, work_units=11, session=partial, **opts)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.pkl"
            partial.save(path)
            restored = LearningSession.load(path)
        actual = learn_approx(xs, ys, work_units=13, session=restored, **opts)
        self.assertEqual(actual["program"], expected["program"])
        self.assertEqual(restored.search.current.root, complete.search.current.root)
        self.assertEqual(restored.search.frontier.cursors, complete.search.frontier.cursors)
        self.assertEqual(restored.search.frontier.extra_cursors, complete.search.frontier.extra_cursors)
        self.assertEqual(restored.search.rng.bit_generator.state, complete.search.rng.bit_generator.state)

        new = rng.integers(-8, 9, (8, 5), dtype=np.int32)
        extra = (3 * new[:, 2] - new[:, 3]).astype(float)
        augmented = (np.concatenate((xs[0], new)), *xs[1:])
        labels = (np.concatenate((ys[0], extra)), *ys[1:])
        with self.assertRaisesRegex(ValueError, "append-only"):
            learn_approx((augmented[0][::-1], *xs[1:]), labels, work_units=1, session=restored, **opts)
        continued = learn_approx(augmented, labels, work_units=6, session=restored, **opts)
        self.assertEqual(restored.search.iteration, 30)
        self.assertEqual(restored.fit_rows, 48)
        self.assertEqual(continued["counts"]["observation_appends"], 1)
        self.assertGreaterEqual(continued["coverage"]["recipe_slots"], actual["coverage"]["recipe_slots"])


if __name__ == "__main__":
    unittest.main()
