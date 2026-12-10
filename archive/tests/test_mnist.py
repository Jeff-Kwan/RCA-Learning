"""Regression checks for portable teacher weights and observed activations."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.mnist import teacher


class MnistTeacher(unittest.TestCase):
    def test_teacher_weights_and_observations_round_trip(self):
        rng = np.random.default_rng(59)
        image = rng.integers(0, 256, (3, 28, 28), dtype=np.uint8)
        model = teacher.Teacher(rng.standard_normal((784, 64), dtype=np.float32), np.zeros(64, np.float32),
                                rng.standard_normal((64, 10), dtype=np.float32), np.zeros(10, np.float32))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "teacher.npz"
            model.save(path)
            restored = teacher.Teacher.load(path)
        observed = restored.observe(image)
        np.testing.assert_equal(observed["probabilities"], model.predict(image))
        np.testing.assert_equal(observed["post_activations"], np.maximum(observed["pre_activations"], 0))
        np.testing.assert_equal(observed["labels"], observed["probabilities"].argmax(axis=1))
