"""Cooperative wall-clock and memory guards for bounded experiment stages."""

from collections import Counter
from contextlib import contextmanager
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import peak_rss_mib


class Budget:
    def __init__(self, seconds=None, memory_mib=1024):
        self.wall_start = perf_counter()
        self.cpu_start = process_time()
        self.seconds = seconds
        self.memory_mib = memory_mib
        self.phases = {}
        self.counts = Counter()
        self.stop = None

    def remaining(self):
        return float("inf") if self.seconds is None else max(0., self.seconds - self.wall_elapsed())

    def wall_elapsed(self):
        return perf_counter() - self.wall_start

    def available(self, reserve=0.):
        if peak_rss_mib() >= self.memory_mib:
            self.stop = "memory guard"
        elif self.remaining() <= reserve:
            self.stop = "wall-clock budget"
        return self.stop is None

    @contextmanager
    def phase(self, name):
        wall, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            phase = self.phases.setdefault(name, {"wall": 0., "cpu": 0.})
            phase["wall"] += perf_counter() - wall
            phase["cpu"] += process_time() - cpu

    def record(self, completed):
        self.available()
        return {"wall_seconds": self.wall_elapsed(), "cpu_seconds": process_time() - self.cpu_start,
                "wall_limit_seconds": self.seconds, "peak_rss_mib": peak_rss_mib(),
                "memory_limit_mib": self.memory_mib, "termination": self.stop or completed,
                "phases": self.phases, "counts": dict(self.counts)}


def batches(n, size=1024):
    for start in range(0, n, size):
        yield slice(start, start + size)


def softmax(logits):
    centered = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(centered)
    return exp / exp.sum(axis=1, keepdims=True)


def classification(proba, labels):
    pred = proba.argmax(axis=1)
    truth = proba[np.arange(len(labels)), labels]
    return {"accuracy": float(np.mean(pred == labels)),
            "cross_entropy": float(-np.log(np.maximum(truth, 1e-30)).mean())}


def batched_predict(predict, images, size=1024):
    return np.concatenate([predict(images[part]) for part in batches(len(images), size)])
