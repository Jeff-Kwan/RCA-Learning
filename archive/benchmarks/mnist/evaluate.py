"""Retrospective task metrics and cold versus warm CPU timing."""

from statistics import median
from time import perf_counter, process_time

import numpy as np

from .runtime import batches, classification, softmax


def timing():
    return perf_counter(), process_time()


def elapsed(start):
    return {"wall_seconds": perf_counter() - start[0], "cpu_seconds": process_time() - start[1]}


def cross_entropy(probability, targets):
    return float(-np.sum(targets * np.log(np.maximum(probability, 1e-30)), axis=1).mean())


def latency(predict, images):
    first = timing()
    predict(images[:1])
    first = elapsed(first)
    warm = {}
    for size, repeats in ((1, 128), (32, 32), (512, 8)):
        batch = images[:size]
        measures = []
        for _ in range(5):
            clock = timing()
            for _ in range(repeats):
                predict(batch)
            factor = 1e6 / (len(batch) * repeats)
            measures.append({key: value * factor for key, value in elapsed(clock).items()})
        warm[str(size)] = {
            "wall_us_per_example": median(m["wall_seconds"] for m in measures),
            "cpu_us_per_example": median(m["cpu_seconds"] for m in measures),
        }
    return {"first_example": first, "warm": warm}


def scored_batches(plan, images):
    outputs = []
    costs = 0.
    for part in batches(len(images)):
        output, cost = plan.run(images[part], profile=True)
        outputs.append(output)
        costs += cost * len(output)
    return np.concatenate(outputs), float(costs / len(images))


def supervision(labels, teacher_probability=None, alpha=0.):
    q = np.eye(10, dtype=np.float32)[labels]
    return q if teacher_probability is None or not alpha else (1 - alpha) * q + alpha * teacher_probability


def objective(loss, size, cost):
    return float(loss + .02 * size / (64 * 1024) + .02 * cost / 10)


def classify(plan, observations, teacher_probabilities, *, alpha=0.):
    latency_images = observations.get("test", observations["validation"]).images
    inference = latency(plan.predict, latency_images)
    metrics = {}
    for split, rows in observations.items():
        scores, cost = scored_batches(plan, rows.images)
        p = softmax(scores)
        teacher = teacher_probabilities[split]
        quality = classification(p, rows.labels)
        loss = cross_entropy(p, supervision(rows.labels, teacher, alpha))
        record = quality | {"target_cross_entropy": loss, "estimated_cpu_us": cost,
                            "regularized_objective": objective(loss, plan.size_bytes, cost)}
        if teacher is not None:
            fidelity = cross_entropy(p, teacher)
            teacher_entropy = cross_entropy(teacher, teacher)
            record |= {"teacher_agreement": float(np.mean(p.argmax(axis=1) == teacher.argmax(axis=1))),
                       "teacher_cross_entropy": fidelity, "teacher_kl": fidelity - teacher_entropy}
        metrics[split] = record
    return {"metrics": metrics, "representation_bytes": int(plan.size_bytes), "inference": inference}


def scalar(plan, observations, activations, fit_mean):
    latency_images = observations.get("test", observations["validation"]).images
    inference = latency(plan.run, latency_images)
    metrics = {}
    for split, rows in observations.items():
        values, cost = scored_batches(plan, rows.images)
        predicted = np.asarray(values).reshape(-1)
        y = activations[split]
        errors = predicted - y
        mse = np.mean(errors ** 2)
        metrics[split] = {
            "mse": float(mse), "mae": float(np.abs(errors).mean()),
            "mean_baseline_mse": float(np.mean((fit_mean - y) ** 2)),
            "mean_baseline_mae": float(np.abs(fit_mean - y).mean()),
            "estimated_cpu_us": cost, "regularized_objective": objective(mse, plan.size_bytes, cost),
        }
    return {"metrics": metrics, "representation_bytes": int(plan.size_bytes), "inference": inference}
