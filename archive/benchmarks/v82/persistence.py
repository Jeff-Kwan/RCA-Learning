"""Replay compatible partial search across independently improving incumbent roots."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from rca.approximate import metrics, warmup
from rca.context import LocalRequirement, Site
from rca.docking import State, moves
from rca.incremental import Partition
from rca.representation import evaluate, from_data, term, to_data
from rca.requirements import affine_fit

SEEDS = (59, 60, 61)


def rows(seed, split):
    x = np.random.default_rng(np.random.SeedSequence([821, seed, split])).integers(
        -9, 10, (1024, 24), dtype=np.int32)
    first = abs(x[:, 8] - x[:, 9])
    second = abs(x[:, 16] - x[:, 17])
    y = np.where(first > second, 1.9 * x[:, 23] + .25, -.9 * x[:, 7] - .5)
    return x, y


def search(seed, persistent):
    x, y = rows(seed, 0)
    lead = term("at", 23)
    slope, intercept = affine_fit(x[:, 23], y)
    operands = tuple(term("absdiff", term("at", 2*i), term("at", 2*i + 1)) for i in range(12))
    operands += tuple(term("at", i) for i in range(x.shape[1]))
    workspace = Partition(x)
    state = State()
    best = None
    losses, trace = [], []
    counts = Counter()
    start = process_time()
    for trial in range(12):
        # Every change moves closer to the fitted univariate least-squares
        # incumbent. The executable signature of the operands is unchanged.
        fraction = (trial + 1) / 13
        root = term("affine", lead, slope * fraction, intercept * fraction)
        current = evaluate(root, x)
        context = LocalRequirement(Site((), root), root, x, y, current, "mse", workspace)
        losses.append(float(np.mean((y - current)**2)))
        if not persistent:
            state = State()
        suggestions = moves(context, operands, state, directed=True, budget=3, counters=counts,
                            family="conditional")
        for move in suggestions:
            executable = context.fit(move)
            if executable is None:
                continue
            cost = context.quality(executable)
            if best is None or cost < best[0]:
                best = cost, executable
        visited = state.visits.get("conditional", 0)
        trace.append({"service": trial + 1, "visit": visited, "best_fit_mse": None if best is None else best[0]})
    return {"incumbent_losses": losses, "trace": trace, "cpu_seconds": process_time() - start,
            "program": to_data(best[1]), "counts": dict(counts), "cache": workspace.report()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82/development"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    warmup()
    frozen = {f"{seed}-{label}": search(seed, persistent) for seed in SEEDS
              for label, persistent in (("reset", False), ("resumed", True))}
    manifest = output / "partial_replay_frozen.json"
    write_json(manifest, frozen)
    result = read_json(manifest)
    for label, record in result.items():
        x, y = rows(int(label.split("-")[0]), 1)
        record["held_out"] = metrics(from_data(record["program"]), x, y, "mse")
    write_json(output / "partial_replay.json", {"frozen_sha256": digest(manifest), "runs": result})


if __name__ == "__main__":
    main()
