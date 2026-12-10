"""Train on the bundled synthetic tasks and report separate held-out scores."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys

import numpy as np

from ..learner import error, learn
from ..library import Library
from ..representation import evaluate, from_data
from . import protocol as exact


def metrics(program, x, y):
    if program is None:
        return None
    predictions = evaluate(program, x)
    matches = predictions == y
    return {"exact": bool(matches.all()), "errors": int(np.count_nonzero(~matches)),
            "values": int(y.size), "loss": error(predictions, y)}


def run_exact(output, suites, panels, selected_seed, cpu):
    failures = []
    for panel in panels:
        for suite in suites:
            for seed, group, budget, spec in exact.groups(panel, suite, None if selected_seed is None else (selected_seed,), cpu):
                rows = exact.data(suite, seed, group, spec, range(4))
                batches = (rows,) if suite == "overlap" else ((row,) for row in rows)
                library = Library()
                for batch in batches:
                    if suite == "standalone":
                        library = Library()
                    name, x, _, _, _ = batch[0]
                    targets = tuple(row[2][:3] for row in batch)
                    kinds = tuple(row[3] for row in batch)
                    outputs, timing = learn(x[:3], targets, kinds, library,
                                            seconds=budget, wall_seconds=12 * budget, task=name)
                    for row, learned in zip(batch, outputs, strict=True):
                        name, x, y, kind, index = row
                        encoded = learned["program"]
                        program = from_data(encoded) if encoded is not None else None
                        record = {"case": name, "suite": suite, "panel": panel, "group": group, "index": index,
                                  "seed": seed, "task": kind, "cpu_budget": budget,
                                  "cpu_seconds": timing["cpu"], "wall_seconds": timing["wall"],
                                  "metrics": {split: metrics(program, values, targets)
                                              for split, values, targets in zip(
                                                  ("fit", "score", "validation"), x[:3], y[:3], strict=True)},
                                  "heldout": metrics(program, x[3], y[3]), "program": encoded,
                                  "fit_validation_exact": learned["fit_validation_exact"],
                                  "first_feasible_cpu": learned["t_exact"], "units": learned["units"],
                                  "stop": learned["stop"], "library_terms": learned["library_terms"],
                                  "reused": learned["reused"], "counts": timing["counts"],
                                  "index_bytes": timing["index_bytes"]}
                        rss = getrusage(RUSAGE_SELF).ru_maxrss
                        record["process_peak_rss_mib"] = rss / (2**20 if sys.platform == "darwin" else 1024)
                        scores = [*record["metrics"].values(), record["heldout"]]
                        if not record["fit_validation_exact"] or any(not m or not m["exact"] for m in scores):
                            failures.append((panel, suite, seed, group, budget, name))
                        output.write(json.dumps(record) + "\n")
                    output.flush()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-suite", choices=(*exact.SUITES, "all"), action="append")
    parser.add_argument("--panel", choices=(*exact.SEEDS, "all"), default="all")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-seconds", type=float)
    args = parser.parse_args()
    if args.cpu_seconds is not None and args.cpu_seconds <= 0:
        parser.error("CPU budget must be positive")
    suites = exact.SUITES if not args.exact_suite or "all" in args.exact_suite else tuple(dict.fromkeys(args.exact_suite))
    panels = tuple(exact.SEEDS) if args.panel == "all" else (args.panel,)
    runs = Path(__file__).resolve().parent.parent / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = runs / f"protocol-{stamp}.jsonl"
    with path.open("x") as output:
        failures = run_exact(output, suites, panels, args.seed, args.cpu_seconds)
    print(path)
    if failures:
        raise SystemExit(f"{len(failures)} incorrect outputs: {failures}")


if __name__ == "__main__":
    main()
