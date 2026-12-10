"""Compare grouped CPU fitting with the observation-based reference."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

from benchmarks.mnist.__main__ import data, evaluate
import numpy as np

from benchmarks.records import peak_rss_mib, read_json, write_json
from rca import fitting
from rca.approximate import warmup
from rca.context import expression_table
from rca.native import compile_native, set_operation_costs
from rca.representation import evaluate as values_of, from_data, term

ROOT = Path("results/v65")
COST = Path("results/v6/cost_model.json")
INCUMBENT = Path("results/v61/bounded/direct/history.json")


def fixture():
    observations = data.training(Path("data"), data.SEED, "full")
    history = read_json(INCUMBENT)
    incumbent = from_data(next(row["program"] for row in history if row["scheduled"] == 5.))
    plan = compile_native(incumbent)
    fit, validation = observations["fit"], observations["score"]
    target = evaluate.supervision(fit.labels).astype(np.float64)
    scored = evaluate.supervision(validation.labels).astype(np.float64)
    probabilities = fitting.softmax(plan.run(fit.images))
    baseline = plan.run(validation.images)
    rng = np.random.default_rng(data.SEED)
    sources = []
    for _ in range(48):
        y, x = map(int, rng.integers(0, 21, 2))
        h, w = map(int, rng.integers(2, 9, 2))
        sources.append(term("rect", y, x, y + h, x + w))
    items = []
    for source in sources:
        edges, codes = fitting.fit_bins(values_of(source, fit.images), 8)
        key = term("key", source, edges)
        items.append((key, codes.astype(np.int32), len(edges) + 1))
    return target, probabilities, items, incumbent, validation.images, scored, baseline


def replay(args):
    warmup()
    set_operation_costs(read_json(COST))
    target, probabilities, items, incumbent, x_score, q_score, baseline = fixture()
    fitting_cpu, fitting_wall = [], []
    kernel = fitting.compiled_correction if args.mode == "compiled" else fitting.correction
    start, cpu_start = perf_counter(), process_time()
    for _ in range(5):
        wall, cpu = perf_counter(), process_time()
        fitted = [kernel(target, probabilities, codes, size) for _, codes, size in items]
        fitting_cpu.append(process_time() - cpu)
        fitting_wall.append(perf_counter() - wall)
    base_plan = compile_native(incumbent)
    _, base_cost = base_plan.run(x_score, profile=True)
    base_ce = float(np.mean(fitting.categorical_loss(q_score, baseline)))
    prior = base_ce + .02 * base_plan.size_bytes / 65536 + .02 * base_cost / 10.
    checked = []
    for (key, _, _), rows in zip(items, fitted, strict=True):
        delta = expression_table(key, rows, np.zeros(10))
        candidate = compile_native(term("combine", incumbent, delta))
        prediction, us = candidate.run(x_score, profile=True)
        loss = float(np.mean(fitting.categorical_loss(q_score, prediction)))
        objective = loss + .02 * candidate.size_bytes / 65536 + .02 * us / 10.
        checked.append({"rows": rows.tolist(), "loss": loss, "objective": objective,
                        "accepted": objective + 1e-8 < prior, "class_predictions": prediction.argmax(axis=1).tolist()})
    return {"fitting_wall_seconds": fitting_wall, "fitting_cpu_seconds": fitting_cpu,
            "total_wall_seconds": perf_counter() - start, "total_cpu_seconds": process_time() - cpu_start,
            "peak_rss_mib": peak_rss_mib(), "candidates": checked, "mode": args.mode}


def compare(output):
    a, b = (read_json(output / f"fixed_{mode}.json") for mode in ("reference", "compiled"))
    value = objective = 0.
    for left, right in zip(a["candidates"], b["candidates"], strict=True):
        value = max(value, float(np.max(np.abs(np.asarray(left["rows"]) - right["rows"]))))
        objective = max(objective, abs(left["objective"] - right["objective"]))
        np.testing.assert_array_equal(left["class_predictions"], right["class_predictions"])
        if left["accepted"] != right["accepted"]:
            raise AssertionError("Candidate acceptance differs")
    rankings = [np.argsort([c["objective"] for c in r["candidates"]]) for r in (a, b)]
    np.testing.assert_array_equal(*rankings)
    return {"candidates": len(a["candidates"]), "fit_rows": 48000, "score_rows": 6000,
            "fit_repetitions_per_process": 5, "max_logit_error": value, "max_objective_error": objective,
            "identical_class_predictions": True, "identical_ranking_and_acceptance": True,
            "timings": {r["mode"]: {"fitting_cpu_seconds_median": median(r["fitting_cpu_seconds"]),
                                    "fitting_wall_seconds_median": median(r["fitting_wall_seconds"]),
                                    "total_wall_seconds": r["total_wall_seconds"],
                                    "total_cpu_seconds": r["total_cpu_seconds"],
                                    "peak_rss_mib": r["peak_rss_mib"]} for r in (a, b)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "compiled", "compare"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        write_json(args.output / "fixed_agreement.json", compare(args.output))
    else:
        write_json(args.output / f"fixed_{args.mode}.json", replay(args))


if __name__ == "__main__":
    main()
