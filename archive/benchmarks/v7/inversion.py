"""Fixed-work forward versus backward construction on independent noisy observations."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter, process_time

from benchmarks.mnist.__main__ import source_hashes, use_cost_model
import numpy as np

from benchmarks.records import digest, environment, peak_rss_mib, read_json, write_json
from rca.approximate import warmup
from rca.native import compile_native
from rca.representation import evaluate, from_data, term, to_data
from rca.requirements import BooleanRequirement, ScalarRequirement, pullback

SEEDS = (59, 60, 61)
CASES = {
    "known_multiplier": {"type": "mse", "quality_threshold": .55},
    "interacting_product": {"type": "mse", "quality_threshold": .55},
    "boolean_gate": {"type": "boolean", "quality_threshold": .07},
    "conditional_gate": {"type": "mse", "quality_threshold": .55},
    "unsigned_contrast": {"type": "mse", "quality_threshold": .55},
}
OUTPUT = Path("results/v7")
COST = Path("results/v6")
WIDTH = 22
ROWS = (1536, 1024, 1024, 4096)


def sample(case, seed, split):
    """The fit, score, validation, and test draws have independent random streams."""
    code = tuple(CASES).index(case)
    rng = np.random.default_rng(np.random.SeedSequence((seed, split, code, 7)))
    x = rng.integers(-8, 9, size=(ROWS[split], WIDTH), dtype=np.int32)
    if case == "boolean_gate":
        y = np.logical_xor(x[:, 1] <= -3, x[:, 17] <= 2) ^ (rng.random(len(x)) < .035)
        return x, y
    if case == "known_multiplier":
        y = x[:, 2] * (1.75 * x[:, 17] - .6)
    elif case == "interacting_product":
        y = x[:, 4] * (1.33 * x[:, 16])
    elif case == "conditional_gate":
        yes = .8 * x[:, 2] + 1.1
        no = -.9 * x[:, 7] - .4
        y = np.where(x[:, 15] <= 1, yes, no)
    else:
        y = .9 * np.abs(x[:, 3] - x[:, 19]) + .6
    return x, y + rng.normal(0., .45, size=len(x))


def measure(timer, bucket, fn):
    wall, cpu = perf_counter(), process_time()
    result = fn()
    timer[bucket]["wall_seconds"] += perf_counter() - wall
    timer[bucket]["cpu_seconds"] += process_time() - cpu
    return result


def metric(node, x, y, task):
    plan = compile_native(node)
    out, elapsed = plan.run(x, profile=True)
    loss = np.mean(out != y if task == "boolean" else (out - y)**2)
    return {"loss": float(loss), "bytes": int(plan.size_bytes), "estimated_us": elapsed,
            "objective": float(loss + .02 * plan.size_bytes / 65536 + .02 * elapsed / 10)}


def fit_affine_forward(values, target, known):
    """Fit from the complete prediction basis, retaining the same two free parameters."""
    basis = np.column_stack((values * known, np.broadcast_to(known, values.shape)))
    return np.linalg.lstsq(basis, target, rcond=None)[0]


def thresholds(values):
    """The two constant choices and every predictor-distinct interior cut."""
    distinct = np.unique(values)
    return np.r_[np.nextafter(float(distinct[0]), -np.inf),
                 (distinct[:-1] + distinct[1:]) * .5, distinct[-1]]


def solve(case, mode, seed, fit, score, validation):
    directed = mode == "backward"
    task = CASES[case]["type"]
    quality_bound = CASES[case]["quality_threshold"]
    x, target = fit
    reads = [term("at", i) for i in range(x.shape[1])]
    timer = defaultdict(lambda: {"wall_seconds": 0., "cpu_seconds": 0.})
    count = Counter()
    winner, winning = None, None
    work_start, cpu_start = perf_counter(), process_time()
    checkpoint = None

    def derive(op, parent, known):
        count["backward_requests"] += 1
        requirement = measure(timer, "derive_requirement", lambda: pullback(op, parent, known))
        count["backward_supported" if requirement is not None else "unsupported_backward_fallbacks"] += 1
        return requirement

    def inspect(node):
        nonlocal winner, winning, checkpoint
        count["complete_candidates"] += 1
        result = measure(timer, "score_verification", lambda: metric(node, *score, task))
        if checkpoint is None and result["loss"] <= quality_bound:
            checkpoint = {"wall_seconds": perf_counter() - work_start, "cpu_seconds": process_time() - cpu_start,
                          "complete_candidates": count["complete_candidates"], "score_loss": result["loss"]}
        if winning is None or result["objective"] + 1e-10 < winning["objective"]:
            winner, winning = node, result

    def scalar_choices():
        parent = ScalarRequirement(target)
        if case == "unsigned_contrast":
            if directed:
                derive("absdiff", parent, None)
            for i, left in enumerate(reads):
                for j in range(i + 1, len(reads)):
                    count["operand_combinations"] += 1
                    values = np.abs(x[:, i] - x[:, j])
                    a, b = measure(timer, "fit_parameters", lambda: fit_affine_forward(values, target, 1.))
                    source = term("absdiff", left, reads[j])
                    count["analytically_fitted_parameters"] += 2
                    yield term("affine", source, a, b)
            return

        anchored = case == "known_multiplier"
        anchors = (2,) if anchored else range(len(reads) - 1)
        for i in anchors:
            known = x[:, i].astype(float)
            requirement = derive("mul", parent, known) if directed else None
            alternatives = range(len(reads)) if anchored else range(i + 1, len(reads))
            for j in alternatives:
                if j == i:
                    continue
                count["operand_combinations"] += 1
                fit = (lambda: requirement.fit_affine(x[:, j])) if requirement is not None else (
                    lambda: fit_affine_forward(x[:, j], target, known))
                a, b = measure(timer, "fit_parameters", fit)
                count["analytically_fitted_parameters"] += 2
                yield term("mul", reads[i], term("affine", reads[j], a, b))

    def gate_choices():
        if case == "boolean_gate":
            sibling = term("threshold", reads[1], -3.)
            known = x[:, 1] <= -3
            parent = BooleanRequirement(target, ~target)
            backward = derive("xor", parent, known) if directed else None

            def build(guard):
                return term("xor", sibling, guard)

            def forecast(mask):
                return known ^ mask

            def loss(out):
                return out != target
        else:
            yes = term("affine", reads[2], .8, 1.1)
            no = term("affine", reads[7], -.9, -.4)
            yes_values, no_values = evaluate(yes, x), evaluate(no, x)
            parent = ScalarRequirement(target)
            backward = derive("choose", parent, (yes_values, no_values)) if directed else None

            def build(guard):
                return term("choose", guard, yes, no)

            def forecast(mask):
                return np.where(mask, yes_values, no_values)

            def loss(out):
                return parent.loss(out)

        for i, read in enumerate(reads):
            values = x[:, i]
            count["operand_combinations"] += 1
            if backward is not None:
                cut = measure(timer, "fit_parameters", lambda: backward.fit_threshold(values))
                count["analytically_fitted_parameters"] += 1
                count["finite_outcomes_screened"] += 2 * len(values) if i == 0 else 0
                count["forward_cut_evaluations_avoided"] += len(thresholds(values))
            else:
                def enumerate_cuts():
                    proposed = thresholds(values)
                    return min(proposed, key=lambda choice: loss(forecast(values <= choice)).sum()), len(proposed)

                cut, tested = measure(timer, "fit_parameters", enumerate_cuts)
                count["forward_cut_evaluations"] += tested
            yield build(term("threshold", read, cut))

    iterator = gate_choices() if case.endswith("_gate") else scalar_choices()
    for candidate in iterator:
        inspect(candidate)
    wall, cpu = perf_counter() - work_start, process_time() - cpu_start
    return {"program": to_data(winner), "structural_score": winning, "validation": metric(winner, *validation, task),
            "time_to_structural_quality": checkpoint, "wall_seconds": wall, "cpu_seconds": cpu,
            "phases": dict(timer), "counts": dict(count)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_path, path = (args.output / name for name in ("inversion_frozen.json", "inversion.json"))
    if frozen_path.exists() or path.exists():
        raise FileExistsError("Choose a fresh output location for this frozen study")

    setup = warmup()
    _, cost_hash = use_cost_model(COST, setup["native"])
    records = {}
    for case in CASES:
        records[case] = []
        for seed in SEEDS:
            fit, score, validation = (sample(case, seed, split) for split in range(3))
            order = ("backward", "forward") if seed % 2 == 0 else ("forward", "backward")
            records[case].append({"seed": seed, "modes": {mode: solve(case, mode, seed, fit, score, validation)
                                                          for mode in order}})
    sources = source_hashes() | {Path(__file__).name: digest(Path(__file__))}
    frozen = {"study": CASES, "seeds": SEEDS, "partition_sizes": ROWS, "sources": sources, "versions": environment(),
              "setup": setup, "cost_model_sha256": cost_hash, "peak_rss_mib": peak_rss_mib(), "results": records}
    write_json(frozen_path, frozen)

    # Read back only the frozen winners before creating the independent test rows.
    frozen = read_json(frozen_path)
    tool_summary = {}
    for case, runs in frozen["results"].items():
        for run in runs:
            test = sample(case, run["seed"], 3)
            for record in run["modes"].values():
                record["test"] = metric(from_data(record["program"]), *test, CASES[case]["type"])
        tool_summary[case] = {mode: {
            "mean_test_loss": mean(run["modes"][mode]["test"]["loss"] for run in runs),
            "median_cpu_seconds": median(run["modes"][mode]["cpu_seconds"] for run in runs),
            "median_wall_seconds": median(run["modes"][mode]["wall_seconds"] for run in runs),
            "median_fit_cpu_seconds": median(run["modes"][mode]["phases"]["fit_parameters"]["cpu_seconds"]
                                             for run in runs),
            "median_derive_cpu_seconds": median(run["modes"][mode]["phases"].get("derive_requirement", {})
                                                .get("cpu_seconds", 0.) for run in runs),
            "threshold_hits": sum(run["modes"][mode]["time_to_structural_quality"] is not None for run in runs),
            "counts": [run["modes"][mode]["counts"] for run in runs],
        } for mode in ("forward", "backward")}
    write_json(path, frozen | {"frozen_sha256": digest(frozen_path), "summary": tool_summary})
    print(path)


if __name__ == "__main__":
    main()
