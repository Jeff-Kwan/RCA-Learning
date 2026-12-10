"""Matched local construction work with independent fitting and scoring observations."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, environment, peak_rss_mib, read_json, write_json
from rca import fitting
from rca.construction import Allocation, mathematical_arguments
from rca.context import LocalRequirement, Site, child_at, fit_constant, loss_values
from rca.incremental import Partition
from rca.library import Library
from rca.native import compile_native, warmup
from rca.representation import evaluate, from_data, replace, term, to_data


SEEDS = (62, 63, 64)
ROWS = (1024, 768, 1024, 4096)
WIDTH = 12
WORK_UNITS, MOVES_PER_UNIT = 9, 12
CASES = {
    "affine": ("mse", .38),
    "comparison": ("boolean", .13),
    "conditional": ("mse", .53),
    "lookup": ("categorical", .65),
    "known_operand": ("mse", .38),
    "unknown_operands": ("mse", .38),
    "nested_site": ("mse", .30),
}


def observations(case, seed, split):
    sequence = np.random.SeedSequence((seed, split, tuple(CASES).index(case), 808))
    rng = np.random.default_rng(sequence)
    x = rng.integers(-8, 9, (ROWS[split], WIDTH), dtype=np.int32)
    if case == "comparison":
        return x, (x[:, 7] < x[:, 10]) ^ (rng.random(len(x)) < .025)
    if case == "lookup":
        labels = np.asarray((1, 2, 0, 1, 0))[np.digitize(x[:, 7], (-5, -1, 2, 5))]
        labels = (labels + (rng.random(len(x)) < .035)) % 3
        return x, np.eye(3)[labels]
    if case == "affine":
        signal = 2.03 * x[:, 7] + .98
    elif case == "conditional":
        signal = np.where(x[:, 3] <= 2, .7 * x[:, 7] - .4, -1.6 * x[:, 7] + 1.1)
    elif case == "known_operand":
        signal = x[:, 2] + x[:, 2] * (2.1 * x[:, 8] + .4)
    elif case == "unknown_operands":
        signal = 1.3 * x[:, 2] * x[:, 8]
    else:
        signal = np.where(x[:, 1] <= 0, np.where(x[:, 3] <= 2, .7 * x[:, 7] + 1., -2.),
                          1.5 * x[:, 0] + .3)
    return x, signal + rng.normal(0., .45, len(x))


def initial(case, y, task):
    if case == "known_operand":
        return term("affine", term("at", 2), 1., 0.), ()
    if case == "nested_site":
        outer = term("threshold", term("at", 1), 0.)
        inner = term("threshold", term("at", 3), 2.)
        inside = term("choose", inner, term("scalar", 0.), term("scalar", -2.))
        outside = term("affine", term("at", 0), 1.5, .3)
        return term("choose", outer, inside, outside), (1, 1)
    return fit_constant(task, y), ()


class FixedSite:
    """Expose the production family allocator to one controlled edit requirement."""

    shape, columns = (WIDTH,), tuple(range(WIDTH))
    conditional = True

    def __init__(self, task, y, seed, inversion):
        self.py, self.task, self.inversion = y, task, inversion
        self.counts = Counter()
        self.iteration = self.cursor = 0
        self.elite, self.origin = {}, {}
        self.library = Library()
        self.rng = np.random.default_rng(seed)

    def read(self):
        source = term("at", self.columns[self.cursor % WIDTH])
        self.cursor += 1
        return source


def measure(root, observations, task):
    x, y = observations
    plan = compile_native(root)
    output, us = plan.run(x, profile=True)
    loss = float(np.mean(loss_values(task, y, output)))
    return {"loss": loss, "objective": loss + .02 * plan.size_bytes / 65536 + .02 * us / 10,
            "size_bytes": plan.size_bytes, "estimated_us": us}


def solve(case, mode, seed, fit, score, val):
    task, quality = CASES[case]
    x, y = fit
    root, path = initial(case, y, task)
    behavior = Partition(x, capacity=4 * 2**20)
    behavior.reset(root, evaluate(root, x))
    site = Site(path, child_at(root, path))
    context = LocalRequirement(site, root, x, y, behavior.current, task, behavior)
    search = FixedSite(task, y, seed, mode != "forward_control")
    allocation = Allocation(directed=(mode != "concrete"))
    wall, cpu = perf_counter(), process_time()
    phases = defaultdict(float)
    best = incumbent = measure(root, score, task)
    winner, first_reach, seen = root, None, set()
    history = []
    for work in range(WORK_UNITS):
        search.iteration = work
        level = work % 3
        search.rng = np.random.default_rng(np.random.SeedSequence((seed, work, 31)))
        started = process_time()
        moves = allocation.propose(search, site, level, context, MOVES_PER_UNIT)
        phases["construction_cpu_seconds"] += process_time() - started
        before = best["objective"]
        for move in moves:
            if move in seen:
                continue
            seen.add(move)
            search.counts["candidate_fits"] += 1
            started = process_time()
            expression = context.fit(move)
            spent = process_time() - started
            phases["fitting_cpu_seconds"] += spent
            allocation.record(context, move, "fitting_cpu", spent)
            if expression is None or expression == site.node:
                continue
            search.counts["mathematical_arguments"] += mathematical_arguments(move, expression)
            search.counts["complete_candidate_evaluations"] += 1
            started = process_time()
            candidate = replace(root, path, expression)
            results = measure(candidate, score, task)
            phases["comparative_cpu_seconds"] += process_time() - started
            if results["objective"] < best["objective"]:
                allocation.record(context, move, "verified_gain", best["objective"] - results["objective"])
                winner, best = candidate, results
            if first_reach is None and results["loss"] <= quality:
                first_reach = {"work_unit": work + 1, "fits": search.counts["candidate_fits"],
                               "evaluations": search.counts["complete_candidate_evaluations"],
                               "cpu_seconds": process_time() - cpu, "loss": results["loss"]}
        allocation.finish(context, best["objective"] < before)
        history.append({"work_unit": work + 1, "objective": best["objective"], "loss": best["loss"],
                        "cpu_seconds": process_time() - cpu})
    return {"program": to_data(winner), "initial_program": to_data(root), "edited_path": path,
            "incumbent": incumbent, "comparative": best, "validation": measure(winner, val, task),
            "first_quality_threshold": first_reach, "learning_trace": history,
            "cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - wall,
            "phases": dict(phases), "counts": dict(search.counts), "allocation": allocation.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "construction_protocol.json"
    frozen_path = args.output / "construction_frozen.json"
    output_path = args.output / "construction.json"
    if any(path.exists() for path in (protocol_path, frozen_path, output_path)):
        raise FileExistsError("Supply a fresh output directory for the frozen study")
    sources = (Path(__file__), Path("rca/construction.py"), Path("rca/context.py"), Path("rca/requirements.py"))
    protocol = {"cases": CASES, "seeds": SEEDS, "partition_sizes": ROWS, "width": WIDTH,
                "work_units": WORK_UNITS, "moves_per_unit": MOVES_PER_UNIT,
                "selection": "lowest comparative objective within a fixed local edit requirement",
                "source_sha256": {str(path): digest(path) for path in sources}, "environment": environment()}
    write_json(protocol_path, protocol)
    warmup()
    fitting.warmup()
    runs = {}
    for case in CASES:
        runs[case] = []
        for seed in SEEDS:
            data = [observations(case, seed, split) for split in range(3)]
            order = ["compact", "concrete"] if seed % 2 == 0 else ["concrete", "compact"]
            if case in ("known_operand", "unknown_operands"):
                order.append("forward_control")
            record = {mode: solve(case, mode, seed, *data) for mode in order}
            runs[case].append({"seed": seed, "modes": record})
    write_json(frozen_path, {"protocol_sha256": digest(protocol_path), "runs": runs})
    frozen = read_json(frozen_path)
    summary = {}
    for case, records in frozen["runs"].items():
        for record in records:
            test = observations(case, record["seed"], 3)
            for run in record["modes"].values():
                run["test"] = measure(from_data(run["program"]), test, CASES[case][0])
        summary[case] = {}
        for mode in records[0]["modes"]:
            arm = [record["modes"][mode] for record in records]
            names = ("partial_hypotheses", "concrete_moves_instantiated", "concrete_source_expressions",
                     "candidate_fits", "complete_candidate_evaluations", "diagnostic_operand_evaluations",
                     "diagnostic_mathematical_arguments", "inversion_invoked", "inversion_skipped")
            summary[case][mode] = {
                "mean_test_loss": mean(r["test"]["loss"] for r in arm),
                "median_cpu_seconds": median(r["cpu_seconds"] for r in arm),
                "median_construction_cpu_seconds": median(r["phases"]["construction_cpu_seconds"] for r in arm),
                "median_fitting_cpu_seconds": median(r["phases"].get("fitting_cpu_seconds", 0.) for r in arm),
                "threshold_hits": sum(r["first_quality_threshold"] is not None for r in arm),
                "median_counts": {key: median(r["counts"].get(key, 0) for r in arm) for key in names},
            }
    write_json(output_path, {"frozen_sha256": digest(frozen_path), "protocol": protocol,
                             "summary": summary, "peak_rss_mib": peak_rss_mib(), "runs": frozen["runs"]})
    print(output_path)


if __name__ == "__main__":
    main()
