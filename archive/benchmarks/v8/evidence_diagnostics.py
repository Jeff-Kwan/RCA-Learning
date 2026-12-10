"""Frozen and controlled experiments for the v8 observation policies."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from rca.evidence import AffineMoments, GroupedMoments, controlled_compare, fit_looks, paired_compare
from rca.native import compile_native, set_operation_costs, warmup
from rca.representation import from_data, term, to_data
from rca.requirements import affine_fit


SEEDS = (59, 60, 61)
FULL_SIZE = 32768
REFERENCE_SIZE = 16384
SCALE = (4096, 32768, 131072)
FROZEN_LOOKS = (256, 512, 2048)
CONTROLLED_LOOKS = (256, 512, 2048, 8192)
ALPHA = .05
TRIALS = 64
STORAGE_FACTOR = .02 / 65536
COST_FACTOR = .02 / 10
COST_MODEL = Path("results/v6/cost_model.json")


def stream(seed, split):
    return np.random.default_rng(np.random.SeedSequence((seed, split)))


def frozen_pairs():
    x = term("at", 0)
    rare = term("threshold", term("at", 1), 0.)
    prior = term("scalar", 0.)
    correct = term("affine", x, .8, 0.)
    near = term("affine", x, .78, 0.)
    # Rare candidates differ from their parent only on the rare route. The
    # mixed candidate changes the common route as well, so support alone cannot
    # protect the comparison from a misleading initial sample.
    return {
        "large_gain": (prior, correct),
        "large_harm": (prior, term("affine", x, -.4, 0.)),
        "small_gain": (near, correct),
        "small_harm": (correct, near),
        "near_equal": (correct, term("affine", x, .8001, 0.)),
        "identical": (correct, correct),
        "rare_gain": (correct, term("choose", rare, term("affine", x, .8, 8.), correct)),
        "rare_harm": (correct, term("choose", rare, term("affine", x, .8, -4.), correct)),
        "mixed_gain_and_rare_harm": (near, term("choose", rare, term("affine", x, .8, -4.), correct)),
    }


def replay_data(seed, size, split):
    rng = stream(seed, split)
    linear = rng.integers(-8, 9, size, dtype=np.int32)
    rare = rng.random(size) < .004
    x = np.column_stack([linear, (~rare).astype(np.int32)])
    return x, .8 * linear + 8. * rare + rng.normal(0., .6, size)


def replay(seed):
    x, y = replay_data(seed, REFERENCE_SIZE, 11)
    record = {}
    for name, (parent, candidate) in frozen_pairs().items():
        old, new = compile_native(parent), compile_native(candidate)

        def compare(full):
            def block(rows):
                old_predictions, old_cost = old.run(x[rows], profile=True)
                new_predictions, new_cost = new.run(x[rows], profile=True)
                loss_delta = (new_predictions - y[rows])**2 - (old_predictions - y[rows])**2
                return loss_delta, COST_FACTOR * (new_cost - old_cost)

            return paired_compare(block, len(x), looks=FROZEN_LOOKS, full=full,
                                  offset=STORAGE_FACTOR * (new.size_bytes - old.size_bytes))

        arms = {}
        for full in (False, True):
            started = process_time()
            outcome = compare(full)
            cpu = process_time() - started
            tracemalloc.start()
            try:
                compare(full)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            arms["full" if full else "progressive"] = outcome.as_dict() | {
                "cpu_seconds": cpu, "python_numpy_traced_peak_bytes": peak}
        record[name] = {"programs": {"parent": to_data(parent), "candidate": to_data(candidate)},
                        "arms": arms, "rare_rows": int(np.count_nonzero(x[:, 1] == 0))}
    return record


GROUP_COUNTS = {"lookup": 20, "correction": 32, "conditional": 6}
FIT_CASES = ("affine", *GROUP_COUNTS)


def fitting_data(seed, case, size, split):
    rng = stream(seed, split)
    x = rng.integers(-10, 11, size, dtype=np.int32)
    noise = rng.normal(size=size)
    if case == "affine":
        return x.reshape(-1, 1), 1.2 * x + 2.65 + noise * (1. + np.abs(x) * .1)
    bins = GROUP_COUNTS[case]
    group = rng.integers(0, bins, size, dtype=np.int32)
    if case == "conditional":
        rare = rng.random(size) < .013
        group *= rare
        return np.column_stack((x, group, (~rare).astype(np.int32))), np.where(rare, 2. + .5 * group, .8) + noise
    pattern = 1.6 * np.sin(group * 1.1)
    base = .43 * x if case == "correction" else 0.
    return np.column_stack((x, group)), base + pattern + noise


def freeze_fit_model(case, parameters):
    base = term("affine", term("at", 0), .43, 0.)
    if case == "affine":
        return term("affine", term("at", 0), *map(float, parameters))
    group = term("key", term("at", 1), tuple(map(float, range(1, GROUP_COUNTS[case]))))
    constants = tuple(map(float, parameters[:GROUP_COUNTS[case]]))
    lookup = term("lookup", group, constants, 0.)
    if case == "lookup":
        return lookup
    if case == "correction":
        return term("combine", base, lookup)
    guard = term("threshold", term("at", 2), 0.)
    return term("choose", guard, lookup, term("scalar", float(parameters[-1])))


def fitting_case(seed, case, size):
    x, y = fitting_data(seed, case, size, 21)
    fit_y = y - .43 * x[:, 0] if case == "correction" else y
    if case == "conditional":
        codes = np.where(x[:, 2] == 0, x[:, 1], GROUP_COUNTS[case])
    else:
        codes = x[:, 1] if case != "affine" else None
    arms = {}
    for full in (False, True):
        started = process_time()
        stages = []
        previous = None
        if case == "affine":
            stats = AffineMoments()
        else:
            count = GROUP_COUNTS[case] + int(case == "conditional")
            stats = GroupedMoments(count)
        end = 0
        for limit in fit_looks(size, full=full):
            block = slice(end, limit)
            if case == "affine":
                weights = (1. + np.abs(x[block, 0]) * .1)**-2
                if full:
                    parameters = np.array(affine_fit(x[block, 0], fit_y[block], weights))
                else:
                    stats.add(x[block, 0], fit_y[block], weights)
                    parameters = np.array(stats.fit())
                support = limit
            else:
                stats.add(codes[block], fit_y[block])
                parameters = stats.mean()
                support = int(stats.count.min())
            drift = None if previous is None else float(np.max(np.abs(parameters - previous)))
            stages.append({"observations": limit, "smallest_support": support, "parameter_drift": drift})
            end = limit
            if limit >= 2048 and support >= 24 and drift is not None and drift <= (.08 if case == "affine" else .28):
                break
            previous = parameters
        arms["full" if full else "progressive"] = {"stages": stages, "observations": end,
            "reused_statistics_rows": sum(stage["observations"] for stage in stages[:-1]),
            "parameter_values": parameters.tolist(), "fit_cpu_seconds": process_time() - started,
            "program": to_data(freeze_fit_model(case, parameters))}
    return arms


def controlled():
    record = {}
    for p in (.35, .48, .50, .52, .65):
        expected = "favorable" if p > .5 else "unfavorable" if p < .5 else "no_difference"
        arms = []
        for seed in SEEDS:
            rng = stream(seed, 31)
            sizes = []
            decisions = Counter()
            errors = 0
            for _ in range(TRIALS):
                values = 1. - 2. * (rng.random(CONTROLLED_LOOKS[-1]) < p)
                outcome = controlled_compare(lambda rows: values[rows], len(values), lower=-1., upper=1.,
                                             alpha=ALPHA, looks=CONTROLLED_LOOKS)
                sizes.append(outcome.observations)
                decisions[outcome.decision] += 1
                errors += int(outcome.decision not in (expected, "ambiguous"))
            arms.append({"seed": seed, "trials": TRIALS, "decisions": dict(decisions),
                         "errors": errors, "mean_observations": float(np.mean(sizes)),
                         "observation_counts": dict(Counter(sizes))})
        record[str(p)] = {"true_mean_difference": 1. - 2. * p, "expected": expected, "arms": arms}
    return record


def retrospective(frozen):
    for key, comparison in frozen["B1"].items():
        seed = int(key)
        x, y = replay_data(seed, REFERENCE_SIZE, 12)
        for record in comparison.values():
            independent = {}
            for role, node in record["programs"].items():
                plan = compile_native(from_data(node))
                predictions, cost = plan.run(x, profile=True)
                loss = float(np.mean((y - predictions)**2))
                independent[role] = {"mse": loss, "objective": loss + COST_FACTOR * cost + STORAGE_FACTOR * plan.size_bytes}
            record["held_out"] = independent
    for key, comparisons in (("B2", frozen["B2"]), ("B5", frozen["B5"])):
        for entry in comparisons:
            x, y = fitting_data(entry["seed"], entry["case"], REFERENCE_SIZE, 22)
            arms = entry["arms"]
            for arm in arms.values():
                plan = compile_native(from_data(arm["program"]))
                arm["held_out_mse"] = float(np.mean((y - plan.run(x))**2))
            progressive, full = arms["progressive"], arms["full"]
            entry["max_parameter_difference"] = float(np.max(np.abs(np.asarray(progressive["parameter_values"]) -
                                                                    full["parameter_values"])))
    return frozen


def run(output):
    warm = warmup()
    set_operation_costs(read_json(COST_MODEL))
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    frozen = {
        "protocol": {"seeds": SEEDS, "scoring_and_reference_rows": REFERENCE_SIZE,
                     "B1_ordering": "independent draw in representative order, no resampling within a comparison",
                     "B1_looks": FROZEN_LOOKS, "B1_tolerance": 1e-8, "B1_minimum_changed": 12,
                     "B2_rows": FULL_SIZE, "B2_minimum_fit_rows": 2048, "B2_minimum_group_support": 24,
                     "B2_parameter_stability": {"affine": .08, "grouped": .28},
                     "B3_looks": CONTROLLED_LOOKS, "B3_alpha_per_frozen_comparison": ALPHA,
                     "B3_difference_bounds": (-1., 1.), "B3_trials_per_seed_per_case": TRIALS,
                     "B3_test": "IID and frozen: old always false, new always true, label Bernoulli(p)",
                     "B5_rows": SCALE, "generator_sha256": digest(source),
                     "cost_model_sha256": digest(COST_MODEL), "environment": environment(), "setup": warm},
        "B1": {str(seed): replay(seed) for seed in SEEDS},
        "B2": [{"seed": seed, "case": case, "arms": fitting_case(seed, case, FULL_SIZE)}
               for seed in SEEDS for case in FIT_CASES],
        "B3": controlled(),
        "B5": [{"seed": seed, "case": case, "fit_partition_rows": size, "arms": fitting_case(seed, case, size)}
               for seed in SEEDS for size in SCALE for case in ("affine", "conditional")],
    }
    frozen_path = output / "evidence_frozen.json"
    write_json(frozen_path, frozen)
    result = retrospective(read_json(frozen_path)) | {"frozen_sha256": digest(frozen_path)}
    pairs = [record["arms"] for comparison in result["B1"].values() for record in comparison.values()]
    result["B1_summary"] = {"comparisons": len(pairs),
        "agreement": sum(arm["progressive"]["decision"] == arm["full"]["decision"] for arm in pairs),
        "early_decisions": sum(not arm["progressive"]["complete"] for arm in pairs),
        "incorrect_favorable": sum(arm["progressive"]["decision"] == "favorable" and
                                   arm["full"]["decision"] != "favorable" for arm in pairs),
        "incorrect_unfavorable": sum(arm["progressive"]["decision"] == "unfavorable" and
                                     arm["full"]["decision"] != "unfavorable" for arm in pairs),
        "ambiguous": sum(arm["progressive"]["decision"] == "ambiguous" for arm in pairs),
        "observations": {mode: sum(arm[mode]["observations"] for arm in pairs) for mode in ("progressive", "full")},
        "cpu_seconds": {mode: sum(arm[mode]["cpu_seconds"] for arm in pairs) for mode in ("progressive", "full")}}
    write_json(output / "evidence.json", result)
    print(result["B1_summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
