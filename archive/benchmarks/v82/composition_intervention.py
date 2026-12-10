"""Isolate the operand shortlist after a failed conditional run."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from benchmarks.v8.language_transfer import observations
from rca.approximate import metrics, warmup
from rca.context import LocalRequirement, Site
from rca.docking import State, _numeric_gates, moves
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, term, to_data
from .baseline_composition import inputs, motifs
from .composition import TargetTrace

FAILURES = ((59, "supplied"), (59, "distractors"), (60, "concrete"))
VISITS = 6


def rewind(task, spec, root, operands):
    x, y = observations(spec, task, 0)
    rank_rng = np.random.default_rng(np.random.SeedSequence([769, spec["seed"]]))
    rows = rank_rng.permutation(len(y))[:512]
    trace = TargetTrace(task)
    x, y = x[rows], y[rows]
    state, counters = State(), Counter()
    site = Site((), root)
    context = LocalRequirement(site, root, x, y, compile_native(root).run(x), "mse")
    comparative = observations(spec, task, 1)
    best = metrics(root, *comparative, "mse")
    original = best.copy()
    selected = root
    examined = []
    start = process_time()
    for visit in range(VISITS):
        proposed = moves(context, operands, state, directed=True, budget=4, counters=counters, family="conditional")
        gates = _numeric_gates(operands, visit)
        for gate in gates:
            trace.record("proposed_gate_sketch", trace.mask(gate))
        for move in proposed:
            trace.candidate("investigated_move", move)
            candidate = context.fit(move)
            if candidate is None:
                continue
            trace.candidate("completed_move", move)
            summary = metrics(candidate, *comparative, "mse")
            pilot_sse = context.quality(candidate)
            compared = summary["objective"] - original["objective"]
            examined.append({"form": to_data(candidate), "comparative": summary,
                             "pilot_loss": pilot_sse, "comparative_delta_from_parent": compared,
                             "both_target_gate_operands": bool(trace.mask(move.guard) & 3 == 3),
                             "branch_operands": [to_data(n) for n in move.source]})
            if summary["objective"] < best["objective"]:
                best, selected = summary, candidate
    return {"parent_comparative": original, "selected_comparative": best, "selected_program": to_data(selected),
            "procedural_counts": dict(counters), "target_funnel": dict(trace.resources),
            "target_funnel_examples": trace.examples, "candidate_scores": examined,
            "investigation_cpu_seconds": process_time() - start}


def run(output, prior):
    output.mkdir(parents=True, exist_ok=True)
    precommit = output / "protocol.json"
    if precommit.exists():
        raise FileExistsError(precommit)
    previous, _, protocol, task = inputs()
    primary = prior / "frozen.json"
    source_protocol = read_json(prior / "protocol.json")
    current = {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))}
    if current != source_protocol["sources"]:
        raise ValueError("Use the exact production snapshot used for the B comparisons")
    scoped = [trial for trial in read_json(primary)["trials"]
              if trial["config"][0] == "conditional" and tuple(trial["config"][1:3]) in FAILURES
              and trial["config"][-1]]
    write_json(precommit, {"primary_frozen_sha256": digest(primary), "task_protocol_sha256": digest(previous),
                           "primary_configurations": [arm["config"] for arm in scoped],
                           "num_visits": VISITS, "pilot_rows": 512, "cpu_bound": "fixed work, 4 moves per visit",
                           "availability_control": "Identical set of 22 derived int operands and 64 raw reads; only order differs.",
                           "sources": current, "script_sha256": digest(Path(__file__))})
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    runs = []
    for arm in scoped:
        _, seed, mode, _ = arm["config"]
        path = prior / arm["model"]["path"]
        assert digest(path) == arm["model"]["sha256"]
        root = from_data(read_json(path)["program"])
        numerical = tuple(term("at", i) for i in range(task["width"]))
        target = motifs(task)
        rng = np.random.default_rng(np.random.SeedSequence([856, seed]))
        pool = {}
        while len(pool) < 20:
            i, j = sorted(rng.choice(len(numerical), size=2, replace=False))
            node = term("absdiff", numerical[i], numerical[j])
            if node not in target:
                pool[node] = None
        observed = protocol | {"seed": seed}
        for form, operands in (("pair-first", (*target, *pool, *numerical)),
                               ("pair-last", (*pool, *target, *numerical))):
            result = rewind(task, observed, root, operands)
            runs.append({"seed": seed, "condition": mode, "form": form,
                         "supplied_operands": [to_data(n) for n in operands], **result})
            print(seed, mode, form, result["selected_comparative"]["loss"], flush=True)
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(precommit), "runs": runs})
    for item in runs:
        x, y = observations(protocol | {"seed": item["seed"]}, task, 4)
        item["heldout"] = metrics(from_data(item["selected_program"]), x, y, "mse")
    write_json(output / "intervention.json", {"frozen_sha256": digest(frozen), "warmup": setup, "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82/composition_intervention"))
    parser.add_argument("--primary", type=Path, default=Path("results/v82/composition"))
    args = parser.parse_args()
    run(args.output, args.primary)


if __name__ == "__main__":
    main()
