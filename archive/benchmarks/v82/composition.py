"""Compare semantic docking with a compatible construction control on frozen clients."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from unittest.mock import patch
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import captures, observations as archived_observations
from rca import docking as docking_module
from rca.approximate import ApproximateSearch, learn_approx, metrics, warmup
from rca.context import LocalRequirement
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, subterms, term, to_data
from .baseline_composition import inputs, make_library, motifs

MODES = ("empty", "concrete", "supplied", "distractors")
SEEDS = (59, 60, 61)
ROOT = Path("results/v82/composition")
EXTENDED = {"name": "four-motif", "width": 64, "index": 82, "noise": .45, "lag": 5,
            "rule": "composed_branches", "terms": ((18, 13), (29, 24), (37, 32), (60, 55)),
            "coefficients": (1.8, -1.4), "intercepts": (-2., 3.)}


def observations(protocol, task, split):
    if task["rule"] != "composed_branches":
        return archived_observations(protocol, task, split)
    rng = np.random.default_rng(np.random.SeedSequence([866, protocol["seed"], task["index"], split]))
    n = protocol["fit_compare_validation_promotion_test_rows"][split]
    x = rng.integers(-12, 13, (n, task["width"]), dtype=np.int32)
    left, right, yes, no = (abs(x[:, a] - x[:, b]) for a, b in task["terms"])
    a, b = task["coefficients"]
    c, d = task["intercepts"]
    return x, np.where(left > right, a * yes + c, b * no + d) + rng.normal(0., task["noise"], n)


def trial_plan(seed_list):
    conditional = [("conditional", seed, mode, docking) for seed in seed_list for mode in MODES
                   for docking in ((True, False) if mode != "empty" else (True,))]
    novel = [("novel-binding", seed, mode, True) for seed in SEEDS for mode in ("empty", "supplied", "distractors")]
    return conditional + novel


def structure(node, task):
    gate_specification = {**task, "terms": task["terms"][:2]}
    branches = []
    interactions = []
    for n in subterms(node):
        if n.op == "choose" and all(captures((n.args[0],), gate_specification)):
            branches.append(n.args[0])
        elif n.op in ("lt", "lt_seq", "equal", "add", "mul", "sub", "minimum", "maximum", "absdiff") and all(
            captures((n,), task)
        ):
            interactions.append(n)
    return {"target_motifs": captures((node,), task),
            "target_pairs_in_joint_arithmetic_or_comparison": [to_data(n) for n in interactions],
            "paired_motif_conditional_gates": [to_data(n) for n in branches]}



class TargetTrace:
    """Benchmark-only instrumentation for exact motif and conditional stage coverage."""

    def __init__(self, task):
        aliases = {term("absdiff", *node.args[::direction]): 1 << i
                   for i, node in enumerate(motifs(task)) for direction in (-1, 1)}
        pair = 3 if len(task["terms"]) >= 2 else 1
        self.resources = Counter()
        self.examples = {}

        @lru_cache(maxsize=1024)
        def mask(node):
            bits = 0
            for child in subterms(node):
                bits |= aliases.get(child, 0)
                if bits & pair == pair:
                    break
            return bits

        self.direct = aliases
        self.mask = mask
        self.pair = pair
        if task["rule"] == "gate":
            sources = [term("at", i) for i in task["branches"]]
        elif task["rule"] == "composed_branches":
            sources = list(motifs(task)[2:])
        else:
            sources = ()
        self.sources = set(sources)

    def operands(self, stage, nodes):
        started = process_time()
        bits = 0
        for node in nodes:
            bits |= self.direct.get(node, 0)
        self.record(stage, bits)
        self.resources["instrumentation_cpu_seconds"] += process_time() - started

    def record(self, stage, bits):
        self.resources[stage] += 1
        if bits & 1:
            self.resources[stage + "_first"] += 1
        if bits & 2:
            self.resources[stage + "_second"] += 1
        if bits & self.pair == self.pair:
            self.resources[stage + "_all"] += 1

    def candidate(self, stage, move, result=None):
        if move.guard is None:
            return
        started = process_time()
        bits = self.mask(move.guard)
        self.record(stage, bits)
        if bits & self.pair == self.pair:
            sources = move.source if isinstance(move.source, tuple) else () if move.source is None else (move.source,)
            includes_required = self.sources and self.sources <= set(sources)
            self.resources[stage + "_required_branches"] += bool(includes_required)
            self.examples.setdefault(stage, {"method": move.method, "gate": to_data(move.guard),
                                             "branch_operands": [to_data(n) for n in sources]})
            if result is not None and stage == "compared_survivor_gate":
                self.examples[stage].setdefault("comparative_delta", result.comparison.mean)
        self.resources["instrumentation_cpu_seconds"] += process_time() - started

    def install(self, stack):
        orig_materialize = ApproximateSearch.materialize
        orig_numeric_gates = docking_module._numeric_gates
        orig_fit = LocalRequirement.fit
        orig_compare = ApproximateSearch.compare

        def materialize(search, resource, context):
            nodes = orig_materialize(search, resource, context)
            self.operands("retrieved_and_materialized_work", nodes)
            return nodes

        def gates(nodes, *args, **kwargs):
            self.operands("eligible_conditional_operand_pool", nodes)
            result = orig_numeric_gates(nodes, *args, **kwargs)
            started = process_time()
            for node in result:
                self.record("gate_partial", self.mask(node))
            self.resources["instrumentation_cpu_seconds"] += process_time() - started
            return result

        def fitted(context, move):
            self.candidate("investigated_gate", move)
            node = orig_fit(context, move)
            if node is not None:
                self.candidate("fitted_gate", move)
            return node

        def compared(search, member, site, move, expression):
            self.candidate("compared_gate", move)
            proposal = orig_compare(search, member, site, move, expression)
            if proposal is not None:
                self.candidate("compared_survivor_gate", move, proposal)
            return proposal

        for obj, name, fn in (
            (ApproximateSearch, "materialize", materialize),
            (docking_module, "_numeric_gates", gates),
            (LocalRequirement, "fit", fitted),
            (ApproximateSearch, "compare", compared),
        ):
            stack.enter_context(patch.object(obj, name, fn))


def train(protocol, task, seed, mode, docking, archive, cpu, development):
    spec = protocol | {"seed": seed}
    started = perf_counter(), process_time()
    xs, ys = zip(*(observations(spec, task, i) for i in range(4)), strict=True)
    language = make_library(protocol, archive, task, mode)
    trace = TargetTrace(task)
    with ExitStack() as stack:
        trace.install(stack)
        model = learn_approx(xs, ys, language, task="mse", started=started, seed=seed, abstract=False,
                             name=f"composition-{task['name']}-{seed}-{mode}-{docking}",
                             seconds=cpu * 8, cpu_seconds=cpu, verification="reject",
                             development=development, docking=docking)
    root = model.pop("program")
    distinct = structure(root, task)
    antecedents = []
    stages = Counter()
    for edit in model["edits"]:
        sources = [from_data(s) for s in edit.get("constructed_sources", ())]
        if sources and all(captures(sources, task)):
            stages["accepted_edits_with_all_motifs"] += 1
            if edit.get("promoted"):
                stages["promoted_edits_with_all_motifs"] += 1
            antecedents.append({k: edit[k] for k in ("id", "family", "constructed_sources", "paired", "promoted")
                                if k in edit})
    print(task["name"], seed, mode, docking, f"{model['cpu_seconds']:.2f}s CPU",
          f"validation MSE {model['metrics']['validation']['loss']:.4f}",
          f"motifs {distinct['target_motifs']}, joint guards {len(distinct['paired_motif_conditional_gates'])}",
          flush=True)
    return root, {"task": task["name"], "mode": mode, "docking": docking, "seed": seed,
                  "selected_ast": distinct, "target_edit_stages": dict(stages),
                  "accepted_target_compositions": antecedents, "target_funnel": dict(trace.resources),
                  "target_funnel_examples": trace.examples, **model}


def run(output, cpu, seeds, development, extended=False):
    output.mkdir(exist_ok=True, parents=True)
    destination = output / "protocol.json"
    if destination.exists():
        raise FileExistsError(destination)
    protocol_file, archive_file, data, _ = inputs()
    archive = read_json(archive_file)["wide"]["definitions"]
    trial_ids = trial_plan(seeds)
    tasks = {task["name"]: task for task in data["clients"]}
    if extended:
        tasks[EXTENDED["name"]] = EXTENDED
        trial_ids = [(EXTENDED["name"], seeds[0], mode, docking) for mode in MODES
                     for docking in ((True, False) if mode == "concrete" else (True,))]
    write_json(destination, {
        "protocol_sha256": digest(protocol_file), "archives_sha256": digest(archive_file),
        "v81_activation_sha256": digest(Path("results/v81/activation/protocol.json")),
        "generator_sha256": digest(Path("benchmarks/v8/language_transfer.py")),
        "script_sha256": digest(Path(__file__)), "sources": {p.as_posix(): digest(p) for p in
                                                            sorted(Path("rca").glob("*.py"))},
        "task": {k: tasks[k] for k in sorted({name for name, *_ in trial_ids})}, "arms": trial_ids,
        "cpu_allowance": cpu, "wall_factor": 8, "development": development, "environment": environment(),
        "control": "Both arms use the ordinary typed language and acquired definitions. Only docking is toggled.",
        "partitions": data["fit_compare_validation_promotion_test_rows"],
    })
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    frozen = []
    for task, seed, mode, docking in trial_ids:
        root, report = train(data, tasks[task], seed, mode, docking, archive, cpu, development)
        prefix = output / f"{task}-{seed}-{mode}-{'docking' if docking else 'compatible'}"
        prefix.mkdir()
        model, trace = prefix / "model.json", prefix / "trace.json"
        write_json(model, {"task": "mse", "program": to_data(root)})
        write_json(trace, report)
        (prefix / "README.md").write_text(f"# {prefix.name}\n\n[Executable](model.json) and [training trace](trace.json).\n")
        frozen.append({"config": [task, seed, mode, docking],
                       "model": {"path": str(model.relative_to(output)), "sha256": digest(model)},
                       "trace": {"path": str(trace.relative_to(output)), "sha256": digest(trace)}})
    manifest = output / "frozen.json"
    write_json(manifest, {"protocol_sha256": digest(destination), "trials": frozen})
    trials = []
    for record in read_json(manifest)["trials"]:
        task, seed, mode, docking = record["config"]
        for item in ("model", "trace"):
            assert digest(output / record[item]["path"]) == record[item]["sha256"]
        root = from_data(read_json(output / record["model"]["path"])["program"])
        report = read_json(output / record["trace"]["path"])
        x, y = observations(data | {"seed": seed}, tasks[task], 4)
        heldout = metrics(root, x, y, "mse")
        pairs = report["selected_ast"]["paired_motif_conditional_gates"]
        gate_alignment = []
        if tasks[task]["rule"] in ("gate", "composed_branches") and pairs:
            left, right = (compile_native(n).run(x) for n in motifs(tasks[task])[:2])
            target = left > right
            for gate in pairs:
                found = compile_native(from_data(gate)).run(x)
                rate = float(np.mean(found == target))
                gate_alignment.append({"gate": gate, "agreement_up_to_branch_order": max(rate, 1 - rate)})
        trials.append({k: report[k] for k in ("task", "seed", "mode", "docking", "metrics", "cpu_seconds",
                                               "wall_seconds", "counts", "selected_ast", "target_edit_stages",
                                               "accepted_target_compositions", "knowledge", "composition",
                                               "target_funnel", "target_funnel_examples")
                       if k in report} | {"heldout": heldout, "paired_gate_alignment": gate_alignment})
    write_json(output / "composition.json", {"frozen_sha256": digest(manifest), "warmup": setup, "trials": trials})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cpu-seconds", type=float, default=4.)
    parser.add_argument("--conditional-seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--development", choices=("greedy", "nonmonotonic", "dynamic"), default="nonmonotonic")
    parser.add_argument("--extended", action="store_true", help="Use only the frozen four-motif extension.")
    args = parser.parse_args()
    run(args.output, args.cpu_seconds, args.conditional_seeds, args.development, args.extended)


if __name__ == "__main__":
    main()
