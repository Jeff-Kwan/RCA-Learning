"""Measure transfer through ordinary and priority-assisted typed construction."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v82.baseline_composition import inputs, make_library, motifs
from benchmarks.v82.composition import structure
from benchmarks.v8.language_transfer import observations
from rca import docking
from rca.approximate import ApproximateSearch, learn_approx, metrics, warmup
from rca.context import LocalRequirement
from rca.frontier import Frontier
from rca.library import Library
from rca.native import compile_native, set_operation_costs
from rca.representation import Expr, from_data, subterms, term, to_data

MODES = ("empty", "concrete", "supplied", "distractors")
TASKS = ("novel-binding", "conditional")
AUTONOMOUS_ARCHIVE = Path("results/v82/cumulative/language.json")
TARGET_VALIDATION = {"novel-binding": .25, "conditional": .30}


def trace_nodes(value):
    if isinstance(value, Expr):
        return (value,)
    return tuple(n for n in value if isinstance(n, Expr)) if isinstance(value, (tuple, list)) else ()


class Funnel:
    def __init__(self, task):
        self.counts = Counter()
        self.examples = {}
        self.first = {}
        self.started = process_time()
        self.aliases = {term("absdiff", *node.args[::direction]): 1 << i
                        for i, node in enumerate(motifs(task)) for direction in (-1, 1)}
        self.target = (1 << len(task["terms"])) - 1
        self.remembered = 0
        self.branches = frozenset(term("at", i) for i in task.get("branches", ()))
        self.mask = lru_cache(maxsize=1024)(self.mask)

    def mask(self, node):
        if not isinstance(node, Expr):
            return 0
        seen = 0
        for n in subterms(node):
            seen |= self.aliases.get(n, 0)
            if seen == self.target:
                break
        return seen

    def record(self, stage, bits, detail=None):
        self.counts[stage] += 1
        for i in range(self.target.bit_length()):
            if bits & (1 << i):
                self.counts[f"{stage}_motif_{i}"] += 1
        if bits == self.target:
            key = stage + "_all"
            self.counts[key] += 1
            if key not in self.first:
                self.first[key] = process_time() - self.started
                if detail is not None:
                    self.examples[stage] = detail()

    def operands(self, stage, operands):
        bits = 0
        for node in operands:
            bits |= self.aliases.get(node, 0)
        self.record(stage, bits)

    def candidate(self, stage, move):
        if move.guard is not None:
            self.gate(stage, move.guard, trace_nodes(move.source))
        else:
            sources = trace_nodes(move.source)
            if len(sources) != 1:
                return
            node = sources[0]
            if node.op == "choose":
                self.gate(stage, node.args[0], node.args[1:])
            if self.target == 1:
                self.record("source_" + stage, self.mask(node), lambda: to_data(node))

    def gate(self, stage, predicate, branches=()):
        bits = self.mask(predicate)
        self.record("gate_" + stage, bits, lambda: {"gate": to_data(predicate),
                                                    "sources": [to_data(n) for n in branches]})
        if self.branches and bits == self.target:
            if predicate.op == "lt" and all(a in self.aliases for a in predicate.args):
                self.counts[f"gate_{stage}_strict_pair"] += 1
            inputs = tuple(branch.args[0] if branch.op == "affine" else branch for branch in branches)
            if self.branches.issubset(inputs):
                self.counts[f"gate_{stage}_and_both_branch_sources"] += 1

    def install(self, stack):
        reference_fit = LocalRequirement.fit
        reference_compare = ApproximateSearch.compare
        reference_moves = Frontier.moves
        reference_take_gates = Frontier.take_gates
        reference_materialize = ApproximateSearch.materialize
        reference_remember = Frontier.remember

        def fit(context, move):
            self.candidate("fit_attempt", move)
            result = reference_fit(context, move)
            if result is not None:
                self.candidate("fitted", move)
                if result.op == "choose":
                    self.gate("fitted_executable", result.args[0], result.args[1:])
            return result

        def compare(search, member, site, move, expression):
            self.candidate("comparative", move)
            result = reference_compare(search, member, site, move, expression)
            if result is not None:
                self.candidate("comparative_survivor", move)
            return result

        def moves(frontier, *args, **kwargs):
            result = reference_moves(frontier, *args, **kwargs)
            for move in result:
                self.candidate("ordinary_proposed", move)
            return result

        def take_gates(frontier, *args, **kwargs):
            result = reference_take_gates(frontier, *args, **kwargs)
            for gate in result:
                self.gate("virtual_sketch", gate)
            return result

        def materialize(search, *args, **kwargs):
            result = reference_materialize(search, *args, **kwargs)
            self.operands("retrieval_activation", result)
            return result

        def remember(frontier, node, *args, **kwargs):
            result = reference_remember(frontier, node, *args, **kwargs)
            if result:
                self.remembered |= self.aliases.get(node, 0)
                self.record("registered_operand_pool", self.remembered)
            return result

        for cls, name, wrapper in ((Frontier, "moves", moves), (Frontier, "take_gates", take_gates),
                                    (LocalRequirement, "fit", fit), (ApproximateSearch, "compare", compare),
                                    (ApproximateSearch, "materialize", materialize), (Frontier, "remember", remember)):
            stack.enter_context(patch.object(cls, name, wrapper))

        # Released v8.2 gate sketching may continue to serve as an accelerator.
        # This observes the real eligible pool and nominated gate structures.
        if reference_gates := getattr(docking, "_numeric_gates", None):
            def gates(nodes, *args, **kwargs):
                self.operands("shortcut_operand_pool", nodes)
                result = reference_gates(nodes, *args, **kwargs)
                for node in result:
                    self.gate("shortcut_sketch", node)
                return result

            stack.enter_context(patch.object(docking, "_numeric_gates", gates))


def trial_plan(seeds, selected=TASKS, *, archival=True):
    for task in selected:
        for seed in seeds:
            for mode in MODES:
                yield task, seed, mode, False
        for mode in ("empty", "supplied"):
            yield task, seeds[0], mode, True
    if archival:
        for mode in ("empty", "bound", "autonomous"):
            yield "conditional", 67, mode, False


def starting_library(protocol, archive, autonomous, task, mode):
    if mode in ("bound", "autonomous"):
        extra = autonomous["autonomous"] if mode == "autonomous" else ()
        return Library.restore(autonomous["bound"], abstractions=extra)
    return make_library(protocol, archive, task, mode)


def train(spec, task, library, arm, cpu):
    label = f"{arm[0]}-{arm[1]}-{arm[2]}-{'ordinary' if arm[3] else 'priority'}"
    starts = perf_counter(), process_time()
    xs, ys = zip(*(observations(spec, task, i) for i in range(4)), strict=True)
    before = {"definitions": library.snapshot(), "templates": library.language.snapshot()}
    trace = Funnel(task)
    with ExitStack() as stack:
        trace.install(stack)
        result = learn_approx(xs, ys, library, task="mse", seed=arm[1], name=label, abstract=False,
                              seconds=cpu * 12, cpu_seconds=cpu, started=starts, ordinary_only=arm[3])
    root = result["program"]
    selected = structure(root, task)
    qualifying = next((row for row in result["history"]
                        if row["validation"]["loss"] <= TARGET_VALIDATION[arm[0]]), None)
    first_target_checkpoint = None if qualifying is None else {
        "cpu_seconds": qualifying["cpu_seconds"], "validation": qualifying["validation"]}
    print(label, f"{result['cpu_seconds']:.2f} CPU s", f"validation {result['metrics']['validation']['loss']:.5f}",
          "motifs", selected["target_motifs"], "paired gates", len(selected["paired_motif_conditional_gates"]),
          flush=True)
    keep = ("metrics", "cpu_seconds", "wall_seconds", "counts", "phases", "composition",
            "knowledge", "termination", "peak_rss_mib", "coverage", "history", "edits")
    report = {key: result[key] for key in keep if key in result}
    report.update(label=label, config=arm, final_structure=selected, target_funnel=dict(trace.counts),
                  first_stage_cpu_seconds=trace.first, target_funnel_examples=trace.examples,
                  target_validation_checkpoint=first_target_checkpoint)
    references = {"before": before, "after": {"definitions": library.snapshot(),
                                             "templates": library.language.snapshot()}}
    return label, root, report, references


def file_record(path, output):
    return {"path": path.relative_to(output).as_posix(), "sha256": digest(path)}


def run(output, cpu, seeds, focus="all"):
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "protocol.json"
    if metadata.exists():
        raise FileExistsError(metadata)
    protocol, historical, data, _ = inputs()
    selected = {t["name"]: t for t in data["clients"] if t["name"] in TASKS}
    archive = read_json(historical)["wide"]["definitions"]
    autonomous = read_json(AUTONOMOUS_ARCHIVE)
    tasks = TASKS if focus == "all" else ("conditional",)
    arms = list(trial_plan(seeds, tasks, archival=focus == "all"))
    write_json(metadata, {
        "environment": environment(),
        "historical_task_protocol_sha256": digest(protocol), "historical_distractors_sha256": digest(historical),
        "historical_autonomous_sha256": digest(AUTONOMOUS_ARCHIVE),
        "sources": {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))},
        "harness_sha256": digest(Path(__file__)), "arms": arms, "task_details": selected,
        "partitions": data["fit_compare_validation_promotion_test_rows"],
        "comparison": "Both priority controls receive identical primitives and starting definitions within each mode.",
        "abstraction": "Disabled in client comparisons. The full study reuses archived autonomous acquisition at seed 67.",
        "validation_thresholds": TARGET_VALIDATION, "cpu_allowance": cpu, "wall_factor": 12,
    })
    setup = warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    trained = []
    for arm in arms:
        name, seed, mode, _ = arm
        task = selected[name]
        library = starting_library(data, archive, autonomous, task, mode)
        label, root, trace, language = train(data | {"seed": seed}, task, library, arm, cpu)
        directory = output / label
        directory.mkdir()
        artifacts = {key: directory / (key + ".json") for key in ("model", "training", "language")}
        write_json(artifacts["model"], {"task": "mse", "program": to_data(root)})
        write_json(artifacts["training"], trace)
        write_json(artifacts["language"], language)
        (directory / "README.md").write_text(f"# {label}\n\n[Selected executable](model.json), "
                                              "[training trace](training.json), [language](language.json).\n")
        trained.append({"config": arm, **{key: file_record(path, output) for key, path in artifacts.items()}})
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(metadata), "trials": trained})
    archived = read_json(frozen)
    assert archived["protocol_sha256"] == digest(metadata)
    reports = []
    for saved in archived["trials"]:
        name, seed, _, _ = saved["config"]
        for key in ("model", "training", "language"):
            assert digest(output / saved[key]["path"]) == saved[key]["sha256"]
        root = from_data(read_json(output / saved["model"]["path"])["program"])
        trace = read_json(output / saved["training"]["path"])
        task = selected[name]
        x, y = observations(data | {"seed": seed}, task, 4)
        trace["heldout"] = metrics(root, x, y, "mse")
        if name == "conditional":
            a, b = (compile_native(n).run(x) for n in motifs(task))
            expected = a > b
            alignments = []
            for gate in trace["final_structure"]["paired_motif_conditional_gates"]:
                actual = compile_native(from_data(gate)).run(x)
                alignment = float(np.mean(actual == expected))
                alignments.append(max(alignment, 1 - alignment))
            trace["best_exact_gate_agreement_allow_branch_swap"] = max(alignments) if alignments else None
        reports.append({k: v for k, v in trace.items() if k not in ("history", "edits")})
    write_json(output / "acquisition.json", {"frozen_sha256": digest(frozen), "warmup": setup, "trials": reports})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-seconds", type=float, default=4.)
    parser.add_argument("--seeds", type=int, nargs="+", default=(59, 60, 61))
    parser.add_argument("--focus", choices=("all", "conditional"), default="all")
    options = parser.parse_args()
    run(options.output, options.cpu_seconds, options.seeds, options.focus)


if __name__ == "__main__":
    main()
