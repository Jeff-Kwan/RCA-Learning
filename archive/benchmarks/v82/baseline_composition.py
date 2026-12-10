"""Reproduce the final v8.1 conditional client and intervene one stage at a time."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import captures, observations
from rca import approximate, construction, requirements
from rca.context import LocalRequirement, Move, Site, fit_constant
from rca.incremental import Partition
from rca.library import Library
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, subterms, term, to_data


def inputs():
    protocol_path = Path("results/v8/language_transfer_protocol.json")
    archive_path = Path("results/v8/language_transfer_archives.json")
    protocol = read_json(protocol_path)
    task = next(item for item in protocol["clients"] if item["name"] == "conditional")
    return protocol_path, archive_path, protocol, task


def motifs(task):
    return tuple(term("absdiff", *(term("at", i) for i in sorted(pair))) for pair in task["terms"])


def definitions_for(terms):
    """Provision only concrete executable definitions with no fitted coefficients."""
    library = Library()
    for node in terms:
        library.retain(node, "supplied-concrete")
    return library.snapshot()


def make_library(protocol, archive, task, mode):
    supplied = [protocol["supplied_abstraction"]] if mode in ("supplied", "distractors") else ()
    definitions = archive if mode == "distractors" else definitions_for(motifs(task)) if mode in ("concrete", "concrete-pool") else ()
    return Library.restore(definitions, abstractions=supplied)


def trace_v81(protocol, archive, task, mode, allowance):
    """Observe the old implementation, with optional direct operand availability."""
    targets = motifs(task)
    target_index = {term("absdiff", *t.args[::direction]): i
                    for i, t in enumerate(targets) for direction in (-1, 1)}
    counts = Counter()
    examples = {}
    library = make_library(protocol, archive, task, mode)

    @lru_cache(maxsize=1024)
    def mask(node):
        bits = 0
        for child in subterms(node):
            if child in target_index:
                bits |= 1 << target_index[child]
            if bits == 3:
                break
        return bits

    def stage(name, nodes=(), *, detail=None, exact=False):
        counts[name] += 1
        present = 0
        for node in nodes:
            if node is not None:
                present |= (1 << target_index[node]) if exact and node in target_index else 0 if exact else mask(node)
        if present:
            counts[f"{name}_first"] += bool(present & 1)
            counts[f"{name}_second"] += bool(present & 2)
            counts[f"{name}_both"] += present == 3
            key = f"{name}_{present}"
            if key not in examples:
                examples[key] = detail

    materialize = approximate.ApproximateSearch.materialize
    basis = construction._Work.basis
    work = construction.Construction.work
    value = Partition.value
    compare = approximate.ApproximateSearch.compare
    original_move = construction._Work.move
    local_fit = LocalRequirement.fit

    def materialize_probe(self, resource, context):
        computed = materialize(self, resource, context)
        stage("acquired_work", computed, detail={"site": context.site.path, "arity": len(computed)})
        return computed

    def basis_probe(self):
        available = basis(self)
        stage("primitive_basis", available, exact=True,
              detail={"site": self.site.path, "ordinary_cap": len(available)})
        if mode == "concrete-pool":
            # The controlled intervention makes the two existing definitions
            # eligible in every ordinary work unit without proposing a gate.
            available = list(dict.fromkeys((*targets, *available)))
        stage("eligible_basis", available, exact=True, detail={"site": self.site.path})
        return available

    def value_probe(self, node, rows=None):
        if node in target_index:
            name = "cached_target_hit" if rows is None and node in self.cache else "target_evaluation"
            stage(name, (node,), exact=True, detail={"rows": len(self.x if rows is None else rows)})
        return value(self, node, rows)

    def sources(move):
        return (*(move.source if isinstance(move.source, tuple) else (move.source,)), move.guard)

    def move_probe(self, *args, **kw):
        candidate = original_move(self, *args, **kw)
        stage(f"hypothesis_{candidate.method}", sources(candidate), detail={"site": self.site.path})
        stage("hypotheses", sources(candidate), detail={"operation": candidate.method})
        return candidate

    def fit_probe(self, move):
        result = local_fit(self, move)
        stage("fitting_trials", sources(move), detail={"method": move.method})
        if result is not None:
            stage("fitted_candidate_ast", (result,), detail={"method": move.method})
            stage("fitted_structure", sources(move), detail={"method": move.method})
        return result

    def work_probe(self, name, search, site, level, context, cap, operands=None):
        result = work(self, name, search, site, level, context, cap, operands)
        counts[f"serviced_{name}"] += 1
        if any(mask(n) == 3 for n in (operands or ())):
            counts[f"service_{name}_joint_source"] += 1
        return result

    def compare_probe(self, member, site, move, expression):
        active = sources(move)
        stage("compared_edits", active, detail={"method": move.method})
        proposal = compare(self, member, site, move, expression)
        if proposal is not None:
            stage("comparative_survivors", active,
                  detail={"method": move.method, "delta": proposal.comparison.mean})
        return proposal

    x, y = zip(*(observations(protocol, task, i) for i in range(4)), strict=True)
    with ExitStack() as stack:
        for obj, name, fn in (
            (approximate.ApproximateSearch, "materialize", materialize_probe),
            (construction._Work, "basis", basis_probe),
            (construction._Work, "move", move_probe),
            (construction.Construction, "work", work_probe),
            (Partition, "value", value_probe),
            (LocalRequirement, "fit", fit_probe),
            (approximate.ApproximateSearch, "compare", compare_probe),
        ):
            stack.enter_context(patch.object(obj, name, fn))
        result = approximate.learn_approx(x, y, library, task="mse", seed=protocol["seed"],
                                          seconds=allowance * 8, cpu_seconds=allowance, abstract=False,
                                          development="dynamic", verification="reject")
    root = result["program"]
    print(f"{mode} {result['cpu_seconds']:.2f} CPU s, validation MSE {result['metrics']['validation']['loss']:.4f}",
          flush=True)
    return {"mode": mode, "selected_program": to_data(root), "metrics": result["metrics"],
            "cpu_seconds": result["cpu_seconds"], "wall_seconds": result["wall_seconds"],
            "instrumented": dict(counts), "stage_examples": examples, "language": result["knowledge"],
            "agenda": result["agenda"], "target_motifs_in_selected_ast": captures((root,), task),
            "accepted": [{"id": edit["id"], "paired": edit["paired"], "promoted": edit["promoted"],
                          "method": edit["family"], "sources": edit["constructed_sources"]}
                         for edit in result["edits"]]}


def fit_branch(x, y, rows):
    features = [term("at", i) for i in range(x.shape[1])]
    pool = []
    for i, source in enumerate(features):
        slope, intercept = requirements.affine_fit(x[rows, i], y[rows])
        residual = x[rows, i] * slope + intercept - y[rows]
        pool.append((float(np.mean(residual**2)), source, slope, intercept))
    _, node, slope, intercept = min(pool, key=lambda item: item[0])
    return term("affine", node, slope, intercept)


def routed_diagnostics(protocol, task):
    xs, ys = zip(*(observations(protocol, task, i) for i in range(4)), strict=True)
    features = motifs(task)
    baseline = fit_constant("mse", ys[0])
    gate = term("lt", features[1], features[0])
    context = LocalRequirement(Site((), baseline), baseline, xs[0], ys[0],
                               compile_native(baseline).run(xs[0]), "mse")
    modes = [("constant", baseline)]
    started = process_time()
    candidates = [context.fit(Move("affine_gate", term("at", i), guard=gate)) for i in range(xs[0].shape[1])]
    best = min((n for n in candidates if n is not None), key=context.quality)
    modes.append(("correct-gate-one-shared-branch-source", best))
    one_branch_cpu = process_time() - started
    started = process_time()
    searches = []
    for comparison in (term("lt", *features), term("lt", *features[::-1]), term("equal", *features)):
        selected = compile_native(comparison).run(xs[0])
        a, b = (fit_branch(xs[0], ys[0], rows) for rows in (selected, ~selected))
        candidate = term("choose", comparison, a, b)
        comparison_score = approximate.metrics(candidate, xs[1], ys[1], "mse")
        searches.append((candidate, comparison_score, int(selected.sum()), int((~selected).sum())))
    best, _, _, _ = min(searches, key=lambda item: item[1]["objective"])
    modes.append(("supplied-pair-comparison-skeleton-independent-branch-search", best))
    two_branch_cpu = process_time() - started
    return [{"mode": name, "selected_program": to_data(root),
             "scores": {key: approximate.metrics(root, xs[i], ys[i], "mse")
                        for i, key in enumerate(("fit", "comparison", "validation", "promotion"))}}
            for name, root in modes], {
                "one_shared_branch_source_count": len(candidates),
                "one_shared_branch_cpu": one_branch_cpu,
                "two_branch_cpu": two_branch_cpu,
                "routed_candidates": [{"program": to_data(root), "comparison": m, "training_support": [a, b]}
                                      for root, m, a, b in searches],
            }


def run(output, cpu):
    output.mkdir(parents=True, exist_ok=True)
    baseline = read_json(Path("results/v81/activation/protocol.json"))
    sources = {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))}
    if baseline["learner_sources"] != sources:
        raise ValueError("Use the exact final v8.1 source snapshot to run this baseline")
    protocol_file, archive_file, protocol, task = inputs()
    archive = read_json(archive_file)["wide"]["definitions"]
    manifest = output / "baseline_composition_protocol.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    write_json(manifest, {"script_sha256": digest(Path(__file__)),
                          "conditional_task": task, "cpu_allowance": cpu, "seed": protocol["seed"],
                          "source_sha256": sources, "original_task_protocol_sha256": digest(protocol_file),
                          "generator_sha256": digest(Path("benchmarks/v8/language_transfer.py")),
                          "source_v81_activation_sha256": digest(Path("results/v81/activation/protocol.json")),
                          "archive_sha256": digest(archive_file), "environment": environment(),
                          "ordinary_conditions": ["empty", "supplied", "distractors", "concrete", "concrete-pool"],
                          "stronger_conditions": ["constant", "correct-gate-one-shared-branch-source",
                                                  "supplied-pair-comparison-skeleton-independent-branch-search"]})
    warmup = approximate.warmup()
    set_operation_costs(read_json(Path("results/v8/language_transfer.json"))["setup"]["native"]["operation_cost_us"])
    runs = [trace_v81(protocol, archive, task, mode, cpu)
            for mode in ("empty", "supplied", "distractors", "concrete", "concrete-pool")]
    completed, diagnostic = routed_diagnostics(protocol, task)
    frozen = output / "baseline_composition_frozen.json"
    write_json(frozen, {"protocol_sha256": digest(manifest), "online": runs, "direct_diagnostics": completed,
                        "fixed_structure_scoring": diagnostic})
    holdout = observations(protocol, task, 4)
    data = read_json(frozen)
    for record in (*data["online"], *data["direct_diagnostics"]):
        model = from_data(record["selected_program"])
        record["holdout"] = approximate.metrics(model, *holdout, "mse")
        print(record["mode"], record["holdout"], flush=True)
    write_json(output / "baseline_composition.json", {"frozen_sha256": digest(frozen), "warmup": warmup, **data})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82"))
    parser.add_argument("--cpu-seconds", type=float, default=4.)
    args = parser.parse_args()
    run(args.output, args.cpu_seconds)


if __name__ == "__main__":
    main()
