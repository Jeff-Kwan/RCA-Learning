"""Trace the final v8 allocator and directly service one archived supplied definition.

Run this instrument on the final-v8 source snapshot, with final-v8 benchmark inputs.
The learner itself is not modified. Direct treatments are explicitly diagnostic.
"""

import argparse
from collections import Counter
from hashlib import sha256
from math import sqrt
from pathlib import Path
from time import process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_diagnostics import motif
from benchmarks.v8.language_transfer import captures, observations
from rca.abstraction import Template, normalize_witness
from rca.approximate import ApproximateSearch, SearchBudget, metrics, warmup
from rca.construction import SOURCES
from rca.context import Move, Site, fit_constant
from rca.library import Library, Selection, _node_compatible, _structurally_compatible
from rca.native import set_operation_costs
from rca.population import Population
from rca.representation import from_data, subterms, to_data


ARCHIVE = Path("results/v8")
TARGET = "novel-binding"


def known_definition(lib):
    return next(iter(lib.language.templates.values()))


def source_files():
    paths = sorted(Path("rca").glob("*.py"))
    paths += [Path("benchmarks/v8", f"{n}.py") for n in
              ("language_transfer", "language_diagnostics", "language_oracle_recheck")]
    return {p.as_posix(): digest(p) for p in paths}


def evidence(search, library, task):
    root = fit_constant(search.task, search.y[0])
    context = search.context(Site((), root), root, 512)
    template = known_definition(library)
    kinds = {root.kind, *SOURCES}
    kwargs = {"context": (context.task, context.role), "preferred": root, "max_active": 7}
    selective = library.select(kinds, search.shape, **kwargs)
    scan = Library.restore(library.snapshot(), abstractions=library.language.snapshot())
    compatible = scan.select(kinds, search.shape, mode="compatible", **kwargs)
    target = next((ref for ref in compatible.refs if ref.template is not None), None)
    if target is None:
        raise ValueError("Archived target is missing from the compatible scan")
    exact = normalize_witness(motif(*task["terms"][0]))
    legal = []
    for value in range(search.shape[0]):
        candidate = template.bind({0: value}).lower()
        if _node_compatible(candidate, search.shape):
            legal.append((value, context.relevance(candidate, context.value(candidate)), candidate))
    selected = sorted(legal, key=lambda sample: -sample[1])
    exact_position = next(i for i, (_, _, node) in enumerate(selected, 1) if normalize_witness(node) == exact)
    return target, selective, compatible, selected, exact_position


def nodes_of(edit):
    return frozenset(from_data(node) for node in edit.get("constructed_sources", ()))


def replay_allocator(x, y, protocol, task, definitions, control, cpu):
    if control == "primitive":
        library = Library()
    else:
        library = Library.restore(definitions, abstractions=[protocol["supplied_abstraction"]])
    settings = {"abstract": False, "consolidation_enabled": True, "retrieve": "selective", "population": 4}
    budget = SearchBudget(5 * cpu, cpu_seconds=cpu)
    search = ApproximateSearch(x, y, library, "mse", protocol["seed"], budget, f"activation-{control}",
                               abstract=False, population=4, evidence_policy="progressive")
    allocate = search.allocation
    choose = allocate.choose
    work = allocate._work
    trace = []
    selections = Counter()
    known_roots = {}
    pending = Counter()
    first = {}
    context_index = {}
    initial_selection = None

    def record_choice(context, available):
        key = context.root, context.site.path
        root = known_roots.setdefault(context.root, len(known_roots))
        progress = allocate.active.get(key)
        before = None if progress is None else (progress.family, progress.misses)
        if progress is not None and progress.misses >= 3:
            if (untried := tuple(name for name in available if name not in progress.visited)):
                ranked = untried
            else:
                ranked = tuple(name for name in available if name != progress.family) or available
        else:
            ranked = available
        scores = {}
        if progress is None or progress.misses >= 3:
            for i, name in enumerate(ranked):
                d = allocate.data(context, name)
                prior = d["relative_gain"] / (.025 + d["construction_cpu"] + d["fitting_cpu"]
                                               + d["verification_cpu"])
                last = allocate.selected_at.get((context.task, context.role, name), 0)
                scores[name] = -.15 * i + .18 * min(prior, 2.) + .045 * sqrt(allocate.clock - last)
        chosen = choose(context, available)
        selections[chosen] += 1
        pending["compatible_reuse_work_units"] += "reuse" in available
        pending["fresh_root_and_site"] += progress is None
        first.setdefault(chosen, budget.cpu_elapsed())
        entry = {"cpu_seconds": budget.cpu_elapsed(), "root": root, "path": context.site.path,
                 "role": context.role, "prior_state": before, "available": available,
                 "scores_when_ranked": scores, "selected": chosen}
        if len(trace) < 120 or chosen == "reuse" and len(trace) < 150:
            trace.append(entry)
        return chosen

    allocate.choose = record_choice

    if control == "direct":
        # Service the known structural definition once at the first root site.
        # Use the ordinary activation cap, typed fitting, paired comparison and promotion.
        def force_first(context, available):
            if not first:
                context_index["direct_path"] = context.site.path
                context_index["direct_eligibles"] = available
                first["target"] = budget.cpu_elapsed()
                return "reuse"
            return record_choice(context, available)

        def detail(family, search, site, level, context, cap):
            if family != "reuse" or context_index.get("direct_serviced"):
                return work(family, search, site, level, context, cap)
            context_index["direct_serviced"] = True
            found = library.select(SOURCES | {site.node.kind}, search.shape,
                                   context=(context.task, context.role), mode="compatible")
            ref = next(ref for ref in found.refs if ref.template is not None)
            selection = Selection((ref,), {}, (context.task, context.role), "selective", 1)
            activated = library.complete(selection, search.shape, evaluate=context.value,
                                         score=context.relevance, max_proposals=12, rng=search.rng)
            search.origin.update(activated.origins)
            context_index["direct_activated"] = [to_data(n) for n in activated.nodes]
            return [Move("affine_extend", n, origin="acquired") for n in activated.nodes][:cap]

        allocate.choose, allocate._work = force_first, detail

    raw = search.run()
    winner = raw["program"]
    accepted = [edit for edit in raw["edits"] if edit.get("template") is not None]
    funnel = {"stored": 0 if control == "primitive" else 1,
              "retrieved_during_learning": raw["language_activation"].get("feedback_retrieved", 0),
              "eligible_work_units": pending["compatible_reuse_work_units"],
              "scheduled_reuse_units": selections["reuse"] + bool(context_index.get("direct_serviced")),
              "legal_instances": known_definition(library).instantiations if control != "primitive" else 0,
              "accepted": len(accepted), "promoted": sum(e["promoted"] for e in accepted),
              "selected_ast_has_target": captures([winner], task)}
    fit_summary = {k: v for k, v in raw["counts"].items()
                   if k.startswith(("generated_", "fitted_", "verified_", "shortlisted_"))}
    return {"mode": control, "funnel": funnel, "family_selections": dict(selections),
            "first_family_service_cpu": first, "scheduler_diagnostics": dict(pending),
            "distinct_roots_observed": len(known_roots), "trace": trace, "direct": context_index,
            "fit_summary_all_sources": fit_summary, "edited_template_uses": accepted,
            "metrics": raw["metrics"], "cpu_seconds": raw["cpu_seconds"],
            "wall_seconds": raw["wall_seconds"], "language_activation": raw["language_activation"],
            "operations": raw["operation_families"], "program": to_data(winner)}


def direct_diagnostics(x, y, protocol, definitions, task):
    start = process_time()
    library = Library.restore(definitions, abstractions=[protocol["supplied_abstraction"]])
    search = ApproximateSearch(x, y, library, "mse", protocol["seed"], SearchBudget(45.),
                               "direct-rank", abstract=False)
    target, selective, compatible, ranked, target_rank = evidence(search, library, task)
    root = fit_constant("mse", y[0])
    site = Site((), root)
    context = search.context(site, root, 512)
    reference = search.complete(root, search.promotion)
    anchor = search.complete(root, tuple(e[: search.anchor_size] for e in search.comparative))
    population = Population(root, anchor, reference, 4, .05 * anchor["loss"])
    member = population.protected
    inspected = []
    search.retention_tolerance = population.tolerance
    # Choose the strongest three unbound completions using only fitting relevance.
    # The hidden target is used above to inspect rank retrospectively, not to select.
    best = root
    for binding, relevance, node in ranked[:3]:
        move = Move("affine_extend", node, origin="acquired")
        expression = context.fit(move)
        frozen = search.refine(context, move, expression, promising=True)
        compared = search.compare(member, site, move, frozen)
        record = {"binding": binding, "pilot_relevance": relevance, "source": to_data(node),
                  "valid_fit": expression is not None, "comparative_advanced": compared is not None}
        if compared is not None:
            promotion = search.promotion_metrics(compared.root)
            record.update(comparative=compared.comparison.as_dict(), promotion=promotion,
                          program=to_data(compared.root))
            if best == root and population.offer(member, compared.root, compared.anchor, compared.comparison.mean,
                                                 compared.opportunity, promotion) is not None:
                best = population.protected.root
                record["accepted"] = True
                record["promoted"] = best == compared.root
        inspected.append(record)
    exact = normalize_witness(motif(*task["terms"][0]))
    return {"stored": {"template": target.template.record(), "bound_definitions": len(library)},
            "structural_compatible": _structurally_compatible(target, search.shape, None, False),
            "structurally_compatible_definitions_total": len(compatible.refs),
            "retrievable_in_initial_selective_pool": any(ref.identity == target.identity for ref in selective.refs),
            "initial_selective_counts": selective.stats, "initial_selective_returned": len(selective.refs),
            "legal_bindings": len(ranked), "target_pilot_relevance_rank": target_rank,
            "nominated_by_fitting_relevance": inspected, "reference_stronger_pool": reference,
            "winner_contains_target": exact in {normalize_witness(n) for n in subterms(best)},
            "program": to_data(best), "cpu_seconds": process_time() - start}


def run(output, cpu):
    output.mkdir(parents=True, exist_ok=True)
    spec = read_json(ARCHIVE / "language_transfer_protocol.json")
    archive = read_json(ARCHIVE / "language_transfer_archives.json")["wide"]["definitions"]
    task = next(task for task in spec["clients"] if task["name"] == TARGET)
    prior = read_json(ARCHIVE / "language_oracle_recheck_protocol.json")
    sources = source_files()
    if any(sources[p] != sha for p, sha in prior["learner_sources"].items()):
        raise ValueError("This diagnostic requires the exact final-v8 production snapshot")
    nparts = tuple(observations(spec, task, i) for i in range(4))
    x, y = zip(*nparts, strict=True)
    hashes = {"sources": sources,
              "archived_v8_protocol_sha256": digest(ARCHIVE / "language_oracle_recheck_protocol.json"),
              "archived_transfer_protocol_sha256": digest(ARCHIVE / "language_transfer_protocol.json"),
              "archived_library_sha256": digest(ARCHIVE / "language_transfer_archives.json"),
              "specification_sha256": digest(Path(__file__))}
    assumptions = {"seed": spec["seed"], "terms": task["terms"], "cpu_allowance": cpu,
                   "wall_safety_factor": 5, "observation_rows": [len(rows) for rows in y],
                   "configuration": "MSE, progressive evidence, 4 slots, selective retrieval, abstraction disabled"}
    write_json(output / "activation_v8_protocol.json", hashes | assumptions | {"environment": environment()})
    setup = warmup()
    set_operation_costs(read_json(ARCHIVE / "language_transfer.json")["setup"]["native"]["operation_cost_us"])
    trials = [replay_allocator(x, y, spec, task, archive, label, cpu)
              for label in ("ordinary", "direct", "primitive")]
    boundary = direct_diagnostics(x, y, spec, archive, task)
    frozen = {run["mode"]: run["program"] for run in trials} | {"direct_small_domain": boundary["program"]}
    path = output / "activation_v8_frozen.json"
    write_json(path, {"programs": frozen, "protocol_sha256": digest(output / "activation_v8_protocol.json")})
    holdout = observations(spec, task, 4)
    for run in (*trials, boundary):
        run["heldout"] = metrics(from_data(frozen[run.get("mode", "direct_small_domain")]), *holdout, "mse")
    write_json(output / "activation_v8.json", {"frozen_sha256": digest(path), "setup": setup,
                                              "trials": trials, "structural_and_direct": boundary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu-seconds", default=5., type=float)
    args = parser.parse_args()
    run(args.output, args.cpu_seconds)


if __name__ == "__main__":
    main()
