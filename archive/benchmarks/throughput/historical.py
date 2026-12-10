"""Tabulate recorded learning and count distinct pipeline events without imputation."""

import argparse
import csv
from pathlib import Path

from benchmarks.records import digest, read_json, write_json


ARCHIVED = (
    ("v5.9 fixed head", "v59/direct", "v59/report.json", "direct"),
    ("v6", "v6/direct", "v6/report.json", "direct"),
    ("v6.1 direct", "v61/direct", "v61/evaluation.json", "direct"),
    ("v6.1 bounded", "v61/bounded/direct", "v61/bounded/evaluation.json", "direct"),
    ("v6.5", "v65/mnist", "v65/evaluation.json", "mnist"),
    ("v7", "v7/mnist", "v7/mnist/evaluation.json", None),
    ("v8", "v8/mnist/one-cpu", "v8/mnist/one-cpu/evaluation.json", None),
    ("v8.1", "v82/mnist/v81-greedy", "v82/mnist/v81-greedy/evaluation.json", None),
    ("v8.2", "v82/mnist/single", "v82/mnist/single/evaluation.json", None),
)
MATCHED = (("v8", "v8"), ("v8.1", "v81"), ("v8.2", "v82"), ("v8.5", "current"))
RECOVERED = (
    ("v5.9 fixed head", "v59-rerun/direct"),
    *((f"v5.9 {arm}", f"v59-search-rerun/{arm}") for arm in ("pixels", "rectangles", "convolution")),
    ("v6 frozen costs", "v6-frozen-cost-rerun/direct"),
    ("v6 recalibrated", "v6-rerun/direct"),
    ("v6.1 direct", "v61-original-rerun/direct"),
    ("v6.1 bounded", "v61-rerun/direct"),
    ("v6.5", "v65-rerun/mnist"),
    ("v7", "v7-rerun/mnist"),
)

METHODS = frozenset(("simplify", "replace", "lookup", "correct", "split", "constant", "table", "extend",
                     "conditional", "specialize", "predicate", "substitute", "refit", "key", "consolidate",
                     "affine", "affine_extend", "affine_joint", "affine_product", "affine_gate", "affine_branches"))

COUNTERS = {
    "recipe_slots": "Cumulative ordinary virtual recipe slots, including inadmissible slots.",
    "instantiated_moves": "Construction-stage concrete move instantiations. Version-specific stage boundaries.",
    "reported_source_expressions": "Recorded construction source-expression events in the legacy counters. May cover a subset.",
    "fixed_head_signatures": "v5.9 feature signatures in its fixed-head pipeline. No statistical edit implied.",
    "fixed_head_proposals": "v5.9 raw-search proposals across pixels, rectangles and kernels, including repeats.",
    "fixed_head_retained_features": "Features retained in the selected fixed head.",
    "historical_proposed": "v6/v6.1 method-prefixed proposed edits before the pilot.",
    "pilot_screened_legacy": "v6/v6.1 method-prefixed reported pilot screens.",
    "pilot_fit_attempts": "v6.5+ method-prefixed generated counters. These candidates reached the pilot fitting path. The earlier two counters above have different conventions.",
    "pilot_fit_results": "Method-prefixed fitted counters. Does not guarantee survival of pilot ranking.",
    "distinct_profiled_sketches": "Instrumented v8.5 distinct Move values, ignoring contextual scope. Only present on the profiling run.",
    "distinct_profiled_fit_results": "Instrumented v8.5 distinct non-null fitted expression identities at pilot, including unchanged results.",
    "same_context_repeat_skips": "Repeated candidates skipped at the same observations, root revision and site (v8.5 bounded set).",
    "pilot_behavior_collisions": "Recorded pilot signature collision/rejection events. Implementations count different collision details.",
    "shortlisted": "Reported method-prefixed shortlisted candidates.",
    "refit_passes": "Sum of fit_looks_* calls. A fresh full pass can serve a cumulative prefix again.",
    "fit_rows": "Candidate fitting rows counted by the learner, including repeat visits across looks and candidates. Initialization separate.",
    "contexts_built": "New local-requirement contexts created.",
    "contexts_reused": "Calls resolved by the local-context cache.",
    "working_signatures": "Aligned semantic signature requests across working partitions. Requests may hit the behavior cache.",
    "working_cache_hits": "Observed numerical partition-cache hits, including memoized payloads, not just signatures.",
    "working_cache_misses": "Observed working cache lookup misses.",
    "semantic_node_rows": "Rows counted when caching observed expression behavior in semantic scopes. Distinct from fitting and verification rows.",
    "native_semantic_subtree_runs": "Recorded full native evaluations of individual subtrees in the working partitions.",
    "verified_attempts": "Sum of verified_<method>. Later versions increment before compare, so an identity or deadline may still skip comparison.",
    "paired_evaluated": "Terminal paired decision counters, including ambiguous. Candidate rows may be partial.",
    "paired_early_rejections": "Reported early unfavorable paired decisions before the full sample.",
    "paired_full": "Paired candidates that consumed the entire comparative split.",
    "paired_rows": "Cumulative candidate-row comparisons, excluding the reference.",
    "comparative_fallback_blocks": "Candidate comparison block requests that fell back to full native execution. A fallback may hit the evidence cache.",
    "comparative_incremental_blocks": "Candidate evaluation blocks admitted by the incremental path. Earlier single-split counts have a different block width.",
    "comparative_native_profiles": "Actual native cost-profile executions in comparative caches, including anchors when reported.",
    "native_profile_cache_hits": "Requests satisfied by a retained full cost-profile result.",
    "comparative_native_profile_rows": "Actual rows passed to native cost profiling in comparative caches.",
    "cached_path_native_lowerings": "Lowering misses counted in learner plan(root), excluding lowerings internal to the partition/executor.",
    "working_incumbent_runs": "Complete incumbent evaluations in the working observation partitions.",
    "instrumented_native_calls": "All native dispatch calls observed by the phase instrumentation, including subtrees and checkpoint scoring.",
    "instrumented_native_profile_calls": "All instrumented native calls with dynamic cost accounting enabled.",
    "instrumented_native_rows": "Rows passed to all instrumented native calls, counting repeated executions.",
    "instrumented_lowering_calls": "All observed native lowering calls, including partition-local lowering.",
    "accepted_edits": "Sum of accepted method counters, excluding aggregate replace/compose and template-use tags in modern versions.",
    "rejected_edits_explicit": "Archived explicit rejected_<method> events with that learner's definition.",
    "promotions": "Successful stronger verification promotions.",
    "rollbacks": "Recorded restoration of a prior executable.",
    "consolidation_groups_indexed": "Groups reported by the structural observer, which can revisit the same relations after edits.",
    "consolidation_attempts": "Investigation services that tried consolidation.",
    "consolidation_accepted": "Consolidation edits accepted by the structural comparison.",
    "template_admissions": "Abstraction vocabulary admissions, including subsequently evicted templates.",
    "templates_at_checkpoint": "Retained templates at the terminal/selected checkpoint when directly recorded.",
    "template_instantiations": "Published template instantiations in the reported route. Directed and ordinary counts are kept separate.",
    "ordinary_template_instantiations": "The ordinary frontier's template instantiation counter.",
    "template_accepted_edits": "Accepted edits credited to one or more learned templates.",
    "bound_library_at_checkpoint": "Recorded retained concrete library terms at the checkpoint.",
    "acquired_operand_edits": "Accepted edits with at least one acquired operand when instrumented.",
}


def sum_known(values, names):
    found = [values[k] for k in names if k in values]
    return sum(found) if found else None


def prefixed(counts, prefix, allowed=METHODS):
    return sum_known(counts, [key for key in counts
                             if key.startswith(prefix) and key[len(prefix):] in allowed])


def partition_counters(record):
    caches = record.get("incremental", {})
    if "working" in caches:
        work = [caches.get("working_previous_generations", {}), *caches["working"].values()]
        score = list(caches.get("comparative", {}).values())
    else:
        work = [caches.get(name, {}) for name in ("fit", "pilot")]
        score = [caches.get("score", {})]
    return work, score


def derive(record, checkpoint=None, profile=None):
    d = record.get("counts", {})
    work, score = partition_counters(record)
    cover = record.get("coverage", {})
    latest = checkpoint or {}
    abs_count = record.get("abstraction_counts", {})
    early = "proposed_lookup" in d

    def z(caches, key):
        found = [c[key] for c in caches if key in c]
        return sum(found) if found else None

    accepted_methods = METHODS if early else METHODS - {"replace"}
    dispatch = (profile or {}).get("native_dispatch", {})
    native_rows = [row for name, row in dispatch.items() if name.endswith("_native")]
    charge_rows = [row for name, row in dispatch.items() if name.endswith("cost_profiled_native")]

    output = dict(
        recipe_slots=cover.get("recipe_slots"), instantiated_moves=d.get("concrete_moves_instantiated"),
        reported_source_expressions=d.get("concrete_source_expressions"),
        historical_proposed=prefixed(d, "proposed_"), pilot_screened_legacy=prefixed(d, "screened_"),
        pilot_fit_attempts=prefixed(d, "generated_"), pilot_fit_results=prefixed(d, "fitted_"),
        fixed_head_signatures=d.get("candidate_signatures", sum_known(d, (
            "signatures_pixels", "signatures_rectangles", "signatures_convolution"))),
        fixed_head_proposals=sum_known(d, ("proposed_pixels", "proposed_rectangles", "proposed_convolution")),
        fixed_head_retained_features=d.get("accepted_features", latest.get("feature_count")),
        distinct_profiled_sketches=(profile or {}).get("unique_sketches"),
        distinct_profiled_fit_results=(profile or {}).get("unique_fitted_expressions"),
        same_context_repeat_skips=d.get("repeated_contextual_investigations"),
        pilot_behavior_collisions=d.get("duplicate_pilot_behaviors"), shortlisted=prefixed(d, "shortlisted_"),
        refit_passes=prefixed(d, "fit_looks_", {key[10:] for key in d if key.startswith("fit_looks_")}),
        fit_rows=d.get("fit_observations"), contexts_built=d.get("context_builds"),
        contexts_reused=d.get("context_hits"), working_signatures=z(work, "signatures_requested"),
        working_cache_hits=z(work, "cache_hits"), working_cache_misses=z(work, "cache_misses"),
        semantic_node_rows=z(work, "semantic_node_rows"),
        native_semantic_subtree_runs=z(work, "native_subtree_executions"),
        verified_attempts=prefixed(d, "verified_"),
        paired_evaluated=sum_known(d, ("comparative_ambiguous", "comparative_unfavorable", "comparative_favorable")),
        paired_early_rejections=d.get("comparative_early_unfavorable"), paired_full=d.get("comparative_full"),
        paired_rows=d.get("comparative_observations"), comparative_fallback_blocks=z(score, "full_fallbacks"),
        comparative_incremental_blocks=z(score, "incremental_candidates"),
        comparative_native_profiles=z(score, "native_profile_executions"),
        native_profile_cache_hits=z(score, "native_profile_cache_hits"),
        comparative_native_profile_rows=z(score, "native_profile_rows"),
        cached_path_native_lowerings=d.get("native_lowerings"),
        working_incumbent_runs=z(work, "full_incumbent_executions"),
        instrumented_native_calls=z(native_rows, "calls"),
        instrumented_native_profile_calls=z(charge_rows, "calls"),
        instrumented_native_rows=z(native_rows, "input_rows"),
        instrumented_lowering_calls=z([row for name, row in dispatch.items() if name.endswith("/lowering")], "calls"),
        accepted_edits=prefixed(d, "accepted_", accepted_methods),
        rejected_edits_explicit=prefixed(d, "rejected_"),
        promotions=d.get("promotions"), rollbacks=d.get("rollbacks"),
        consolidation_groups_indexed=d.get("indexed_groups"),
        consolidation_attempts=d.get("consolidation_attempts"),
        consolidation_accepted=d.get("consolidation_accepted"),
        template_admissions=abs_count.get("admitted"), templates_at_checkpoint=latest.get("abstractions"),
        template_instantiations=d.get("language_template_instantiations"),
        ordinary_template_instantiations=cover.get("instantiated_templates"),
        template_accepted_edits=d.get("accepted_template_edit"),
        bound_library_at_checkpoint=latest.get("library_terms", record.get("final_library_count")),
        acquired_operand_edits=d.get("edits_with_acquired_operand"),
    )
    return output


def normalized_metrics(record):
    metrics = record["metrics"]
    size = record.get("representation_bytes", record.get("bytes", record.get("model_bytes")))
    result = {}
    for split, row in metrics.items():
        result[split] = {
            "accuracy": row.get("accuracy"), "loss": row.get("loss", row.get("cross_entropy")),
            "objective": row.get("objective", row.get("regularized_objective")),
            "size": row.get("size_bytes", size),
            "estimated_us": row.get("estimated_us", row.get("estimated_cpu_us")),
        }
    result["inference_cpu_us_batch512"] = record.get("inference", {}).get(
        "warm", record.get("inference", {})).get("512", {}).get("cpu_us_per_example")
    result["structure"] = record.get("structure")
    return result


def archived_records(root):
    for name, rel, eval_path, section in ARCHIVED:
        d = root / rel
        training = read_json(d / "training.json")
        evaluation = read_json(root / eval_path)
        if section:
            evaluation = evaluation[section]
        history = read_json(d / "history.json")
        yield name, tracking(name, training, normalized_metrics(evaluation), history,
                             d / "training.json", root / eval_path, regime="archived")
    d = root / "v85/mnist"
    row = read_json(d / "02-record.json")
    evaluation = read_json(d / "evaluation.json")[2]
    evaluation = evaluation | {"metrics": {split: evaluation[split] for split in ("fit", "validation", "test")}}
    base = read_json(d / "00-record.json")
    yield "v8.5 archive", tracking("v8.5 archive", row, normalized_metrics(evaluation), [base, row],
                                  d / "02-record.json", d / "evaluation.json", regime="archived")


def tracking(name, training, metrics, history, signal, evaluation, *, regime, profile=None):
    latest = history[-1]
    return {"version": name, "regime": regime, "cpu_seconds": training["cpu_seconds"],
            "wall_seconds": training["wall_seconds"], "peak_rss_mib": training.get("peak_rss_mib"),
            "training_source": str(signal), "evaluation_source": str(evaluation),
            "training_sha256": digest(signal), "evaluation_sha256": digest(evaluation),
            "metrics": metrics, "counts": derive(training, latest, profile),
            "raw_counts": training.get("counts", {}), "inclusive_phases": training.get("phases", {}),
            "history": [{k: row.get(k) for k in ("cpu_seconds", "wall_seconds", "scheduled", "validation",
                                                "coverage", "counts", "test")} |
                        {k: row[k] for k in ("features", "feature_count", "kept", "stage", "abstractions",
                                             "library_terms", "accepted") if k in row}
                        for row in history]}


def recovered_records(out):
    for name, relative in RECOVERED:
        directory = out / "legacy" / relative
        signal = directory / "training.json"
        if directory.parent.name == "v59-search-rerun":
            evaluation = directory.parent / "report.json"
            evaluation_record = read_json(evaluation)["arms"][directory.name]
        else:
            evaluation = directory / "evaluation.json"
            evaluation_record = read_json(evaluation)
        yield tracking(name, read_json(signal), normalized_metrics(evaluation_record),
                       read_json(directory / "history.json"), signal, evaluation, regime="recovered")


def matched_records(out):
    arms = (*MATCHED, ("v8.5 phase timers", "phase"), ("v8.5 heavy profile", "profile"),
            ("v8.5 consolidation off", "consolidation-off"))
    for name, label in arms:
        d = out / label
        history = read_json(d / "evaluation.json")
        training = read_json(d / "training.json")
        final = history[-1]
        score = {split: final[split] for split in ("fit", "validation", "test")}
        metrics = normalized_metrics(final | {"metrics": score})
        profile = read_json(d / "profile.json") if label in ("phase", "profile") else None
        group = "profiled" if profile else "control" if label == "consolidation-off" else "matched"
        yield tracking(name, training, metrics, history, d / "training.json", d / "evaluation.json",
                       regime=group, profile=profile)


def write_counts(out, groups):
    with (out / "counters.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("regime", "version", "counter", "total", "per_learning_cpu_second", "archive_training"))
        for row in groups:
            for key, value in row["counts"].items():
                writer.writerow((row["regime"], row["version"], key, value,
                                 value / row["cpu_seconds"] if value is not None else None,
                                 row["training_source"]))
    md = ["# Throughput counter definitions and reported values", "",
          "Each cell shows total (rate per process CPU second). — means unrecorded or unavailable. "
          "Execution counts from older whole-split scorers and recent paired block scorers use different units.", ""]
    for group in ("archived", "recovered", "matched", "profiled", "control"):
        subset = [row for row in groups if row["regime"] == group]
        md.extend((f"## {group.capitalize()}", "", "| Counter | " + " | ".join(row["version"] for row in subset) + " |",
                   "| --- | " + " | ".join("---:" for _ in subset) + " |"))
        for key in COUNTERS:
            cells = [f"{r['counts'][key]:,} ({r['counts'][key]/r['cpu_seconds']:.2f})"
                     if r["counts"][key] is not None else "—" for r in subset]
            md.append("| " + " | ".join((key, *cells)) + " |")
        md.append("")
    md.extend(("## Definitions", ""))
    md.extend(f"- **{key}** — {value}" for key, value in COUNTERS.items())
    (out / "COUNTERS.md").write_text("\n".join(md) + "\n")


def write_recovered_checkpoints(out, runs):
    lines = ["# Pre-v8 validation checkpoints", "",
             "The original trainers logged these training-side checkpoints. Each final frozen program was "
             "scored separately on the official test split. The fixed-head trainers logged wall time only. "
             "Their trial checkpoints can include changes the learner discarded. — means unrecorded.", ""]

    def fmt(value, spec):
        return format(value, spec) if value is not None else "—"

    for run in runs:
        lines.extend((f"## {run['version']}", "",
                      "| CPU s | Wall s | Validation accuracy | Validation CE | Validation J | Native bytes | Features | Kept trial |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"))
        for row in run["history"]:
            validation = row["validation"] or {}
            cells = (fmt(row["cpu_seconds"], ".3f"), fmt(row["wall_seconds"], ".3f"),
                     fmt(validation.get("accuracy"), ".2%"),
                     fmt(validation.get("loss", validation.get("cross_entropy")), ".5f"),
                     fmt(validation.get("objective"), ".5f"), fmt(validation.get("size_bytes"), ",d"),
                     fmt(row.get("feature_count", row.get("features")), "d"),
                     {True: "yes", False: "no"}.get(row.get("kept"), "—"))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    (out / "legacy" / "CHECKPOINTS.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/throughput"))
    args = parser.parse_args()
    rows = [row for _, row in archived_records(Path("results"))]
    recovered = list(recovered_records(args.output))
    rows.extend(recovered)
    rows.extend(matched_records(args.output))
    write_json(args.output / "summary.json", {"counter_definitions": COUNTERS, "runs": rows})
    write_counts(args.output, rows)
    write_recovered_checkpoints(args.output, recovered)


if __name__ == "__main__":
    main()
