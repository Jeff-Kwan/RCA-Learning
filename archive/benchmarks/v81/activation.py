"""Autonomous activation of the archived lag-five language in novel clients."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import captures, observations
from rca.abstraction import normalize_witness
from rca.approximate import learn_approx, metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data, subterms, to_data


INPUTS = Path("results/v8")
DEFAULT_OUTPUT = Path("results/v81/activation")
MODES = ("empty", "supplied", "distractors")
SEEDS = (59, 60, 61)


def train_trial(specification, task, seed, mode, archive, settings):
    spec = specification | {"seed": seed}
    started = perf_counter(), process_time()
    x, y = zip(*(observations(spec, task, i) for i in range(4)), strict=True)
    supplied = [specification["supplied_abstraction"]] if mode != "empty" else ()
    definitions = archive if mode == "distractors" else ()
    vocabulary = Library.restore(definitions, abstractions=supplied)
    result = learn_approx(x, y, vocabulary, task="mse", started=started,
                          name=f"activation-{task['name']}-{seed}-{mode}", seed=seed,
                          seconds=settings["wall_factor"] * settings["cpu_allowance"],
                          cpu_seconds=settings["cpu_allowance"], abstract=False,
                          development=settings["development"], verification="reject")
    root = result.pop("program")
    template_edits = [e for e in result["edits"] if e.get("template")]
    selected_parts = {normalize_witness(n) for n in subterms(root)}
    traces = []
    for edit in template_edits:
        sources = [from_data(value) for value in edit.get("constructed_sources", ())]
        traces.append({
            "promotion_flag": edit.get("promoted", False),
            "id": edit.get("id"),
            "cpu_seconds": edit.get("cpu_seconds"),
            "sources": [to_data(n) for n in sources],
            "sources_matching_selected_ast": [to_data(n) for n in sources if normalize_witness(n) in selected_parts],
            "comparative": edit.get("paired"),
            "contains_target": captures(sources, task),
        })
    threshold = 1.5 * task["noise"]**2
    qualifying = next((h["cpu_seconds"] for h in result["history"] if h["validation"]["loss"] <= threshold), None)
    template_ids = {r["id"] for r in result.get("knowledge", {}).get("resources", ()) if r["template"]}
    template_services = [e for e in result.get("agenda", {}).get("trace", ())
                         if e["kind"] == "acquired" and e["key"][1] in template_ids]
    print(f"{task['name']} | {seed} | {mode} | {result['cpu_seconds']:.2f} CPU s | "
          f"validation MSE {result['metrics']['validation']['loss']:.4f} | "
          f"{len(template_edits)} template edits", flush=True)
    return {"program": to_data(root), "mode": mode, "task": task["name"], "seed": seed,
            "supplied_templates": len(supplied), "supplied_definitions": len(definitions),
            "target_present_in_selected_ast": captures((root,), task),
            "validation_target_mse": threshold, "first_qualifying_checkpoint_cpu": qualifying,
            "template_services": template_services,
            "template_origin_edit_trace": traces, **result}


def run(output, allowance, development, conditional=False):
    output.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if protocol.exists():
        raise FileExistsError(f"A study already exists under {output}")
    previous = read_json(INPUTS / "language_transfer_protocol.json")
    archive = read_json(INPUTS / "language_transfer_archives.json")["wide"]["definitions"]
    goals = {task["name"]: task for task in previous["clients"]}
    trials = [("novel-binding", seed, mode) for seed in SEEDS for mode in MODES]
    if conditional:
        trials.extend(("conditional", SEEDS[0], mode) for mode in MODES)
    settings = {"cpu_allowance": allowance, "development": development, "wall_factor": 6}
    protocol_data = {"arms": trials, "goals": {name: goals[name] for name in sorted({t[0] for t in trials})},
                     "partitions": previous["fit_compare_validation_promotion_test_rows"],
                     "learner_sources": {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))},
                     "script_sha256": digest(Path(__file__)),
                     "generator_sha256": digest(Path("benchmarks/v8/language_transfer.py")),
                     "input_protocol_sha256": digest(INPUTS / "language_transfer_protocol.json"),
                     "input_archive_sha256": digest(INPUTS / "language_transfer_archives.json"),
                     "shared_cost_calibration": "Archived v8 transfer native calibration",
                     "validation_threshold": "1.5 times the observation noise variance",
                     "settings": settings, "environment": environment()}
    write_json(protocol, protocol_data)
    setup = warmup()
    set_operation_costs(read_json(INPUTS / "language_transfer.json")["setup"]["native"]["operation_cost_us"])
    frozen = []
    for name, seed, mode in trials:
        record = train_trial(previous, goals[name], seed, mode, archive, settings)
        run_dir = output / f"{name}-{seed}-{mode}"
        run_dir.mkdir()
        model = run_dir / "model.json"
        write_json(model, {"task": "mse", "program": record.pop("program")})
        trace = run_dir / "trace.json"
        write_json(trace, record)
        (run_dir / "README.md").write_text(
            f"# {name} seed {seed}, {mode}\n\n[Native program](model.json) and [development trace](trace.json).\n")
        frozen.append({"task": name, "seed": seed, "mode": mode,
                       "model": {"path": str(model.relative_to(output)), "sha256": digest(model)},
                       "trace": {"path": str(trace.relative_to(output)), "sha256": digest(trace)}})
    freeze_path = output / "frozen.json"
    write_json(freeze_path, {"protocol_sha256": digest(protocol), "trials": frozen})
    results = []
    for arm in read_json(freeze_path)["trials"]:
        name, seed, mode = arm["task"], arm["seed"], arm["mode"]
        model, trace = arm["model"], arm["trace"]
        for raw in (model, trace):
            if digest(output / raw["path"]) != raw["sha256"]:
                raise ValueError(f"Frozen artifact changed: {raw['path']}")
        saved = read_json(output / model["path"])
        result = read_json(output / trace["path"])
        task = goals[name]
        holdout = observations(previous | {"seed": seed}, task, 4)
        metrics_ = metrics(from_data(saved["program"]), *holdout, "mse")
        results.append({"task": name, "seed": seed, "mode": mode, "holdout": metrics_,
                        **{key: result[key] for key in ("cpu_seconds", "wall_seconds", "metrics", "counts",
                                                       "knowledge", "target_present_in_selected_ast",
                                                       "template_origin_edit_trace", "language_activation", "template_services",
                                                       "validation_target_mse", "first_qualifying_checkpoint_cpu")
                           if key in result}})
    write_json(output / "activation.json", {"frozen_sha256": digest(freeze_path), "setup": setup, "runs": results})
    (output / "README.md").write_text(
        "# Autonomous activation\n\n[Protocol](protocol.json), [frozen manifests](frozen.json), "
        "and [held-out metrics and activation stages](activation.json). The arms share the final v8.1 learner. "
        "The template and task law were reused from the prior study. Source overlaps record native AST membership.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cpu-seconds", type=float, default=5.)
    parser.add_argument("--development", choices=("greedy", "nonmonotonic", "dynamic"), default="dynamic")
    parser.add_argument("--conditional", action="store_true")
    args = parser.parse_args()
    run(args.output, args.cpu_seconds, args.development, args.conditional)


if __name__ == "__main__":
    main()
