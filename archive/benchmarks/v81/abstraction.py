"""Replay coherent witnesses and follow narrow acquired language through the agenda."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter, process_time

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_diagnostics import SEEDS, corpus, run_witnesses
from benchmarks.v8.language_transfer import COST, ROWS, captures, observations, specification
from rca.approximate import learn_approx, metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data, subterms, to_data

ROOT = Path("results/v81/abstraction")
CLIENT = {"name": "new-signed-binding", "index": 29, "width": 20, "terms": [(15, 11)],
          "coefficients": [1.25], "rule": "difference", "lag": 4, "noise": .45}


def episode(protocol, task, label, library, *, abstract):
    clock = perf_counter(), process_time()
    x, y = zip(*(observations(protocol, task, i) for i in range(4)), strict=True)
    run = learn_approx(x, y, library, task="mse", name=f"{task['name']}-{label}",
                       seed=protocol["seed"], started=clock, abstract=abstract,
                       development="dynamic", verification="reject",
                       seconds=protocol["wall_seconds"], cpu_seconds=protocol["cpu_seconds"])
    model = run.pop("program")
    run.pop("library")
    templates = run.pop("abstractions")
    support = {(json.dumps(t["prototype"]), tuple(map(tuple, t["formulas"]))): t["witness_sources"]
               for t in templates}
    for h in run["history"]:
        h.pop("program", None)
    run["program"] = to_data(model)
    run["task"], run["condition"] = task["name"], label
    used = []
    for edit in run["edits"]:
        ref = edit.get("template")
        if ref is None:
            continue
        key = json.dumps(ref["prototype"]), tuple(map(tuple, ref["formulas"]))
        if "consolidation" in ref.get("witness_sources", support.get(key, ())):
            used.append(edit)
    deployed = set(subterms(model))
    # A single template-backed source makes source attribution unambiguous
    # at the edit. Later overlap is evidence of a retained executable value.
    retained = set()
    for edit in used:
        if len(edit["constructed_sources"]) == 1:
            retained.update(deployed.intersection(map(from_data, edit["constructed_sources"])))
    run["deployed_motif"] = captures([model], task)
    run["consolidation_template_edits"] = len(used)
    run["consolidation_template_edits_promoted"] = sum(bool(e.get("promoted")) for e in used)
    run["consolidation_source_overlap"] = [to_data(n) for n in sorted(retained, key=str)]
    print(f"{run['task']} / {label} {run['cpu_seconds']:.2f}s CPU "
          f"validation MSE {run['metrics']['validation']['loss']:.6g}", flush=True)
    return run


def template_stats(language):
    templates = language["abstractions"]
    references = []
    for t in templates:
        pairs = [(a, b) for (slot, a), (slot2, b) in combinations(t["formulas"], 2) if slot == slot2 and slot >= 0
                 and isinstance(a, int) and isinstance(b, int) and abs(a - b) == 4]
        if pairs:
            references.append({"prototype": t["prototype"], "free_parameters": t["free_parameters"],
                               "witness_sources": t["witness_sources"], "support": t["witness_details"],
                               "conflicts": t["conflicting_witnesses"], "lag_four_relationships": len(pairs)})
    return {"bound": len(language["definitions"]), "templates": len(templates),
            "templates_by_evidence": dict(Counter(source for t in templates for source in set(t["witness_sources"]))),
            "lag_four_relations": references}


def study(output, cpu, wall):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        raise FileExistsError(path)
    sources = [*sorted(Path("rca").glob("*.py")), Path("benchmarks/v8/language_diagnostics.py"),
               Path("benchmarks/v8/language_transfer.py"), Path(__file__).resolve().relative_to(Path.cwd()), COST]
    protocol = {"seed": 59, "cpu_seconds": cpu, "wall_seconds": wall,
                "fit_compare_validation_promotion_test_rows": ROWS,
                "narrow_donors": specification()["narrow_donors"], "client": CLIENT,
                "intended_offsets": [2, 5], "witnesses": [{"seed": seed, "corpus": corpus(seed)} for seed in SEEDS],
                "sources": {p.as_posix(): digest(p) for p in sources}, "environment": environment()}
    write_json(path, protocol)
    witness_replay = run_witnesses(read_json(path))
    setup = warmup()
    set_operation_costs(read_json(COST))
    archive = Library()
    donors = []
    for task in protocol["narrow_donors"]:
        run = episode(protocol, task, "donor", archive, abstract=True)
        run["language"] = template_stats({"definitions": archive.snapshot(),
                                          "abstractions": archive.language.snapshot()})
        donors.append(run)
    languages = {"definitions": archive.snapshot(), "abstractions": archive.language.snapshot()}
    language_path = output / "language.json"
    write_json(language_path, languages)
    cohort = [("bound", ()), ("all", languages["abstractions"])]
    ordinary = [t for t in languages["abstractions"] if "consolidation" not in t["witness_sources"]]
    if ordinary and len(ordinary) != len(languages["abstractions"]):
        cohort.insert(1, ("ordinary-provenance", ordinary))
    clients = [episode(protocol, protocol["client"], label,
                       Library.restore(languages["definitions"], abstractions=entries), abstract=False)
               for label, entries in cohort]
    frozen = output / "frozen.json"
    write_json(frozen, {"protocol_sha256": digest(path), "language_sha256": digest(language_path),
                        "programs": [{k: row[k] for k in ("task", "condition", "program")} for row in (*donors, *clients)]})
    tasks = {t["name"]: t for t in (*protocol["narrow_donors"], protocol["client"])}
    models = {(r["task"], r["condition"]): from_data(r["program"]) for r in read_json(frozen)["programs"]}
    for run in (*donors, *clients):
        key = run["task"], run["condition"]
        run["held_out"] = metrics(models[key], *observations(protocol, tasks[run["task"]], 4), "mse")
    write_json(output / "abstraction.json", {"frozen_sha256": digest(frozen), "warmup": setup,
                                              "supplied_witnesses": witness_replay,
                                              "donors": donors, "clients": clients,
                                              "language": template_stats(languages),
                                              "client_templates": {k: len(v) for k, v in cohort}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-seconds", type=float, default=3.)
    parser.add_argument("--wall-factor", type=float, default=6.)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.cpu_seconds <= 0 or args.wall_factor < 1:
        parser.error("Use a positive CPU allowance and a wall factor of at least one")
    study(args.output, args.cpu_seconds, args.cpu_seconds * args.wall_factor)


if __name__ == "__main__":
    main()
