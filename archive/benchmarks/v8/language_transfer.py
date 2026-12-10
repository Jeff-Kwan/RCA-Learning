"""Learn donor programs and measure frozen downstream computational transfer."""

import argparse
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_diagnostics import motif
from rca.abstraction import generalize, normalize_witness
from rca.approximate import learn_approx, metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data, subterms, term, to_data

COST = Path("results/v6/cost_model.json")
ROWS = (3072, 1024, 1024, 512, 4096)
SEED = 59
WIDE_LAG = 5
DONOR_SECONDS = 5.0
CLIENT_SECONDS = 5.0


def signed(a, b):
    return term("sub", term("at", a), term("at", b))


def specification():
    narrow = [{"name": f"signed-{i}", "width": 14, "terms": [(b, b - 4)],
               "coefficients": [1.25], "rule": "difference", "lag": 4, "noise": .45}
              for i, b in enumerate((4, 6, 7, 9))]
    wide = [{"name": f"wide-{i}", "width": 64, "terms": [(a, a - WIDE_LAG), (b, b - WIDE_LAG)],
             "coefficients": [.8, 1.1], "rule": "mixed", "lag": WIDE_LAG, "noise": .45}
            for i, (a, b) in enumerate(((14, 40), (21, 49), (26, 53), (32, 57)))]
    clients = [
        {"name": "novel-binding", "width": 64, "terms": [(18, 13)], "coefficients": [1.35],
         "rule": "mixed", "lag": WIDE_LAG, "noise": .45},
        {"name": "two-motifs", "width": 64, "terms": [(29, 24), (45, 40)], "coefficients": [1.1, .8],
         "rule": "mixed", "lag": WIDE_LAG, "noise": .45},
        {"name": "conditional", "width": 64, "terms": [(31, 26), (51, 46)], "coefficients": [1.8, -1.4],
         "rule": "gate", "lag": WIDE_LAG, "branches": [4, 61], "intercepts": [-2., 3.], "noise": .45},
        {"name": "changed-lag", "width": 64, "terms": [(24, 15), (30, 21)], "coefficients": [1.1, .8],
         "rule": "mixed", "lag": 9, "noise": .45},
    ]
    all_tasks = [*narrow, *wide, *clients]
    for i, task in enumerate(all_tasks):
        task["index"] = i
    oracle = generalize([motif(i, i - WIDE_LAG) for i in (9, 14, 17)],
                        ("oracle-a", "oracle-b", "oracle-c"), sources=("supplied",) * 3)
    return {"seed": SEED, "fit_compare_validation_promotion_test_rows": ROWS,
            "donor_cpu_allowance": DONOR_SECONDS, "client_cpu_allowance": CLIENT_SECONDS,
            "relative_validation_threshold": .65, "narrow_donors": narrow, "wide_donors": wide,
            "clients": clients, "supplied_abstraction": oracle.record(),
            "acquisition_included": "Charge the four wide donors once per set of four client tasks.",
            "source_sha256": digest(Path(__file__)), "cost_sha256": digest(COST),
            "learner_sources": {path.as_posix(): digest(path) for path in sorted(Path("rca").glob("*.py"))}}


def observations(protocol, task, split):
    rng = np.random.default_rng(np.random.SeedSequence([866, protocol["seed"], task["index"], split]))
    rows = protocol["fit_compare_validation_promotion_test_rows"][split]
    x = rng.integers(-12, 13, (rows, task["width"]), dtype=np.int32)
    differences = np.column_stack([x[:, a] - x[:, b] for a, b in task["terms"]])
    a = np.asarray(task["coefficients"])
    if task["rule"] == "difference":
        y = differences @ a
    elif task["rule"] == "mixed":
        y = np.abs(differences) @ a
    else:
        branch = x[:, task["branches"]] * a + task["intercepts"]
        y = np.where(np.abs(differences[:, 0]) > np.abs(differences[:, 1]), branch[:, 0], branch[:, 1])
    return x, y + rng.normal(0., task["noise"], rows)


def captures(exprs, task):
    pairs = [signed(a, b) if task["rule"] == "difference" else motif(a, b) for a, b in task["terms"]]
    parts = {normalize_witness(p) for expr in exprs for p in subterms(expr)}
    return [normalize_witness(pair) in parts or
            (pair.op == "sub" and normalize_witness(term("sub", *pair.args[::-1])) in parts)
            for pair in pairs]


def run_task(protocol, task, label, library, cpu, *, abstract):
    start = (perf_counter(), process_time())
    x, y = zip(*(observations(protocol, task, i) for i in range(4)), strict=True)
    result = learn_approx(x, y, library, task="mse", seconds=3 * cpu, cpu_seconds=cpu,
                          seed=protocol["seed"], name=f"{task['name']}-{label}", started=start,
                          abstract=abstract, population=4, evidence_policy="progressive")
    deployed = result["program"]
    chosen = [from_data(source) for edit in result["edits"] for source in edit["constructed_sources"]]
    edited = [edit for edit in result["edits"] if edit.get("consolidation")]
    threshold = float(np.mean((y[2] - y[0].mean())**2) * protocol["relative_validation_threshold"])
    checkpoints = [entry for entry in result["history"] if entry.get("validation") and
                   entry["validation"]["loss"] < threshold]
    recovery = {"deployed_motifs": captures([deployed], task),
                "constructed_motifs": captures(chosen, task),
                "consolidation_events": len(edited),
                "consolidation_template_supports": sum("consolidation" in t.get("witness_sources", ())
                                                       for t in result["abstractions"]),
                "accepted_template_edits": result["counts"].get("accepted_template_edit", 0),
                "crossed_relative_validation_threshold": bool(checkpoints),
                "first_qualifying_checkpoint": checkpoints[0] if checkpoints else None}
    record = {key: result[key] for key in (
        "metrics", "cpu_seconds", "wall_seconds", "history", "edits", "counts", "abstraction_counts",
        "language_activation") if key in result}
    record.update(task=task["name"], condition=label, program=to_data(deployed), **recovery)
    print(f"{record['task']} / {label}: {record['cpu_seconds']:.2f} CPU s, "
          f"validation MSE {record['metrics']['validation']['loss']:.4f}", flush=True)
    return record


def acquire(protocol, tasks, library, *, label):
    episodes = []
    for task in tasks:
        learned = run_task(protocol, task, label, library, protocol["donor_cpu_allowance"], abstract=True)
        learned["acquired_abstractions"] = library.language.snapshot()
        episodes.append(learned)
    return episodes


def active_offset(record):
    if record["prototype"][0] != "absdiff" or record["free_parameters"] != 1:
        return None
    formulas = record["formulas"]
    if len(formulas) == 2 and all(slot == 0 for slot, _ in formulas):
        return abs(formulas[0][1] - formulas[1][1])
    return None


def transfer(output):
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "language_transfer_protocol.json"
    write_json(protocol_path, specification() | {"environment": environment()})
    protocol = read_json(protocol_path)
    set_operation_costs(read_json(COST))
    setup = warmup()
    signed_library = Library()
    narrow = acquire(protocol, protocol["narrow_donors"], signed_library, label="narrow-donor")
    wide_library = Library()
    wide = acquire(protocol, protocol["wide_donors"], wide_library, label="wide-donor")
    signed = {"definitions": signed_library.snapshot(), "abstractions": signed_library.language.snapshot()}
    learned = {"definitions": wide_library.snapshot(), "abstractions": wide_library.language.snapshot()}
    archive_path = output / "language_transfer_archives.json"
    write_json(archive_path, {"protocol_sha256": digest(protocol_path), "signed": signed, "wide": learned})
    learned = read_json(archive_path)["wide"]
    configs = {"empty": ((), ()), "bound": (learned["definitions"], ()),
               "autonomous": (learned["definitions"], learned["abstractions"]),
               "supplied": (learned["definitions"], [protocol["supplied_abstraction"]])}
    clients = [run_task(protocol, task, label, Library.restore(definitions, abstractions=abstractions),
                        protocol["client_cpu_allowance"], abstract=False)
               for task in protocol["clients"] for label, (definitions, abstractions) in configs.items()]
    frozen_path = output / "language_transfer_frozen.json"
    write_json(frozen_path, {"protocol_sha256": digest(protocol_path), "archives_sha256": digest(archive_path),
                            "programs": [{"task": row["task"], "condition": row["condition"],
                                          "program": row["program"]} for row in (*narrow, *wide, *clients)]})
    persisted = read_json(frozen_path)
    tasks = {t["name"]: t for t in (*protocol["narrow_donors"], *protocol["wide_donors"], *protocol["clients"])}
    expected = {(row["task"], row["condition"]): from_data(row["program"]) for row in persisted["programs"]}
    heldout = {}
    for task in tasks.values():
        heldout[task["name"]] = observations(protocol, task, 4)
    for row in (*narrow, *wide, *clients):
        key = row["task"], row["condition"]
        row["heldout"] = metrics(expected[key], *heldout[row["task"]], "mse")
    acquisition = float(sum(row["cpu_seconds"] for row in wide))
    amortization = {"shared_wide_donor_cpu_seconds": acquisition, "conditions": {}}
    for label, rows in ((label, [row for row in clients if row["condition"] == label]) for label in configs):
        client_cpu = float(sum(row["cpu_seconds"] for row in rows))
        amortization["conditions"][label] = {
            "clients_cpu_seconds": client_cpu,
            "clients_plus_shared_donor_cpu_seconds": client_cpu + (acquisition if label != "empty" else 0.),
            "mean_heldout_mse": float(np.mean([row["heldout"]["loss"] for row in rows])),
        }
    write_json(output / "language_transfer.json",
               {"frozen_sha256": digest(frozen_path), "setup": setup, "narrow_donors": narrow,
                "wide_donors": wide, "clients": clients, "amortization": amortization,
                "autonomous_wide_offsets": [offset for t in learned["abstractions"]
                                            if (offset := active_offset(t)) is not None]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    transfer(parser.parse_args().output)


if __name__ == "__main__":
    main()
