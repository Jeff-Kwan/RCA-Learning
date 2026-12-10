"""Recheck whether the final scheduler reaches a supplied template."""

import argparse
from pathlib import Path

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import observations, run_task
from rca.approximate import metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data


def run(output):
    protocol_input = output / "language_transfer_protocol.json"
    archive_path = output / "language_transfer_archives.json"
    earlier = read_json(protocol_input)
    archive = read_json(archive_path)["wide"]
    setup = warmup()
    set_operation_costs(read_json(output / "language_transfer.json")["setup"]["native"]["operation_cost_us"])
    selected = [task for task in earlier["clients"] if task["name"] in ("novel-binding", "conditional")]
    protocol = {"seed": earlier["seed"], "cpu_allowance": earlier["client_cpu_allowance"],
                "fit_compare_validation_promotion_test_rows": earlier["fit_compare_validation_promotion_test_rows"],
                "relative_validation_threshold": earlier["relative_validation_threshold"],
                "tasks": selected, "transfer_protocol_sha256": digest(protocol_input),
                "archive_sha256": digest(archive_path), "environment": environment(),
                "learner_sources": {p.as_posix(): digest(p) for p in sorted(Path("rca").glob("*.py"))},
                "script_sha256": digest(Path(__file__)),
                "primary_outcome": "Attempted and completed use of supplied vocabulary under ordinary scheduling"}
    protocol_file = output / "language_oracle_recheck_protocol.json"
    write_json(protocol_file, protocol)
    runs = []
    for task in selected:
        for label, definitions, templates in (
            ("empty", (), ()), ("supplied", archive["definitions"], [earlier["supplied_abstraction"]]),
        ):
            run = run_task(protocol, task, label, Library.restore(definitions, abstractions=templates),
                           protocol["cpu_allowance"], abstract=False)
            run.pop("edits")
            run.pop("history")
            run.pop("first_qualifying_checkpoint")
            runs.append(run)
    frozen = output / "language_oracle_recheck_frozen.json"
    write_json(frozen, {"protocol_sha256": digest(protocol_file), "programs": [
        {key: run[key] for key in ("task", "condition", "program")} for run in runs
    ]})
    tasks = {task["name"]: task for task in selected}
    for run, saved in zip(runs, read_json(frozen)["programs"], strict=True):
        x, y = observations(protocol, tasks[run["task"]], 4)
        run["heldout"] = metrics(from_data(saved["program"]), x, y, "mse")
    write_json(output / "language_oracle_recheck.json",
               {"frozen_sha256": digest(frozen), "setup": setup, "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
