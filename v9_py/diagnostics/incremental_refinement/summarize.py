"""Summarize run artifacts, counting shared synthetic batches once."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[2] / "runs" / "incremental-refinement"
summary = {}
for folder in sorted(root.iterdir()):
    synthetic = folder / "synthetic.jsonl"
    if not synthetic.exists():
        continue
    with synthetic.open() as lines:
        outputs = [json.loads(line) for line in lines]
    batches = {row["batch_id"]: row for row in outputs}.values()
    telemetry = [row["telemetry"] for row in batches]
    progress = [trace["progress"]["first_satisfactory_incumbent"] for trace in telemetry]
    with (folder / "commands.jsonl").open() as lines:
        commands = [json.loads(line) for line in lines]
    result = {
        "commands": commands,
        "solved": sum(row["all_partitions_exact"] for row in outputs),
        "outputs": len(outputs),
        "batches": len(batches),
        "learner_cpu_seconds": sum(row["cpu_seconds"] for row in batches),
        "command_wall_seconds": commands[0]["wall"],
        "time_to_satisfactory_cpu_seconds": sum(item["cpu_seconds"] for item in progress if item is not None),
        "terminations": Counter(trace["run"]["termination"] for trace in telemetry),
        "admissions": sum(trace["language"]["admissions"] for trace in telemetry),
        "witness_instance_proposals": sum(trace["language"].get("witness_instance_proposals", 0) for trace in telemetry),
        "returned_hypotheses": sum(trace["discovery"]["returned_hypotheses"] for trace in telemetry),
        "mean_final_frontier_structures": sum(trace["resources"]["frontier_structures"] for trace in telemetry) / len(batches),
        "median_final_description_units": median(row["units"] for row in batches),
        "full_program_assessments": sum(trace["discovery"]["full_program_assessments"] for trace in telemetry),
        "batches_with_final_acquired_use": sum(any(name.startswith("acquired:") and record["final_program_occurrences"]
            for name, record in trace["language"]["usage"].items()) for trace in telemetry),
        "services": Counter(),
        "mnist": {},
    }
    for trace in telemetry:
        result["services"].update({key: phase["services"] for key, phase in trace["investigations"].items()})
    for seed in (59, 60):
        metrics = folder / f"mnist-{seed}" / "metrics.json"
        if metrics.exists():
            report = json.loads(metrics.read_text())
            result["mnist"][str(seed)] = {
                key: report[key] for key in ("cpu_seconds", "wall_seconds", "cost_sha256", "dataset_sha256",
                    "split_order_sha256", "program_description_units", "estimated_execution_us_per_image",
                    "process_peak_rss_mib_at_training_end", "prediction_reload_exact", "partitions")
            }
    summary[folder.name] = result
for stage, record in summary.items():
    for seed, metric in record["mnist"].items():
        baseline = summary["baseline"]["mnist"][seed]
        for key in ("dataset_sha256", "cost_sha256", "split_order_sha256"):
            assert baseline[key] == metric[key], (stage, seed, key)
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
