"""Verify frozen RCA v5.5 checkpoints and summarize accuracy, CPU and memory."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .bench import load_frozen
from .records import digest, read_json, write_json


COLORS = ("#74818e", "#365bd8")


def summarized(rows):
    all_tasks = [task for row in rows for task in row["tasks"]]
    errors = [task["test"]["mae"] for task in all_tasks if task["test"]["mae"] is not None]
    sizes = [task["units"] for task in all_tasks if task["units"] is not None]
    scores = [task["t_exact"] for task in all_tasks
              if task["test"]["exact"] and task.get("t_exact") is not None]
    solutions = sum(task["test"]["exact"] for task in all_tasks)
    cpu = sum(row["cpu"] for row in rows)
    stats = {"tasks": len(all_tasks), "test_exact": solutions,
             "selection_exact": sum(task["fit_validation_exact"] for task in all_tasks),
             "accuracy": mean(task["test"]["accuracy"] for task in all_tasks),
             "mae_with_program": mean(errors) if errors else None,
             "cpu_seconds": cpu, "wall_seconds": sum(row["wall"] for row in rows),
             "exact_per_cpu_second": solutions / cpu if cpu else None,
             "median_cpu_to_verified_checkpoint": median(scores) if scores else None,
             "median_units": median(sizes) if sizes else None,
             "library_units_max": max(task.get("library_units", 0) for task in all_tasks),
             "library_terms_max": max(task.get("library_terms", 0) for task in all_tasks),
             "tasks_with_reuse": sum(bool(task.get("reused")) for task in all_tasks),
             "peak_rss_mib": max(row["rss_mib"] for row in rows),
             "peak_index_mib": max(row["index_bytes"] for row in rows) / 2**20}
    for count in (1, 32, 512):
        samples = [task["test"]["inference_us"][str(count)] for task in all_tasks
                   if str(count) in task["test"]["inference_us"]]
        stats[f"median_inference_us_at_{count}"] = median(samples) if samples else None
    return stats


def validated(folder):
    _, trained = load_frozen(folder)
    rows = read_json(folder / "test.json")
    for before, after in zip(trained, rows, strict=True):
        copied = after | {"tasks": [{key: val for key, val in t.items() if key != "test"} for t in after["tasks"]]}
        if before != copied:
            raise ValueError(f"Test output differs from frozen selection records at {folder}")
    return rows


def overview(run, rows):
    datasets = defaultdict(list)
    families = defaultdict(Counter)
    profiles = defaultdict(lambda: {"counts": Counter(), "cpu_phases": Counter()})
    for row in rows:
        catalog = row["suite"]
        keys = [catalog]
        if catalog in ("curricula", "overlap", "depth"):
            keys.append(f'{catalog}/{row["group"]}')
        if catalog == "depth":
            keys.append(f'{catalog}/{row["group"]}/{row["budget"]}')
        for group in keys:
            datasets[group].append(row)
            profiles[group]["counts"].update(row["counts"])
            profiles[group]["cpu_phases"].update(row["phases"])
        for task in row["tasks"]:
            family = families[f'{catalog}/{row["group"]}/{task["name"]}']
            family["tasks"] += 1
            family["exact"] += task["test"]["exact"]
    summary = [{"run": run, "group": group, **summarized(items)} for group, items in datasets.items()]
    details = [{"run": run, "family": group, "tasks": stat["tasks"], "exact": stat["exact"]}
               for group, stat in families.items()]
    return summary, details, dict(profiles)


def csv_file(path, records):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plots(root, runs):
    main = [(name.removeprefix("main-").title(), rows) for name, rows in runs.items()
            if name.startswith("main-")]
    if not main:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    for ax, suite in zip(axes[0], ("streams", "curricula"), strict=True):
        for i, (label, rows) in enumerate(main):
            tasks = [task for row in rows if row["suite"] == suite for task in row["tasks"]]
            if tasks:
                cpu = np.cumsum([0., *[task["cpu"] for task in tasks]])
                solved = np.cumsum([0, *[task["test"]["exact"] for task in tasks]])
                ax.step(cpu, solved, color=COLORS[i % len(COLORS)], where="post", label=label)
        ax.set(xlabel="Cumulative training CPU seconds", ylabel="Exact held-out tasks",
               title="Ordered streams" if suite == "streams" else "Mixed curricula")
    ax = axes[1, 0]
    for i, (label, rows) in enumerate(main):
        depth = [row for row in rows if row["suite"] == "depth"]
        ceilings = sorted({row["budget"] for row in depth})
        if ceilings:
            fractions = []
            for cap in ceilings:
                tasks = [t for row in depth if row["budget"] == cap for t in row["tasks"]]
                fractions.append(sum(t["test"]["exact"] for t in tasks) / len(tasks))
            ax.plot(ceilings, fractions, marker="o", color=COLORS[i % len(COLORS)], label=label)
    ax.set(xlabel="CPU ceiling per task (s)", ylabel="Fraction of exact tasks",
           title="Difficulty sweep", ylim=(0, 1.05))
    ax = axes[1, 1]
    width = .7 / len(main)
    for i, (label, rows) in enumerate(main):
        for j, kind in enumerate(("bool", "int")):
            sizes = [row["index_bytes"] for row in rows if row["suite"] == "overlap" and row["group"] == kind]
            if sizes:
                offset = (i - (len(main) - 1) / 2) * width
                bars = ax.bar(j + offset, mean(sizes) / 2**20, width,
                              label=label if j == 0 else None, color=COLORS[i % len(COLORS)])
                ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set(xticks=(0, 1), xticklabels=("Boolean", "Integer"), ylabel="Mean peak indexed payload (MiB)",
           title="Concurrent objectives")
    for ax in axes.flat:
        if ax.has_data():
            ax.grid(axis="y", alpha=.2)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        else:
            ax.set_visible(False)
    fig.savefig(root / "learning_and_compute.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/v55-current"))
    args = parser.parse_args()
    folders = sorted(path for path in args.root.iterdir() if path.is_dir()
                     and path.name.startswith(("main-", "ablation-")) and (path / "test.json").exists())
    if not folders:
        parser.error("No evaluated v5.5 runs found. Use the current benchmark output directory.")
    runs = {folder.name: validated(folder) for folder in folders}
    profiles = {}
    summaries, family = [], []
    for name, rows in runs.items():
        aggregate, detail, profile = overview(name, rows)
        summaries.extend(aggregate)
        family.extend(detail)
        profiles[name] = profile
    csv_file(args.root / "summary.csv", summaries)
    csv_file(args.root / "families.csv", family)
    plots(args.root, runs)
    write_json(args.root / "verification.json", {folder.name: {
        "frozen_sources_and_models_verified": True, "test_sha256": digest(folder / "test.json"),
        "groups": len(runs[folder.name]), "tasks": sum(len(row["tasks"]) for row in runs[folder.name]),
    } for folder in folders})
    (args.root / "profiles").mkdir(exist_ok=True)
    write_json(args.root / "profiles" / "phase_totals.json", profiles)
    print(f"Verified {len(folders)} runs and summarized {len(summaries)} groups.")


if __name__ == "__main__":
    main()
