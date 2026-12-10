"""Build learning, candidate funnel, CPU and RSS plots from frozen audit records."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.records import read_json, write_json
from .historical import MATCHED, derive, recovered_records


def intervals(rows):
    out = []
    for i, right in enumerate(rows[1:], start=1):
        for left in (rows[0], rows[i - 1]) if i > 1 else (rows[0],):
            times = right["cpu_seconds"] - left["cpu_seconds"]
            old = derive(left)
            new = derive(right)
            screened = (new["pilot_fit_attempts"] or 0) - (old["pilot_fit_attempts"] or 0)
            verified = (new["paired_evaluated"] or 0) - (old["paired_evaluated"] or 0)
            delta = left["validation"]["objective"] - right["validation"]["objective"]
            out.append({
                "start": left["scheduled"], "stop": right["scheduled"], "cpu_seconds": times,
                "validation_objective_improvement": delta, "objective_per_cpu_second": delta / times,
                "pilot_fits": screened, "paired_candidates": verified,
                "pilot_fits_per_cpu_second": screened / times,
                "paired_per_pilot_fit": verified / screened if screened else None,
                "objective_per_paired_candidate": delta / verified if verified else None,
            })
    return out


def grid(axes):
    for ax in axes.ravel():
        ax.grid(alpha=.23)


def learning(output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    productivity = {}
    for version, directory in MATCHED:
        rows = read_json(output / directory / "evaluation.json")
        cpu = [row["cpu_seconds"] for row in rows]
        rates = intervals(rows)
        productivity[version] = rates
        cumulative = [row for row in rates if row["start"] == 0.]
        axes[0, 0].plot(cpu, [100 * row["test"]["accuracy"] for row in rows], "o-", label=version)
        axes[0, 1].plot(cpu, [row["validation"]["objective"] for row in rows], "o-", label=version)
        axes[1, 0].plot(cpu[1:], [row["pilot_fits_per_cpu_second"] for row in cumulative], "o-", label=version)
        axes[1, 1].plot(cpu[1:], [row["paired_candidates"] / row["cpu_seconds"] for row in cumulative],
                        "o-", label=version)
    axes[0, 0].set(ylabel="Official test accuracy (%)")
    axes[0, 1].set(ylabel="Validation objective")
    axes[1, 0].set(ylabel="Cumulative pilot fits / CPU s", xlabel="Learning process CPU seconds")
    axes[1, 1].set(ylabel="Cumulative paired candidates / CPU s", xlabel="Learning process CPU seconds")
    axes[0, 0].legend(frameon=False, ncol=2)
    for ax in axes[0, :]:
        ax.set_xlabel("Learning process CPU seconds")
    grid(axes)
    fig.savefig(output / "learning.png", dpi=155)
    plt.close(fig)
    write_json(output / "productivity.json", productivity)


def recovered_learning(output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for run in recovered_records(output):
        name = run["version"]
        fixed_head = name.startswith("v5.9")
        clock = "wall_seconds" if fixed_head else "cpu_seconds"
        rows = [row for row in run["history"] if row.get("kept") is not False]
        ax = axes[0] if fixed_head else axes[1]
        ax.plot([row[clock] for row in rows], [100 * row["validation"]["accuracy"] for row in rows],
                "o-", markersize=3, label=name)
    for ax, title, clock in zip(axes, ("Fixed heads", "Statistical programs"), ("Wall time", "Process CPU time")):
        ax.set(title=title, xlabel=f"{clock} (s)", ylabel="Validation accuracy (%)")
        ax.legend(frameon=False, fontsize=8)
    grid(axes)
    fig.savefig(output / "legacy" / "learning.png", dpi=155)
    plt.close(fig)


def profile(output):
    path = output / "phase" / "profile.json"
    data = read_json(path)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    top = sorted(data["exclusive"].items(), key=lambda row: row[1])[-12:]
    axes[0].barh([key.replace("_", " ") for key, _ in top], [t for _, t in top])
    axes[0].set(xlabel="Exclusive process CPU seconds")
    rows = data["checkpoints"]
    times = [row["cpu_seconds"] for row in rows]
    axes[1].plot(times, [row["rss_bytes"] / 2**20 for row in rows], "o-", label="RSS at checkpoint")
    axes[1].plot(times, [row["peak_rss_mib"] for row in rows], "o--", label="Reported peak RSS")
    axes[1].plot(times, [sum(row["live_cache_payload"].values()) / 2**20 for row in rows],
                 "o-", label="Tracked cache payload")
    axes[1].set(xlabel="Learning process CPU seconds", ylabel="MiB")
    axes[1].legend(frameon=False)
    grid(axes)
    fig.savefig(output / "profile.png", dpi=155)
    plt.close(fig)


def replay(output):
    data = read_json(output / "replay-current.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, label in (("shared", "Shared pilot"), ("cold", "Independent pilots"),
                       ("progressive", "Progressive fit"), ("large-once", "8,192 rows once")):
        rows = sorted(data["cases"].values(), key=lambda row: row["bytes"])
        axes[0].plot([r["bytes"] / 1024 for r in rows], [r["fitting"][key]["cpu_seconds"] * 1000 for r in rows],
                     "o-", label=label)
    rows = [(name, r) for name, r in data["cases"].items()]
    for i, mode in enumerate(("native-full", "native-progressive", "shared-full", "shared-progressive")):
        axes[1].bar([j + .19 * i for j in range(len(rows))],
                    [r["verification"][mode]["cpu_seconds"] * 1000 for _, r in rows], .18,
                    label=mode.replace("-", " "))
    axes[0].set(xlabel="Deployed incumbent (KiB)", ylabel="24-recipe fitting batch (CPU ms)")
    axes[1].set(ylabel="Comparative replay (CPU ms)",
                xticks=[j + .285 for j in range(len(rows))],
                xticklabels=[name.replace("developed-static-intervention", "static intervention") for name, _ in rows])
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    axes[1].tick_params(axis="x", labelrotation=18)
    grid(axes)
    fig.savefig(output / "replay.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/throughput"))
    args = parser.parse_args()
    learning(args.output)
    recovered_learning(args.output)
    profile(args.output)
    replay(args.output)


if __name__ == "__main__":
    main()
