"""Plot frozen learning and scaling records for RCA v8."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.records import read_json

COLORS = ("#185d79", "#d66c2c", "#7056a0", "#248457", "#bc4a63", "#536cb0")
MNIST_LABELS = {
    "evidence30": "Full evidence, 30 s wall", "full-cpu": "Four slots, 30 s CPU",
    "full30": "Four slots, 30 s wall", "full60": "Four slots, 60 s wall",
    "one-cpu": "One slot, 30 s CPU", "one30": "One slot, 30 s wall",
}


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def image_curves(root):
    directory = root / "mnist"
    paths = sorted(directory.glob("*/history.json"))
    if not paths:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    fig.suptitle("Raw MNIST development on validation data", x=.02, ha="left", fontweight="bold")
    for idx, path in enumerate(paths):
        h = read_json(path)
        color = COLORS[idx % len(COLORS)]
        label = MNIST_LABELS.get(path.parent.name, path.parent.name)
        accuracy = [100 * row["validation"]["accuracy"] for row in h]
        loss = [row["validation"]["loss"] for row in h]
        cpu = [row["cpu_seconds"] for row in h]
        kib = [row["validation"]["size_bytes"] / 1024 for row in h]
        axes[0].plot(cpu, accuracy, ".-", color=color, label=label)
        axes[1].plot(kib, loss, ".-", color=color)
        axes[2].plot(cpu, kib, ".-", color=color)
    for ax, x, y in zip(axes, ("Training CPU seconds", "Native program (KiB)", "Training CPU seconds"),
                        ("Accuracy (%)", "Cross-entropy", "Native program (KiB)"), strict=True):
        ax.set(xlabel=x, ylabel=y)
        ax.grid(alpha=.24)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, root / "mnist_curves.png")


def organization_curves(root):
    path = root / "organization_trajectories_frozen.json"
    if path.exists():
        data = read_json(path)["arms"]
    elif path.with_suffix(".json.gz").exists():
        with gzip.open(path.with_suffix(".json.gz"), "rt") as stream:
            data = json.load(stream)["arms"]
    else:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Continuing program development", x=.02, ha="left", fontweight="bold")
    for idx, (name, record) in enumerate(data.items()):
        h = record["history"]
        cpu = [row["cpu_seconds"] for row in h]
        validation = [row["validation"]["loss"] for row in h]
        size = [row["validation"]["size_bytes"] / 1024 for row in h]
        color = COLORS[idx % len(COLORS)]
        axes[0].plot(cpu, validation, ".-", color=color, label=name)
        axes[1].plot(size, validation, ".-", color=color)
    for ax, key in zip(axes, ("Training CPU seconds", "Native program (KiB)"), strict=True):
        ax.set(xlabel=key, ylabel="Validation MSE", yscale="log")
        ax.grid(alpha=.24)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, root / "organization_curves.png")


def scaling(root):
    path = root / "language_diagnostics.json"
    if not path.exists():
        return
    data = read_json(path)["activation"]
    if not data:
        return
    modes = sorted({row["mode"] for row in data})
    sizes = sorted({row["size"] for row in data})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
    fig.suptitle("Selective activation scaling across frozen archives", x=.02, ha="left", fontweight="bold")
    for idx, mode in enumerate(modes):
        grouped = [[row for row in data if row["mode"] == mode and row["size"] == n] for n in sizes]
        inspected = [median(row["definitions_inspected"] for row in group) for group in grouped]
        cpu = [1e3 * median(row["retrieval_cpu_seconds"] for row in group) for group in grouped]
        axes[0].plot(sizes, inspected, "o-", color=COLORS[idx], label=mode)
        axes[1].plot(sizes, cpu, "o-", color=COLORS[idx], label=mode)
    for ax, label in zip(axes, ("Definitions inspected", "Retrieval CPU (ms)"), strict=True):
        ax.set(xlabel="Stored definitions", ylabel=label, xscale="log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.grid(alpha=.24)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False)
    save(fig, root / "language_scaling.png")


def evidence_scaling(root):
    path = root / "evidence.json"
    if not path.exists():
        return
    rows = read_json(path)["B5"]
    sizes = sorted({row["fit_partition_rows"] for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained")
    fig.suptitle("Progressive fitting as the observation pool grows", x=.02, ha="left", fontweight="bold")
    for idx, case in enumerate(sorted({row["case"] for row in rows})):
        for mode, line in (("progressive", "o-"), ("full", ".--")):
            groups = [[r["arms"][mode] for r in rows if r["case"] == case and
                       r["fit_partition_rows"] == n] for n in sizes]
            counts = [median(r["observations"] for r in group) for group in groups]
            cpu = [1e3 * median(r["fit_cpu_seconds"] for r in group) for group in groups]
            label = f"{case}, {mode}"
            axes[0].plot(sizes, counts, line, color=COLORS[idx], label=label)
            axes[1].plot(sizes, cpu, line, color=COLORS[idx], label=label)
    for ax, label in zip(axes, ("Fitting observations used", "Fit CPU (ms)"), strict=True):
        ax.set(xlabel="Available fitting observations", ylabel=label, xscale="log", yscale="log")
        ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
        ax.grid(alpha=.24)
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, root / "evidence_scaling.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    args = parser.parse_args()
    image_curves(args.output)
    organization_curves(args.output)
    scaling(args.output)
    evidence_scaling(args.output)


if __name__ == "__main__":
    main()
