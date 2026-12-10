"""Render frozen v7 learning and acquisition measurements."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.records import read_json

ROOT = Path("results/v7")


def mnist(output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for arm, label in (("mnist", "RCA · 30 s"), ("mnist60", "RCA · 60 s, first run"),
                       ("mnist-repeat/mnist60", "RCA · 60 s, quieter repeat"),
                       ("mnist-no-consolidation", "Targeted consolidation off")):
        directory = output / arm
        if not (directory / "frozen.json").exists():
            continue
        rows = read_json(directory / "history.json")
        scores = [h["validation"]["loss"] for h in rows]
        series, = axes[0].plot([h["wall_seconds"] for h in rows], scores, marker=".", label=label)
        axes[1].plot([h["validation"]["size_bytes"] / 1024 for h in rows], scores, color=series.get_color(), marker=".")
        edits = [e for e in read_json(directory / "edits.json") if e.get("consolidation")]
        axes[0].scatter([e["wall_seconds"] for e in edits], [e["validation"]["loss"] for e in edits],
                        color=series.get_color(), s=16, marker="x")
    for ax, label in zip(axes, ("Learning wall time (s)", "Native program size (KiB)"), strict=True):
        ax.set_xlabel(label)
        ax.set_ylabel("Validation cross-entropy")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(output / "mnist_curves.png", dpi=170)
    plt.close(fig)


def language(output):
    report = read_json(output / "autonomous_transfer.json")
    clients = report["clients"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    names = ("same", "composed", "changed")
    positions = np.arange(len(names))
    for i, (mode, label, color) in enumerate((("empty", "Empty", "#8294a5"), ("bound", "Bound", "#245888"),
                                              ("abstract", "Abstraction arm", "#b86133"))):
        values = [clients[f"acquired-{name}-{mode}"]["heldout"]["metrics"]["test"]["loss"] for name in names]
        axes[0].bar(positions + (i - 1) * .25, values, width=.24, label=label, color=color)
    axes[0].set_xticks(positions, ("Same", "Composed", "Changed"))
    axes[0].set_title("Autonomous transfer")
    axes[0].set_ylabel("Held-out mean squared error")
    axes[0].legend(frameon=False, fontsize=8)
    diagnostic = read_json(output / "retrieval_diagnostic.json")["comparisons"]
    for mode, label in (("compatible", "Compatible scan"), ("selective", "Selective activation")):
        sizes = (16, 48, 128)
        work = [np.mean([r.get("definitions_inspected", 0) for r in diagnostic
                         if r["size"] == n and r["mode"] == mode]) for n in sizes]
        axes[1].plot(sizes, work, marker="o", label=label)
    axes[1].set_title("Supplied library diagnostic")
    axes[1].set_xlabel("Stored definitions")
    axes[1].set_ylabel("Definitions inspected")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output / "language_comparisons.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if (args.output / "mnist" / "frozen.json").exists():
        mnist(args.output)
    if (args.output / "autonomous_transfer.json").exists():
        language(args.output)


if __name__ == "__main__":
    main()
