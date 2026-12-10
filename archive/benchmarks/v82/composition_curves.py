"""Render the matched conditional and novel-binding learning curves and test summaries."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.records import read_json

ROOT = Path("results/v82/composition")
COLORS = {"empty": "#64748b", "concrete": "#216789", "supplied": "#137762", "distractors": "#b95828"}
LABELS = {"empty": "Empty library", "concrete": "Concrete operands",
          "supplied": "Template", "distractors": "Template with distractors"}


def curve(axis, directory, rows, task, seed):
    for t in rows:
        if t["task"] != task or t["seed"] != seed:
            continue
        mode, docking = t["mode"], t["docking"]
        name = f"{task}-{seed}-{mode}-{'docking' if docking else 'compatible'}"
        history = read_json(directory / name / "trace.json")["history"]
        condition = LABELS[mode]
        if mode != "empty" and task == "conditional":
            condition += " · " + ("docking" if docking else "compatible")
        axis.plot([x["cpu_seconds"] for x in history], [x["validation"]["loss"] for x in history],
                  label=condition, color=COLORS[mode], marker="o", markersize=3.5,
                  linestyle="-" if docking else "--", alpha=1 if docking else .8)
    axis.set_xlabel("Training CPU seconds")
    axis.set_ylabel("Validation MSE")
    axis.set_yscale("log")
    axis.grid(alpha=.22)


def final_results(axis, rows, task):
    values = [x for x in rows if x["task"] == task]
    modes = list(dict.fromkeys((x["mode"], x["docking"]) for x in values))
    labels = []
    for i, (mode, direction) in enumerate(modes):
        ys = [r["heldout"]["loss"] for r in values if r["mode"] == mode and r["docking"] == direction]
        offsets = np.linspace(-.12, .12, len(ys))
        axis.scatter(i + offsets, ys, color=COLORS[mode], s=27,
                     marker="o" if direction else "s", alpha=.95 if direction else .64)
        axis.plot([i-.20, i+.20], [np.median(ys)] * 2, color=COLORS[mode], alpha=.9, linewidth=1.7)
        labels.append(LABELS[mode] + ("\nDocking" if direction else "\nCompatible") if task == "conditional"
                      and mode != "empty" else LABELS[mode])
    axis.set_xticks(range(len(labels)), labels, rotation=24, ha="right")
    axis.set_ylabel("Held-out MSE")
    axis.set_yscale("log")
    axis.grid(axis="y", alpha=.22)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    rows = read_json(args.output / "composition.json")["trials"]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5), layout="constrained")
    fig.suptitle("Compositional use of acquired operands", x=.015, ha="left", fontweight="bold")
    seed = min(x["seed"] for x in rows if x["task"] == "conditional")
    for i, (task, title) in enumerate((("conditional", "Conditional client"), ("novel-binding", "Novel binding"))):
        curve(axes[0, i], args.output, rows, task, seed)
        final_results(axes[1, i], rows, task)
        axes[0, i].set_title(f"{title}, seed {seed}", loc="left")
        axes[1, i].set_title(f"{title}, all seeds", loc="left")
        axes[0, i].legend(loc="best", fontsize=8, frameon=False)
    fig.savefig(args.output / "composition_curves.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
