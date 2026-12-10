"""Plot frozen validation curves for the RCA transfer study."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.records import digest, read_json


def plot(directory):
    frozen = read_json(directory / "frozen.json")
    assert frozen["protocol_sha256"] == digest(directory / "protocol.json")
    runs = {}
    for record in frozen["trials"]:
        name, seed, mode, ordinary = record["config"]
        if seed == 67:
            continue
        path = directory / record["training"]["path"]
        assert digest(path) == record["training"]["sha256"]
        curve = read_json(path)["history"]
        runs.setdefault((name, mode, ordinary), []).append(curve)

    colors = {"empty": "#4B5563", "concrete": "#1B729B", "supplied": "#1A7761", "distractors": "#BE642D"}
    labels = {"empty": "Empty", "concrete": "Concrete", "supplied": "Template", "distractors": "Template + distractors"}
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.5, 4.2))
    fig.subplots_adjust(top=.84, bottom=.23, left=.10, right=.99, wspace=.10)
    fig.suptitle("RCA v8.5 transfer during four CPU seconds")
    line_labels = {}
    for (task, mode, ordinary), curves in runs.items():
        ax = axes[0] if task == "novel-binding" else axes[1]
        x = np.array([[row["cpu_seconds"] for row in curve] for curve in curves])
        y = np.array([[row["validation"]["loss"] for row in curve] for curve in curves])
        suffix = " · ordinary" if ordinary else ""
        linestyle = "--" if ordinary else "-"
        if len(curves) > 1:
            for x_seed, y_seed in zip(x, y, strict=True):
                ax.plot(x_seed, y_seed, color=colors[mode], alpha=.18, linewidth=.9)
        line, = ax.plot(np.median(x, axis=0), np.median(y, axis=0), linestyle=linestyle, linewidth=1.8,
                        marker="o", markersize=3, color=colors[mode], label=labels[mode] + suffix)
        line_labels.setdefault(labels[mode] + suffix, line)
    axes[0].set_title("Novel binding")
    axes[1].set_title("Conditional composition")
    axes[0].set_ylabel("Validation MSE")
    for ax in axes:
        ax.set_xlabel("Process CPU seconds")
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", alpha=.24)
        ax.axhline(.45**2, linestyle=":", linewidth=1, color="#9099A4")
    fig.legend(line_labels.values(), line_labels.keys(), ncol=3, loc="lower center", frameon=False)
    fig.savefig(directory / "validation_curves.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)


if __name__ == "__main__":
    main()
