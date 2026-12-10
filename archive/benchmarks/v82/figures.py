"""Render raw MNIST protected checkpoints against CPU time and native size."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.records import read_json

ARMS = (
    ("mnist/v81-greedy", "v8.1 greedy reference", "#424a57"),
    ("mnist/single", "v8.2 shared evidence", "#176e90"),
    ("mnist/full-native", "v8.2 full native", "#a9502c"),
    ("mnist-extended/single", "v8.2 shared, 60 CPU s", "#a5356c"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82"))
    args = parser.parse_args()
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), layout="constrained")
    figure.suptitle("RCA development on raw MNIST validation data", x=.015, ha="left", fontweight="bold")
    for directory, label, color in ARMS:
        path = args.output / directory / "history.json"
        if not path.exists():
            continue
        trace = read_json(path)
        cpu = [point["cpu_seconds"] for point in trace]
        size = [point["validation"]["size_bytes"] / 1024 for point in trace]
        accuracy = [100 * point["validation"]["accuracy"] for point in trace]
        loss = [point["validation"]["loss"] for point in trace]
        line = ".--" if directory.startswith("mnist-extended") else ".-"
        axes[0].plot(cpu, accuracy, line, label=label, color=color)
        axes[1].plot(cpu, loss, line, color=color)
        axes[2].plot(size, loss, line, color=color)
    for ax, x, y in zip(axes, ("Training CPU seconds", "Training CPU seconds", "Native program (KiB)"),
                        ("Validation accuracy (%)", "Validation cross-entropy", "Validation cross-entropy"), strict=True):
        ax.set(xlabel=x, ylabel=y)
        ax.grid(alpha=.24)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    figure.savefig(args.output / "mnist_curves.png", dpi=160, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
