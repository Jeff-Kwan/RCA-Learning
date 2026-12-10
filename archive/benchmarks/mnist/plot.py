"""Plot v6 checkpoints without reading the official test set."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.records import read_json


LABELS = {"direct": "Direct", "distill": "Teacher outputs", "transfer": "Activation library"}
STYLES = {"direct": "#176c9b", "distill": "#9a4381", "transfer": "#bb5a07"}


def plot(root):
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout="constrained")
    specifications = (
        ("accuracy", "Validation accuracy (%)", 100),
        ("loss", "Validation supervision cross-entropy", 1),
        ("objective", "Validation regularized objective", 1),
        ("size_bytes", "Compact program size (KiB)", 1 / 1024),
    )
    available = [stage for stage in LABELS if (root / stage / "frozen.json").is_file()]
    for ax, (key, label, scale) in zip(axes.flat, specifications, strict=True):
        for stage in available:
            history = read_json(root / stage / "history.json")
            clock = [row["wall_seconds"] for row in history]
            value = [scale * row["validation"][key] for row in history]
            ax.step(clock, value, where="post", label=LABELS[stage], color=STYLES[stage])
            ax.scatter(clock, value, color=STYLES[stage], s=9)
        ax.set(xlabel="Learning wall time (s)", ylabel=label)
        ax.grid(alpha=.22)
    axes[0, 0].legend(loc="lower right")
    figure.savefig(root / "learning_curves.png", dpi=170)
    plt.close(figure)

    if (root / "activations" / "frozen.json").is_file():
        acquisitions = read_json(root / "activations" / "history.json")
        if acquisitions:
            figure, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
            for unit in acquisitions:
                rows = unit["checkpoints"]
                ax.step([row["wall_seconds"] for row in rows], [row["validation"]["loss"] for row in rows],
                        where="post", label=f"Hidden unit {unit['unit']}")
            ax.set(xlabel="Shared learning wall time (s)", ylabel="Validation activation MSE")
            ax.grid(alpha=.22)
            ax.legend()
            figure.savefig(root / "activation_curves.png", dpi=170)
            plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v6"))
    plot(parser.parse_args().output)
