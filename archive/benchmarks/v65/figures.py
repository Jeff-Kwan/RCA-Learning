"""Summarize the frozen comparisons and render publication-ready PNG figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.records import read_json, write_json
from rca.representation import from_data, subterms, to_data

from . import problems

ROOT = Path("results/v65")


def curves(output):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), layout="constrained")
    for arm, label in (("mnist", "RCA, 30 s"), ("mnist-no-abstract", "Abstraction disabled"),
                       ("mnist60", "RCA, 60 s")):
        history = read_json(output / arm / "history.json")
        loss = [h["validation"]["loss"] for h in history]
        x = [h["wall_seconds"] for h in history]
        bytes_in_kib = [h["validation"]["size_bytes"] / 1024 for h in history]
        series, = axes[0].plot(x, loss, marker=".", label=label)
        axes[1].plot(bytes_in_kib, loss, color=series.get_color(), marker=".")
    for axis, label in zip(axes, ("Learning wall time (s)", "Native program size (KiB)"), strict=True):
        axis.set_xlabel(label)
        axis.set_ylabel("Validation cross-entropy")
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(output / "mnist_curves.png", dpi=170)
    plt.close(fig)


def summaries(output):
    records = read_json(output / "evaluation.json")
    study = {}
    for name, report in records.items():
        directory = output / name
        training = read_json(directory / "training.json")
        history = read_json(directory / "history.json")
        edits = read_json(directory / "edits.json")
        heldout = report["metrics"]["test"]
        value = (heldout.get("cross_entropy") if "mnist" in name else heldout["loss"])
        hit = min((e["wall_seconds"] for e in edits if e["validation"]["loss"] <= 1.), default=None)
        structure = report["structure"]
        program = from_data(read_json(directory / "model.json")["program"])
        examples = [n for n in subterms(program) if n.op == "choose"]
        representative = min(examples, key=lambda n: n.units, default=None)
        item = {"wall_seconds": training["wall_seconds"], "cpu_seconds": training["cpu_seconds"],
                "test_loss": value, "test_accuracy": heldout["accuracy"], "test_estimated_us": (
                    heldout.get("estimated_cpu_us") if "mnist" in name else heldout["estimated_us"]),
                "validation_selected": history[-1]["validation"], "structure": structure,
                "abstraction_events": training["abstraction_counts"],
                "time_to_validation_loss_1": hit, "verified": sum(n for k, n in training["counts"].items()
                                                                if k.startswith("verified_")),
                "accepted_template_edits": training["counts"].get("accepted_template_edit", 0),
                "example_conditional": to_data(representative) if representative else None}
        study[name] = item
    write_json(output / "summary.json", study)
    return study


def task_comparison(output, study):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), gridspec_kw={"width_ratios": [1, 2]}, layout="constrained")
    datasets = [name for name in ("structure", "structure1") if f"{name}-full" in study]
    positions = np.arange(len(datasets))
    for i, (mode, label, color) in enumerate((("full", "Full RCA", "#235980"),
                                              ("no-conditional", "Specialization off", "#8294a5"))):
        axes[0].bar(positions + (i - .5) * .35, [study[f"{name}-{mode}"]["test_loss"] for name in datasets],
                    width=.34, color=color, label=label)
    axes[0].set_xticks(positions, [f"Dataset {i}" for i, _ in enumerate(datasets)])
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Conditional task")
    index = np.arange(len(problems.CLIENTS))
    for i, (mode, label, color) in enumerate((("empty", "Empty", "#8294a5"), ("bound", "Bound", "#235980"),
                                              ("abstract", "Abstraction arm", "#c36b40"))):
        axes[1].bar(index + (i - 1) * .24, [study[f"client-{j}-{mode}"]["test_loss"] for j in index],
                    width=.23, color=color, label=label)
    axes[1].set_xticks(index, ("0", "1", "2", "3\nchanged", "4\nchanged"))
    archive = read_json(output / f"donor-{len(problems.DONORS) - 1}" / "language.json")
    count = len(archive["abstractions"])
    axes[1].set_title(f"Transfer clients · {count} templates in donor archive")
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.set_ylabel("Held-out mean squared error")
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.savefig(output / "synthetic_comparisons.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    curves(args.output)
    task_comparison(args.output, summaries(args.output))


if __name__ == "__main__":
    main()
