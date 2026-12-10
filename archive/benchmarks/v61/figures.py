"""Render frozen MNIST diagnostics as reproducible scientific plots."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from benchmarks.records import read_json
from rca.representation import from_data, subterms

from benchmarks.mnist import data

ROOT = Path("results/v61")


def curves(output):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    for arm, label in (("reference", "Full executor"), ("direct", "Incremental"),
                       ("unpenalized", "No penalties"), ("directed", "Directed"),
                       ("stall", "Stall-triggered"), ("direct60", "60 s direct"),
                       ("transfer", "Acquired library")):
        if not (output / arm / "history.json").exists():
            continue
        history = read_json(output / arm / "history.json")
        elapsed = [row["wall_seconds"] for row in history]
        if arm == "transfer":
            acquired = read_json(output / "acquisition" / "training.json")["wall_seconds"]
            elapsed = [t + acquired for t in elapsed]
        loss = [r["validation"]["loss"] for r in history]
        size = [r["validation"]["size_bytes"] / 1024 for r in history]
        line, = axes[0].plot(elapsed, loss, marker=".", label=label, linewidth=1.3)
        axes[1].plot(size, loss, marker=".", color=line.get_color(), linewidth=1.3)
    axes[0].set_xlabel("End-to-end learning wall time (s)")
    axes[1].set_xlabel("Native program size (KiB)")
    axes[0].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.set_ylabel("Validation cross-entropy")
        axis.set_ylim(bottom=0.18, top=2.4)
        axis.grid(alpha=.18)
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)


def calibration(output):
    records = read_json(output / "cost_calibration.json")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for axis, scale, label in zip(axes, ("single", "batch_128"), ("One image", "128 images"), strict=True):
        for i, row in enumerate(records):
            stat = row[scale]
            marker = "D" if row["program"].startswith("fair_split") else "o"
            axis.scatter(stat["estimated"], stat["full_prediction"], s=27, marker=marker, color="#264985",
                         label="Warm prediction" if i == 0 else None)
            axis.scatter(stat["estimated"], stat["kernel_with_softmax"], s=22, marker=marker, color="#ad6740",
                         label="Native kernel" if i == 0 else None)
        axis.set_title(label)
        axis.set_xlabel("Estimated µs per image")
        axis.set_ylabel("Measured µs per image")
        axis.grid(alpha=.18)
    axes[0].legend(frameon=False)
    fig.savefig(output / "cost_calibration.png", dpi=170)
    plt.close(fig)


def evidence(output, images):
    terms = [from_data(root) for root in read_json(output / "components.json")["direct"]]
    traces = read_json(output / "prediction_traces.json")["direct"]
    selected = []
    for example in (traces[0], traces[1]):
        indexed = sorted(example["contributions"], key=lambda row: abs(row["margin_contribution"]), reverse=True)
        for record in indexed:
            rects = [n.args for n in subterms(terms[record["term"]]) if n.op == "rect"]
            if rects:
                selected.append((example, record, rects))
                break
    fig, axes = plt.subplots(len(selected), 2, figsize=(8.2, 3.3 * len(selected)), squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [1, 2]})
    for (example, record, rects), (image, bars) in zip(selected, axes, strict=True):
        image.imshow(images[example["index"]], cmap="gray", vmin=0, vmax=255)
        for top, left, bottom, right in rects:
            image.add_patch(Rectangle((left - .5, top - .5), right - left, bottom - top, fill=False,
                                      edgecolor="#ecac46", linewidth=1.8))
        image.set_xticks([])
        image.set_yticks([])
        image.set_title(f"Test #{example['index']} · label {example['truth']} · RCA {example['prediction']}")
        values = np.asarray(record["score_contribution"])
        bars.bar(np.arange(len(values)), values, color=np.where(values >= 0, "#2d695e", "#a05236"))
        bars.set_title(f"Learned additive term {record['term']}")
        bars.set_ylabel("Logit contribution")
        bars.set_xlabel("Digit class")
        bars.set_xticks(np.arange(len(values)))
        bars.axhline(0., linewidth=.6, color="#424242")
    fig.savefig(output / "learned_regions.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    curves(args.output)
    if (args.output / "cost_calibration.json").exists():
        calibration(args.output)
        evidence(args.output, data.official_test(args.data).images)


if __name__ == "__main__":
    main()
