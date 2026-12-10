"""Freeze a cross-context transfer replay and evaluate its held-out results."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from .bench import grade, load_frozen
from rca.representation import from_data
from rca.learner import Config, learn
from rca.library import Library
from .protocol import curriculum_tasks, hashes, task_samples
from .records import digest, read_json, write_json


def train(reference, output):
    _, records = load_frozen(reference)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frozen.json").exists():
        raise ValueError("Choose a new transfer directory.")
    rows = []
    witnesses = []
    for group in records:
        if (group["suite"], group["group"]) != ("curricula", "hard_first"):
            continue
        seed = group["seed"]
        donor, client = group["tasks"][:2]
        if not donor["fit_validation_exact"] or not client["fit_validation_exact"]:
            continue
        compounds = [p for p in client["reused"] if p["from_task"] == "hard4" and p["units"] > 5]
        if not compounds:
            continue
        target = from_data(donor["program"])
        missed = {from_data(p["term"]) for p in compounds}
        specs = {name: (node, narrow, index) for name, node, narrow, index in curriculum_tasks(seed, "hard_first")}
        x, y = task_samples(seed, specs["client3"][2], *specs["client3"][:2], range(3))
        donor_x, _ = task_samples(seed, specs["hard4"][2], *specs["hard4"][:2], (0,))
        for repeat in range(5):
            arms = ("intact", "remove", "empty")
            for offset in range(3):
                arm = arms[(offset + repeat) % 3]
                library = Library()
                if arm != "empty":
                    library.retain(target, "hard4")
                if arm == "remove":
                    for item in missed:
                        library.parts.pop(item, None)
                result, cost = learn(x, (y,), ("bool",), library, Config(), seconds=.12)
                rows.append({"seed": seed, "arm": arm, "repeat": repeat, **result[0], **cost})
        snapshot = Library()
        snapshot.retain(target, "hard4")
        snapshot.retain(from_data(client["program"]), "client3")
        witnesses.append({"seed": seed, "donor_context": sha256(donor_x[0].tobytes()).hexdigest()[:16],
                          "client_context": sha256(x[0].tobytes()).hexdigest()[:16],
                          "donor": donor["program"], "client": client["program"],
                          "reused": compounds, "definitions": snapshot.snapshot()})
        if len(witnesses) == 1:
            np.save(output / "example_inputs.npy", x[0][:8], allow_pickle=False)
    if not witnesses:
        raise RuntimeError("The training traces contain no verified transferable compound")
    write_json(output / "witnesses.json", witnesses)
    write_json(output / "trained.json", rows)
    write_json(output / "frozen.json", signatures(output))


def signatures(output):
    return {
        "sources": hashes() | {"benchmarks/transfer.py": digest(Path(__file__))},
        "trained": digest(output / "trained.json"),
        "witnesses": digest(output / "witnesses.json"),
    }


def evaluate(output):
    if read_json(output / "frozen.json") != signatures(output):
        raise ValueError("Frozen transfer artifacts changed.")
    rows = read_json(output / "trained.json")
    for row in rows:
        seed = row["seed"]
        _, target, narrow, index = next(item for item in curriculum_tasks(seed, "hard_first") if item[0] == "client3")
        x, y = task_samples(seed, index, target, narrow, (3,))
        row["test"] = grade(row["program"], x[0], y[0])
    write_json(output / "test.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("train")
    a.add_argument("--reference", type=Path, default=Path("results/v55-current/main-historical"))
    a.add_argument("--output", type=Path, required=True)
    b = commands.add_parser("evaluate")
    b.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args.reference, args.output)
    else:
        evaluate(args.output)


if __name__ == "__main__":
    main()
