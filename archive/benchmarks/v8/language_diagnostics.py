"""Freeze and run the v8 coherent-witness and language-activation diagnostics."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from rca.abstraction import Vocabulary, generalize
from rca.library import Library
from rca.representation import evaluate, from_data, term, to_data

SEEDS = (59, 60, 61)
SIZES = (32, 128, 512, 2048)
WIDTH = 64
TARGET = (37, 42)


def at(index):
    return term("at", index)


def motif(a, b):
    return term("absdiff", at(a), at(b))


def expressions():
    return (
        (motif(9, 15), "offset-six"),
        (motif(7, 18), "offset-eleven"),
        (motif(5, 7), "offset-two-a"),
        (motif(7, 5), "duplicate-reversed"),
        (motif(8, 10), "offset-two-b"),
        (term("abs", term("sub", at(13), at(11))), "offset-two-c"),
        (term("abs", term("sub", term("read", 14), term("read", 12))), "offset-two-d"),
        (motif(1, 6), "offset-five-a"),
        (motif(10, 15), "offset-five-b"),
        (motif(13, 18), "offset-five-c"),
        (motif(20, 29), "same-investigation"),
        (motif(23, 32), "same-investigation"),
        (term("abs", term("sub", at(29), at(20))), "duplicate-alias"),
        (motif(19, 28), "second-nine"),
        (motif(16, 27), "two-eleven"),
    )


def corpus(seed):
    rows = expressions()
    order = [0, 1, *map(int, np.random.default_rng(seed).permutation(len(rows) - 2) + 2)]
    return [{"term": to_data(rows[i][0]), "investigation": rows[i][1],
             "task": f"supplied-{i}", "lineage": f"diagnostic-{seed}"}
            for i in order]


def run_witnesses(frozen):
    findings = []
    for record in frozen["witnesses"]:
        for label, subgroup, normalize in (
            ("whole", False, False), ("subgroup", True, False), ("normalized", True, True),
        ):
            vocabulary = Vocabulary(capacity=16, subgroup=subgroup, normalize=normalize)
            start = process_time()
            for row in record["corpus"]:
                vocabulary.observe([from_data(row["term"])], row["task"], source="supplied",
                                   investigation=row["investigation"], lineage=row["lineage"])
            elapsed = process_time() - start
            relations = []
            for template in vocabulary.templates.values():
                if template.prototype.op != "absdiff" or template.dimensions != 1:
                    continue
                a, b = template.formulas
                if a[0] != 0 or b[0] != 0:
                    continue
                offset = b[1] - a[1]
                relations.append({"offset": offset, "support": len(template.supports),
                                  "conflicts": len(template.conflicting_witnesses),
                                  "arguments_eliminated": template.arguments_eliminated})
            expected = set(frozen["intended_offsets"])
            found = {row["offset"] for row in relations}
            findings.append({"seed": record["seed"], "mode": label, "cpu_seconds": elapsed,
                             "useful_offsets": sorted(found & expected),
                             "spurious_offsets": sorted(found - expected), "relations": relations,
                             "counts": dict(vocabulary.stats), "templates": vocabulary.snapshot()})
    return findings


def supplied_library(size):
    rng = np.random.default_rng(725)
    arithmetic = [term(op, at(i), at(j)) for op in ("sub", "add", "absdiff", "minimum")
                  for i in range(WIDTH) for j in range(i + 1, WIDTH)
                  if (i, j) != TARGET]
    rng.shuffle(arithmetic)
    useful = motif(*TARGET)
    count = size // 8
    incompatible = [term("absdiff", at(WIDTH + i), at(0)) for i in range(count)]
    booleans = [term("lt", at(i % WIDTH), at((i * 11 + i // WIDTH) % WIDTH)) for i in range(count)]
    duplicates = [term("add", node, term("const", 0)) for node in arithmetic[:count]]
    base = [*arithmetic[:size - 1 - 3 * count], *incompatible, *booleans, *duplicates]
    rng.shuffle(base)
    definitions = [{"term": to_data(node), "task": "supplied", "role": "subexpression"}
                   for node in (*base, useful)]
    template = generalize([motif(i, i + 5) for i in (2, 9, 14)], ("supplied-a", "supplied-b", "supplied-c"),
                          sources=("supplied",) * 3)
    return {"definitions": definitions, "abstractions": [template.record()]}


def retrieval_data(seed, split):
    rng = np.random.default_rng(np.random.SeedSequence([589, seed, split]))
    x = rng.integers(-15, 16, ((768, 384, 4096)[split], WIDTH), dtype=np.int32)
    y = .9 * np.abs(x[:, TARGET[0]] - x[:, TARGET[1]]) + rng.normal(0, .35, len(x))
    return x, y


def fit_affine(node, x, y):
    if node is None:
        return term("scalar", y.mean())
    values = evaluate(node, x).astype(np.float64)
    centered = values - values.mean()
    norm = float(centered @ centered)
    slope = float(centered @ y) / norm if norm else 0.
    return term("affine", node, slope, y.mean() - slope * values.mean())


def run_activation(frozen):
    selected = []
    for record in frozen["languages"]:
        size, archive = record["size"], record["archive"]
        for seed in frozen["seeds"]:
            pilot, y_pilot = retrieval_data(seed, 0)
            fit, y_fit = retrieval_data(seed, 1)
            for mode in ("compatible", "selective"):
                library = Library.restore(archive["definitions"], capacity=size, abstractions=archive["abstractions"])
                centered_y = y_pilot - y_pilot.mean()

                def gain(_node, values):
                    centered = values.astype(np.float64) - values.mean()
                    norm = float(centered @ centered)
                    return float(centered @ centered_y)**2 / norm / len(values) if norm else 0.

                start = process_time()
                active = library.activate("int", (WIDTH,), families=("arithmetic",), mode=mode,
                                          evaluate=lambda node: evaluate(node, pilot), score=gain,
                                          max_active=8, max_proposals=24, rng=np.random.default_rng(seed))
                winner = max(active.nodes, key=lambda node: gain(node, evaluate(node, pilot)), default=None)
                program = fit_affine(winner, fit, y_fit)
                elapsed = process_time() - start
                found = motif(*TARGET) in active.origins
                origin = active.origins.get(winner)
                selected.append({"size": size, "seed": seed, "mode": mode,
                                 "cpu_seconds_including_downstream_fit": elapsed,
                                 "target_in_activation": found,
                                 "winner_uses_template": origin is not None and origin.template is not None,
                                 "program": to_data(program), "actual_archived_definitions": len(library),
                                 **active.stats})
    return selected


def diagnostic(output):
    protocol = output / "language_protocol.json"
    frozen = {
        "source_sha256": digest(Path(__file__)), "seeds": SEEDS, "intended_offsets": (2, 5),
        "width": WIDTH, "target": to_data(motif(*TARGET)), "pilot_fit_test_rows": (768, 384, 4096),
        "witnesses": [{"seed": seed, "corpus": corpus(seed)} for seed in SEEDS],
        "languages": [{"size": size, "archive": supplied_library(size)} for size in SIZES],
    }
    write_json(protocol, frozen)
    frozen = read_json(protocol)
    witnesses = run_witnesses(frozen)
    activated = run_activation(frozen)
    selected_path = output / "language_selected.json"
    write_json(selected_path, {"protocol_sha256": digest(protocol), "activation": activated})
    selected_digest = digest(selected_path)
    for row in read_json(selected_path)["activation"]:
        heldout, y = retrieval_data(row["seed"], 2)
        program = from_data(row["program"])
        yielded = evaluate(program, heldout)
        row["heldout_mse"] = float(np.mean((yielded - y)**2))
        key = (row["size"], row["seed"], row["mode"])
        next(item for item in activated if (item["size"], item["seed"], item["mode"]) == key).update(row)
    write_json(output / "language_diagnostics.json",
               {"protocol_sha256": digest(protocol), "selected_sha256": selected_digest,
                "supplied_witnesses": witnesses, "activation": activated})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    diagnostic(args.output)


if __name__ == "__main__":
    main()
