"""Measure aligned matching, index recall and cost on frozen Boolean operand archives."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from rca.docking import match
from rca.incremental import Partition
from rca.library import Library
from rca.requirements import ExactRequirement
from rca.representation import from_data, term, to_data


ROOT = Path("results/v82/retrieval")
SEEDS = (59, 60, 61)
SIZES = (32, 128, 512, 2048)
MODES = ("compatible-forward", "compatible-docking", "indexed-docking")
CORPORA = ("distinct_shape", "same_shape")
BOUNDED_WIDTH = 24


def integer(value):
    if value <= 3:
        return term("const", value)
    quotient, remainder = divmod(value, 3)
    return term("add", term("mul", integer(quotient), term("const", 3)), term("const", remainder))


def interval(column, offset=0):
    node = term("at", column)
    if offset:
        node = term("add", node, integer(offset))
    return term("lt", node, integer(offset + 1))


def archive(seed, size, corpus):
    rng = np.random.default_rng(np.random.SeedSequence([seed, size, 8222]))
    relevant_column = 7 + seed % 3
    known = interval(0)
    partner = interval(relevant_column)
    columns = [i for i in range(1, 64) if i != relevant_column]
    definitions = [partner]
    for k in range(size - 1):
        col, shift = columns[k % len(columns)], k // len(columns) + 1
        if k % 13 == 0:
            # Correct type with an incompatible domain constraint.
            node = interval(64 + k, shift)
        elif k % 11 == 0:
            # Wrong type. Some Boolean distractors elsewhere are observationally redundant.
            node = term("add", term("at", col), integer(shift))
        else:
            node = interval(col, 0 if corpus == "same_shape" and k < len(columns) else shift)
        definitions.append(node)
    order = rng.permutation(len(definitions))
    return {"seed": seed, "size": size, "corpus": corpus, "known": to_data(known), "partner": to_data(partner),
            "relevant_column": relevant_column, "definitions": [to_data(definitions[i]) for i in order]}


def observations(seed, split, count, related):
    rng = np.random.default_rng(np.random.SeedSequence([seed, split, 8222]))
    x = np.column_stack([rng.permutation(np.arange(count) % 2) for _ in range(64)]).astype(np.int32)
    aligned = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32), (count // 4, 1))
    aligned = rng.permutation(aligned, axis=0)
    x[:, (0, related)] = aligned
    return x, np.logical_xor(aligned[:, 0] == 0, aligned[:, 1] == 0)


def run_archive(spec, fit_data, mode):
    x, y = fit_data
    known, partner = (from_data(spec[key]) for key in ("known", "partner"))
    library = Library.restore(({"term": node, "task": "supplied_pool", "role": "subexpression"}
                               for node in spec["definitions"]), capacity=spec["size"])
    partition = Partition(x)
    wanted = ExactRequirement(y)
    counts = Counter()
    indexed = mode.startswith("indexed")
    directed = mode.endswith("docking")

    start = process_time()
    query = library.select("bool", x.shape[1:], max_active=BOUNDED_WIDTH // 2,
                           preferred=known, families=("logical",), mode="selective" if indexed else "compatible")
    inspected = process_time() - start
    operands = [ref.prototype for ref in query.refs][:BOUNDED_WIDTH] if indexed else [ref.prototype for ref in query.refs]

    def value(node):
        counts["signatures_requested"] += 1
        counts["available_cached_signatures"] += int(node in partition.cache)
        return partition.signature(node).values

    anchor = value(known)
    proc = process_time()
    first = match("xor", wanted, anchor, operands, value, kind="bool", directed=directed, counters=counts)
    cold = process_time() - proc
    cold_counts = dict(counts)
    counts.clear()
    proc = process_time()
    second = match("xor", wanted, anchor, operands, value, kind="bool", directed=directed, counters=counts)
    warm = process_time() - proc
    winner = first[0].node if first else known
    program = term("xor", known, winner)
    assert [m.node for m in second] == [m.node for m in first]
    return {"mode": mode, "seed": spec["seed"], "library_size": spec["size"], "corpus": spec["corpus"],
            "stored_definitions": len(library), "definitions_inspected": query.stats["definitions_inspected"],
            "compatible_returned": len(query.refs), "operands_offered": len(operands),
            "selected_target_binding": winner == partner, "target_binding_in_operand_pool": partner in operands,
            "completed_correct_composition": bool(first and first[0].loss == 0.), "bindings_instantiated": 0,
            "retrieval_cpu_seconds": inspected, "cold_match_cpu_seconds": cold, "warm_rematch_cpu_seconds": warm,
            "cold_end_to_end_cpu_seconds": inspected + cold, "cold_counts": cold_counts, "warm_counts": dict(counts),
            "cache": partition.report(), "training_error": None if not first else first[0].loss,
            "program": to_data(program)}


def run(output):
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        raise FileExistsError(protocol_path)
    write_json(protocol_path, {"seeds": SEEDS, "sizes": SIZES, "modes": MODES, "environment": environment(),
                               "fit_observations": 512, "held_out_observations": 4096,
                               "indexed_binding_limit": BOUNDED_WIDTH, "no_templates": True,
                               "sources": {str(p.absolute().relative_to(Path.cwd())): digest(p) for p in
                                           (Path(__file__), Path("rca/incremental.py"), Path("rca/docking.py"),
                                            Path("rca/requirements.py"), Path("rca/library.py"))},
                      "archives": [archive(seed, size, corpus) for seed in SEEDS for size in SIZES
                                   for corpus in CORPORA]})
    protocol = read_json(protocol_path)
    runs = []
    for spec in protocol["archives"]:
        sample = observations(spec["seed"], 0, protocol["fit_observations"], spec["relevant_column"])
        order = spec["seed"] % len(MODES)
        for mode in MODES[order:] + MODES[:order]:
            runs.append(run_archive(spec, sample, mode))
    manifest = output / "frozen.json"
    write_json(manifest, {"protocol_sha256": digest(protocol_path),
                          "models": [{k: row[k] for k in ("seed", "library_size", "corpus", "mode", "program")}
                                     for row in runs]})
    from rca.representation import evaluate
    frozen = read_json(manifest)
    for row, model in zip(runs, frozen["models"], strict=True):
        col = next(archive["relevant_column"] for archive in protocol["archives"]
                   if archive["seed"] == row["seed"] and archive["size"] == row["library_size"])
        x, y = observations(row["seed"], 1, protocol["held_out_observations"], col)
        assert row["program"] == model["program"]
        row["held_out_error"] = float(np.mean(evaluate(from_data(model["program"]), x) != y))
    write_json(output / "retrieval.json", {"frozen_sha256": digest(manifest), "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.output)


if __name__ == "__main__":
    main()
