"""Exercise finite typed recipe prefixes before any expensive fitting."""

import argparse
from itertools import combinations_with_replacement, product
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, environment, write_json
from rca.abstraction import generalize
from rca.frontier import Frontier, Recipe
from rca.representation import evaluate, term, to_data


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "coverage.json").exists():
        raise FileExistsError(output)

    frontier = Frontier((4,))
    raw = tuple(term("at", i) for i in range(4))
    gates = tuple(term("threshold", node, 0.) for node in raw)
    observations = np.random.default_rng(59).integers(-12, 13, (48, 4), dtype=np.int32)
    rows = {}

    def record(name, expected, nodes, work, start, exclusion):
        unique = set(nodes)
        signature_bytes = {evaluate(node, observations).tobytes() for node in unique}
        missing = expected - unique
        unexpected = unique - expected
        rows[name] = {
            "admissible": len(expected), "reached": len(expected & unique), "screened": len(unique),
            "constructed_selected_prefix": len(nodes), "duplicates": len(nodes) - len(unique),
            "recipe_or_decoder_positions": work, "nonselected_positions": work - len(nodes),
            "nonselected_positions_explanation": exclusion, "observed_semantics": len(signature_bytes),
            "permanently_excluded_in_prefix": len(missing), "unexpected_expressions": len(unexpected),
            "missing": sorted((to_data(node) for node in missing), key=repr),
            "elapsed_cpu_seconds": process_time() - start,
        }

    for recipe, arguments in (
        (Recipe("abs", "int", ("raw",)), ((node,) for node in raw)),
        (Recipe("sub", "int", ("raw", "raw")), product(raw, repeat=2)),
        (Recipe("absdiff", "int", ("raw", "raw")), combinations_with_replacement(raw, 2)),
        (Recipe("choose", "int", ("raw_bool", "raw", "raw")), product(gates, raw, raw)),
    ):
        work = len(raw) ** len(recipe.roles)
        expected = {term(recipe.op, *args) for args in arguments}
        start = process_time()
        nodes = [recipe.build(values) for rank in range(work)
                 if (values := frontier._ordinary_arguments(recipe.roles, rank, recipe.op)) is not None]
        record(recipe.op, expected, nodes, work, start,
               "Reverse order skipped only for the commutative operand pair" if recipe.op == "absdiff"
               else "All finite coordinates are valid")

    start = process_time()
    expected = {term("abs", term("sub", a, b)) for a, b in product(raw, repeat=2)}
    nodes = []
    pending = set(expected)
    for rank in range(30000):
        node = frontier.expression("int", rank)
        if node in expected:
            nodes.append(node)
            pending.discard(node)
        if not pending:
            break
    record("nested_abs_sub", expected, nodes, rank + 1, start,
           "Includes other valid grammar structures outside the selected shape, plus invalid cells")

    start = process_time()
    acquired = Frontier((9,))
    examples = [term("absdiff", term("at", i), term("at", i + 2)) for i in (0, 1, 2)]
    template = generalize(examples, ("donor-a", "donor-b", "donor-c"))
    acquired.add_template(template)
    expected = {term("absdiff", term("at", i), term("at", i + 2)) for i in range(7)}
    nodes = [bound[0] for rank in range(9)
             if (bound := acquired._addition_arguments(template, ("raw",), 0, rank)) is not None]
    observations = np.random.default_rng(59).integers(-12, 13, (48, 9), dtype=np.int32)
    record("offset_template", expected, nodes, 9, start,
           "Both out-of-range bindings fail the common input-coordinate domain")

    write_json(output / "coverage.json", {
        "protocol": "Independent eager prefix oracle versus production ordinary rank construction",
        "seed": 59, "screen_rows": 48, "timing_includes": "Decoding and semantic screening",
        "environment": environment(), "harness_sha256": digest(Path(__file__)),
        "frontier_sha256": digest(Path(__file__).parents[2] / "rca/frontier.py"), "cases": rows,
    })
    assert not any(row["permanently_excluded_in_prefix"] or row["unexpected_expressions"]
                   for row in rows.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
