"""Isolate two known-executable evaluation choices without altering production."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from benchmarks.records import digest, read_json, write_json
from benchmarks.v7.common import COST
from rca import native
from rca.approximate import warmup
from rca.context import LocalRequirement
from rca.representation import from_data, term, to_data

from .replay import (agreement, benchmark, candidate_moves, compare_sets, fit_batch,
                     observations, verification)


def static_subset(node):
    if node.op == "choose":
        return static_subset(node.args[1])
    if node.op == "count":
        return term("const", 0)
    return term(node.op, *(static_subset(arg) if hasattr(arg, "op") else arg for arg in node.args))


def run(fixture_path, completed_path, output, dataset):
    fixture = read_json(fixture_path)
    completed = read_json(completed_path)
    x, y, comparative, target = observations(fixture, dataset)
    moves = candidate_moves(fixture)
    variants = {}
    for name in ("early", "developed"):
        root = from_data(fixture["roots"][name])
        static = static_subset(root)
        programs = [term("combine", static, from_data(row["correction"]))
                    for row in completed["candidates"][name]]
        plans = native.compile_native(static), [native.compile_native(node) for node in programs]
        scores = {}
        for mode in ("native", "shared"):
            comparisons, results = benchmark(
                lambda: verification(static, programs, plans, comparative, target, execution=mode, look="full"))
            scores[mode] = results | {"comparisons": comparisons}
        scores["agreement"] = agreement(scores["native"]["comparisons"], scores["shared"]["comparisons"])

        regular, full = benchmark(lambda: fit_batch(root, x, y, moves, "progressive"))
        original = LocalRequirement.value
        bypass = 0

        def value(context, node):
            nonlocal bypass
            if node.op == "combine" and not context.site.path and node.args[0] == context.root:
                bypass += 1
                return context.current + original(context, node.args[1])
            return original(context, node)

        with patch.object(LocalRequirement, "value", value):
            reused, cheap = benchmark(lambda: fit_batch(root, x, y, moves, "progressive"))
        match = compare_sets(regular, reused, lambda node: (
            None if node is None else float(native.compile_native(node).run(comparative).mean())))
        # Establish exact model equality and exact logits, not just a scalar
        # score. The check uses identical evaluation for both expressions.
        equal = [a == b for a, b in zip(regular, reused, strict=True)]
        if not all(equal):
            raise AssertionError("Incumbent reuse changed fitted programs")
        serialized, serialize_time = benchmark(lambda: (json.dumps(to_data(root)), {}))
        variants[name] = {"static_projection": {"root": to_data(static), "bytes": plans[0].size_bytes, "pairs": scores},
                          "stability_comparisons": {"full_candidate": full, "reuse_root": cheap, "agreement": match,
                                                    "equal_expressions_including_none": sum(equal),
                                                    "bypasses_across_repeats": bypass},
                          "outside_budget_snapshot": {"serialized_bytes": len(serialized.encode()), **serialize_time}}
        print(f"{name} static and root-reuse controls done", flush=True)
    write_json(output, {"fixture_sha256": digest(fixture_path), "completed_sha256": digest(completed_path),
                        "version": "v8.5", "harness_sha256": digest(Path(__file__)), "cases": variants})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path("results/throughput/fixture.json"))
    parser.add_argument("--completed", type=Path, default=Path("results/throughput/candidates.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    warmup()
    native.set_operation_costs(read_json(COST))
    run(args.fixture, args.completed, args.output, args.data)


if __name__ == "__main__":
    main()
