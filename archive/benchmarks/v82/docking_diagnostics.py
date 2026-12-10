"""Frozen exact, weighted and pure-interaction semantic matching controls."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json
from rca import docking, requirements
from rca.approximate import warmup
from rca.context import LocalRequirement, Site
from rca.native import compile_native
from rca.representation import evaluate, from_data, term, to_data


SEEDS = (59, 60, 61)
CASES = ("wrapped_add", "approximate_add", "weighted_comparison", "branch_preference",
         "lookup_key", "xor_known", "xor_unknown", "xor_distractors", "product_known",
         "product_unknown", "product_distractors")
FIT_ROWS, TEST_ROWS = 1024, 4096


def variant(case, seed, split):
    rng = np.random.default_rng(np.random.SeedSequence([1873, CASES.index(case), seed, split]))
    n = FIT_ROWS if split == 0 else TEST_ROWS
    width = 48 if case.endswith("distractors") or not case.endswith("unknown") else 2
    low, high = (0, 2) if case.startswith("xor") else (-8, 9)
    if case.startswith("product"):
        low, high = -8, 9
    x = rng.integers(low, high, (n, width), dtype=np.int32)
    a, b = 0, 1
    if case == "wrapped_add":
        x[:, a] = np.where(x[:, a] > 0, np.iinfo(np.int32).max - 1, np.iinfo(np.int32).min + 1)
        y = np.add(x[:, a], x[:, b], dtype=np.int32)
    elif case == "approximate_add":
        y = x[:, a] + x[:, b] + rng.normal(scale=.25, size=n)
    elif case == "weighted_comparison":
        y = x[:, a] < x[:, b]
    elif case == "branch_preference":
        y = np.where(x[:, 2] <= -.5, 1.2 * x[:, a] + .6, -.9 * x[:, b] - .8) + rng.normal(scale=.25, size=n)
    elif case == "lookup_key":
        y = np.asarray((1., 5., -2.))[np.searchsorted((-2., 2.), x[:, b], side="right")] + rng.normal(scale=.22, size=n)
    elif case.startswith("xor"):
        if n % 4 != 0:
            raise ValueError("Exact balanced XOR requires complete groups")
        patterns = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
        x[:, (a, b)] = np.tile(patterns, (n // 4, 1))[rng.permutation(n)]
        y = (x[:, a] ^ x[:, b]).astype(bool)
    else:
        y = x[:, a] * (2. * x[:, b] + .3) + rng.normal(scale=.25, size=n)
    return x, y


def views(case, x, y):
    reads = tuple(term("at", i) for i in range(x.shape[1]))
    if case.startswith("xor"):
        nodes = tuple(term("threshold", node, .5) for node in reads)
        return "xor", ExactRequirement(y), nodes, lambda anchor, best: term("xor", anchor, best.node), None, False
    if case.startswith("product"):
        form = lambda anchor, best: term("mul", anchor, term("affine", best.node, *best.coefficients))
        return "mul", ScalarRequirement(y), reads, form, "real", True
    if case == "wrapped_add":
        return "add", ExactRequirement(y), reads, lambda anchor, best: term("add", anchor, best.node), "int", False
    if case == "approximate_add":
        form = lambda anchor, best: term("real", term("add", anchor, best.node))
        return "add", ScalarRequirement(y), reads, form, "real", False
    if case == "weighted_comparison":
        loss0, loss1 = np.where(y, 1. + np.abs(x[:, 0]), 0.), np.where(y, 0., 1. + np.abs(x[:, 1]))
        return "lt", BooleanRequirement(loss0, loss1), reads, lambda anchor, best: term("lt", anchor, best.node), None, False
    if case == "branch_preference":
        left, right = term("affine", reads[0], 1.2, .6), term("affine", reads[1], -.9, -.8)
        nodes = tuple(term("threshold", n, -.5) for n in reads)
        form = lambda _, best: term("choose", best.node, left, right)
        return "choose", ScalarRequirement(y), nodes, form, (left, right), False
    nodes = tuple(term("key", read, (-2., 2.)) for read in reads)
    table, default = (1., 5., -2.), .4
    form = lambda _, best: term("lookup", best.node, table, default)
    return "lookup", ScalarRequirement(y), nodes, form, (table, default, len(y)), False


ExactRequirement = requirements.ExactRequirement
ScalarRequirement = requirements.ScalarRequirement
BooleanRequirement = requirements.BooleanRequirement


def diagnostic(case, seed, directed):
    x, y = variant(case, seed, 0)
    op, req, nodes, form, special, affine = views(case, x, y)
    root = term("flag", 0) if y.dtype.kind == "b" else term("scalar", 0.)
    context = LocalRequirement(Site((), root), root, x, y, np.zeros(len(y)), "mse")
    counts = Counter()
    rng = np.random.default_rng(np.random.SeedSequence([391, seed]))
    if case.endswith(("unknown", "distractors")):
        anchors = tuple(nodes[i] for i in rng.permutation(len(nodes))[:min(4, len(nodes))])
    elif op in ("choose", "lookup"):
        anchors = (None,)
    else:
        anchors = nodes[:1]
    possibilities = []
    start = process_time()
    seen = set()

    def behavior(node):
        if node in seen:
            counts["signature_reuses"] += 1
        else:
            seen.add(node)
            counts["signature_acquisitions"] += 1
        return context.signature(node).values

    for anchor in anchors:
        pool = tuple(n for n in nodes if n != anchor)
        if op == "choose":
            known = tuple(map(behavior, special))
        elif op == "lookup":
            known = special
        else:
            known = behavior(anchor)
        result = docking.match(op, req, known, pool, behavior,
                               operand=0 if anchor is None else 1, kind=special if anchor is not None else None,
                               directed=directed, affine=affine, counters=counts)
        if result:
            selected = result[0]
            node = form(anchor, selected)
            possibilities.append((selected.loss, node))
            counts["completed_compositions"] += 1
    elapsed = process_time() - start
    estimated, selected = min(possibilities, key=lambda item: item[0])
    outputs = evaluate(selected, x)
    fit = float(np.mean(req.loss(outputs)))
    return {"case": case, "seed": seed, "directed": directed, "cpu_seconds": elapsed, "counts": dict(counts),
            "anchors_available": len(nodes), "anchors_attempted": len(anchors),
            "match_score": estimated, "forward_fit_objective": fit, "program": to_data(selected),
            "marginal_correlations": _correlations(x, y)}


def _correlations(x, y):
    if y.std() == 0.:
        return [0., 0.]
    return [float(np.corrcoef(x[:, i], y)[0, 1]) if x[:, i].std() else 0. for i in range(2)]


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    protocol = output / "protocol.json"
    frozen = output / "frozen.json"
    if protocol.exists():
        raise FileExistsError(f"Study already present in {output}")
    metadata = {"seeds": SEEDS, "cases": CASES, "fit_rows": FIT_ROWS, "held_out_rows": TEST_ROWS,
                "methods": ["construct each forward behavior", "match compact pullback"],
                "unknown_anchors": "up to four seeded compatible operands, with equal order for both methods",
                "harness_sha256": digest(source),
                "implementation_sha256": {str(p): digest(p) for p in (
                    Path("rca/docking.py"), Path("rca/requirements.py"), Path("rca/context.py"))},
                "environment": environment()}
    write_json(protocol, metadata)
    setup = warmup()
    arms = [diagnostic(case, seed, directed) for case in CASES for seed in SEEDS for directed in (False, True)]
    write_json(frozen, {"protocol_sha256": digest(protocol), "arms": arms})
    results = []
    archived = read_json(frozen)
    if archived["protocol_sha256"] != digest(protocol):
        raise ValueError("Protocol changed after freezing")
    for arm in archived["arms"]:
        x, y = variant(arm["case"], arm["seed"], 1)
        node = from_data(arm["program"])
        plan = compile_native(node)
        predicted = plan.run(x)
        loss = np.not_equal(predicted, y).mean() if y.dtype.kind in "biu" else np.mean((predicted - y)**2)
        results.append({**arm, "held_out_loss": float(loss), "bytes": plan.size_bytes})
    write_json(output / "docking.json", {"setup": setup, "frozen_sha256": digest(frozen), "results": results})
    (output / "README.md").write_text(
        "# Operator-completion diagnostics\n\n[Protocol](protocol.json), [frozen programs](frozen.json), "
        "and [held-out metrics](docking.json). The forward and requirement-directed arms inspect the same "
        "seeded operands and can use the same fitted operator form. Known-operand and pure interaction cases are separate.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82/docking"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
