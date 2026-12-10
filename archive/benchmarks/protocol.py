"""Synthetic benchmark contexts and independent evaluation splits."""

from pathlib import Path

import numpy as np

from rca.representation import WIDTH, evaluate, term
from .records import digest


SEEDS = {"historical": (401, 503, 607), "fresh": (1009, 1103, 1201)}
SUITES = ("standalone", "streams", "curricula", "overlap", "depth")
BUDGETS = (.12, .26, .52)
CURRICULA = ("ordered", "shuffled", "missing", "hard_first", "misleading")
SPLIT_SIZES = (80, 96, 112, 512)
SOURCE_FILES = (
    "benchmarks/protocol.py", "benchmarks/bench.py", "benchmarks/records.py",
    "rca/representation.py", "rca/learner.py", "rca/library.py",
)


def comparison_pairs(columns):
    return [term("lt", term("read", a), term("read", b))
            for a, b in zip(columns[::2], columns[1::2], strict=True)]


def reference_tasks(seed):
    rng = np.random.default_rng(seed)
    columns = rng.permutation(WIDTH)

    def read(i):
        return term("read", columns[i])

    a, b, c, d = comparison_pairs(columns[:8])
    gap = int(rng.integers(1, 4))
    source = term("input")
    pair = term("xor", a, b)
    return {
        "parity3": term("xor", pair, c),
        "parity4": term("xor", pair, term("xor", c, d)),
        "nested_arithmetic": term("sub", term("add", read(0), read(7)),
                                  term("minimum", read(2), read(3))),
        "and_comparisons": term("both", a, b),
        "conditional": term("select", a, term("add", read(3), read(4)), read(6)),
        "sequence": term("sub_seq", term("shift", source, -gap), term("shift", source, gap)),
        "mix_arithmetic": term("sub", term("sum_window", int(columns[0]) % 12, 3),
                               term("minimum", read(2), read(3))),
    }


def narrow_tasks(seed):
    a, b, c, d = comparison_pairs(np.random.default_rng(seed + 115).permutation(8))
    pair = term("xor", a, b)
    return {
        "narrow_xor2": pair,
        "narrow_parity3": term("xor", pair, c),
        "narrow_parity4": term("xor", pair, term("xor", c, d)),
    }


def standalone_tasks(seed):
    tasks = [(name, node, False) for name, node in reference_tasks(seed).items() if name != "mix_arithmetic"]
    tasks.extend((name, node, True) for name, node in narrow_tasks(seed).items())
    return [(name, node, narrow, 1400 + i) for i, (name, node, narrow) in enumerate(tasks)]


def stream_tasks(seed):
    def difference(position, offset):
        return term("sub", term("read", position + offset), term("read", position))

    tasks = [(f"source_{i}", difference(p, 2), False) for i, p in enumerate(range(0, 13, 2))]
    tasks.extend((f"related_{i}", difference(p, 2), False) for i, p in enumerate(range(1, 14, 2)))
    tasks.extend((
        ("changed_gap", difference(3, 4), False),
        ("unrelated_minimum", term("minimum", term("read", 4), term("read", 11)), False),
    ))
    tasks.extend((name, node, True) for name, node in narrow_tasks(seed).items())
    tasks.append(("conditional", reference_tasks(seed)["conditional"], False))
    return [(name, node, narrow, 1500 + i) for i, (name, node, narrow) in enumerate(tasks)]


def curriculum_tasks(seed, curriculum):
    rng = np.random.default_rng(seed + 542)
    a, b, c, d = comparison_pairs(rng.permutation(8))
    u, v = term("lt", *reversed(c.args)), term("lt", *reversed(d.args))
    base = term("xor", a, b)
    related = {
        "base2": base,
        "base3": term("xor", base, c),
        "hard4": term("xor", base, term("xor", c, d)),
        "client3": term("xor", base, d),
        "client4": term("xor", base, term("xor", u, d)),
        "unrelated": term("minimum", term("read", 7), term("read", 4)),
        "changed": term("xor", term("xor", a, u), v),
    }
    ordered = ("base2", "base3", "hard4", "client3", "client4", "conditional", "sequence")
    names = {
        "ordered": ordered,
        "shuffled": tuple(rng.permutation(ordered)),
        "missing": ("hard4", "client3", "client4", "nested_arithmetic", "conditional", "sequence", "and_comparisons"),
        "hard_first": ("hard4", "client3", "client4", "base2", "base3", "conditional", "sequence"),
        "misleading": ("unrelated", "changed", "hard4", "client3", "client4", "conditional", "sequence"),
    }[curriculum]
    all_tasks = reference_tasks(seed) | related
    task_ids = {name: 1600 + i for i, name in enumerate(
        (*related, "nested_arithmetic", "conditional", "sequence", "and_comparisons"))}
    return [(name, all_tasks[name], name in related, task_ids[name]) for name in names]


def groups(panel, suite, seeds=None, cpu=None):
    """Yield the same specifications for training and test generation."""
    for seed in SEEDS[panel] if seeds is None else seeds:
        if suite == "standalone":
            yield seed, "independent", cpu or .52, standalone_tasks(seed)
            if panel == "fresh":
                extra = reference_tasks(seed)["mix_arithmetic"]
                yield seed, "arithmetic_extra", cpu or .52, [("mix_arithmetic", extra, False, 1799)]
        elif suite == "streams":
            yield seed, "ordered", cpu or .32, stream_tasks(seed)
        elif suite == "curricula":
            for curriculum in CURRICULA:
                yield seed, curriculum, cpu or .52, curriculum_tasks(seed, curriculum)
        elif suite == "overlap":
            for output in ("bool", "int"):
                yield seed, output, cpu or .65, [(f"root_{root}", None, False, root) for root in range(3)]
        elif suite == "depth":
            for budget in BUDGETS if cpu is None else (cpu,):
                for width in (2, 3, 4):
                    yield seed, f"depth_{width}", budget, [(f"parity{width}", None, False, width)]


def task_samples(seed, index, node, narrow, parts):
    rows = []
    for part in parts:
        bound = 48 if part == 3 else 12 + index % 3
        rng = np.random.default_rng(np.random.SeedSequence((seed, index, part, 55201)))
        x = rng.integers(-bound, bound + 1, (SPLIT_SIZES[part], WIDTH), dtype=np.int32)
        if narrow:
            x[:, 8:] = 0
        rows.append(x)
    return tuple(rows), tuple(evaluate(node, x) for x in rows)


def overlap_inputs(seed, parts):
    rows = []
    for part in parts:
        rng = np.random.default_rng(np.random.SeedSequence((seed, part, 9134)))
        bound = 48 if part == 3 else 12
        x = rng.integers(-bound, bound + 1, (SPLIT_SIZES[part], WIDTH), dtype=np.int32)
        x[:, 10:] = 0
        rows.append(x)
    return tuple(rows)


def overlap_targets(seed, kind):
    columns = np.random.default_rng(seed + 129).permutation(10)
    if kind == "bool":
        a, b, c, d, e = comparison_pairs(columns)
        shared = term("xor", a, b)
        return [term("xor", shared, term("xor", left, right)) for left, right in ((c, d), (c, e), (d, e))]
    reads = [term("read", col) for col in columns]
    a, b, c, d, e = [term("add", *reads[i:i + 2]) for i in range(0, 10, 2)]
    shared = term("add", a, b)
    return [term("sub", shared, term("add", left, right)) for left, right in ((c, d), (c, e), (d, e))]


def depth_samples(seed, width, parts):
    columns = np.random.default_rng(seed + 1901).permutation(10)
    target, *remaining = comparison_pairs(columns[:2 * width])
    for other in remaining:
        target = term("xor", target, other)
    xs = overlap_inputs(seed, parts)
    return xs, tuple(evaluate(target, x) for x in xs)


def data(suite, seed, group, tasks, parts):
    if suite == "overlap":
        xs = overlap_inputs(seed, parts)
        targets = overlap_targets(seed, group)
        return [(name, xs, tuple(evaluate(target, x) for x in xs), group, i)
                for i, ((name, *_), target) in enumerate(zip(tasks, targets, strict=True))]
    if suite == "depth":
        name, _, _, width = tasks[0]
        xs, ys = depth_samples(seed, width, parts)
        return [(name, xs, ys, "bool", width)]
    return [(name, *task_samples(seed, index, node, narrow, parts), node.kind, index)
            for name, node, narrow, index in tasks]


def hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: digest(root / name) for name in SOURCE_FILES}
