"""CPU profiles, fresh-process startup samples and an algebraic parity control."""

import argparse
import cProfile
import json
from pathlib import Path
from pstats import Stats
import subprocess
import sys
from time import perf_counter, process_time

from rca.representation import term
from rca.learner import Config, Search, learn
from rca.library import Library
from .protocol import data, depth_samples, groups
from .records import write_json


def startup():
    command = ("import time, json; "
               "c=time.process_time(); w=time.perf_counter(); "
               "import rca.learner; "
               "print(json.dumps([time.process_time()-c, time.perf_counter()-w]))")
    samples = []
    for _ in range(7):
        start = perf_counter()
        completed = subprocess.run([sys.executable, "-c", command], check=True, capture_output=True, text=True)
        cpu, wall = json.loads(completed.stdout)
        samples.append({"import_cpu": cpu, "import_wall": wall, "process_wall": perf_counter() - start})
    return samples


def instrument(kind):
    profiler = cProfile.Profile(timer=process_time)
    seed, label, _, spec = next(g for g in groups("historical", "overlap") if g[:2] == (401, kind))
    sample = data("overlap", seed, label, spec, range(3))
    learned, cost = profiler.runcall(learn, sample[0][1], tuple(row[2] for row in sample),
                                     (kind,) * 3, Library(), Config(), seconds=8.)
    solved = sum(model["fit_validation_exact"] for model in learned)
    stats = Stats(profiler)
    stats_rows = []
    for (path, line, name), (_, calls, own, total, _) in stats.stats.items():
        parent = Path(path).parent
        if parent.parent == Path(__file__).resolve().parents[1] and parent.name in {"rca", "benchmarks"}:
            stats_rows.append({"function": f"{Path(path).parent.name}/{Path(path).name}:{line}:{name}",
                               "calls": calls, "self_cpu": own, "inclusive_cpu": total})
    return {"output": kind, "verified_roots": solved, **cost,
            "top_self_cpu": sorted(stats_rows, key=lambda row: row["self_cpu"], reverse=True)[:22],
            "top_inclusive_cpu": sorted(stats_rows, key=lambda row: row["inclusive_cpu"], reverse=True)[:22]}


def gf2(entries, target):
    """Row echelon solve over GF(2), with an expression provenance bit vector."""
    basis = {}
    for i, entry in enumerate(entries):
        key, provenance = entry.key, 1 << i
        while key:
            pivot = key.bit_length()
            previous = basis.get(pivot)
            if previous is None:
                basis[pivot] = (key, provenance)
                break
            key ^= previous[0]
            provenance ^= previous[1]
    key, provenance = target, 0
    while key:
        previous = basis.get(key.bit_length())
        if previous is None:
            return len(basis), []
        key ^= previous[0]
        provenance ^= previous[1]
    return len(basis), [entry.expr for i, entry in enumerate(entries) if provenance & 1 << i]


def algebra():
    rows = []
    for seed in (401, 503, 607):
        for width in (3, 4):
            x, y = depth_samples(seed, width, range(3))
            with_bank = Search(x, (y,), ("bool",), Config(), .52)
            before = process_time()
            with_bank.atoms("bool")
            with_bank.grid("bool", ("lt", "equal"))
            entries = sorted(with_bank.bank.entries("bool"), key=lambda e: e.expr.units)
            warmed = process_time()
            goal = with_bank.targets[0]
            rank, chosen = gf2(entries, goal.key)
            gf2_cpu = process_time() - warmed
            units = sum(e.units for e in chosen) + len(chosen) - 1 if chosen else None
            exact = False
            if chosen and units <= with_bank.config.max_units:
                node = chosen[0]
                for right in chosen[1:]:
                    node = term("xor", node, right)
                exact = with_bank.verify(goal, node)
            goal.program, goal.objective, goal.exact_at = None, float("inf"), None
            start_pairs = process_time()
            with_bank.pairs("bool")
            rows.append({"seed": seed, "parity_width": width, "dictionary": len(entries),
                         "bank_cpu": warmed - before, "gf2_rank": rank, "gf2_cpu": gf2_cpu,
                         "gf2_operands": len(chosen), "gf2_units": units,
                         "gf2_verified_within_limit": exact, "pair_cpu": process_time() - start_pairs,
                         "pairs_verified": goal.exact_at is not None})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("startup", "instrument", "algebra"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actions = {"startup": startup, "algebra": algebra,
               "instrument": lambda: [instrument(kind) for kind in ("bool", "int")]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, actions[args.kind]())


if __name__ == "__main__":
    main()
