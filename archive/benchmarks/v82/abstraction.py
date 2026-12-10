"""Replay coherent witnesses and compare isolated vs composed accepted evidence."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time

from benchmarks.records import digest, read_json, write_json
from benchmarks.v8.language_diagnostics import SEEDS, corpus, run_witnesses
from rca.abstraction import Vocabulary
from rca.representation import from_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--composition", type=Path, default=Path("results/v82/composition"))
    parser.add_argument("--output", type=Path, default=Path("results/v82/abstraction"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_path = args.composition / "frozen.json"
    frozen = read_json(frozen_path)
    accepted = []
    for trial in frozen["trials"]:
        if trial["config"][0] != "conditional" or not trial["config"][3]:
            continue
        trace = args.composition / trial["trace"]["path"]
        if trial["trace"]["sha256"] != digest(trace):
            raise ValueError(f"Modified frozen trace {trace}")
        for edit in read_json(trace)["edits"]:
            if edit.get("composition") is None or not edit["promoted"]:
                continue
            accepted.append({"task": trace.parent.name, "id": edit["id"], "trajectory": edit["trajectory"],
                             "operands": edit["constructed_sources"], "composition": edit["composition"]})
    protocol = {"composition_manifest_sha256": digest(frozen_path),
                "intended_offsets": [2, 5], "witnesses": [{"seed": seed, "corpus": corpus(seed)} for seed in SEEDS],
                "accepted": accepted}
    path = args.output / "abstraction_evidence.json"
    write_json(path, protocol)
    diagnostic = run_witnesses(read_json(path))
    results = {}
    for mode in ("isolated", "with-composition"):
        vocabulary = Vocabulary(capacity=24)
        start = process_time()
        for row in accepted:
            nodes = row["operands"] if mode == "isolated" else [row["composition"], *row["operands"]]
            vocabulary.observe(tuple(map(from_data, nodes)), row["task"], source=mode,
                               investigation=(row["task"], row["id"]), lineage=(row["task"], row["trajectory"]))
        templates = vocabulary.snapshot()
        results[mode] = {"cpu_seconds": process_time() - start, "counts": dict(vocabulary.stats),
                         "root_operators": dict(Counter(t["prototype"][0] for t in templates)),
                         "templates": templates}
    write_json(args.output / "abstraction.json", {"evidence_sha256": digest(path), "accepted_investigations": len(accepted),
                                                "mixed_witnesses": diagnostic, "composition_replay": results})


if __name__ == "__main__":
    main()
