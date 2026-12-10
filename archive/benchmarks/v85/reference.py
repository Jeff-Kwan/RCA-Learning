"""Reduce archived and replayed v8.2 coverage records into comparable rows."""

import argparse
from pathlib import Path

from benchmarks.records import digest, read_json, write_json


def compact(pair, docking):
    gate_runs = read_json(pair)["runs"]
    pure_runs = read_json(docking)["results"]
    gates = []
    for arm in gate_runs:
        funnel = arm["target_funnel"]
        gates.append({
            **{key: arm[key] for key in ("seed", "condition", "form", "investigation_cpu_seconds")},
            "gate_sketches": funnel["proposed_gate_sketch"],
            "target_gate_sketches": funnel.get("proposed_gate_sketch_all", 0),
            "completed_moves": funnel["completed_move"],
            "completed_correct_branch_pairs": funnel.get("completed_move_required_branches", 0),
            "chosen_bytes": arm["heldout"]["size_bytes"],
            "heldout_mse": arm["heldout"]["loss"],
        })
    pure = [{key: arm[key] for key in ("seed", "case", "directed", "anchors_available", "anchors_attempted",
                                       "counts", "cpu_seconds", "held_out_loss", "marginal_correlations")}
            for arm in pure_runs if arm["case"].endswith("_distractors")]
    return {"pair_record_sha256": digest(pair), "pure_record_sha256": digest(docking),
            "failed_roots": gates, "pure_interactions": pure}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    historical = Path("results/v82")
    reference = compact(historical / "composition_intervention/intervention.json",
                        historical / "docking/docking.json")
    replay = compact(args.replay / "pair/intervention.json", args.replay / "docking/docking.json")
    comparisons = {}
    for section in ("failed_roots", "pure_interactions"):
        comparisons[section] = all({key: value for key, value in o.items() if not key.endswith("cpu_seconds")}
                                   == {key: value for key, value in n.items() if not key.endswith("cpu_seconds")}
                                   for o, n in zip(reference[section], replay[section], strict=True))
    write_json(args.output, {"archived": reference, "replayed": replay, "matches_ignoring_cpu": comparisons})


if __name__ == "__main__":
    main()
