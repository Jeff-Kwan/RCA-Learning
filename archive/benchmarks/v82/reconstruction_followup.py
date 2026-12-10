"""Test whether calibrating a complementary operand repairs a missed group fit."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from benchmarks.v7.common import COST
from rca import consolidation, requirements
from rca.approximate import warmup
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.native import set_operation_costs
from rca.representation import from_data, replace, term, to_data

from .reconstruction import SEEDS, data, locate, quality, route_for


def centered_pairs(group, context, sources):
    """Compare calibrated partners under the existing scalar loss pullback."""
    desired = requirements.ScalarRequirement(context.value(group))
    values = [(node, context.value(node).astype(float)) for node in sources]
    anchors = []
    for node, raw in values:
        slope, intercept = desired.fit_affine(raw)
        known = slope * raw + intercept
        anchors.append((float(np.mean(desired.loss(known))), node, known))
    result = []
    observations = 0
    for _, a, known in sorted(anchors, key=lambda row: row[0])[:2]:
        local = requirements.pullback("add", desired, known, operand=1, kind="real")
        candidates = []
        for b, values_ in values:
            if b != a:
                slope, intercept = local.fit_affine(values_)
                error = float(np.mean(local.loss(slope * values_ + intercept)))
                candidates.append((error, b))
                observations += 1
        if candidates:
            result.append((a, min(candidates, key=lambda row: row[0])[1]))
    return tuple(dict.fromkeys(result)), observations


def run(output):
    original_path = output / "protocol.json"
    protocol = read_json(original_path)
    predecessors = {case: from_data(root) for case, root in protocol["initial_programs"].items()}
    setup = warmup()
    set_operation_costs(read_json(COST))
    design = output / "followup_protocol.json"
    write_json(design, {"previous_protocol_sha256": digest(original_path), "cost_sha256": digest(COST),
                        "followup_sha256": digest(Path(__file__)), "seeds": SEEDS,
                        "interventions": ["affine-calibrated residual ranking on the same operands",
                                          "known structural pair supplied; both weights and intercept refitted"]})
    episodes = []
    for case, seed in (*(("supplied", seed) for seed in SEEDS), ("developed", 59)):
        root = predecessors[case]
        op, _, _ = locate(case, root)
        x, y = data(case, seed, 0, root)
        xc, yc = data(case, seed, 1, root)
        partition = Partition(x)
        context = LocalRequirement(Site(op.path, op.node, op.additive, consolidation=op), root, x, y,
                                   partition.reset(root), "mse", partition)
        pool = consolidation._numerical_sources(op.group, tuple(term("at", j) for j in range(x.shape[1])))
        start = process_time()
        pairs, count = centered_pairs(op.group, context, pool)
        cpu = process_time() - start
        interventions = {"affine_calibrated": pairs}
        if case == "supplied":
            a = term("absdiff", term("at", 0), term("at", 3))
            b = term("minimum", term("at", 1), term("at", 5))
            interventions["supplied_pair"] = ((a, b),)
        for mode, selected in interventions.items():
            route = route_for(root, xc, op)
            baseline = quality(root, root, xc, yc, route=route)
            choices = []
            for pair in selected:
                amended = replace(root, op.path, consolidation.fit(op, consolidation.Plan("joint_behavior", pair), context))
                score = quality(root, amended, xc, yc, route=route)
                choices.append((amended, score, [to_data(node) for node in pair]))
            node, score, names = min(choices, key=lambda row: row[1]["objective"])
            improved = score["objective"] + 1e-8 < baseline["objective"]
            episodes.append({"case": case, "seed": seed, "mode": mode, "before": baseline, "compared": score,
                             "nominated_pair": names, "cpu_seconds": cpu if mode == "affine_calibrated" else 0.,
                             "partner_fits": count if mode == "affine_calibrated" else 0,
                             "candidate_improves": improved, "program": to_data(node if improved else root)})
    frozen = output / "followup_frozen.json"
    write_json(frozen, {"protocol_sha256": digest(design), "episodes": episodes})
    selected = read_json(frozen)
    if selected["protocol_sha256"] != digest(design):
        raise ValueError("Frozen followup protocol changed")
    for stage in selected["episodes"]:
        case, seed = stage["case"], stage["seed"]
        root = predecessors[case]
        op, _, _ = locate(case, root)
        x, y = data(case, seed, 4, root)
        stage["heldout"] = quality(root, from_data(stage["program"]), x, y, route=route_for(root, x, op))
    write_json(output / "followup.json", {"frozen_sha256": digest(frozen), "setup": setup,
                                         "episodes": selected["episodes"]})
    readme = output / "README.md"
    extra = ("\n[Counterfactual repair](followup.json) separates supplied-pair feasibility from affine-calibrated "
             "residual ranking on identical operands. The interventions did not change the production learner.\n")
    readme.write_text(readme.read_text() + extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v82/reconstruction"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
