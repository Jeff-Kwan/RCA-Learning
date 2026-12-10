"""Test whether consolidation-sourced definitions help on a fresh signed contrast."""

import argparse
from pathlib import Path

from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v8.language_transfer import COST, observations, run_task
from rca.approximate import metrics, warmup
from rca.library import Library
from rca.native import set_operation_costs
from rca.representation import from_data, subterms


def comparison(output):
    archive_path = output / "language_transfer_archives.json"
    borrowed = read_json(archive_path)["signed"]
    source = output / "language_transfer_protocol.json"
    original = read_json(source)
    task = {"name": "new-signed-binding", "index": 29, "width": 20, "terms": [(15, 11)],
            "coefficients": [1.25], "rule": "difference", "lag": 4, "noise": .45}
    ordinary = [entry for entry in borrowed["abstractions"] if "consolidation" not in entry["witness_sources"]]
    modes = {"bound": (), "ordinary-provenance": ordinary,
             "including-consolidation": borrowed["abstractions"]}
    protocol = {"seed": 59, "definition_archive_sha256": digest(archive_path),
                "transfer_protocol_sha256": digest(source), "source_sha256": digest(Path(__file__)),
                "cost_sha256": digest(COST),
                "learner_sources": {path.as_posix(): digest(path) for path in sorted(Path("rca").glob("*.py"))},
                "fit_compare_validation_promotion_test_rows":
                    original["fit_compare_validation_promotion_test_rows"],
                "relative_validation_threshold": original["relative_validation_threshold"],
                "cpu_allowance": 5.0, "task": task, "environment": environment(),
                "template_counts": {mode: len(templates) for mode, templates in modes.items()},
                "control": "Same final bound donor archive. Remove all templates with any consolidation support "
                           "in the ordinary-provenance arm. This is a provenance control."}
    protocol_path = output / "consolidation_language_protocol.json"
    write_json(protocol_path, protocol)
    protocol = read_json(protocol_path)
    setup = warmup()
    set_operation_costs(read_json(COST))
    runs = [run_task(protocol, task, mode, Library.restore(borrowed["definitions"], abstractions=templates),
                     protocol["cpu_allowance"], abstract=False) for mode, templates in modes.items()]
    frozen_path = output / "consolidation_language_frozen.json"
    write_json(frozen_path, {"protocol_sha256": digest(protocol_path),
                             "programs": {run["condition"]: run["program"] for run in runs}})
    saved = read_json(frozen_path)
    x, y = observations(protocol, task, 4)
    for run in runs:
        root = from_data(saved["programs"][run["condition"]])
        run["heldout"] = metrics(root, x, y, "mse")
        deployed = set(subterms(root))
        retained = set()
        consolidation_edits = 0
        for edit in run["edits"]:
            template = edit["template"]
            if template is None or "consolidation" not in template["witness_sources"]:
                continue
            consolidation_edits += 1
            if len(edit["constructed_sources"]) == 1:
                retained.update(deployed.intersection(map(from_data, edit["constructed_sources"])))
        run["consolidation_template_edits"] = consolidation_edits
        run["single_source_consolidation_dependencies_retained"] = len(retained)
    write_json(output / "consolidation_language.json",
               {"frozen_sha256": digest(frozen_path), "setup": setup, "runs": runs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v8"))
    comparison(parser.parse_args().output)


if __name__ == "__main__":
    main()
