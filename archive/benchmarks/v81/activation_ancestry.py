"""Check whether acquired expressions in frozen programs came from accepted ancestors."""

import argparse
from pathlib import Path

from benchmarks.records import digest, read_json, write_json
from rca.abstraction import normalize_witness
from rca.representation import from_data, subterms, term, to_data


def audit(base):
    freeze = base / "frozen.json"
    protocol = read_json(base / "protocol.json")
    findings = []
    for trial in read_json(freeze)["trials"]:
        trace_entry, model_entry = trial["trace"], trial["model"]
        trace_path, model_path = base / trace_entry["path"], base / model_entry["path"]
        if digest(trace_path) != trace_entry["sha256"] or digest(model_path) != model_entry["sha256"]:
            raise ValueError(f"Frozen model or trace changed in {trace_path.parent}")
        trace, selected = read_json(trace_path), read_json(model_path)["program"]
        checkpoint = min(trace["history"], key=lambda h: h["validation"]["objective"])
        if checkpoint["program"] != selected:
            raise ValueError(f"Selected checkpoint and frozen executable disagree in {model_path.parent}")
        edits = {edit["id"]: edit for edit in trace["edits"]}
        parents = {event["id"]: event["parent"] for event in trace["population"]["trace"]
                   if event["event"] == "rollback"}
        parents.update({identifier: edit["parent"] for identifier, edit in edits.items()})
        ancestor_ids = set()
        node = checkpoint["id"]
        while node != 0:
            if node in ancestor_ids:
                raise ValueError("Cyclic edit ancestry")
            ancestor_ids.add(node)
            node = parents[node]
        retained = {normalize_witness(p) for p in subterms(from_data(selected))}
        ancestry, other = {}, set()
        for identifier, edit in edits.items():
            if not edit.get("template"):
                continue
            sources = {normalize_witness(from_data(value)) for value in edit["constructed_sources"]} & retained
            if identifier in ancestor_ids:
                for source in sources:
                    ancestry.setdefault(source, []).append(identifier)
            else:
                other.update(sources)
        task = protocol["goals"][trial["task"]]
        targets = [normalize_witness(term("absdiff", term("at", a), term("at", b)))
                   for a, b in task["terms"]]
        findings.append({"task": trial["task"], "seed": trial["seed"], "mode": trial["mode"],
                         "selected_checkpoint_id": checkpoint["id"], "ancestry_length": len(ancestor_ids),
                         "target_dependencies": [
                             {"expression": to_data(expr), "deployed": expr in retained,
                              "accepted_template_ancestry": ancestry.get(expr, []),
                              "accepted_template_ancestry_directly_promoted": [
                                  i for i in ancestry.get(expr, ()) if edits[i]["promoted"]]}
                             for expr in targets],
                         "retained_template_sources_with_accepted_ancestor":
                             [to_data(expr) for expr in sorted(ancestry, key=repr)],
                         "overlap_only_from_other_trajectories": [to_data(expr) for expr in sorted(other - ancestry.keys(), key=repr)]})
    return {"frozen_sha256": digest(freeze), "findings": findings,
            "interpretation": "An ancestor supplied a matching executable subexpression. "
                              "The log does not establish that the occurrence survived every intervening rewrite."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/v81/activation"))
    args = parser.parse_args()
    write_json(args.input / "ancestry.json", audit(args.input))


if __name__ == "__main__":
    main()
