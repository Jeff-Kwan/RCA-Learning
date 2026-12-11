"""Run the saved synthetic observations through the current unified RCA learner."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from ..src.objectives.exact_match import ExactMatch, boolean_loss, integer_loss, product_loss
from ..src.policies import LearningPolicies
from ..src.primitives.boolean import BOOLEAN, boolean
from ..src.primitives.integer import INTEGER, integer, integer_type
from ..src.primitives.product import product
from ..src.primitives.sequence import sequence
from ..src.representation import Application, Input, Observations, ObservationScope, Slot, Value
from ..src.scheduler import Budget
from ..src.telemetry import Telemetry
from ..src.workflow import RCA, Task
from ..task.costs import StructuralCosts
from . import protocol

SPLITS = ("fit", "score", "validation", "heldout")


def declare_task(batch, seconds, inherited=None):
    """Only observations and declared domains enter learning, never target expressions."""
    inputs = batch[0][1]
    sequences = sequence(inputs[0].shape[1])
    source_type = sequences.types[0].identity
    domains = {"bool": (boolean.types[0], boolean_loss, Value(BOOLEAN, False)),
               "int": (integer_type, integer_loss, Value(INTEGER, 0)),
               "seq": (sequences.types[0], integer_loss, Input(source_type))}
    selected = [domains[row[3]] for row in batch]
    plugins = (boolean, integer, sequences)
    for row in batch[1:]:
        if any(not np.array_equal(a, b) for a, b in zip(inputs, row[1], strict=True)):
            raise ValueError("Concurrent outputs must share observations")
    if len(batch) == 1:
        kind, loss, initial = selected[0]
        targets = batch[0][2]
        verification_targets = np.concatenate(targets[1:3])
    else:
        outputs = product(*(entry[0] for entry in selected))
        plugins += (outputs,)
        kind = outputs.types[0]
        loss = product_loss(*(entry[1] for entry in selected))
        initial = Application(outputs.definitions[0].name, tuple(entry[2] for entry in selected), kind.identity)
        targets = tuple(tuple(row[2][part] for row in batch) for part in range(4))
        verification_targets = tuple(np.concatenate((targets[1][i], targets[2][i])) for i in range(len(batch)))
    # Preserve equal score/validation weight despite their different row counts.
    weights = tuple(weight for part in (1, 2) for weight in [0.5 / len(inputs[part])] * len(inputs[part]))
    return Task(source_type, kind.identity, kind.identity,
        Observations(ObservationScope("fit"), inputs[0], targets[0]),
        Observations(ObservationScope("verification"), np.concatenate(inputs[1:3]), verification_targets),
        plugins, ExactMatch(kind, loss, verification_weights=weights),
        Budget(cpu=seconds, wall=12 * seconds), StructuralCosts(), initial, inherited)


def encode(term):
    if isinstance(term, Input):
        return {"input": term.type}
    if isinstance(term, Value):
        return {"value": term.value, "type": term.type}
    if isinstance(term, Slot):
        return {"slot": term.index, "type": term.type, "role": term.role}
    return {"apply": term.definition, "type": term.type, "arguments": [encode(arg) for arg in term.arguments]}


def metrics(predictions, targets):
    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes differ")
    errors = int(np.count_nonzero(predictions != targets))
    loss = boolean_loss if targets.dtype == np.bool_ else integer_loss
    return {"exact": errors == 0, "errors": errors, "values": int(targets.size),
            "loss": float(np.mean(loss(predictions, targets)))}


def train_batch(batch, seconds, inherited=None):
    task = declare_task(batch, seconds, inherited)
    telemetry = Telemetry()
    engine = RCA(task, policies=LearningPolicies(observation_rows=64), telemetry=telemetry)
    cpu, wall = process_time(), perf_counter()
    state = engine.run()
    timing = {"cpu_seconds": process_time() - cpu, "wall_seconds": perf_counter() - wall}
    stop = ("satisfied" if state.rank is not None and task.objective.satisfied(state.rank) else
            "budget" if not engine.budget.available() else "exhausted")
    report = telemetry.report()
    predictions = []
    for part, split in enumerate(SPLITS):
        observations = Observations(ObservationScope(split), batch[0][1][part], batch[0][2][part])
        values = engine.computation.evaluate(state.program, observations).values
        predictions.append((values,) if len(batch) == 1 else values)
    definitions = [{"name": definition.name, "output": definition.output,
                    "inputs": [{"type": arg.type, "role": arg.role} for arg in definition.inputs],
                    "schema": encode(definition.schema),
                    "relations": [{"slot": encode(relation.slot), "sources": relation.sources,
                                   "identity": relation.identity} for relation in definition.relations]} for definition in state.language.acquired]
    records = []
    for output, (name, _, targets, kind, index) in enumerate(batch):
        scores = {split: metrics(predictions[part][output], targets[part]) for part, split in enumerate(SPLITS)}
        records.append({"format": "rca-src-synthetic-v1", "case": name, "index": index, "task": kind,
            "output_index": output, "batch_outputs": len(batch), "cpu_budget": seconds, **timing,
            "metrics": {split: scores[split] for split in SPLITS[:3]}, "heldout": scores["heldout"],
            "fit_validation_exact": all(scores[split]["exact"] for split in SPLITS[:3]),
            "all_partitions_exact": all(score["exact"] for score in scores.values()),
            "program": encode(state.program), "definitions": definitions,
            "units": task.costs.description(state.program, engine.computation),
            "services": engine.budget.services, "revisions": state.revision,
            "stop": stop, "telemetry": report})
    return records, state.language


def inherited_knowledge(language, mode):
    """Isolate cross-task transfer while keeping within-task learning available."""
    if language is None or mode == "all":
        return language
    if mode == "fresh":
        return None
    if mode == "abstract":
        return replace(language, concrete={})
    primitives = {definition.name for definition in language.primitives}

    def primitive_term(term):
        return (not isinstance(term, Application) or term.definition in primitives
                and all(map(primitive_term, term.arguments)))

    return replace(language, acquired=[], retained=set(), witnesses={}, support={},
                   usage={}, concrete={key: item for key, item in language.concrete.items()
                                       if primitive_term(item.witness.structure)})


def run_exact(output, suites, panels, selected_seed=None, cpu=None, cases=(), max_batches=None, inherit="all"):
    failures, batches_run = [], 0
    for panel in panels:
        for suite in suites:
            seeds = None if selected_seed is None else (selected_seed,)
            for seed, group, protocol_budget, spec in protocol.groups(panel, suite, seeds):
                budget = protocol_budget if cpu is None else cpu
                rows = protocol.data(suite, seed, group, spec, range(4))
                batches = (rows,) if suite == "overlap" else ((row,) for row in rows)
                inherited = None
                for batch in batches:
                    # Keep concurrent groups intact when filtering by a component name.
                    if cases and not any(row[0] in cases for row in batch):
                        continue
                    if max_batches is not None and batches_run >= max_batches:
                        return failures
                    if suite == "standalone":
                        inherited = None
                    records, inherited = train_batch(batch, budget, inherited_knowledge(inherited, inherit))
                    batch_id = batches_run
                    batches_run += 1
                    for record in records:
                        record.update(panel=panel, suite=suite, seed=seed, group=group,
                                      batch_id=batch_id, protocol_cpu_budget=protocol_budget, inheritance=inherit)
                        if not record["all_partitions_exact"]:
                            failures.append((panel, suite, seed, group, record["case"]))
                        output.write(json.dumps(record) + "\n")
                    output.flush()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-suite", choices=(*protocol.SUITES, "all"), action="append")
    parser.add_argument("--panel", choices=(*protocol.SEEDS, "all"), default="all")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu-seconds", type=float)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--inherit", choices=("all", "fresh", "concrete", "abstract"), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_seconds is not None and (not np.isfinite(args.cpu_seconds) or args.cpu_seconds <= 0):
        parser.error("CPU budget must be finite and positive")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("Maximum batches must be positive")
    suites = protocol.SUITES if not args.exact_suite or "all" in args.exact_suite else tuple(dict.fromkeys(args.exact_suite))
    panels = tuple(protocol.SEEDS) if args.panel == "all" else (args.panel,)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output or Path(__file__).resolve().parent.parent / "runs" / f"src-protocol-{stamp}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as output:
        failures = run_exact(output, suites, panels, args.seed, args.cpu_seconds, args.case, args.max_batches,
                             args.inherit)
    print(path)
    if path.stat().st_size == 0:
        raise SystemExit("No tasks matched the requested filters")
    if failures:
        raise SystemExit(f"{len(failures)} outputs were not exact on all partitions")


if __name__ == "__main__":
    main()
