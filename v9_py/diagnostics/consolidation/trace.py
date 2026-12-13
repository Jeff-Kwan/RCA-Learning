"""Compare service trajectories with fixed work and deterministic service CPU."""
from dataclasses import replace
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v9_py.src.policies import LearningPolicies
from v9_py.src.representation import (
    Assessment, Behavior, Context, Discovery, Hypothesis, LanguageModification, RequirementEvidence, Witness,
)
from v9_py.src.scheduler import Budget
from v9_py.src.telemetry import Telemetry
from v9_py.src.workflow import RCA
from v9_py.task.negation import negation_task
from v9_py.task.reuse import DevelopUntilReuse, reuse_task
from v9_py.task.squaring import squaring_task
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task, encode
from v9_py.tasks.mnist import declare_task as image_task


def event_subject(subject):
    if isinstance(subject, Context):
        return subject.revision, subject.path
    if isinstance(subject, Hypothesis):
        return encode(subject.structure), event_subject(subject.context)
    if isinstance(subject, tuple):
        return tuple(event_subject(item) for item in subject)
    if isinstance(subject, Witness):
        return encode(subject.structure)
    if isinstance(subject, str):
        return subject
    return None


def modification(change):
    if isinstance(change, LanguageModification):
        definition = change.definition
        return (definition.name, encode(definition.schema),
                [(relation.slot.index, relation.sources, relation.identity) for relation in definition.relations],
                [(encode(w.structure), [(i, encode(term)) for i, term in w.bindings]) for w in change.witnesses])
    return event_subject(change.context), encode(change.replacement), change.transformation


def evidence(item):
    if isinstance(item, Behavior):
        return encode(item.structure), repr(item.scope)
    if isinstance(item, RequirementEvidence):
        req = item.requirement
        return repr(req.scope), req.output_type, evidence(item.behavior), item.rank, item.incumbent_rank
    if isinstance(item, Witness):
        return encode(item.structure)
    return None


def record(item):
    ev = [evidence(value) for value in item.evidence]
    if isinstance(item, Discovery):
        return ("discover", ev, [event_subject(h) for h in item.hypotheses],
                [modification(x) for x in item.modifications], item.status, item.work)
    if isinstance(item, Assessment):
        return ("assess", ev, modification(item.modification), encode(item.root) if item.root else None,
                item.rank, item.incumbent_rank, item.utility, item.valid, item.feasible)


def digest(item):
    return sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()


class Traced(RCA):
    def step(self, item):
        start = len(self.state.evidence)
        revision = self.state.revision
        progress = item.expenditure
        self.purpose = item.investigation.purpose
        super().step(item)
        entry = item.investigation
        self.trace.append(digest((entry.purpose, event_subject(entry.subject), entry.evidence_method,
            entry.expected, item.expenditure - progress, item.gain, item.resolved,
            list(map(record, self.state.evidence[start:])),
            None if revision == self.state.revision else (encode(self.state.program), self.state.rank))))


def run(task, policies, clock, work):
    telemetry = Telemetry()
    engine = Traced(replace(task, budget=Budget(work=work, cache_bytes=task.budget.cache_bytes)),
                    policies=policies, telemetry=telemetry)
    engine.trace = []
    engine.purpose = None
    tick = count()
    simulated_time = 0.
    def time():
        nonlocal simulated_time
        if clock == "zero":
            return 0.
        if clock == "counted":
            return next(tick) / 10000
        simulated_time += 0.01 if engine.purpose == "verify" else 0.0001
        return simulated_time
    with patch("v9_py.src.workflow.process_time", time):
        state = engine.run()
    report = telemetry.report()
    final = digest((encode(state.program), state.rank, report["run"]["termination"],
        [(d.name, encode(d.schema), [(r.slot.index, r.sources, r.identity) for r in d.relations])
         for d in state.language.acquired], sorted(state.language.retained or ()),
        [encode(term) for term in state.frontier.ordered]))
    return state.language, [final, engine.trace]


def image():
    rng = np.random.default_rng(59)
    images = rng.integers(0, 256, (920, 28, 28), dtype=np.uint8)
    labels = (images[:, 10, 13].astype(int) + images[:, 11, 14]) // 52
    y = np.eye(10, dtype=np.float32)[labels]
    costs = json.loads(Path("v9_py/tasks/mnist-costs.json").read_text())
    return image_task((images[:768], images[768:]), (y[:768], y[768:]), Budget(work=96), costs,
                      key_docking=True, local_extensions=True, rectangles=True)


clock = sys.argv[1]
result = {}
for key, task, policies, work in (
    ("boolean", negation_task(), LearningPolicies(), 24),
    ("squared_error", squaring_task(), LearningPolicies(), 24),
    ("reuse", reuse_task(), DevelopUntilReuse(), 300),
    ("image", image(), LearningPolicies(pilot_candidates=True), 96),
):
    _, result[key] = run(task, policies, clock, work)
for suite in protocol.SUITES:
    for seed, group, seconds, spec in protocol.groups("historical", suite, (401,)):
        rows = protocol.data(suite, seed, group, spec, range(4))
        batches = (rows,) if suite == "overlap" else ((row,) for row in rows)
        inherited = None
        for batch in batches:
            task = declare_task(batch, seconds, inherited)
            language, trace = run(task, LearningPolicies(observation_rows=64), clock, 420)
            if suite in ("streams", "curricula"):
                inherited = language
            key = repr((suite, group, seconds, tuple(row[0] for row in batch)))
            result[key] = trace
print(json.dumps(result, sort_keys=True))
