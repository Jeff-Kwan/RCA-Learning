"""Time the first availability, index entry, proposal and assessment of known witnesses."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import process_time

from v9_py.src.primitives.boolean import BOOLEAN, _packed
from v9_py.src.representation import Application, ProgramModification
from v9_py.tasks import protocol
from v9_py.tasks.__main__ import declare_task
from v9_py.src.workflow import RCA
from trace_helpers import lower


def trial(case, seeded):
    seed, group, budget, specs = next(protocol.groups('historical', 'standalone', (401,)))
    row = next(r for r in protocol.data('standalone', seed, group, specs, range(4)) if r[0] == case)
    target = next(s[1] for s in specs if s[0] == case)
    task = declare_task((row,), budget)
    events, calls = {}, Counter()
    def mark(key):
        events.setdefault(key, [engine.budget.services, process_time() - engine.budget.started_cpu])
    class Traced(RCA):
        def initialize(self):
            state = super().initialize()
            goal = lower(self.computation, task, target)
            self.components = tuple(term for path, term in self.computation.occurrences(goal)
                                    if path and isinstance(term, Application)
                                    and term.definition in ('int.lt', 'int.minimum', 'int.add'))
            self.component_keys = {self.computation.structural_key(term) for term in self.components}
            if seeded:
                for term in self.components:
                    state.frontier.remember(term)
                    self.observe(term, task.fit.scope)
            return state

        def step(self, item):
            super().step(item)
            if self.component_keys <= self.state.frontier.terms.keys():
                mark('components_retained')
            raw = self._indexes.get((task.fit.scope, task.fit, ('raw', BOOLEAN, _packed)))
            if raw is not None and self.component_keys <= raw.entries.keys():
                mark('components_indexed')
            calls[item.investigation.purpose] += 1

        def verify(self, discovery):
            for change in discovery.modifications:
                if isinstance(change, ProgramModification):
                    refs = {self.computation.structural_key(term)
                            for _, term in self.computation.occurrences(change.replacement)}
                    if self.component_keys and self.component_keys <= refs:
                        mark('candidate_containing_components_proposed')
            for assessment in super().verify(discovery):
                if assessment.rank is not None and task.objective.satisfied(assessment.rank):
                    mark('exact_verified')
                yield assessment
    engine = Traced(task)
    state = engine.run()
    return dict(case=case, seeded=seeded, satisfied=task.objective.satisfied(state.rank), events=events,
                services=dict(calls), retained=len(state.frontier.terms))


if __name__ == '__main__':
    results = [trial(case, seeded) for case, seeded in
               [('narrow_xor2', False), ('parity4', False), ('narrow_parity4', False),
                ('nested_arithmetic', False), ('conditional', False),
                ('parity4', True), ('narrow_parity4', True), ('conditional', True)]]
    print(json.dumps(results, indent=2))
