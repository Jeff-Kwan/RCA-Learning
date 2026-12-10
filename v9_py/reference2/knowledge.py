"""Run-local access to acquired definitions and abstraction evidence."""

from collections import Counter, OrderedDict, deque

import numpy as np

from .context import NUMERIC
from .library import Selection
from .proposal import COORDINATED_BRANCHES, move_operands
from .representation import Expr, subterms, to_data


class Operands:
    """Keep expression identity and provenance; behavior lives in the partition."""

    def __init__(self, capacity=96):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.cursor = 0

    def remember(self, node, origin=None):
        if node in self.entries:
            origin = origin if origin is not None else self.entries[node]
        elif len(self.entries) == self.capacity:
            victim = next((n for n, ref in self.entries.items() if ref is None), next(iter(self.entries)))
            self.entries.pop(victim)
        self.entries[node] = origin
        self.entries.move_to_end(node)

    def compatible(self, kinds, current=None):
        return tuple(n for n in self.entries if n.kind in kinds and n != current)

    def sample(self, context, kinds, limit):
        eligible = self.compatible(kinds, context.site.node)
        if len(eligible) <= limit:
            return eligible
        if not limit:
            return ()
        count = (limit + 1) // 2
        offset = self.cursor % len(eligible)
        self.cursor += count
        rotated = eligible[offset:] + eligible[:offset]
        values = []
        for node in eligible:
            score = context.relevance(node, context.value(node))
            values.append((float(score) if np.isfinite(score) else -np.inf, node))
        ranked = sorted(values, key=lambda item: -item[0])
        lead = tuple(node for _, node in ranked[:count])
        return tuple(dict.fromkeys((*lead, *rotated)))[:limit]

    def provenance(self, operands):
        answer = {}
        for expr in operands:
            if isinstance(expr, Expr):
                for node in subterms(expr):
                    if (source := self.entries.get(node)) is not None:
                        answer[node] = source
        return answer


class LanguageDevelopment:
    """Track how library resources enter construction and survive in programs."""

    def __init__(self, library, frontier, operands, rng, shape, task, name, budget, counts, *,
                 abstract, retrieval):
        self.library, self.frontier, self.operands = library, frontier, operands
        self.rng, self.shape, self.task, self.name = rng, shape, task, name
        self.budget, self.counts = budget, counts
        self.abstract, self.retrieval = abstract, retrieval
        self.language_revision = -1
        self.activation_visits = OrderedDict()
        self.witnesses = deque(maxlen=24)
        self.resources = {}
        self.promoted_sources = set()
        self.initial_language = len(library) + len(library.language.templates)

    def sync(self):
        """Make compatible definitions and templates available to the frontier."""
        if self.retrieval == "off":
            return
        revision = self.library.resources_revision()
        if revision == self.language_revision:
            return
        self.language_revision = revision
        for node, _ in self.library.items():
            if self.frontier.remember(node):
                ref = self.library.bound_resource(node)
                if node.kind in NUMERIC | {"bool"} and ref is not None:
                    self.operands.remember(node, ref)
        for template in self.library.language.templates.values():
            self.frontier.add_template(template)

    def feedback(self, context, move, stage, gain=0., cpu=0.):
        refs = set(self.operands.provenance(move_operands(move)).values())
        if refs:
            self.library.feedback(refs, (context.task, context.role), stage=stage, gain=gain, cpu=cpu)

    def materialize(self, context, iteration):
        """Activate a selected definition for the current local requirement."""
        if self.retrieval == "off":
            return ()
        selection = self.library.select(NUMERIC | {"bool"}, self.shape,
                                        context=(self.task, context.role), preferred=context.site.node,
                                        max_active=4, mode=self.retrieval)
        self.counts["language_definitions_inspected"] += selection.stats.get("definitions_inspected", 0)
        self.counts["language_compatible_retrieved"] += len(selection.refs)
        if not selection.refs:
            return ()
        active = selection.refs[iteration % len(selection.refs)]
        if active.identity not in self.activation_visits and len(self.activation_visits) >= 64:
            self.activation_visits.popitem(last=False)
        visited = self.activation_visits.setdefault(active.identity, set())
        if len(visited) >= 256:
            visited.clear()
        self.activation_visits.move_to_end(active.identity)
        one = Selection((active,), {}, selection.context, self.retrieval, 1)
        activation = self.library.complete(one, self.shape, evaluate=context.value, score=context.relevance,
                                           max_proposals=8, rng=self.rng, visited=visited)
        for node, ref in activation.origins.items():
            self.operands.remember(node, ref)
            self.frontier.remember(node)
            self.resources.setdefault(ref.identity, (ref, Counter()))[1]["activated"] += 1
        return activation.nodes

    def remember_template(self, node, template):
        """Preserve provenance when a frontier expression instantiates a template."""
        ref = self.library.template_resource(template.identity)
        if ref is not None:
            self.operands.remember(node, ref)

    def credit(self, member, gain):
        """Credit acquired resources present in the protected revision."""
        for node, ref in self.operands.provenance((member.root,)).items():
            if (ref.identity, node) in self.promoted_sources:
                continue
            self.promoted_sources.add((ref.identity, node))
            self.resources.setdefault(ref.identity, (ref, Counter()))[1]["promoted"] += 1
            self.library.feedback((ref,), (self.task, "prediction"), stage="accepted", gain=gain)

    def observe(self, move, changed, site, revision_id):
        """Record accepted edit provenance and return any new witness revision."""
        parts = subterms(changed)
        active = set(parts)
        lineage = move_operands(move)
        used = tuple(dict.fromkeys(node for node in lineage if node in active))
        learned = [(node, ref) for node, ref in self.operands.provenance(lineage).items() if node in active]
        if learned:
            self.counts["edits_with_acquired_operand"] += 1
        if len(learned) > 1:
            self.counts["edits_with_multiple_acquired_operands"] += 1
        if move.method in COORDINATED_BRANCHES:
            self.counts["coordinated_conditionals_accepted"] += 1
        for node in used:
            if node.kind in NUMERIC | {"bool"} and node.op not in ("at", "read", "const", "scalar", "flag"):
                self.operands.remember(node)
                self.frontier.remember(node)
        template = next((ref.template for _, ref in learned if ref.template is not None), None)
        for _, ref in learned:
            self.resources.setdefault(ref.identity, (ref, Counter()))[1]["accepted"] += 1
        if template is not None:
            self.counts["accepted_template_edit"] += 1
        witness_revision = None
        if self.abstract:
            evidence = list(used)
            if move.method in COORDINATED_BRANCHES and changed.op == "choose":
                evidence.insert(0, changed)
            if site.consolidation:
                evidence.extend(node for node in reversed(parts) if node.kind in NUMERIC)
            evidence = tuple(dict.fromkeys(n for n in evidence if n.op not in ("at", "read", "scalar", "const", "flag")))
            if evidence:
                source = "consolidation" if site.consolidation else "developed"
                self.witnesses.append((evidence[:8], revision_id, source))
                witness_revision = revision_id
        return used, learned, template, witness_revision

    def generalize(self, _evidence, _offer):
        with self.budget.phase("abstraction"):
            for _ in range(min(4, len(self.witnesses))):
                nodes, identifier, source = self.witnesses.popleft()
                self.library.language.observe(nodes, self.name, source=source, investigation=(self.name, identifier),
                                              lineage=(self.name, 0))
        return 0., "promising" if self.witnesses else "resolved"

    def report(self, returned):
        active = set(subterms(returned))
        deployed = Counter(identity for identity, node in self.promoted_sources if node in active)
        report, totals = [], Counter(stored_initial=self.initial_language,
                                     inspected=self.counts["language_definitions_inspected"],
                                     compatible_retrieved=self.counts["language_compatible_retrieved"])
        for index, (identity, (ref, counts)) in enumerate(self.resources.items(), start=1):
            counts = dict(counts) | {"deployed": deployed[identity]}
            totals.update(counts)
            report.append({"id": index, "prototype": to_data(ref.prototype),
                           "template": ref.template is not None, "counts": counts})
        return {"totals": dict(totals), "resources": report}
