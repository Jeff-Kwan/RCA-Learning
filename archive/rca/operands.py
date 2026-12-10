"""Bounded executable operands shared by all local construction families."""

from collections import OrderedDict

import numpy as np

from .representation import Expr, subterms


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

    def sample(self, context, kinds, limit, *, directed=False):
        eligible = self.compatible(kinds, context.site.node)
        if len(eligible) <= limit:
            return eligible
        if not limit:
            return ()
        count = (limit + 1) // 2
        offset = self.cursor % len(eligible)
        self.cursor += count
        rotated = eligible[offset:] + eligible[:offset]
        if not directed:
            return rotated[:limit]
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
