"""Generate typed moves and report their fitting and verification families."""

from collections import OrderedDict, defaultdict
from itertools import islice

import numpy as np

from . import consolidation, docking
from .context import NUMERIC, Site
from .frontier import Frontier
from .proposal import Move, family, move_operands
from .representation import Expr, subterms, term


BATCH = 12


class Hypotheses:
    """Generate moves from the systematic frontier and local search policies."""

    def __init__(self, task, shape, rng, operands, counts, budget, *, conditional,
                 docking, inversion, ordinary_only):
        self.task, self.shape, self.rng = task, shape, rng
        self.operands, self.counts, self.budget = operands, counts, budget
        self.conditional, self.docking, self.inversion = conditional, docking, inversion
        self.ordinary_only = ordinary_only
        self.columns = rng.permutation(int(np.prod(shape)))
        self.cursor = 0
        self.frontier = Frontier(shape, columns=self.columns.copy())
        self.partials = OrderedDict()
        self.stats = defaultdict(dict)

    def record(self, context, move, stage, amount=1):
        record = self.stats[(context.task, context.role, family(move))]
        record[stage] = record.get(stage, 0.) + amount
        if stage == "verified_gain" and amount > 0.:
            record["relative_gain"] = record.get("relative_gain", 0.) + amount / (1e-4 + context.baseline)

    def snapshot(self):
        return {"/".join(key): dict(values) for key, values in self.stats.items()}

    def moves(self, site, context, *, kind, first, iteration, serving_direct=False,
              materialize, remember_template):
        """Construct and register operands in the scheduled investigation order."""
        channel = "root" if not site.path else context.role
        with self.budget.phase("hypothesis_generation"):
            if site.consolidation is not None:
                return self._reconstructions(site, context, serving_direct)
            if kind == "ordinary":
                moves = self.frontier.moves(site, self.task, conditional=self.conditional,
                                            limit=BATCH, channel=channel)
                for move in moves:
                    for source in move_operands(move):
                        if isinstance(source, Expr):
                            for node in subterms(source):
                                template = self.frontier.template_origin(node)
                                if template is not None:
                                    remember_template(node, template)
                return moves
            moves = self._priority(site, context, BATCH, iteration, materialize)
            if first:
                special = "refit" if site.node.op == "lookup" else "constant"
                if not (site.predicate or site.key or site.fallback):
                    moves = [Move(special), *moves]
            return moves

    def _read(self):
        if self.cursor == len(self.columns):
            self.cursor = 0
            self.rng.shuffle(self.columns)
        index = int(self.columns[self.cursor])
        self.cursor += 1
        return term("at", index)

    def _rectangle(self):
        rng = self.rng
        h, w = (int(rng.integers(1, min(n, 10) + 1)) for n in self.shape)
        a, b = (int(rng.integers(n - k + 1)) for n, k in zip(self.shape, (h, w), strict=True))
        return term("rect", a, b, a + h, b + w)

    def _priority(self, site, context, limit, iteration, materialize):
        """Investigate compact semantic shortcuts alongside ordinary construction."""
        with self.budget.phase("retrieval"):
            fresh = materialize(context, iteration) if iteration % 3 == 1 else ()
        kinds = NUMERIC | {"bool"}
        if site.fallback:
            allowed = NUMERIC if site.node.kind == "real" else {site.node.kind}
            return [Move("substitute", n) for n in (*fresh, self._read()) if n.kind in allowed]
        if site.key:
            core = [Move("key", n) for n in (*fresh, self._read()) if n.kind in kinds]
        elif site.predicate or self.task == "boolean":
            core = [Move("predicate", n) for n in (*fresh, self._read(), self._read()) if n.kind in kinds]
        elif self.task == "mse":
            core = [Move("affine", n) for n in (*fresh, self._read()) if n.kind in NUMERIC]
            if core and iteration % 2 == 0:
                core.append(Move("affine_extend", core[-1].source))
        else:
            boxes = (self._rectangle(), self._rectangle()) if len(self.shape) == 2 else ()
            simple = (*fresh[:2], *boxes, self._read(), self._read(), self._read())
            method = "table" if iteration % 7 == 1 else "extend"
            core = [Move(method, n, bins=(4, 8, 12)[(iteration + i) % 3])
                    for i, n in enumerate(simple) if n.kind in kinds]
            if site.node.op == "lookup":
                core.insert(0, Move("refit"))
            if self.conditional and iteration % 5 == 0:
                core.insert(1, Move("conditional", self._read(), guard=self._read()))
        if self.docking and len(self.shape) == 1:
            known = self.operands.sample(context, kinds, 20)
            raw_count = min(64 if self.task == "mse" else 48, len(self.columns))
            raw = tuple(term("at", int(i)) for i in self.columns[:raw_count])
            near = (n for n in reversed(subterms(site.node)) if n.kind in kinds
                    and n.op not in ("combine", "choose", "scalar", "lookup"))
            pool = tuple(dict.fromkeys((*fresh, *known, *islice(near, 6), *raw)))
            key = context.role, site.path, site.node.kind
            state = self.partials.get(key)
            if state is None:
                state = docking.State()
                self.partials[key] = state
                self.counts["partial_opportunities_created"] += 1
                if len(self.partials) > 24:
                    self.partials.popitem(last=False)
            else:
                self.partials.move_to_end(key)
                self.counts["partial_opportunities_resumed"] += 1
            if site.key:
                operator = "associative"
            elif site.predicate or self.task == "boolean":
                operator = "logical"
            else:
                operator = "conditional" if self.conditional and iteration % 3 != 0 else "arithmetic"
            with self.budget.phase("semantic_docking"):
                if operator == "conditional" and iteration % 2 == 0:
                    gates = self.frontier.take_gates(16, channel="conditional")
                    candidates = docking._conditional(context, pool, 0, True, 3, self.counts, candidates=gates)
                    self.counts["continued_gate_candidates"] += len(gates)
                else:
                    candidates = docking.moves(context, pool, state, directed=self.inversion, family=operator,
                                                budget=3, counters=self.counts)
            core = [*candidates, *core]
        return core[:limit]

    def _reconstructions(self, site, context, serving_direct):
        group = site.consolidation
        group_moves = consolidation.moves(group)
        if serving_direct:
            direct = [move for move in group_moves if move.expression is not None]
            if direct:
                return direct
        sketch = self.frontier.moves(Site((), group.group), self.task, limit=6, channel="consolidation")
        moves = []
        for move in sketch:
            source = move.source
            if isinstance(source, Expr) and source.kind in NUMERIC | {"bool"}:
                method = "affine_behavior" if self.task == "mse" and source.kind in NUMERIC else "lookup_behavior"
                moves.append(Move.reconstruct(method, source))
            elif move.method == "affine_joint":
                moves.append(Move.reconstruct("joint_behavior", source))
        if not self.ordinary_only:
            operands = self.operands.sample(context, NUMERIC, 8)
            joint = consolidation.semantic_moves(group, context, operands, directed=self.docking, counters=self.counts)
            self.counts["consolidation_semantic_proposals"] += len(joint)
            moves.extend(joint)
            moves.extend(group_moves)
        moves = list(dict.fromkeys(moves))
        self.counts["consolidation_reconstructions_proposed"] += len(moves)
        return moves[:BATCH]
