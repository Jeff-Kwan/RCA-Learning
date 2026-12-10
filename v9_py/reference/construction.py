"""Account for mathematical fitting and verification by operation family."""

from collections import defaultdict

from .representation import Expr, subterms


METHOD_FAMILY = {
    "affine": "arithmetic", "affine_extend": "arithmetic", "affine_joint": "arithmetic",
    "affine_product": "arithmetic", "predicate": "logical", "affine_gate": "conditional",
    "affine_branches": "conditional",
    "conditional": "conditional", "specialize": "conditional", "split": "conditional",
    "extend": "associative", "refit": "associative", "table": "associative", "key": "associative",
    "substitute": "replace", "constant": "replace", "consolidate": "consolidation",
}
FITTED_PARAMETERS = {
    "affine", "affine_extend", "affine_joint", "affine_product", "affine_gate", "affine_branches",
    "predicate", "constant", "split", "specialize", "conditional", "key", "refit", "table",
    "extend",
}


def family(move):
    return METHOD_FAMILY[move.method]


def mathematical_arguments(move, result):
    """Count fitted values in fresh output; fixed reused operands are excluded."""
    if move.method not in FITTED_PARAMETERS:
        return 0
    if move.method in ("extend", "conditional", "affine_extend", "affine_product"):
        result = result.args[1]
    sources = move.source if isinstance(move.source, tuple) else (move.source,)
    fixed = {node for source in (*sources, move.guard) if isinstance(source, Expr)
             for node in subterms(source)}
    count = 0
    for node in subterms(result):
        if node in fixed:
            continue
        if node.op == "affine":
            count += 2
        elif node.op in ("scalar", "flag", "threshold"):
            count += 1
        elif node.op == "scores":
            count += node.width
        elif node.op == "key":
            count += len(node.args[1])
        elif node.op == "lookup":
            count += len(node.args[1]) * node.width
    return count


class Construction:
    """Aggregate fitting and verification by typed completion family."""

    def __init__(self):
        self.stats = defaultdict(dict)

    def record(self, context, move, stage, amount=1):
        record = self.stats[(context.task, context.role, family(move))]
        record[stage] = record.get(stage, 0.) + amount
        if stage == "verified_gain" and amount > 0.:
            record["relative_gain"] = record.get("relative_gain", 0.) + amount / (1e-4 + context.baseline)

    def snapshot(self):
        return {"/".join(key): dict(values) for key, values in self.stats.items()}
