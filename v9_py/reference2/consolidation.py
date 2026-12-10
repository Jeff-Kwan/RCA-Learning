"""Bounded, requirement-directed rewrites of executable additive regions."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import fitting
from .completion import affine, fit_key, joint_affine, lookup_expression, mean_rows
from .proposal import Move
from .representation import Expr, child_at, subterms, term
from .requirements import ScalarRequirement, affine_fit


@dataclass(frozen=True, slots=True)
class Opportunity:
    path: tuple
    node: Expr
    additive: bool
    kind: str
    slots: tuple
    group: Expr
    exact: bool
    estimated_savings: int


def normalize(node):
    """Remove exact local identities, with the input domain held fixed."""
    op, args = node.op, node.args
    if op in ("choose", "select"):
        gate, left, right = args
        if left == right:
            return left
        if gate.op == "flag":
            return left if gate.args[0] else right
    if op == "not" and args[0].op == "not":
        return args[0].args[0]
    if op in ("add", "sub", "mul", "combine") and node.kind == "int":
        neutral = term("const", int(op == "mul"))
        left, right = args
        if right == neutral:
            return left
        if left == neutral and op != "sub":
            return right
    # The equivalent-looking floating additions can change signed-zero
    # behavior. Leave them to verified approximate proposals.
    return node


def _combine(left, right):
    if left is None:
        return right
    if right is None:
        return left
    return term("combine", left, right)


def _remap(node, edits, extract=False):
    """Update selected leaf occurrences without visiting unrelated branches."""
    if () in edits:
        return edits[()]
    left_edits, right_edits = {}, {}
    for (branch, *path), value in edits.items():
        (left_edits if branch == 0 else right_edits)[tuple(path)] = value
    left, right = node.args
    a = _remap(left, left_edits, extract) if left_edits else (None if extract else left)
    b = _remap(right, right_edits, extract) if right_edits else (None if extract else right)
    return _combine(a, b)


def _leaf_occurrences(node):
    pending = [((), node)]
    found = []
    while pending:
        path, child = pending.pop()
        if child.op == "combine":
            # Most recent corrections are usually on the right.
            pending.extend((path + (i,), value) for i, value in enumerate(child.args))
        else:
            found.append((path, child))
    return found


def _eligible_dependency(node):
    if node.op == "lookup":
        key = node.args[0]
        return key.args[0] if key.op == "key" else key
    if node.op == "affine":
        return node.args[0]
    if node.op == "choose" and node.args[0].op == "threshold":
        return node.args[0].args[0]
    return None


def _bounds(group):
    return [node for _, node in _leaf_occurrences(group)]


def _base_guard(guard):
    return guard.args[0] if guard.op == "not" else guard


def _choice(nodes):
    if len(nodes) >= 2 and all(n.op == "choose" for n in nodes):
        guards = [n.args[0] for n in nodes]
        if all(_base_guard(g) == _base_guard(guards[0]) for g in guards):
            return "shared_gate"
        return "related_gate"
    if len(nodes) >= 2 and all(n.op == "lookup" and n.args[0] == nodes[0].args[0] for n in nodes):
        return "lookup_merge"
    return "reconstruct"


def _priority(op):
    order = {"normalization": 0, "shared_gate": 1, "lookup_merge": 1, "related_gate": 2, "reconstruct": 3}
    return order[op.kind], not op.exact, -op.estimated_savings, len(op.path)


def opportunities(root, limit=8, *, scope="global", stats=None):
    """Index complete additive islands within their original routing scope.

    The returned reconstruction batch is bounded. Observation covers all
    additive occurrences, including distant terms and groups of any size.
    The local diagnostic uses the same reconstructions on adjacent subtrees.
    """
    proposals = {}
    queue = [((), root, False, True)]
    while queue:
        path, node, additive, island = queue.pop()
        normalized = normalize(node)
        if node != normalized:
            op = Opportunity(path, node, additive, "normalization", ((),), node, True,
                             node.units - normalized.units)
            proposals[(path, op.slots)] = op
        if node.op == "choose":
            queue.extend((path + (i,), node.args[i], additive, True) for i in (1, 2))
        if node.op != "combine":
            continue
        children = list(node.args)
        kind = _choice(children)
        if (path, ((),)) not in proposals and (scope != "local" or all(n.op != "combine" for n in children)):
            size = min(node.units, 1024) if kind in ("shared_gate", "lookup_merge") else min(c.units for c in children)
            proposals[(path, ((),))] = Opportunity(path, node, additive, kind, ((),), node,
                                                      kind in ("shared_gate", "lookup_merge"), size)
        if island and scope == "global":
            indexed = defaultdict(list)
            for leaf_path, leaf in _leaf_occurrences(node):
                if leaf.op in ("lookup", "choose"):
                    key = leaf.args[0]
                    if leaf.op == "choose":
                        key = _base_guard(key)
                    indexed[(leaf.op, key)].append((leaf_path, leaf))
                dependency = _eligible_dependency(leaf)
                if dependency is not None:
                    indexed[("dependency", dependency)].append((leaf_path, leaf))
            for (role, _), members in indexed.items():
                if len(members) < 2:
                    continue
                selected = sorted(members)
                if stats is not None:
                    stats["indexed_groups"] += 1
                    stats["largest_indexed_group"] = max(stats["largest_indexed_group"], len(selected))
                common_path = _prefix([leaf_path for leaf_path, _ in selected])
                enclosing = child_at(node, common_path)
                by_slot = {leaf_path[len(common_path):]: leaf for leaf_path, leaf in selected}
                slots = tuple(by_slot)
                group = _remap(enclosing, by_slot, extract=True)
                grouped_path = path + common_path
                if group == enclosing:
                    slots = ((),)
                kind = _choice(list(by_slot.values()))
                op = Opportunity(grouped_path, enclosing, additive or bool(common_path), kind, slots, group,
                                 slots == ((),) and kind in ("shared_gate", "lookup_merge"),
                                 min(group.units, 2048))
                existing = proposals.get((grouped_path, slots))
                if existing is None or _priority(op) < _priority(existing):
                    proposals[grouped_path, slots] = op
        queue.extend((path + (i,), child, True, False) for i, child in enumerate(node.args))
    return sorted(proposals.values(), key=_priority)[:limit]


def _prefix(paths):
    n = 0
    while n < min(map(len, paths)) and len({p[n] for p in paths}) == 1:
        n += 1
    return paths[0][:n]


def _factor(group, branch):
    if group.op == "combine":
        return _combine(*(_factor(child, branch) for child in group.args))
    return group.args[3 - branch if group.args[0].op == "not" else branch]


def _sum(a, b):
    if isinstance(a, tuple):
        return tuple(x + y for x, y in zip(a, b, strict=True))
    return a + b


def _merge(group):
    if group.op == "lookup":
        return group
    a, b = map(_merge, group.args)
    if a is None or b is None:
        return None
    key, rows_a, fallback_a = a.args
    key_b, rows_b, fallback_b = b.args
    if key != key_b:
        return None
    rows = tuple(_sum(rows_a[k] if k < len(rows_a) else fallback_a,
                      rows_b[k] if k < len(rows_b) else fallback_b)
                 for k in range(max(len(rows_a), len(rows_b))))
    try:
        return term("lookup", key, rows, _sum(fallback_a, fallback_b))
    except ValueError:
        # Illegal fitted parameters, for example an overflowed table sum.
        return None


def _numerical_sources(group, sources):
    dependencies = []
    for leaf in _bounds(group):
        if leaf.op == "choose":
            dependencies.extend(_eligible_dependency(branch) for branch in leaf.args[1:])
        else:
            dependencies.append(_eligible_dependency(leaf))
    dependencies.extend(sources)
    dependencies.extend(islice((n for n in reversed(subterms(group)) if n.op in
                                ("at", "read", "rect", "sum_window", "absdiff", "add", "sub")), 10))
    return list(dict.fromkeys(n for n in dependencies if isinstance(n, Expr) and n.kind in ("int", "real")))[:8]


def moves(opportunity):
    """Propose a bounded set of group substitutions."""
    op = opportunity
    group = op.group
    if op.kind == "normalization":
        return (Move.reconstruct("normalize", expression=normalize(group)),)
    result = []
    leaves = _bounds(group)
    if op.kind == "shared_gate":
        gate = _base_guard(leaves[0].args[0])
        result.append(Move.reconstruct("factor_gate",
                                       expression=term("choose", gate, _factor(group, 1), _factor(group, 2))))
    elif op.kind == "lookup_merge":
        merged = _merge(group)
        if merged is not None:
            result.append(Move.reconstruct("merge_lookup", expression=merged))
    numerics = _numerical_sources(group, ())
    if group.kind == "real":
        result.extend(Move.reconstruct("affine_behavior", source) for source in numerics[:3])
        result.extend(Move.reconstruct("affine_context", source) for source in numerics[:2])
    if group.kind in ("real", "scores"):
        result.extend(Move.reconstruct("lookup_behavior", source) for source in numerics[:3])
    return tuple(result)


def semantic_moves(opportunity, context, sources, *, directed=True, counters=None):
    """Nominate compact group reconstructions using the same typed matcher."""
    if context.task != "mse" or opportunity.group.kind != "real":
        return ()
    from .docking import match

    target = context.value(opportunity.group)
    operands = _numerical_sources(opportunity.group, sources)
    order = []
    for source in operands:
        values = context.value(source)
        slope, bias = affine_fit(values, target)
        known = slope * values + bias
        loss = np.mean((target - known)**2)
        order.append((float(loss), source, known))
    order.sort(key=lambda x: x[0])
    choices = []
    for _, operand, known in order[:2]:
        complements = tuple(n for n in operands if n != operand)
        residual = ScalarRequirement(target - known)

        def calibrated(node):
            values = context.signature(node).values
            slope, intercept = residual.fit_affine(values)
            if counters is not None:
                counters["reconstruction_affine_partner_fits"] += 1
            return slope * values + intercept

        hit = match("add", ScalarRequirement(target), known, complements, calibrated,
                    kind="real", directed=directed, counters=counters)
        if hit:
            choices.append(Move.reconstruct("joint_behavior", (operand, hit[0].node)))
    return tuple(dict.fromkeys(choices))


def _fit_behavior(context, target, source):
    if source is None:
        return None
    grouped = fit_key(context, source, 8)
    if grouped is None:
        return None
    key, codes, count = grouped
    if context.task == "mae":
        estimates, fallback = fitting.numeric(target, codes, count, "mae")
    else:
        estimates, fallback = mean_rows(target, codes, count)
    return lookup_expression(key, estimates, fallback)


def fit(opportunity, move, context):
    """Fit a group substitution inside the existing routed requirement."""
    op, method = opportunity, move.reconstruction
    candidate = move.expression
    if candidate is None:
        behavior = context.value(op.group)
        if context.task == "categorical":
            # Per-row shifts leave every final softmax probability unchanged.
            target = behavior - behavior.mean(axis=1, keepdims=True)
        else:
            target = behavior
        if method == "joint_behavior":
            candidate = joint_affine(context, move.source, target)
        elif method.startswith("affine"):
            if context.task != "mse":
                return None
            if method == "affine_context":
                remainder = context.current - behavior
                target = context.y - remainder
            candidate = affine(context, move.source, target=target)
        else:
            candidate = _fit_behavior(context, target, move.source)
    if candidate is None:
        return None
    if op.slots == ((),):
        result = candidate
    else:
        result = _remap(op.node, dict.fromkeys(op.slots) | {op.slots[0]: candidate})
    return result if result != op.node else None
