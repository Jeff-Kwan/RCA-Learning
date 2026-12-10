"""Bounded, requirement-directed rewrites of executable additive regions."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import math

import numpy as np

from . import fitting
from .representation import Expr, subterms, term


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


@dataclass(frozen=True, slots=True)
class Plan:
    method: str
    source: Expr | tuple | None = None
    gate: Expr | None = None
    expression: Expr | None = None


@dataclass(frozen=True, slots=True)
class Rewrite:
    method: str
    expression: Expr
    exact: bool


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
                enclosing = _at(node, common_path)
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


def _at(node, path):
    for slot in path:
        node = node.args[slot]
    return node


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


def plans(opportunity, sources=()):
    """Enumerate a bounded set of repeatable fits for one selected requirement."""
    op = opportunity
    group = op.group
    if op.kind == "normalization":
        return (Plan("normalize", expression=normalize(group)),)
    result = []
    leaves = _bounds(group)
    if op.kind == "shared_gate":
        gate = _base_guard(leaves[0].args[0])
        result.append(Plan("factor_gate", expression=term("choose", gate, _factor(group, 1), _factor(group, 2))))
    elif op.kind == "lookup_merge":
        merged = _merge(group)
        if merged is not None:
            result.append(Plan("merge_lookup", expression=merged))
    numerics = _numerical_sources(group, sources)
    if group.kind == "real":
        result.extend(Plan("affine_behavior", source) for source in numerics[:3])
        result.extend(Plan("affine_context", source) for source in numerics[:2])
    if group.kind in ("real", "scores"):
        result.extend(Plan("lookup_behavior", source) for source in numerics[:3])
        if op.kind == "related_gate":
            gates = list(dict.fromkeys(leaf.args[0] for leaf in leaves if leaf.op == "choose"))
            alternative = next((node for node in sources if isinstance(node, Expr) and node.kind == "bool"
                                and node not in gates), None)
            if alternative is not None:
                gates = [*gates[:2], alternative]
            result.extend(Plan("shared_gate_behavior", source, gate)
                          for gate in gates[:3] for source in numerics[:2])
    return tuple(result)


def semantic_plans(opportunity, context, sources, *, directed=True, counters=None):
    """Nominate compact group reconstructions using the same typed matcher."""
    if context.task != "mse" or opportunity.group.kind != "real":
        return ()
    from .docking import match
    from .requirements import ScalarRequirement, affine_fit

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
            choices.append(Plan("joint_behavior", source=(operand, hit[0].node)))
    return tuple(dict.fromkeys(choices))


def _fit_behavior(context, target, source, mask=None, *, small=False):
    if mask is not None and np.count_nonzero(mask) < 8:
        return None
    rows = slice(None) if mask is None else mask
    if source is not None and context.task == "mse" and small:
        return _affine(context, source, target, rows)
    if source is None:
        return None
    grouped = context.key(source, 4 if small else 8)
    if grouped is None:
        return None
    key, codes, count = grouped
    chosen = target[rows]
    active_codes = codes[rows]
    if context.task == "mae":
        values, fallback = fitting.numeric(chosen, active_codes, count, "mae")
        return term("lookup", key, tuple(map(float, values)), float(fallback))
    array = np.ascontiguousarray(chosen.reshape(len(chosen), -1), dtype=float)
    total, _, support = fitting.grouped_sums(array, active_codes, count, fitting.EMPTY_GATE)
    fallback = array.mean(axis=0)
    estimates = np.broadcast_to(fallback, (count, len(fallback))).copy()
    np.divide(total[0], support[0, :, None], out=estimates, where=support[0, :, None] > 0)
    if target.ndim == 1:
        return term("lookup", key, tuple(map(float, estimates[:, 0])), float(fallback[0]))
    return term("lookup", key, tuple(map(tuple, estimates.tolist())), tuple(map(float, fallback)))


def _affine(context, source, target, rows=slice(None)):
    from .requirements import affine_fit

    try:
        fit = affine_fit(context.value(source)[rows], target[rows])
    except ValueError:
        return None
    if fit is None:
        return None
    slope, intercept = fit
    if not (math.isfinite(slope) and math.isfinite(intercept)):
        return None
    return term("affine", source, slope, intercept) if slope != 0. else term("scalar", intercept)


def _prediction_loss(context, predicted):
    if context.task == "categorical":
        return fitting.categorical_loss(context.y, predicted)
    errors = predicted - context.y
    return errors**2 if context.task == "mse" else abs(errors)


def _fit_gate(context, plan, target, remainder):
    gate = plan.gate

    def branches(guard):
        mask = context.value(guard).astype(bool, copy=False)
        return tuple(_fit_behavior(context, target, plan.source, rows, small=True) for rows in (mask, ~mask))

    first, second = branches(gate)
    if first is None or second is None:
        return None
    initial = term("choose", gate, first, second)
    if gate.op != "threshold":
        return initial
    source = gate.args[0]
    # Learn weighted branch preferences in the complete predictive context.
    yes = _prediction_loss(context, remainder + context.value(first))
    no = _prediction_loss(context, remainder + context.value(second))
    cut = fitting.thresholds(context.value(source), no, yes)
    if not math.isfinite(cut) or cut == gate.args[1]:
        return initial
    adjusted = term("threshold", source, cut)
    revised = branches(adjusted)
    mask = context.value(adjusted).astype(bool, copy=False)
    if all(branch is not None for branch in revised):
        second_fit = term("choose", adjusted, *revised)
        original_loss = np.mean(_prediction_loss(context, remainder + context.value(initial)))
        alternative_loss = np.mean(_prediction_loss(context, remainder + context.value(second_fit)))
        if mask.any() and alternative_loss < original_loss:
            return second_fit
    return initial


def fit(opportunity, plan, context):
    """Fit a group substitution inside the existing routed requirement."""
    if not len(context.y):
        return None
    op = opportunity
    candidate = plan.expression
    if candidate is None:
        behavior = context.value(op.group)
        remainder = context.current - behavior
        if context.task == "categorical":
            # Per-row shifts leave every final softmax probability unchanged.
            target = behavior - behavior.mean(axis=1, keepdims=True)
        else:
            target = behavior
        if plan.method == "joint_behavior":
            candidate = context.joint_affine(plan.source, target)
        elif plan.method.startswith("affine"):
            if context.task != "mse":
                return None
            candidate = _affine(context, plan.source, context.y - remainder if plan.method == "affine_context" else target)
        elif plan.method == "shared_gate_behavior":
            candidate = _fit_gate(context, plan, target, remainder)
        else:
            candidate = _fit_behavior(context, target, plan.source)
    if candidate is None:
        return None
    if op.slots == ((),):
        result = candidate
    else:
        result = _remap(op.node, dict.fromkeys(op.slots) | {op.slots[0]: candidate})
    return result if result != op.node else None


def proposals(opportunity, context, sources=()):
    """Fit the small candidate batch and label the equivalence guarantee."""
    exact_methods = {"normalize", "factor_gate", "merge_lookup"}
    for plan in plans(opportunity, sources):
        result = fit(opportunity, plan, context)
        if result is not None:
            yield Rewrite(plan.method, result, opportunity.exact and plan.method in exact_methods)
