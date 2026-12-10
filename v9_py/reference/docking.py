"""Resolve typed operands from cached behavior under a local requirement."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from . import requirements
from .context import MIN_ROWS, NUMERIC, Move
from .representation import subterms, term


@dataclass(frozen=True, slots=True)
class Match:
    node: object
    loss: float
    coefficients: tuple = ()


def _forward(op, known, values, operand, kind):
    if op == "choose":
        if operand == 0:
            mask = values.reshape((-1,) + (1,) * (np.ndim(known[0]) - 1))
            return np.where(mask, *known)
        mask, other = known
        mask = mask.reshape((-1,) + (1,) * (np.ndim(other) - 1))
        return np.where(mask, values, other) if operand == 1 else np.where(mask, other, values)
    if op == "lookup":
        return requirements.lookup_values(values, *known[:2])
    if op == "threshold":
        return known <= values if operand == 1 else values <= known
    lhs, rhs = (values, known) if operand == 0 else (known, values)
    operation = {
        "add": np.add, "sub": np.subtract, "mul": np.multiply, "lt": np.less, "equal": np.equal,
        "xor": np.logical_xor, "both": np.logical_and, "either": np.logical_or,
    }[op]
    if op in ("add", "sub", "mul") and kind in ("int", "real"):
        return operation(lhs, rhs, dtype=np.int32 if kind == "int" else float)
    return operation(lhs, rhs)


def _inverse(op, requirement, known, operand, kind, counts):
    if known is None or op == "mul" and not np.any(known):
        counts["inverse_skipped"] += 1
        return None
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        backwards = requirements.pullback(op, requirement, known, operand=operand, kind=kind)
    if backwards is None or isinstance(backwards, requirements.DeferredRequirement):
        counts["inverse_skipped"] += 1
        return None
    if isinstance(backwards, requirements.ScalarRequirement) and backwards.weights is not None:
        active = backwards.weights > 0.
        if not np.isfinite(backwards.weights).all() or not np.isfinite(backwards.target[active]).all():
            counts["inverse_skipped"] += 1
            return None
    counts["inverse_informative"] += 1
    return backwards


def match(op, requirement, known, operands, value, *, operand=0, kind=None, directed=True,
          limit=None, top=1, affine=False, counters=None):
    """Rank aligned behavior before forming operator expressions.

    The forward control visits the same operands and can fit the same scalar
    product. Exact floating-point inversion is avoided: equality after a
    rounded forward operation need not agree with an inverse fingerprint.
    """
    counts = Counter() if counters is None else counters
    if affine and not (op == "mul" and isinstance(requirement, requirements.ScalarRequirement)):
        raise ValueError("Affine matching applies to a squared-loss product with one known argument")
    if kind is None and isinstance(requirement, requirements.ExactRequirement) and op in ("add", "sub", "mul"):
        kind = "int" if requirement.target.dtype.kind in "iu" else "real"
    exact_real = kind == "real" and isinstance(requirement, requirements.ExactRequirement)
    backwards = _inverse(op, requirement, known, operand, kind, counts) if directed and not exact_real else None
    candidates = tuple(operands)
    if limit is not None:
        candidates = candidates[:limit]
    results = []
    for node in candidates:
        values = value(node)
        counts["signatures_inspected"] += 1
        coefficients = ()
        if affine:
            coefficients = requirements.affine_product_fit(requirement, known, values, backwards=backwards)
            if coefficients is None:
                continue
            values = values * coefficients[0] + coefficients[1]
        if backwards is None:
            losses = requirement.loss(_forward(op, known, values, operand, kind))
            counts["forward_behavior_combinations"] += 1
        elif op == "mul" and isinstance(backwards, requirements.ScalarRequirement):
            # Zero multipliers impose no operand demand but still incur loss.
            zero = np.asarray(known) == 0.
            unavoidable = requirement.loss(0.)
            losses = np.where(zero, unavoidable, backwards.loss(values))
        else:
            losses = backwards.loss(values)
        loss = float(np.mean(losses))
        if np.isfinite(loss):
            results.append(Match(node, loss, coefficients))
    return sorted(results, key=lambda item: item.loss)[:top]


@dataclass(slots=True)
class State:
    """Bounded enumeration progress. No contextual arrays survive service."""

    visits: dict = field(default_factory=dict)

    def advance(self, family):
        visit = self.visits.get(family, 0)
        self.visits[family] = visit + 1
        return visit


def _value(context, node):
    signature = getattr(context, "signature", None)
    return context.value(node) if signature is None else signature(node).values


def _predict_sse(xsum, xsquare, cross, mass, ysum, ysquare):
    variance = np.maximum(xsquare - xsum**2 / mass, 0.)
    co = cross - xsum * ysum / mass
    gain = np.divide(co**2, variance, out=np.zeros_like(co), where=variance > 1e-12)
    return np.maximum(0., ysquare - ysum**2 / mass - gain)


def _mask_costs(masks, features, target):
    """Least-squares branch loss for each gate/feature using batched moments."""
    mask = np.asarray(masks, dtype=float)
    target = target - target.mean()
    features = features - features.mean(axis=0)
    parts = np.column_stack((features, features**2, features * target[:, None], target, target**2))
    totals = parts.sum(axis=0)
    mass = mask.sum(axis=1)
    true = mask @ parts
    count = features.shape[1]

    def score(moment, rows):
        x, xx, xy = np.split(moment[:, :3 * count], 3, axis=1)
        y = moment[:, -2:-1]
        yy = moment[:, -1:]
        return _predict_sse(x, xx, xy, rows[:, None], y, yy)

    return score(true, mass), score(totals - true, len(target) - mass)


def _numeric_gates(nodes, visit):
    # Structural anchors stay admissible even with weak marginal prediction.
    numerical = [n for n in nodes if n.kind in NUMERIC]
    derived = [n for n in numerical if n.op not in ("at", "read", "const", "scalar", "rect")]
    boolean = [n for n in nodes if n.kind == "bool"]
    result = boolean[:4]
    if len(derived) >= 2:
        # Bound the pair list to a compact rolling slice; callers can place
        # promising intermediate computations first without dropping raw reads.
        active = derived[:12]
        if len(derived) > 12 and visit % 2:
            offset = ((visit // 2) * 10) % len(derived)
            active = (derived + derived)[offset:offset + 12]
        pairs = list(combinations(active, 2))
    else:
        first = min(12, len(numerical))
        offset = (visit * 7) % max(1, len(numerical))
        active = (numerical + numerical)[offset:offset + first]
        pairs = list(combinations(active, 2))
    if pairs:
        start = (visit * 8) % len(pairs)
        for left, right in (pairs + pairs)[start:start + min(8, len(pairs))]:
            if left.kind == right.kind == "int":
                result.extend((term("lt", left, right), term("lt", right, left)))
            else:
                a = left if left.kind == "real" else term("real", left)
                b = right if right.kind == "real" else term("real", right)
                result.append(term("combine", a, term("affine", b, -1., 0.)))
    if numerical:
        start = (3 * visit) % len(numerical)
        result.extend((numerical + numerical)[start:start + min(3, len(numerical))])
    return tuple(dict.fromkeys(result))


def _conditional(context, nodes, visit, directed, budget, counts, *, candidates=None):
    numeric = tuple(n for n in nodes if n.kind in NUMERIC)
    if context.task != "mse" or len(numeric) < 2 or len(context.y) < 2 * MIN_ROWS:
        return []
    target = context.scalar_target()
    features = np.column_stack([_value(context, n) for n in numeric]).astype(float)
    counts["conditional_operand_signatures"] += len(numeric)
    gates, masks = [], []
    for gate in _numeric_gates(nodes, visit) if candidates is None else candidates:
        scores = _value(context, gate)
        counts["gate_signatures"] += 1
        # Candidate splits are cheap row-level screens. Fitting refines a
        # numeric gate using weighted counterfactual branch losses.
        variants = (scores,) if gate.kind == "bool" else tuple(
            scores <= cut for cut in np.unique(np.quantile(scores, (.25, .5, .75))))
        for mask in variants:
            count = np.count_nonzero(mask)
            if MIN_ROWS <= count <= len(target) - MIN_ROWS:
                gates.append(gate)
                masks.append(mask)
    if not masks:
        return []
    choices = []
    if directed:
        yes, no = _mask_costs(masks, features, target)
        best_yes, best_no = yes.argmin(axis=1), no.argmin(axis=1)
        counts["partial_branch_fits"] += 2 * len(numeric) * len(masks)
        counts["conditional_combinations_ranked"] += len(gates)
        for row, (left, right) in enumerate(zip(best_yes, best_no, strict=True)):
            choices.append((yes[row, left] + no[row, right], gates[row], left, right))
    else:
        centered = features - features.mean(axis=0)
        score = np.abs(centered.T @ (target - target.mean()))
        norms = np.linalg.norm(centered, axis=0)
        np.divide(score, norms, out=score, where=norms > 1e-12)
        candidate_sources = np.argsort(-score, kind="stable")[:4]
        # Forward construction can fit the identical branch form and sees the
        # complete operand list. It proposes only bounded branch pairs.
        for row, (gate, mask) in enumerate(zip(gates, masks, strict=True)):
            a, b = candidate_sources[(visit + row) % len(candidate_sources)], candidate_sources[visit % len(candidate_sources)]
            if visit % 3 == 2:
                a = (row + visit) % len(numeric)
                b = (row * 3 + visit) % len(numeric)
            error = 0.
            for column, rows in ((a, mask), (b, ~mask)):
                values, outputs = features[rows, column], target[rows]
                slope, intercept = requirements.affine_fit(values, outputs)
                error += np.sum((outputs - (slope * values + intercept))**2)
            counts["partial_branch_fits"] += 2
            counts["conditional_combinations_ranked"] += 1
            choices.append((error, gate, a, b))
    ranked = sorted(choices, key=lambda item: item[0])
    moves = dict.fromkeys(Move("affine_branches", (numeric[a], numeric[b]), guard=gate,
                               origin="docking" if directed else "forward")
                          for _, gate, a, b in ranked)
    return list(moves)[:min(budget, 4)]


def _arithmetic(context, nodes, visit, directed, budget, counts):
    numerical = tuple(n for n in nodes if n.kind in NUMERIC)
    if context.task != "mse" or len(numerical) < 2 or len(context.y) < MIN_ROWS:
        return []
    known = [n for n in reversed(subterms(context.site.node)) if n in numerical]
    # Weak independent operands must remain available for pure interactions.
    anchor = (known or numerical)[visit % len(known or numerical)]
    others = [n for n in numerical if n != anchor]
    observe = lambda n: _value(context, n)
    target = requirements.ScalarRequirement(context.scalar_target(residual=True))
    counts["partial_hypotheses_bound"] += 1
    product = match("mul", target, observe(anchor), others, observe, kind="real", directed=directed,
                    top=min(budget, 2), affine=True, counters=counts)
    moves = [Move("affine_product", (anchor, hit.node), origin="backward" if directed else "forward")
             for hit in product]
    # The incumbent anchor's fitted behavior makes an additive complement
    # meaningful. Its coefficients are refitted jointly on the next block.
    target = requirements.ScalarRequirement(context.scalar_target())
    estimate = _value(context, context.affine(anchor))
    additive = match("add", target, estimate, others, observe, kind="real", directed=directed,
                     counters=counts)
    if additive:
        moves.append(Move("affine_joint", (anchor, additive[0].node),
                          origin="docking" if directed else "forward"))
    return moves[:budget]


def _binary(context, nodes, visit, directed, budget, counts):
    wanted = context.counterfactual
    if wanted is None or len(context.y) < 2 * MIN_ROWS:
        return []
    requirement = requirements.BooleanRequirement(*wanted)
    numeric = tuple(n for n in nodes if n.kind in NUMERIC)
    boolean = tuple(n for n in nodes if n.kind == "bool")
    result = [(float(requirement.loss(_value(context, n)).mean()), n) for n in boolean]
    anchors = boolean
    if numeric:
        column = numeric[visit % len(numeric)]
        values = _value(context, column)
        low, high = np.min(values), np.max(values)
        if low < high:
            anchors += (term("threshold", column, float(.5 * low + .5 * high)),)
    for anchor in anchors[:2]:
        a = _value(context, anchor)
        if np.count_nonzero(a) < MIN_ROWS or np.count_nonzero(~a) < MIN_ROWS:
            continue
        counts["partial_hypotheses_bound"] += 1
        options = tuple(n for n in boolean if n != anchor)
        found = match("xor", requirement, a, options, lambda n: _value(context, n),
                      directed=directed, counters=counts)
        if found:
            chosen = found[0]
            result.append((chosen.loss, term("xor", anchor, chosen.node)))
        pullback = _inverse("xor", requirement, a, 1, None, counts) if directed else None
        for node in numeric:
            if node in subterms(anchor):
                continue
            values = _value(context, node)
            wanted = pullback or requirements.BooleanRequirement(requirement.loss(a), requirement.loss(~a))
            cut = wanted.fit_threshold(values)
            counts["signatures_inspected"] += 1
            if np.isfinite(cut):
                mask = values <= cut
                actual = wanted.loss(mask)
                result.append((float(actual.mean()), term("xor", anchor, term("threshold", node, cut))))
    result.sort(key=lambda item: item[0])
    label = "docking" if directed else "forward"
    return [Move("predicate", node, origin=label) for node in dict.fromkeys(n for _, n in result)][:min(3, budget)]


def _keys(context, nodes, directed, budget, counts):
    if not context.site.key or context.ll_lookup.op != "lookup":
        return []
    _, rows, default = context.ll_lookup.args
    prepared = {}
    for node in nodes:
        if node.kind in NUMERIC or node.kind == "bool":
            grouped = context.key(node, len(rows))
            if grouped is not None and grouped[2] <= len(rows):
                prepared[node] = grouped[1]
    downstream = requirements.DeferredRequirement(context.loss)
    found = match("lookup", downstream, (rows, default, len(context.y)), prepared, prepared.__getitem__,
                  directed=directed, top=min(3, budget), counters=counts)
    return [Move("key", hit.node, bins=len(rows), origin="docking" if directed else "forward") for hit in found]


def moves(context, operands, state, *, directed, budget, counters, family="conditional"):
    """Develop one bounded work unit, returning only complete local edits."""
    if budget <= 0:
        return []
    nodes = tuple(dict.fromkeys(operands))
    visit = state.advance(family)
    counters["work_units"] += 1
    if family == "conditional":
        result = _conditional(context, nodes, visit, directed, budget, counters)
    elif family == "arithmetic":
        result = _arithmetic(context, nodes, visit, directed, budget, counters)
    elif family == "logical":
        result = _binary(context, nodes, visit, directed, budget, counters)
    elif family == "associative":
        result = _keys(context, nodes, directed, budget, counters)
    else:
        return []
    counters["completed_compositions"] += len(result)
    return result
