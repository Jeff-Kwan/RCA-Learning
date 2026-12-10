"""Resolve typed operands from cached behavior under a local requirement."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from . import completion, fitting, requirements
from .context import MIN_ROWS, NUMERIC
from .proposal import Move
from .representation import subterms, term


@dataclass(frozen=True, slots=True)
class Match:
    node: object
    loss: float
    coefficients: tuple = ()


def _inverse(op, requirement, known, operand, kind, counts, cached=None):
    if known is None or op == "mul" and not np.any(known):
        counts["inverse_skipped"] += 1
        return None
    backwards = cached
    if backwards is None:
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
          limit=None, top=1, affine=False, counters=None, cached_inverse=None):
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
    backwards = _inverse(op, requirement, known, operand, kind, counts, cached_inverse) if directed and not exact_real else None
    weighted_product = op == "mul" and isinstance(backwards, requirements.ScalarRequirement)
    if weighted_product:
        zero = np.asarray(known) == 0.
        unavoidable = requirement.loss(0.)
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
            losses = requirement.loss(requirements.known_output(op, known, values, operand, kind))
            counts["forward_behavior_combinations"] += 1
        elif weighted_product:
            # Zero multipliers impose no operand demand but still incur loss.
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
    numerical = [n for n in nodes if n.kind in NUMERIC]
    result = [n for n in nodes if n.kind == "bool"][:4]
    # One rolling slice covers both primitive and constructed operands.
    offset = (visit * 7) % max(1, len(numerical))
    active = (numerical + numerical)[offset:offset + min(12, len(numerical))]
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
        if gate.kind == "bool":
            variants = (scores,) if fitting.supported_split(scores) else ()
        else:
            variants = (mask for _, mask in fitting.quartile_splits(scores))
        for mask in variants:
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
    counts["partial_hypotheses_bound"] += 1
    product = match("mul", context.residual_requirement, observe(anchor), others, observe, kind="real", directed=directed,
                    top=min(budget, 2), affine=True, counters=counts)
    moves = [Move("affine_product", (anchor, hit.node), origin="backward" if directed else "forward")
             for hit in product]
    # The incumbent anchor's fitted behavior makes an additive complement
    # meaningful. Its coefficients are refitted jointly on the next block.
    estimate = _value(context, completion.affine(context, anchor))
    additive = match("add", context.replacement_requirement, estimate, others, observe, kind="real", directed=directed,
                     counters=counts)
    if additive:
        moves.append(Move("affine_joint", (anchor, additive[0].node),
                          origin="docking" if directed else "forward"))
    return moves[:budget]


def _binary(context, nodes, visit, directed, budget, counts):
    requirement = context.boolean_requirement
    if requirement is None or len(context.y) < 2 * MIN_ROWS:
        return []
    numeric = tuple(n for n in nodes if n.kind in NUMERIC)
    boolean = tuple(n for n in nodes if n.kind == "bool")
    behaviors = {n: _value(context, n) for n in boolean}
    result = [(float(requirement.loss(values).mean()), n) for n, values in behaviors.items()]
    # A perfect match for the weighted preference must agree on every row that
    # distinguishes true from false. The exact index sees only those rows.
    index = {}
    active = requirement.false_loss != requirement.true_loss
    if (directed and behaviors and active.any() and np.isfinite(requirement.false_loss).all()
            and np.isfinite(requirement.true_loss).all()):
        target = requirements.pack(requirement.preference[active])
        for node, values in behaviors.items():
            index.setdefault(requirements.pack(values[active]), []).append(node)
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
        exact = None
        if index:
            hits = requirements.xor_matches(index, target, requirements.pack(a[active]))
            exact = next((node for node in hits if node != anchor), None)
        if exact is not None:
            counts["indexed_boolean_matches"] += 1
            loss = float(requirement.loss(a ^ behaviors[exact]).mean())
            result.append((loss, term("xor", anchor, exact)))
        else:
            found = match("xor", requirement, a, options, behaviors.__getitem__, directed=directed, counters=counts)
            if found:
                chosen = found[0]
                result.append((chosen.loss, term("xor", anchor, chosen.node)))
        wanted = _inverse("xor", requirement, a, 1, None, counts) if directed else None
        for node in numeric:
            if node in subterms(anchor):
                continue
            values = _value(context, node)
            if wanted is None:
                wanted = requirements.pullback("xor", requirement, a, operand=1)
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
            grouped = completion.fit_key(context, node, len(rows))
            if grouped is not None and grouped[2] <= len(rows):
                prepared[node] = grouped[1]
    downstream = requirements.DeferredRequirement(context.loss)
    found = match("lookup", downstream, (rows, default, len(context.y)), prepared, prepared.__getitem__,
                  directed=directed, top=min(3, budget), counters=counts,
                  cached_inverse=context.key_requirement if directed else None)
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
