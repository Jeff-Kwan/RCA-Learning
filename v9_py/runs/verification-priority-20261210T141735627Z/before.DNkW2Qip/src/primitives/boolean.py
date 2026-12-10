"""Boolean value semantics and the Reference2 negation and conjunction primitives."""

from dataclasses import dataclass, replace
from math import isqrt

import numpy as np

from .matching import BehaviorIndex, InverseRequirement, raw_index

from ..plugins import Argument, Definition, Invocation, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, ObservationScope, Pullback, Slot, Value

BOOLEAN = "bool"
# Bound temporary Boolean banks; every operand remains eligible.
_MATCH_BATCH_BYTES = 64 * 1024


def row_count(values: object) -> int:
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype != np.bool_:
        raise ValueError("Expected a one-dimensional Boolean array")
    return values.size


def _broadcast(value: object, size: int) -> np.ndarray:
    return np.full(size, value, dtype=np.bool_)


def _argument(invocation: Invocation, index: int) -> np.ndarray:
    argument = invocation.argument(index)
    if isinstance(argument, Value):
        return _broadcast(argument.value, invocation.size)
    return argument.values


def _not(invocation: Invocation) -> np.ndarray:
    return np.logical_not(_argument(invocation, 0))


def _both(invocation: Invocation) -> np.ndarray:
    return np.logical_and(_argument(invocation, 0), _argument(invocation, 1))


def _xor(invocation: Invocation) -> np.ndarray:
    return np.logical_xor(_argument(invocation, 0), _argument(invocation, 1))


@dataclass(frozen=True, slots=True)
class BooleanLossRequirement:
    row_local = True  # Declared independent per-observation loss.
    scope: ObservationScope
    false_loss: np.ndarray
    true_loss: np.ndarray
    output_type: str = BOOLEAN

    def restricted(self, scope, positions):
        return replace(self, scope=scope, false_loss=self.false_loss[positions], true_loss=self.true_loss[positions])

    def loss(self, outputs):
        if row_count(outputs) != len(self.false_loss):
            raise ValueError("Boolean losses and outputs must align")
        return np.where(outputs, self.true_loss, self.false_loss)


def _matching_losses(request):
    false_loss = np.asarray(request.requirement.loss(_broadcast(False, request.size)), dtype=float)
    true_loss = np.asarray(request.requirement.loss(_broadcast(True, request.size)), dtype=float)
    if (false_loss.shape != (request.size,) or true_loss.shape != (request.size,)
            or not np.isfinite(false_loss).all() or not np.isfinite(true_loss).all()):
        raise ValueError("Boolean matching requires finite, aligned local losses")
    return false_loss, true_loss


def _matching_evidence(request):
    false_loss, true_loss = _matching_losses(request)
    cache = getattr(request, "index", None)
    bank = (cache(("raw", BOOLEAN, _packed), lambda: BehaviorIndex(_packed))
            if cache is not None else BehaviorIndex(_packed))
    operands = list(bank.entries.values())
    seen = set(bank.entries)
    for record in request.evidence:
        for behavior in record.evidence:
            if not request.available():
                return false_loss, true_loss, operands
            if (not isinstance(behavior, Behavior) or behavior.structure.type != BOOLEAN
                    or behavior.scope != request.requirement.scope):
                continue
            if row_count(behavior.values) != request.size:
                raise ValueError("Indexed Boolean observations must align")
            key = request.computation.structural_key(behavior.structure)
            if key not in seen:
                seen.add(key)
                operands.append(behavior)
                bank.add(key, behavior)
    return false_loss, true_loss, operands


def _matching_batches(operands, request):
    batch_size = max(1, _MATCH_BATCH_BYTES // max(1, request.size))
    batch_size = min(batch_size, getattr(request, "work_limit", batch_size))
    for start in range(0, len(operands), batch_size):
        if not request.available():
            return
        group = operands[start:start + batch_size]
        values = group[0].values[None, :] if len(group) == 1 else np.stack([item.values for item in group])
        yield group, values


def complementary_matches(request):
    """Loss-ranked complementary matches; distinct computations remain distinct."""
    if not request.available():
        return
    if getattr(request, "index", None) is not None:
        yield from raw_index(request, BOOLEAN, _packed)
    false_loss, true_loss, operands = _matching_evidence(request)
    scores = []
    for _, values in _matching_batches(operands, request):
        scores.extend(np.where(values, false_loss, true_loss).sum(axis=1))
        if getattr(request, "index", None) is not None:
            yield Discovery()
    context = None if request.hypothesis is None else request.hypothesis.context
    for _, operand in sorted(zip(scores, operands), key=lambda item: item[0]):
        if not request.available():
            return
        yield Discovery(hypotheses=(Hypothesis(Application("not", (operand.structure,), BOOLEAN), context),))


def xor_matches(request):
    """Indexed joint matches, or a missing partner demand when it is not yet known."""
    if not request.available():
        return
    if getattr(request, "index", None) is not None:
        yield from raw_index(request, BOOLEAN, _packed)
    false_loss, true_loss, operands = _matching_evidence(request)
    positions = np.flatnonzero(true_loss != false_loss)
    target = np.packbits((true_loss < false_loss)[positions])
    cache = getattr(request, "index", None)
    projection = (cache(("xor-projection", positions.tobytes()), lambda: {"index":{}, "packed":{}})
                  if cache is not None else {"index":{}, "packed":{}})
    index = projection["index"]
    key = request.computation.structural_key
    missing = [operand for operand in operands if key(operand.structure) not in projection["packed"]]
    for group, values in _matching_batches(missing, request):
        packed = np.packbits(np.take(values, positions, axis=1), axis=1)
        for operand, signature in zip(group, packed):
            identity = key(operand.structure)
            if identity not in projection["packed"]:
                index.setdefault(signature.tobytes(), []).append(operand.structure)
                projection["packed"][identity] = signature
        if cache is not None:
            yield Discovery(work=len(group))
    queries = (np.bitwise_xor(projection["packed"][key(operand.structure)], target).tobytes()
               for operand in operands)
    context = None if request.hypothesis is None else request.hypothesis.context
    for operand, wanted in zip(operands, queries):
        if not request.available():
            return
        partners = index.get(wanted, ())
        for partner in partners:
            if not request.available():
                return
            yield Discovery(hypotheses=(Hypothesis(
                Application("xor", (operand.structure, partner), BOOLEAN), context),))
        if not partners:
            slot = Slot(0, BOOLEAN, "operand")
            demand = BooleanLossRequirement(request.requirement.scope,
                np.where(operand.values, true_loss, false_loss),
                np.where(operand.values, false_loss, true_loss))
            yield Discovery(hypotheses=(Hypothesis(
                Application("xor", (operand.structure, slot), BOOLEAN), context, ((slot.index, demand),)),))


def _logical_pullback(operation, requirement, operand, known):
    other = known[1 - operand].values
    if not getattr(requirement, "row_local", False):
        return Pullback(InverseRequirement(requirement, other, operation, BOOLEAN, operand), "loss")
    false = np.zeros(len(other), dtype=bool)
    true = np.ones(len(other), dtype=bool)
    return Pullback(BooleanLossRequirement(requirement.scope,
        requirement.loss(operation(false, other)), requirement.loss(operation(true, other))), "loss")


def _packed(values):
    return len(values), np.packbits(values).tobytes()


def logical_matches(request, name, operation):
    bank = yield from raw_index(request, BOOLEAN, _packed)
    context = None if request.hypothesis is None else request.hypothesis.context
    for left in tuple(bank.entries.values()):
        demand = _logical_pullback(operation, request.requirement, 1, {0:left}).requirement
        false = demand.loss(np.zeros(request.size, dtype=bool))
        true = demand.loss(np.ones(request.size, dtype=bool))
        active = false != true
        target = true < false
        ranked, scores = [], {}
        for right in tuple(bank.entries.values()):
            if not request.available():
                return
            observed = _packed(right.values)
            if observed not in scores:
                scores[observed] = (float(demand.loss(right.values).sum()),
                                    np.array_equal(right.values[active], target[active]))
            score, exact = scores[observed]
            ranked.append((not exact, score, right))
            yield Discovery()
        for _, _, right in sorted(ranked, key=lambda item:item[:2]):
            yield Discovery(hypotheses=(Hypothesis(Application(name,(left.structure,right.structure),BOOLEAN),context),))


def xor_pairs(request):
    """Join each packed pair with its predecessors as soon as it is indexed."""
    bank = yield from raw_index(request, BOOLEAN, _packed)
    false, true = _matching_losses(request)
    target = np.packbits(true < false)
    terms, recipes, index = bank.pairs.setdefault("xor", ([], [], {}))
    context = None if request.hypothesis is None else request.hypothesis.context
    cursor = 0
    read = 0
    width = max(1, min(request.work_limit, _MATCH_BATCH_BYTES // max(1, target.nbytes)))

    def pair_term(recipe):
        i, j, _ = recipe
        return Application("xor", (terms[i][0], terms[j][0]), BOOLEAN)

    while request.available():
        if request.latest_evidence is not None:
            evidence = request.latest_evidence()
            if read < len(evidence):
                yield from raw_index(replace(request, evidence=evidence[read:]), BOOLEAN, _packed)
                read = len(evidence)
        if len(terms) < len(bank.entries):
            operands = tuple(bank.entries.values())
            terms.extend((item.structure, np.packbits(item.values)) for item in operands[len(terms):])
        if cursor == len(terms)**2:
            return
        end = min(cursor + width, len(terms)**2)
        if len(recipes) < end:
            coordinates = []
            for pos in range(len(recipes), end):
                last = isqrt(pos)
                offset = pos - last**2
                coordinates.append((last, offset) if offset <= last else (offset - last - 1, last))
            values = np.bitwise_xor(np.stack([terms[i][1] for i, _ in coordinates]),
                                    np.stack([terms[j][1] for _, j in coordinates]))
            for (i, j), value in zip(coordinates, values, strict=True):
                index.setdefault(value.tobytes(), []).append(len(recipes))
                recipes.append((i, j, value))
            yield Discovery(work=len(coordinates))
        if not request.available():
            return
        batch = recipes[cursor:end]
        wanted = np.bitwise_xor(np.stack([value for _, _, value in batch]), target)
        yield Discovery(work=len(batch))
        for pos, key in enumerate(wanted, cursor):
            for partner in index.get(key.tobytes(), ()):
                if not request.available():
                    return
                if partner > pos:
                    break
                left, right = pair_term(recipes[pos]), pair_term(recipes[partner])
                yield Discovery(hypotheses=(Hypothesis(Application("xor", (left, right), BOOLEAN), context),))
                if partner != pos and request.available():
                    yield Discovery(hypotheses=(Hypothesis(Application("xor", (right, left), BOOLEAN), context),))
        cursor = end


boolean = PrimitivePlugin(
    "boolean",
    types=(TypeDefinition(BOOLEAN, lambda value: isinstance(value, (bool, np.bool_)),
                          bool, row_count, broadcast=_broadcast,
                          select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
                          behavior_equal=np.array_equal, concatenate=np.concatenate,
                          behavior_key=lambda values: (len(values), np.packbits(values).tobytes())),),
    definitions=(
        Definition("not", (Argument(BOOLEAN),), BOOLEAN, execute=_not, row_local=True, propose=complementary_matches),
        Definition("both", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN, execute=_both, row_local=True,
                   propose=lambda request: logical_matches(request, "both", np.logical_and),
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_and, req, operand, known)),
        Definition("xor", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN,
                   execute=_xor, row_local=True, propose=xor_matches, join=xor_pairs,
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_xor, req, operand, known)),
        Definition("either", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN,
                   execute=lambda call: np.logical_or(_argument(call,0),_argument(call,1)), row_local=True,
                   propose=lambda request: logical_matches(request,"either",np.logical_or),
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_or,req,operand,known)),
    ),
)
