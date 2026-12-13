"""Boolean value semantics and the Reference2 negation and conjunction primitives."""

from dataclasses import dataclass, replace
from functools import partial
from itertools import chain, product
from math import isqrt

import numpy as np

from ..frontier import additions
from .matching import BehaviorIndex, InverseRequirement, PairCodes, raw_index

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

    def dependency_key(self):
        return tuple((loss.shape, loss.dtype.str, loss.tobytes()) for loss in (self.false_loss, self.true_loss))


def conditional_pullback(requirement, operand, known):
    """Share lazy conditional requirements across the scalar output types."""
    if operand != 0:
        restrict = getattr(requirement, "restricted", None)
        if restrict is None:
            return None
        mask = known[0].values
        positions = np.flatnonzero(mask if operand == 1 else ~mask)
        if not len(positions):
            return None
        rows = requirement.scope.rows or tuple(range(len(mask)))
        scope = ObservationScope(requirement.scope.partition, tuple(rows[i] for i in positions))
        return Pullback(restrict(scope, positions), "minimizer")
    if not getattr(requirement, "row_local", False):
        branches = known[1].values, known[2].values
        replay = lambda gate, branches: np.where(gate, *branches)
        return Pullback(InverseRequirement(requirement, branches, replay, BOOLEAN, 0), "loss")
    false_loss = requirement.loss(known[2].values)
    true_loss = requirement.loss(known[1].values)
    return Pullback(BooleanLossRequirement(requirement.scope, false_loss, true_loss), "loss")


def _matching_losses(request):
    local = getattr(request, "pullback", None)
    requirement = local.requirement if local is not None and local.requirement.scope == request.requirement.scope else request.requirement
    false_loss = np.asarray(requirement.loss(_broadcast(False, request.size)), dtype=float)
    true_loss = np.asarray(requirement.loss(_broadcast(True, request.size)), dtype=float)
    if (false_loss.shape != (request.size,) or true_loss.shape != (request.size,)
            or not np.isfinite(false_loss).all() or not np.isfinite(true_loss).all()):
        raise ValueError("Boolean matching requires finite, aligned local losses")
    return false_loss, true_loss


def _matching_evidence(request):
    if not request.available():
        return
    if getattr(request, "index", None) is not None:
        yield from raw_index(request, BOOLEAN, _packed)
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
    evidence = yield from _matching_evidence(request)
    if evidence is None:
        return
    false_loss, true_loss, operands = evidence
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
    evidence = yield from _matching_evidence(request)
    if evidence is None:
        return
    false_loss, true_loss, operands = evidence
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
    context = None if request.hypothesis is None else request.hypothesis.context
    for operand in operands:
        if not request.available():
            return
        wanted = np.bitwise_xor(projection["packed"][key(operand.structure)], target).tobytes()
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


def logical_on_evidence(request, name, invert=False):
    """A conjunction operand must cover every required true row.

    Disjunction has the same constraint on complements.
    """
    false, true = _matching_losses(request)
    active = false != true
    def encode(values):
        return int.from_bytes(np.packbits(values[active] != invert).tobytes(), "big")
    target = encode(true < false)
    context = request.hypothesis.context
    site = context.path
    bank, links, cursor = request.index(("logical-delta", name, site, active.tobytes(), target),
                                        lambda: ({}, {}, [0]))
    while request.available():
        batch = request.bank_operands(BOOLEAN, cursor[0], cursor[0] + request.work_limit)
        if not batch:
            return
        matches = []
        work = len(batch)
        for behavior in batch:
            key = encode(behavior.values)
            if target & ~key:
                continue
            if key not in bank:
                links[key] = []
                for other in bank:
                    work += 1
                    if key & other == target:
                        links[key].append(other)
                        links[other].append(key)
                bank[key] = []
                if key == target:
                    links[key].append(key)
            term = behavior.structure
            matches.append((term, [(other, len(bank[other])) for other in links[key]], key == target))
            bank[key].append(term)
        cursor[0] += len(batch)
        def candidates():
            for term, partners, self_match in matches:
                if self_match:
                    yield term, term
                for key, size in partners:
                    for i in range(size):
                        other = bank[key][i]
                        yield term, other
                        yield other, term
        for args in candidates():
            yield Discovery(hypotheses=(Hypothesis(Application(name, args, BOOLEAN), context),),
                            work=max(1, work))
            work = 0
            if not request.available():
                return
        if work:
            yield Discovery(work=work)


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
        work = end - cursor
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
            work += len(coordinates)
        batch = recipes[cursor:end]
        wanted = np.bitwise_xor(np.stack([value for _, _, value in batch]), target)
        for pos, key in enumerate(wanted, cursor):
            for partner in index.get(key.tobytes(), ()):
                if partner > pos:
                    break
                left, right = pair_term(recipes[pos]), pair_term(recipes[partner])
                yield Discovery(hypotheses=(Hypothesis(Application("xor", (left, right), BOOLEAN), context),),
                                work=max(1, work))
                work = 0
                if not request.available():
                    return
                if partner != pos and request.available():
                    yield Discovery(hypotheses=(Hypothesis(Application("xor", (right, left), BOOLEAN), context),))
        if work:
            yield Discovery(work=work)
        cursor = end


def xor_on_evidence(request):
    """Share projected operands and XOR codes; each target advances its own join."""
    false, true = _matching_losses(request)
    active = false != true
    mask = active.tobytes()
    target = int.from_bytes(np.packbits((true < false)[active]).tobytes(), "big")
    context = request.hypothesis.context
    width = max(1, min(request.work_limit, _MATCH_BATCH_BYTES // max(1, len(active))))
    journal, by_code, groups, pairs = request.index(("xor-evidence", mask),
        lambda: ([], {}, [], PairCodes(int.__xor__)))
    state = request.index(("xor-delta", context.path, mask, target),
        lambda: dict(cursor=0, counts={}, recipes={}, pending=iter(())))
    counts, recipes = state["counts"], state["recipes"]

    def candidate(indices, work):
        terms = tuple(groups[group][alias] for group, alias in indices)
        if len(terms) == 4:
            terms = tuple(Application("xor", terms[i:i + 2], BOOLEAN) for i in (0, 2))
        return Discovery(hypotheses=(Hypothesis(Application("xor", terms, BOOLEAN), context),),
                         work=work)

    def bindings(recipe, previous=None):
        sizes = tuple(counts[group] for group in recipe)
        old = None if previous is None else tuple(size - (group == previous)
                                                 for group, size in zip(recipe, sizes, strict=True))
        for aliases in additions(old, sizes):
            yield tuple(zip(recipe, aliases, strict=True))

    def matching_recipes(group, partner):
        if partner in counts:
            yield partner, group
        start = group * (group + 1) // 2
        for pos in range(start, start + group + 1):
            for other in pairs.through(pairs.values[pos] ^ target, pos - 1):
                yield *pairs.operands(other), *pairs.operands(pos)

    def remember_bindings(found):
        for recipe in found:
            for member in dict.fromkeys(recipe):
                recipes.setdefault(member, []).append(recipe)
            yield from bindings(recipe)

    while request.available():
        match = next(state["pending"], None)
        if match is not None:
            yield candidate(match, 1)
            continue
        start = len(journal)
        batch = request.bank_operands(BOOLEAN, start, start + width)
        work = 0
        if batch:
            codes = np.packbits(np.stack([item.values for item in batch])[:, active], axis=1)
            for behavior, packed in zip(batch, codes, strict=True):
                code = int.from_bytes(packed.tobytes(), "big")
                group = by_code.get(code)
                if group is None:
                    group = by_code[code] = len(groups)
                    pairs.codes.append(code)
                    groups.append([])
                journal.append((group, len(groups[group])))
                groups[group].append(behavior.structure)
            work = len(batch)
        stop = min(len(journal), state["cursor"] + width)
        match = None
        for index in range(state["cursor"], stop):
            if not request.available():
                break
            group, alias = journal[index]
            counts[group] = alias + 1
            state["cursor"] = index + 1
            work += 1
            if alias:
                ready = chain.from_iterable(bindings(recipe, group) for recipe in recipes.get(group, ()))
            else:
                partner = by_code.get(pairs.codes[group] ^ target)
                work += pairs.extend((group + 1) * (group + 2) // 2) + group + 1
                ready = remember_bindings(matching_recipes(group, partner))
            match = next(ready, None)
            if match is not None:
                state["pending"] = ready
                yield candidate(match, work)
                break
        if match is None:
            if not work:
                return
            yield Discovery(work=work)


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
                   on_evidence=partial(logical_on_evidence, name="both"),
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_and, req, operand, known)),
        Definition("xor", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN,
                   execute=_xor, row_local=True, propose=xor_matches, join=xor_pairs,
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_xor, req, operand, known),
                   on_evidence=xor_on_evidence),
        Definition("either", (Argument(BOOLEAN), Argument(BOOLEAN)), BOOLEAN,
                   execute=lambda call: np.logical_or(_argument(call,0),_argument(call,1)), row_local=True,
                   propose=lambda request: logical_matches(request,"either",np.logical_or),
                   on_evidence=partial(logical_on_evidence, name="either", invert=True),
                   pullback=lambda req, operand, known: _logical_pullback(np.logical_or,req,operand,known)),
    ),
)
