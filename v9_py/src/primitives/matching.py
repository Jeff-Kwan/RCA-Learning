"""Plugin-owned raw signatures and inverse matching for array-valued operations."""
from bisect import bisect_right
from dataclasses import dataclass, replace
from itertools import chain, islice
from math import isqrt
import numpy as np
from ..representation import Application, Behavior, Discovery, Hypothesis, Slot


class BehaviorIndex:
    """Raw observations only; masks and desired outputs do not define this bank."""
    def __init__(self, signature):
        self.signature = signature
        self.entries = {}
        self.buckets = {}
        self.pairs = {}

    def add(self, key, behavior):
        if key in self.entries:
            return False
        self.entries[key] = behavior
        self.buckets.setdefault(self.signature(behavior.values), []).append(behavior)
        return True


def raw_index(request, kind, signature):
    """Extend a scoped signature index in charged, bounded batches."""
    factory = lambda: BehaviorIndex(signature)
    bank = request.index(("raw", kind, signature), factory) if request.index is not None else factory()
    pending = 0
    for record in request.evidence:
        for behavior in record.evidence:
            if not request.available():
                return bank
            if (isinstance(behavior, Behavior) and behavior.structure.type == kind
                    and behavior.scope == request.requirement.scope):
                key = request.computation.structural_key(behavior.structure)
                if bank.add(key, behavior):
                    pending += 1
                    if pending >= request.work_limit:
                        yield Discovery(work=pending)
                        pending = 0
    if pending:
        yield Discovery(work=pending)
    return bank


def signature(values):
    return values.shape, values.dtype.str, values.tobytes()


@dataclass(frozen=True)
class InverseRequirement:
    """Replay the operation: wrapping arithmetic need not preserve residual loss."""
    parent: object
    known: object
    operation: object
    output_type: object
    operand: int = 1
    target: object = None  # Optional probe; loss remains authoritative.

    @property
    def scope(self):
        return self.parent.scope

    def loss(self, values):
        arguments = (self.known, values) if self.operand == 1 else (values, self.known)
        return self.parent.loss(self.operation(*arguments))

    def rank(self, loss, description, execution):
        return self.parent.rank(loss, description, execution)


def inverse_matches(request, name, kind, operation, inverse):
    bank = yield from raw_index(request, kind, signature)
    operands = tuple(bank.entries.values())
    context = None if request.hypothesis is None else request.hypothesis.context
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    target = getattr(local, "target", None)
    emitted = set()
    if target is not None:
        for left in operands:
            if not request.available():
                return
            found = False
            probes = inverse(target, left.values)
            matches = [right for probe in probes for right in bank.buckets.get(signature(probe), ())]
            if len(probes) > 1:
                for right in operands:
                    if not request.available():
                        return
                    if np.logical_or.reduce([right.values == probe for probe in probes]).all():
                        matches.append(right)
                    yield Discovery()
            for right in matches:
                if request.available():
                    key = (request.computation.structural_key(left.structure),
                           request.computation.structural_key(right.structure))
                    if key not in emitted:
                        emitted.add(key)
                        found = True
                        yield Discovery(hypotheses=(Hypothesis(Application(name,
                            (left.structure, right.structure), kind), context),))
            if not found:
                yield Discovery()
    for left in operands:
        if not request.available():
            return
        probes = () if target is None else inverse(target, left.values)
        demand = InverseRequirement(request.requirement, left.values, operation, kind,
                                    target=probes[0] if len(probes) == 1 else None)
        ranked, scores = [], {}
        for right in operands:
            if not request.available():
                return
            observed = signature(right.values)
            if observed not in scores:
                scores[observed] = float(np.sum(demand.loss(right.values)))
            ranked.append((scores[observed], right))
            yield Discovery()
        for _, right in sorted(ranked, key=lambda item: item[0]):
            key = (request.computation.structural_key(left.structure),
                   request.computation.structural_key(right.structure))
            if key not in emitted:
                emitted.add(key)
                yield Discovery(hypotheses=(Hypothesis(Application(name,
                    (left.structure, right.structure), kind), context),))
        slot = Slot(0, kind, "operand")
        yield Discovery(hypotheses=(Hypothesis(Application(name, (left.structure, slot), kind),
                                               context, ((slot.index, demand),)),))


class PairCodes:
    """An append-only triangular index over operand codes, independent of targets."""

    def __init__(self, combine):
        self.combine = combine
        self.codes = []
        self.values = []
        self.postings = {}

    @staticmethod
    def operands(position):
        last = (isqrt(8 * position + 1) - 1) // 2
        return last, position - last * (last + 1) // 2

    def extend(self, stop):
        first = len(self.values)
        for position in range(first, stop):
            i, j = self.operands(position)
            key = self.combine(self.codes[i], self.codes[j])
            self.values.append(key)
            self.postings.setdefault(key, []).append(position)
        return max(0, stop - first)

    def through(self, key, stop):
        positions = self.postings.get(key)
        if not positions or positions[0] > stop:
            return ()
        return islice(positions, bisect_right(positions, stop))

    @property
    def possible_pairs(self):
        size = len(self.codes)
        return size * (size + 1) // 2


def additive_on_evidence(request, name, kind, operation, inverse, *, paired=False):
    """Extend raw evidence once, then probe new operands and pairs for this target."""
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    target = getattr(local, "target", None)
    if target is None:
        evidence = request.evidence if request.latest_evidence is None else request.latest_evidence()
        yield from inverse_matches(replace(request, evidence=evidence), name, kind, operation, inverse)
        return
    context = request.hypothesis.context
    paired = paired and any(definition.name == "int.add" for definition in request.definitions)
    operands, bank = request.index(("additive-operands", kind), lambda: ([], {}))
    state = request.index(("additive-delta", name, context.path, signature(target)),
                          lambda: dict(cursor=0, pair=0, pending=iter(())))
    width = request.work_limit
    lane = (1 << 32) - 1
    mask = lane | (lane << 64)

    def new_pairs():
        rng = np.random.default_rng(11807)
        weights = rng.integers(0, 2**32, size=(2, target.size), dtype=np.uint32)
        return PairCodes(lambda a, b: (a + b) & mask), weights

    def code(values):
        low, high = weights @ values.reshape(-1).view(np.uint32)
        return int(low) | (int(high) << 64)

    if paired:
        pairs, weights = request.index(("additive-pairs", kind, target.shape, target.dtype.str), new_pairs)
        target_code = code(target)

    def offer(terms, work):
        return Discovery(hypotheses=(Hypothesis(Application(name, terms, kind), context),), work=work)

    def sum_at(position):
        return Application("int.add", tuple(operands[i].structure for i in pairs.operands(position)), kind)

    def pair_matches_at(position, lower, upper):
        current = sum_at(position)
        yield from ((current, sum_at(other)) for other in lower)
        yield from ((sum_at(other), current) for other in upper)

    fallback = iter(())
    while request.available():
        if (match := next(state["pending"], None)) is not None:
            yield offer(match, 1)
            continue
        work = 0
        if paired:
            # Catch up to the shared operand journal, independently of target probes.
            start = len(pairs.codes)
            stop = min(start + width, len(operands))
            pairs.codes.extend(code(operands[i].values) for i in range(start, stop))
            work += stop - start
        start = len(operands)
        for item in request.bank_operands(kind, start, start + width):
            if not request.available():
                break
            bank.setdefault(signature(item.values), []).append(len(operands))
            operands.append(item)
            if paired and len(pairs.codes) == len(operands) - 1:
                pairs.codes.append(code(item.values))
            work += 1
        stop = min(len(operands), state["cursor"] + width)
        match = None
        for i in range(state["cursor"], stop):
            if not request.available():
                break
            item = operands[i]
            forward = inverse(target, item.values)[0]
            reverse = np.add(target, item.values, dtype=np.int32) if operation is np.subtract else forward
            before = bank.get(signature(forward), ())
            after = bank.get(signature(reverse), ())
            state["cursor"] = i + 1
            work += 1
            if (before and before[0] <= i) or (after and after[0] < i):
                left = islice(before, bisect_right(before, i))
                right = islice(after, bisect_right(after, i - 1))
                state["pending"] = chain(((item.structure, operands[j].structure) for j in left),
                                         ((operands[j].structure, item.structure) for j in right))
                match = next(state["pending"])
                break
        if match is None and paired:
            start = state["pair"]
            stop = min(start + min(width**2, 4096), pairs.possible_pairs)
            # Bound both extension and deadline checks, then query all compatible shared recipes.
            for begin in range(start, stop, width):
                if not request.available():
                    break
                end = min(begin + width, stop)
                work += pairs.extend(end)
                for position in range(begin, end):
                    key = pairs.values[position]
                    needed = ((key | (1 << 32)) - target_code) & mask
                    lower = pairs.through(needed, position)
                    upper = pairs.through((key + target_code) & mask, position - 1)
                    state["pair"] = position + 1
                    work += 1
                    if lower or upper:
                        state["pending"] = pair_matches_at(position, lower, upper)
                        match = next(state["pending"])
                        break
                else:
                    continue
                break
        if match is not None:
            yield offer(match, max(1, work))
        elif work:
            yield Discovery(work=work)
        else:
            # Only advance the broad fallback when no incremental work is ready.
            result = next(fallback, None)
            if result is None:
                if state.get("fallback") == state["cursor"]:
                    return
                state["fallback"] = state["cursor"]
                live = request.latest_evidence() if request.latest_evidence is not None else request.evidence
                fallback = inverse_matches(replace(request, evidence=live), name, kind, operation, inverse)
                result = next(fallback, None)
            if result is not None:
                yield result


def conditional(invocation, dtype):
    """Lazy scalar branches; inactive observations are never executed."""
    from ..representation import Value
    gate = invocation.argument(0)
    mask = np.full(invocation.size, gate.value, dtype=bool) if isinstance(gate, Value) else gate.values
    output = np.empty(invocation.size, dtype=dtype)
    for index, active in ((1, mask), (2, ~mask)):
        positions = np.flatnonzero(active)
        if len(positions):
            argument = invocation.argument(index, invocation.subset(positions))
            output[positions] = argument.value if isinstance(argument, Value) else argument.values
    return output


def branch_pullback(requirement, operand, known):
    from ..representation import ObservationScope, Pullback
    restrict = getattr(requirement, "restricted", None)
    if operand == 0 or restrict is None:
        return None
    mask = known[0].values
    positions = np.flatnonzero(mask if operand == 1 else ~mask)
    if not len(positions):
        return None
    rows = requirement.scope.rows or tuple(range(len(mask)))
    scope = ObservationScope(requirement.scope.partition, tuple(rows[i] for i in positions))
    return Pullback(restrict(scope, positions), "minimizer")


def pair_matches(request, name, kind, operation, inverse, *, fingerprint=signature, affine=False, encoding=None):
    """Batch elementwise array pairs; materialize terms only for returned candidates.

    An optional plugin encoding must preserve the supplied operation and inverse.
    """
    bank = yield from raw_index(request, kind, signature)
    identity = (name, fingerprint) if encoding is None else (name, fingerprint, encoding)
    pairs = bank.pairs.setdefault(identity, {'size':0, 'recipes':[], 'index':{}, 'lookup':{}})
    operands = tuple(bank.entries.values())
    old, size = pairs['size'], len(operands)
    encoded = pairs.setdefault('encoded', {})
    if encoding is not None:
        for operand in operands:
            if not request.available():
                return
            key = request.computation.structural_key(operand.structure)
            if key not in encoded:
                encoded[key] = encoding(operand.values)
    sources = [operand.values if encoding is None else encoded[request.computation.structural_key(operand.structure)]
               for operand in operands]
    # Batch only mathematical pair evaluation; recipes retain every structural pair.
    # Shared row values are scoped indexing evidence, never structural equivalence.
    values_by_signature = pairs.setdefault('values', {})
    width = max(1, min(request.work_limit, 65536 // max(1, sources[0].nbytes))) if operands else 1
    coordinates = []
    def register():
        left = np.stack([sources[i] for i, _ in coordinates])
        right = np.stack([sources[j] for _, j in coordinates])
        for (i, j), values in zip(coordinates, operation(left, right)):
            if (i, j) in pairs['index']:
                continue
            key = signature(values)
            if key not in values_by_signature:
                values_by_signature[key] = values.copy()
            values = values_by_signature[key]
            pairs['index'][i, j] = len(pairs['recipes'])
            recipe = (operands[i], operands[j], values)
            pairs['recipes'].append(recipe)
            pairs['lookup'].setdefault(fingerprint(values), []).append(recipe)
    for i in range(size):
        for j in range(size):
            if max(i, j) < old or (i, j) in pairs['index']:
                continue
            if not request.available():
                return
            coordinates.append((i, j))
            if len(coordinates) >= width:
                register()
                yield Discovery(work=len(coordinates))
                coordinates.clear()
    if coordinates and request.available():
        register()
        yield Discovery(work=len(coordinates))
    pairs['size'] = max(pairs['size'], size)
    target = getattr(request.requirement,'target',None)
    if target is None and request.pullback is not None:
        target = getattr(request.pullback.requirement,'target',None)
    context = None if request.hypothesis is None else request.hypothesis.context
    def term(recipe):
        left, right, _ = recipe
        return Application(name, (left.structure, right.structure), kind)
    if target is not None:
        target = target if encoding is None else encoding(target)
        index = pairs['lookup']
        queries = {}
        for left in pairs['recipes']:
            if not request.available():
                return
            identity = signature(left[2])
            if identity not in queries:
                queries[identity] = fingerprint(inverse(target, left[2]))
            matches = index.get(queries[identity], ())
            for right in matches:
                yield Discovery(hypotheses=(Hypothesis(Application(name,(term(left),term(right)),kind),context),))
            if not matches:
                yield Discovery()
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    affine_definition = next((definition for definition in request.definitions
        if definition.name == 'affine' and definition.output == kind
        and tuple((arg.type, arg.role) for arg in definition.inputs)
        == ((kind, 'operand'), (kind, 'parameter'), (kind, 'parameter'))), None)
    if affine and affine_definition is not None and callable(getattr(local, 'fit_affine', None)):
        for recipe in pairs['recipes']:
            if not request.available():
                return
            # Structural choice and analytical fitting resolve one ordinary hypothesis.
            yield Discovery(hypotheses=(Hypothesis(Application('affine',
                (term(recipe),Slot(3,kind,'parameter'),Slot(8,kind,'parameter')),kind),context),))
