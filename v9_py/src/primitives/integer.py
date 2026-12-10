"""Signed int32 scalars and their arithmetic, comparison and selection operations."""

from collections import deque
from functools import partial
from itertools import chain, product

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Application, Behavior, Discovery, Hypothesis, Pullback, Value
from .matching import (InverseRequirement, additive_on_evidence, inverse_matches,
                       conditional, branch_pullback, raw_index, signature, pair_matches)
from .boolean import BOOLEAN, BooleanLossRequirement, _packed, boolean

INTEGER = "int32"


def valid_integer(value):
    return (isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            and -(2**31) <= int(value) < 2**31)


def row_count(values):
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype != np.int32:
        raise ValueError("Expected a one-dimensional int32 array")
    return len(values)


def _broadcast(value, size):
    return np.full(size, value, dtype=np.int32)


integer_type = TypeDefinition(
    INTEGER, valid_integer, int, row_count,
    select_rows=lambda values, rows: values[np.asarray(rows, dtype=int)],
    broadcast=_broadcast, behavior_equal=np.array_equal, concatenate=np.concatenate,
    behavior_key=lambda values: (len(values), values.tobytes()),
)


def _argument(invocation, index):
    argument = invocation.argument(index)
    return _broadcast(argument.value, invocation.size) if isinstance(argument, Value) else argument.values


def _binary(operation, invocation):
    return operation(_argument(invocation, 0), _argument(invocation, 1))


def _select(invocation):
    return conditional(invocation, np.int32)


def _select_pullback(requirement, operand, known):
    if operand != 0:
        return branch_pullback(requirement, operand, known)
    if not getattr(requirement, "row_local", False):
        branches = known[1].values, known[2].values
        replay = lambda gate, branches: np.where(gate, *branches)
        return Pullback(InverseRequirement(requirement, branches, replay, BOOLEAN, 0), "loss")
    return Pullback(BooleanLossRequirement(requirement.scope,
        requirement.loss(known[2].values), requirement.loss(known[1].values)), "loss")


def _probes(operation, target, known):
    if operation == "add":
        return (np.subtract(target, known, dtype=np.int32),)
    if operation == "sub":
        return (np.subtract(known, target, dtype=np.int32),)
    return (np.subtract(known, target, dtype=np.int32), np.add(known, target, dtype=np.int32))


def _absolute(left, right):
    return np.abs(np.subtract(left, right, dtype=np.int32))


def _inverse_pullback(operation, inverse, requirement, operand, known):
    other = known[1 - operand].values
    target = getattr(requirement, "target", None)
    probes = () if target is None else inverse(target, other)
    return Pullback(InverseRequirement(requirement, other, operation, INTEGER, operand,
                                      probes[0] if len(probes) == 1 else None), "loss")


def _literals(request):
    for value in (-1, 0, 1):
        if not request.available():
            return
        yield Discovery(hypotheses=(Hypothesis(Value(INTEGER, value)),))


def minimum_matches(request):
    bank = yield from raw_index(request, INTEGER, signature)
    target = getattr(request.requirement, "target", None)
    context = None if request.hypothesis is None else request.hypothesis.context
    ranked = []
    for left in tuple(bank.entries.values()):
        for right in tuple(bank.entries.values()):
            if not request.available():
                return
            exact = (target is not None and np.all(left.values >= target) and np.all(right.values >= target)
                     and np.all((left.values == target) | (right.values == target)))
            term = Application("int.minimum", (left.structure,right.structure), INTEGER)
            if exact:
                yield Discovery(hypotheses=(Hypothesis(term,context),))
            else:
                ranked.append((float(np.sum(request.requirement.loss(np.minimum(left.values,right.values)))),term))
                yield Discovery()
    for _, term in sorted(ranked,key=lambda item:item[0]):
        yield Discovery(hypotheses=(Hypothesis(term,context),))


def prepare_scalar_pairs(request, terms, columns):
    """Evaluate declared elementary operations on pairs of atomic reads."""
    declared = {definition.name: definition for definition in request.definitions}
    width = len(terms)
    batch = max(1, min(request.work_limit**2, 65536 // max(1, columns.shape[0] * columns.itemsize)))
    for name, operation in (("int.lt", np.less), ("int.add", np.add), ("int.minimum", np.minimum)):
        definition = declared.get(name)
        if definition is None or not any(definition is primitive for primitive in integer.definitions):
            continue
        for start in range(0, width**2, batch):
            if not request.available():
                return
            left, right = np.divmod(np.arange(start, min(start + batch, width**2)), width)
            values = operation(columns.T[left], columns.T[right])
            yield Discovery(work=len(left), evidence=tuple(
                Behavior(Application(name, (terms[i], terms[j]), definition.output), request.requirement.scope, value)
                for i, j, value in zip(left, right, values, strict=True)))


def select_matches(request):
    """Match each branch on the fitting rows where a known gate selects it."""
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    target = getattr(local, "target", None)
    if target is None or not getattr(local, "row_local", False):
        return
    branches = yield from raw_index(request, INTEGER, signature)
    gates = yield from raw_index(request, BOOLEAN, _packed)
    operands = tuple(item for item in branches.entries.values()
                     if request.computation.row_local(item.structure))
    context = None if request.hypothesis is None else request.hypothesis.context
    width = max(1, min(request.work_limit, 65536 // max(1, target.nbytes)))
    for gate in tuple(gates.entries.values()):
        yes, no = [], []
        for start in range(0, len(operands), width):
            if not request.available():
                return
            batch = operands[start:start + width]
            equal = np.stack([branch.values for branch in batch]) == target
            yes.extend(branch for branch, match in zip(batch, (equal | ~gate.values).all(axis=1)) if match)
            no.extend(branch for branch, match in zip(batch, (equal | gate.values).all(axis=1)) if match)
            yield Discovery(work=len(batch))
        for left in yes:
            for right in no:
                if not request.available():
                    return
                yield Discovery(hypotheses=(Hypothesis(Application("int.select",
                    (gate.structure, left.structure, right.structure), INTEGER), context),))


def select_on_evidence(request):
    """Extend each gate's route matches when either gates or branches arrive."""
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    target = getattr(local, "target", None)
    if target is None or not getattr(local, "row_local", False):
        return
    context = request.hypothesis.context
    site = context.path
    branches, gates, cursors, pending = request.index(("select-delta", site, signature(target)),
                                                     lambda: ({}, {}, [0, 0], deque()))

    def next_hypothesis():
        while pending:
            choices = pending.popleft()
            args = next(choices, None)
            if args is not None:
                pending.append(choices)
                return Hypothesis(Application("int.select", args, INTEGER), context)
        return None

    # Bits outside the selected observation rows do not constrain a branch.
    full = int.from_bytes(np.packbits(np.ones(len(target), dtype=bool)).tobytes(), "big")
    # Registration is a packed array kernel. Bound its scratch and amortize
    # service overhead in the same way as the pair-join tiles.
    width = max(1, min(request.work_limit**2, 65536 // max(1, target.nbytes)))
    gate_width = min(request.work_limit**2, 256)
    while request.available():
        new_branches = request.bank_operands(INTEGER, cursors[0], cursors[0] + width)
        new_gates = request.bank_operands(BOOLEAN, cursors[1], cursors[1] + width)
        if not new_branches and not new_gates:
            hypothesis = next_hypothesis()
            if hypothesis is None:
                return
            yield Discovery(hypotheses=(hypothesis,))
            continue
        new_groups = {}
        eligible = [item for item in new_branches if request.computation.row_local(item.structure)]
        if eligible:
            codes = np.packbits(np.stack([item.values for item in eligible]) == target, axis=1)
            for item, code in zip(eligible, codes, strict=True):
                equal = int.from_bytes(code.tobytes(), "big")
                new_groups.setdefault(equal, []).append(item.structure)
            for equal, terms in new_groups.items():
                branches.setdefault(equal, []).extend(terms)
        added = {}
        if new_gates:
            codes = np.packbits(np.stack([gate.values for gate in new_gates]), axis=1)
            for gate, code in zip(new_gates, codes, strict=True):
                mask = int.from_bytes(code.tobytes(), "big")
                added.setdefault(mask, []).append(gate.structure)
        cursors[0] += len(new_branches)
        cursors[1] += len(new_gates)
        masks = tuple(dict.fromkeys(chain(gates, added))) if new_groups else tuple(added)
        for start in range(0, max(1, len(masks)), gate_width):
            if not request.available():
                return
            work = len(new_branches) + len(new_gates) if start == 0 else 0
            hits = []
            for mask in masks[start:start + gate_width]:
                if not request.available():
                    break
                structures, yes, no = gates.get(mask, ([], [], []))
                new_structures = added.get(mask, [])
                old_yes, old_no = len(yes), len(no)
                complement = full ^ mask
                groups = new_groups if structures else branches
                for equal, terms in groups.items():
                    if equal & mask == mask:
                        yes.extend(terms)
                    if equal & complement == complement:
                        no.extend(terms)
                work += len(groups)
                old_structures = tuple(structures)
                hits.append((old_structures, yes[old_yes:], no))
                hits.append((old_structures, yes[:old_yes], no[old_no:]))
                hits.append((new_structures, yes, no))
                structures.extend(new_structures)
                gates[mask] = structures, yes, no
            for guards, left, right in hits:
                if guards and left and right:
                    pending.append(product(guards, left, right))
            # Publish the first ready match with this tile's measured work.
            hypothesis = next_hypothesis()
            yield Discovery(hypotheses=() if hypothesis is None else (hypothesis,), work=max(1, work))


integer = PrimitivePlugin(
    "integer", types=(integer_type, *boolean.types),
    definitions=(
        Definition("int.add", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.add), row_local=True, prepare=_literals,
                   propose=partial(inverse_matches, name="int.add", kind=INTEGER, operation=np.add,
                                   inverse=partial(_probes, "add")),
                   on_evidence=partial(additive_on_evidence, name="int.add", kind=INTEGER,
                                       operation=np.add, inverse=partial(_probes, "add")),
                   join=lambda request: pair_matches(request,"int.add",INTEGER,np.add,
                                                      lambda t,a:np.subtract(t,a,dtype=np.int32)),
                   pullback=partial(_inverse_pullback, np.add, partial(_probes, "add"))),
        Definition("int.sub", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.subtract), row_local=True,
                   propose=partial(inverse_matches, name="int.sub", kind=INTEGER, operation=np.subtract,
                                   inverse=partial(_probes, "sub")),
                   on_evidence=partial(additive_on_evidence, name="int.sub", kind=INTEGER,
                                       operation=np.subtract, inverse=partial(_probes, "sub"), paired=True),
                   pullback=lambda req, operand, known: _inverse_pullback(np.subtract,
                       partial(_probes, "sub") if operand == 1 else lambda t, a: (np.add(t, a, dtype=np.int32),),
                       req, operand, known)),
        Definition("int.absdiff", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, _absolute), row_local=True,
                   propose=partial(inverse_matches, name="int.absdiff", kind=INTEGER, operation=_absolute,
                                   inverse=partial(_probes, "abs"))),
        Definition("int.minimum", (Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=partial(_binary, np.minimum), row_local=True, propose=minimum_matches),
        Definition("int.lt", (Argument(INTEGER), Argument(INTEGER)), BOOLEAN,
                   execute=partial(_binary, np.less), row_local=True),
        Definition("int.select", (Argument(BOOLEAN), Argument(INTEGER), Argument(INTEGER)), INTEGER,
                   execute=_select, row_local=True, pullback=_select_pullback, propose=select_matches,
                   on_evidence=select_on_evidence),
    ),
)
