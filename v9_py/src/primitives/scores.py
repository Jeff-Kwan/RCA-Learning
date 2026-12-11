"""Ten-class score computations and grouped image corrections."""

from dataclasses import dataclass
from functools import cached_property, lru_cache, partial
from itertools import chain, cycle

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Application, Discovery, Hypothesis, Input, ObservationScope, Pullback, Slot, Value
from .image import (IMAGE, PIXEL, PIXEL_READ, RECT_SUM, RECTANGLE, SIDE, directed_coordinates,
                    directed_rectangles, pixel_values, rectangle_values, select_rows)

CLASSES = 10
BINS = 8
MIN_SUPPORT = 8
PILOT_ROWS = 512
SHORTLIST = 3
MAX_SCORE = float(np.finfo(np.float32).max)
SCORES = "scores10.logits"
CORRECTION = "scores10.correction"
EDGES = "pixel.bin_edges"
KEY = "pixel.bin_key"
TABLE = "scores10.table"
CONSTANT = "scores10.constant"
BIN = "pixel.bin"
RECT_BIN = "image28.rectangle_bin"
LOOKUP = "scores10.lookup"
ADD = "scores10.add"


def _finite(value):
    return type(value) in (int, float) and -MAX_SCORE <= value <= MAX_SCORE


def _vector(value):
    return isinstance(value, tuple) and len(value) == CLASSES and all(map(_finite, value))


def score_rows(values):
    if (not isinstance(values, np.ndarray) or values.shape[1:] != (CLASSES,)
            or values.dtype.kind != "f" or not np.isfinite(values).all()):
        raise ValueError("Expected finite ten-class score rows")
    return len(values)


def _broadcast(value, size):
    return np.broadcast_to(np.asarray(value, dtype=np.float32), (size, CLASSES))


def _edges(value):
    return (isinstance(value, tuple) and len(value) < BINS and all(map(_finite, value))
            and all(left < right for left, right in zip(value, value[1:])))


def _keys(values):
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind != "i":
        raise ValueError("Expected an integer key per row")
    return len(values)


def bin_codes(values, edges):
    return np.searchsorted(edges, values, side="right").astype(np.int8)


def fit_bins(values, bins=BINS):
    low, high = values.min(), values.max()
    if low == high or bins == 1:
        return (), np.zeros(len(values), dtype=np.int8)
    edges = np.quantile(values, np.arange(1, bins) / bins)
    if np.any(edges <= low):
        edges[edges <= low] = (float(low) + float(values[values > low].min())) / 2
    edges = tuple(map(float, np.unique(edges)))
    return edges, bin_codes(values, edges)


def _supported(keys):
    return np.count_nonzero(np.bincount(keys) >= MIN_SUPPORT) >= 2


def _values(argument, size):
    return _broadcast(argument.value, size) if isinstance(argument, Value) else argument.values


def _constant(invocation):
    return _broadcast(invocation.argument(0).value, invocation.size)


def _bin(invocation):
    pixels, edges = invocation.argument(0), invocation.argument(1)
    values = np.full(invocation.size, pixels.value) if isinstance(pixels, Value) else pixels.values
    return bin_codes(values, edges.value)


def _lookup(invocation):
    key, table, fallback = (invocation.argument(i) for i in range(3))
    keys = np.full(invocation.size, key.value) if isinstance(key, Value) else key.values
    rows = np.asarray((*table.value, fallback.value), dtype=np.float32)
    return _lookup_rows(rows, keys)


def _lookup_rows(rows, keys):
    fallback = len(rows) - 1
    return rows[np.where((keys >= 0) & (keys < fallback), keys, fallback)]


def _add(invocation):
    return np.add(*(_values(invocation.argument(i), invocation.size) for i in range(2)))


@dataclass(frozen=True)
class _SumRequirement:
    parent: object
    operand: int
    known: object
    output_type: str

    @property
    def scope(self):
        return self.parent.scope

    @property
    def row_local(self):
        return getattr(self.parent, "row_local", False)

    @cached_property
    def sibling(self):
        argument = self.known[1 - self.operand]
        return np.asarray(argument.value, dtype=np.float32) if isinstance(argument, Value) else argument.values

    def _sum(self, values):
        arguments = (values, self.sibling) if self.operand == 0 else (self.sibling, values)
        return np.add(*arguments)

    def loss(self, values):
        return self.parent.loss(self._sum(values))

    @property
    def correction_fitter(self):
        fit = getattr(self.parent, "correction_fitter", None)
        if callable(fit):
            return lambda offsets: fit(self._sum(offsets))

    def rank(self, loss, description_cost, execution_cost):
        return self.parent.rank(loss, description_cost, execution_cost)


@dataclass(frozen=True)
class _KeyRequirement:
    parent: object
    rows: np.ndarray
    output_type = KEY

    @property
    def scope(self):
        return self.parent.scope

    def loss(self, keys):
        return self.parent.loss(_lookup_rows(self.rows, keys))

    def rank(self, loss, description_cost, execution_cost):
        return self.parent.rank(loss, description_cost, execution_cost)


def _add_pullback(requirement, operand, known):
    return Pullback(_SumRequirement(requirement, operand, known, (SCORES, CORRECTION)[operand]), "loss")


def _lookup_pullback(requirement, operand, known):
    if operand == 0:
        rows = np.asarray((*known[1].value, known[2].value), dtype=np.float32)
        return Pullback(_KeyRequirement(requirement, rows), "loss")


def _can_propose_correction(input_type, root, path, *, local_extensions=False):
    return (input_type == IMAGE and callable(getattr(root, "correction_fitter", None))
            and (not path or local_extensions))


def _can_propose_key(input_type, root, path):
    if input_type != IMAGE:
        return False
    if not path:
        return isinstance(root, _KeyRequirement)
    if path[-1][0].pullback is _lookup_pullback:
        return path[-1][1] == 0


def _feature_batch(request, name, identity, features):
    key = name, request.hypothesis.context.path
    cursor = request.index(key, features)
    remaining = request.index((key, identity), lambda: [SIDE * SIDE])
    for _ in range(min(request.work_limit, remaining[0])):
        if not request.available():
            return
        remaining[0] -= 1
        yield next(cursor)


def _feature_groups(request, bins):
    groups = request.index(("scores10.feature_groups", bins), dict) if request.size <= PILOT_ROWS else {}

    def group(feature):
        identity = feature.type, feature.value
        if identity not in groups:
            read = rectangle_values if feature.type == RECTANGLE else pixel_values
            edges, keys = fit_bins(read(request.observations.inputs, feature.value), bins)
            groups[identity] = edges, keys, _supported(keys)
        return groups[identity]

    return group


def _screen_features(request, features, bins, rank):
    group = _feature_groups(request, bins)
    ranked = []
    work = 0
    for feature in features:
        work += 1
        if not request.available():
            break
        edges, keys, supported = group(feature)
        if supported:
            ranked.append((rank(edges, keys), feature, edges))
    ranked.sort(key=lambda item: item[0])
    return ranked[:SHORTLIST], work


def _feature_key(feature, edges):
    if feature.type == RECTANGLE:
        node = Application(RECT_SUM, (Input(IMAGE), feature), RECT_SUM)
        return Application(RECT_BIN, (node, edges), KEY)
    node = Application(PIXEL_READ, (Input(IMAGE), feature), PIXEL)
    return Application(BIN, (node, edges), KEY)


def _key_loss(requirement, size):
    if getattr(requirement.parent, "row_local", False):
        losses = tuple(requirement.parent.loss(np.broadcast_to(row, (size, CLASSES)))
                       for row in requirement.rows[:-1])
        if all(np.shape(loss) == (size,) for loss in losses):
            by_key = np.column_stack(losses)
            rows = np.arange(size)
            return lambda keys: by_key[rows, keys]
    return requirement.loss


def _propose_key(request):
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    context = request.hypothesis.context
    if not isinstance(local, _KeyRequirement) or context is None or not request.available():
        return
    features = _feature_batch(request, "scores10.key_cursor", context.revision, _image_features)
    first = next(features, None)
    if first is None:
        return
    loss = _key_loss(local, request.size)
    ranked, work = _screen_features(request, chain((first,), features), len(local.rows) - 1,
                                    lambda _, keys: local.rank(loss(keys), 0., 0.))
    return Discovery(hypotheses=tuple(Hypothesis(_feature_key(feature, Value(EDGES, edges)), context)
                                      for _, feature, edges in ranked), work=work)


@lru_cache(maxsize=8)
def pilot_sample(scope, size):
    """Return aligned positions and row identities for the shared fitting pilot."""
    if size <= PILOT_ROWS:
        return (), scope
    positions = tuple(map(int, np.random.default_rng(59).permutation(size)[:PILOT_ROWS]))
    rows = positions if scope.rows is None else tuple(scope.rows[i] for i in positions)
    return positions, ObservationScope(scope.partition, rows)


def _image_features(with_rectangles=False):
    pixels = cycle(directed_coordinates())
    if not with_rectangles:
        yield from pixels
        return
    for pixel, rectangle in zip(pixels, directed_rectangles()):
        yield pixel
        yield rectangle


def _propose(request, *, with_rectangles=False):
    """Screen a bounded feature batch against the incumbent on fitting rows."""
    context = request.hypothesis.context
    incumbent = request.hypothesis.structure
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    if (not callable(getattr(local, "correction_fitter", None))
            or context is None or request.computation.unresolved(incumbent) or not request.available()):
        return
    identity = context.revision if context.path else request.computation.structural_key(incumbent)
    features = _feature_batch(request, "scores10.pixel_cursor", identity,
                              partial(_image_features, with_rectangles))
    first = next(features, None)
    if first is None:
        return
    offsets = request.evaluate(incumbent).values
    fit = local.correction_fitter(offsets)

    def rank(edges, keys):
        rows = fit(keys, len(edges) + 1, MIN_SUPPORT).astype(np.float32)
        return local.rank(local.loss(offsets + rows[keys]), 0., 0.)

    ranked, work = _screen_features(request, chain((first,), features), BINS, rank)
    hypotheses = []
    for _, feature, _ in ranked:
        key = _feature_key(feature, Slot(0, EDGES, "parameter"))
        correction = Application(LOOKUP, (key, Slot(1, TABLE, "parameter"),
                                          Value(SCORES, (0.,) * CLASSES)), CORRECTION)
        update = Application(ADD, (incumbent, correction), SCORES)
        hypotheses.append(Hypothesis(update, context))
    return Discovery(hypotheses=tuple(hypotheses), work=work)


def _complete(request):
    local = request.pullback.requirement if request.pullback is not None else request.requirement
    fit = getattr(local, "correction_fitter", None)
    if not callable(fit) or not request.available():
        return
    term = request.hypothesis.structure
    incumbent, correction = term.arguments
    if not isinstance(correction, Application) or correction.definition != LOOKUP:
        return
    key, table, _ = correction.arguments
    if (not isinstance(table, Slot) or request.computation.unresolved(incumbent)
            or not isinstance(key, Application) or key.definition not in (BIN, RECT_BIN)):
        return
    computation, observations = request.computation, request.observations
    pixel, edges = key.arguments
    if computation.unresolved(pixel):
        return
    values = computation.evaluate(pixel, observations).values
    bindings = {}
    if isinstance(edges, Slot):
        boundaries, keys = fit_bins(values)
        if not _supported(keys):
            return
        bindings[edges.index] = Value(EDGES, boundaries)
    else:
        boundaries = edges.value
        keys = bin_codes(values, boundaries)
    if not request.available():
        return
    offsets = request.evaluate(incumbent).values
    if not request.available():
        return
    rows = fit(offsets)(keys, len(boundaries) + 1, MIN_SUPPORT)
    bindings[table.index] = Value(TABLE, tuple(map(tuple, rows.tolist())))
    bound = computation.bind(term, bindings)
    if request.available():
        yield Discovery(hypotheses=(Hypothesis(bound, request.hypothesis.context),))


_TYPES = (
    *(TypeDefinition(kind, _vector, tuple, score_rows, select_rows, _broadcast,
                     concatenate=np.concatenate) for kind in (SCORES, CORRECTION)),
    TypeDefinition(EDGES, _edges, tuple, len),
    TypeDefinition(KEY, lambda value: type(value) is int and -128 <= value < 128, int, _keys,
                   select_rows, lambda value, size: np.full(size, value, dtype=np.int8),
                   concatenate=np.concatenate),
    TypeDefinition(TABLE, lambda value: isinstance(value, tuple) and 0 < len(value) <= BINS
                   and all(map(_vector, value)), tuple, len),
)


def image_scores(*, local_extensions=False, with_rectangles=False, key_docking=True):
    definitions = (
        Definition(CONSTANT, (Argument(SCORES, "parameter"),), SCORES, execute=_constant, row_local=True),
        Definition(BIN, (Argument(PIXEL), Argument(EDGES, "parameter")), KEY, execute=_bin, row_local=True,
                   propose_batch=_propose_key if key_docking else None,
                   can_propose_batch=_can_propose_key if key_docking else None, proposal_uses_pilot=key_docking,
                   reads_evidence=False),
        Definition(LOOKUP, (Argument(KEY), Argument(TABLE, "parameter"), Argument(SCORES, "parameter")),
                   CORRECTION, execute=_lookup, row_local=True, pullback=_lookup_pullback),
        Definition(ADD, (Argument(SCORES), Argument(CORRECTION)), SCORES, execute=_add, row_local=True,
                   pullback=_add_pullback, propose_batch=partial(_propose, with_rectangles=with_rectangles),
                   can_propose_batch=partial(_can_propose_correction, local_extensions=local_extensions),
                   proposal_uses_pilot=True, complete=_complete, reads_evidence=False),
    )
    if with_rectangles:
        definitions += (Definition(RECT_BIN, (Argument(RECT_SUM), Argument(EDGES, "parameter")),
                                   KEY, execute=_bin, row_local=True),)
    return PrimitivePlugin("scores10", types=_TYPES, definitions=definitions)


scores = image_scores()
