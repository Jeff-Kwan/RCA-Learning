"""Replayable typed construction from ranked Cartesian recipes."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
from math import isqrt, ldexp, prod

from .abstraction import binding_axes, literal_slots
from .proposal import Move, move_operands
from .representation import (COMMUTATIVE, DOMAINS, KEY_SOURCE_KINDS, NUMERIC_KINDS, PRIMITIVE_SIGNATURES,
                             TYPES, Expr, node_compatible, term)


def cartesian_at(rank, limits):
    """Unrank a product in increasing maximum-coordinate shells.

    Each shell fixes its first maximal coordinate. None marks an unbounded axis.
    """
    limits = tuple(limits)
    if rank < 0 or any(size == 0 for size in limits):
        return None
    if not limits:
        return () if rank == 0 else None
    if len(limits) == 1:
        return (rank,) if limits[0] is None or rank < limits[0] else None
    if None not in limits and rank >= prod(limits):
        return None
    if len(limits) == 2 and limits[0] == limits[1]:
        edge = isqrt(rank)
        offset = rank - edge**2
        return (edge, offset) if offset <= edge else (offset - edge - 1, edge)

    def size(edge):
        return prod(edge if limit is None else min(edge, limit) for limit in limits)

    lo, hi = 0, rank + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if size(mid) <= rank:
            lo = mid
        else:
            hi = mid
    edge = lo
    rank -= size(edge)
    for axis, limit in enumerate(limits):
        if limit is not None and edge >= limit:
            continue
        widths = tuple(
            min(edge + (i > axis), n) if n is not None else edge + (i > axis)
            for i, n in enumerate(limits) if i != axis
        )
        count = prod(widths)
        if rank >= count:
            rank -= count
            continue
        indices = []
        for width in reversed(widths):
            rank, coordinate = divmod(rank, width)
            indices.append(coordinate)
        indices.reverse()
        indices.insert(axis, edge)
        return tuple(indices)
    raise AssertionError("Missing Cartesian shell coordinate")


@dataclass(frozen=True, slots=True)
class Recipe:
    """Build one typed operand expression from its structural arguments."""

    op: str
    kind: str
    roles: tuple

    def build(self, values) -> Expr | None:
        try:
            node = term(self.op, *values)
        except (ValueError, TypeError):
            return None
        return node if node.kind == self.kind else None


def _operators():
    outputs = {}
    for op, (kind, roles) in PRIMITIVE_SIGNATURES.items():
        if op in {"at", "input", "const", "flag", "rect", "scores", "lookup"}:
            continue
        if op == "key":
            # Variable-size lookup rows and quantile edges have contextual
            # fitters. Keys with one literal edge also enter composition.
            roles = ("key_source", "one_edge")
        if kind in {"branch", "combination"}:
            variants = (("int", "real", "bool", "seq", "key", "scores") if op == "choose"
                        else ("int", "real", "scores"))
            for output in variants:
                arguments = ("bool", output, output) if op == "choose" else (output, output)
                outputs.setdefault(output, []).append(Recipe(op, output, arguments))
            continue
        if op == "mul":
            for output, arguments in (("int", ("int", "int")), ("real", ("real", "numeric")),
                                      ("real", ("int", "real"))):
                outputs.setdefault(output, []).append(Recipe(op, output, arguments))
            continue
        outputs.setdefault(kind, []).append(Recipe(op, kind, roles))
    return {kind: tuple(ops) for kind, ops in outputs.items()}


GRAMMAR = _operators()
TYPE_DOMAINS = {
    "numeric": NUMERIC_KINDS, "key_source": KEY_SOURCE_KINDS,
    "raw": ("int",), "raw_bool": ("bool",), "rect": ("int",),
    "derived_int": ("int",), "derived_bool": ("bool",), "derived_real": ("real",),
    "paired_int": ("int",), "paired_bool": ("bool",),
}
EXPR_KINDS = frozenset(TYPES | TYPE_DOMAINS.keys())
SURFACE = {
    kind: tuple(
        Recipe(recipe.op, kind, ("raw" if recipe.roles[0] == "int" else "raw_bool",) * 2)
        for recipe in GRAMMAR[kind]
        if recipe.roles in (("int", "int"), ("bool", "bool"))
    )
    for kind in ("int", "bool")
}


def _signed(rank):
    return -(rank + 1) // 2 if rank % 2 else rank // 2


def _dyadic(rank):
    magnitude, exponent = cartesian_at(rank, (None, 2098))
    try:
        return ldexp(float(_signed(magnitude)), _signed(exponent))
    except OverflowError:
        return None


@dataclass(frozen=True, slots=True)
class Form:
    """Bind ranked arguments into the slots of a Move awaiting local fitting.

    A nested recipe supplies the entire source expression. Routed forms bind
    the gate first, followed by the sources in branch order.
    Gate discovery also uses forms while reading their expressions directly.
    """

    method: str
    roles: tuple
    bins: int = 8
    constructor: Recipe | None = None

    def move(self, values) -> Move | None:
        if self.constructor is not None:
            node = self.constructor.build(values)
            return Move(self.method, node, bins=self.bins) if node is not None else None
        if not all(isinstance(value, Expr) for value in values):
            return None
        guard = None
        if self.method in ("affine_branches", "conditional"):
            guard, *sources = values
            values = tuple(sources)
        source = values[0] if len(values) == 1 else values or None
        return Move(self.method, source, bins=self.bins, guard=guard)


@lru_cache(maxsize=64)
def _forms(task, kind, role, conditional, image):
    base = ("raw", "paired_int", "derived_int") + (("rect",) if image else ())
    if role == "fallback":
        return (Form("substitute", (kind,)),)
    if role == "key":
        return (Form("key", ("raw",)), Form("key", ("derived_int",)), Form("substitute", ("key",)))
    if kind == "bool":
        return (Form("predicate", ("raw",)), Form("substitute", ("paired_bool",)),
                Form("substitute", ("bool",)))
    if kind == "real" and task == "mse":
        forms = tuple(Form(method, (domain,)) for domain in (*base, "derived_real")
                      for method in ("affine_extend", "affine"))
        forms += (Form("affine_product", ("raw", "raw")), Form("affine_joint", ("numeric", "numeric")))
        if conditional:
            forms += (Form("affine_branches", ("paired_bool", "raw", "raw")),
                      Form("affine_branches", ("bool", "numeric", "numeric")))
        return forms + (Form("substitute", ("real",)),)
    if kind in {"real", "scores"}:
        forms = tuple(Form("extend", (domain,), bins) for domain in base for bins in (8, 16))
        forms += (Form("table", ("raw",), 8), Form("extend", ("raw", "raw"), 4),
                  Form("extend", ("numeric", "numeric"), 4))
        if conditional:
            forms += (Form("split", ("key_source",)), Form("conditional", ("bool", "numeric"), 4),
                      Form("conditional", ("bool", "numeric", "numeric"), 4))
        return forms + (Form("substitute", (kind,)),)
    return (Form("substitute", (kind,)),)


@lru_cache(maxsize=128)
def _variants(forms, kind):
    direct = [(form, slot) for form in forms for slot, role in enumerate(form.roles)
              if kind in TYPE_DOMAINS.get(role, (role,))]
    operations = {"affine": NUMERIC_KINDS, "extend": NUMERIC_KINDS, "substitute": ()}
    first = {}
    for form in forms:
        if form.method in operations and len(form.roles) == 1:
            first.setdefault(form.method, form)
    composed = []
    for method, form in first.items():
        outputs = operations[method] or TYPE_DOMAINS.get(form.roles[0], form.roles)
        for output in outputs:
            for recipe in GRAMMAR.get(output, ()):
                nested = Form(method, recipe.roles, form.bins, recipe)
                composed.extend(
                    (nested, slot) for slot, role in enumerate(recipe.roles)
                    if kind in TYPE_DOMAINS.get(role, (role,))
                )
    # Bind directly first, then start visiting composed forms before finishing
    # a complete cycle of the direct variants.
    return tuple(pair for row in zip_longest(direct, composed) for pair in row if pair is not None)


class Frontier:
    """Ordinary construction with bounded services and replayable positions.

    The fixed grammar stays indexable without storing its enumerated trees.
    Named operands are append-only identities. Their service uses a second
    diagonal through the same root forms, with each new symbol starting at
    its first binding while older symbols retain their positions.
    """

    def __init__(self, shape, columns=None):
        self.shape = tuple(map(int, shape))
        self.width = prod(self.shape)
        self.columns = range(self.width) if columns is None else tuple(map(int, columns))
        if len(self.columns) != self.width:
            raise ValueError("Column order must cover the full input")
        self.symbols = []
        self._symbol_ids = set()
        self._by_kind = {}
        self._origins = OrderedDict()
        self.cursors = {}
        self.extra_cursors = {}
        self.stats = Counter()
        self.recipes = Counter()
        self._memo = OrderedDict()

    def remember(self, node):
        identity = "operand", node
        if isinstance(node, Expr) and identity not in self._symbol_ids and node_compatible(node, self.shape):
            return self._register(identity, node)
        return False

    def add_template(self, template):
        if len(self.shape) != 2 and any(node.op == "rect" for node, _, _ in
                                        literal_slots(template.prototype, template.holes)):
            return False
        return self._register(("template", template.identity), template)

    def _register(self, identity, symbol):
        if identity in self._symbol_ids:
            return False
        self._symbol_ids.add(identity)
        self.symbols.append(symbol)
        if isinstance(symbol, Expr):
            self._by_kind.setdefault(symbol.kind, []).append(symbol)
        self.stats["registered_symbols"] += 1
        return True

    def _literal_count(self, role):
        if role in ("raw", "raw_bool"):
            return self.width
        if role == "position":
            return min(self.width, len(DOMAINS[role]))
        if role in DOMAINS:
            return len(DOMAINS[role])
        if role == "bit":
            return 2
        if role == "nonnegative":
            return self.width + 1
        if role == "rect":
            if len(self.shape) != 2:
                return 0
            h, w = self.shape
            return h * (h + 1) * w * (w + 1) // 4
        return None

    def _value(self, role, rank):
        count = self._literal_count(role)
        if count is not None and rank >= count:
            return None
        if role == "raw":
            return term("at", self.columns[rank])
        if role == "raw_bool":
            return term("threshold", term("at", self.columns[rank]), 0.)
        if role == "rect":
            h, w = self.shape
            a, b = cartesian_at(rank, (h * (h + 1) // 2, w * (w + 1) // 2))
            top, bottom = _interval(a)
            left, right = _interval(b)
            return term("rect", top, left, bottom, right)
        if role in ("paired_int", "paired_bool"):
            return self._constructed(role.removeprefix("paired_"), rank, surface=True)
        if role.startswith("derived_"):
            return self._constructed(role.removeprefix("derived_"), rank)
        if role in ("numeric", "key_source"):
            kinds = TYPE_DOMAINS[role]
            rank, slot = divmod(rank, len(kinds))
            return self.expression(kinds[slot], rank)
        if role in EXPR_KINDS:
            return self.expression(role, rank)
        if role in DOMAINS:
            return DOMAINS[role][rank]
        if role in ("bit", "nonnegative"):
            return rank
        if role == "positive":
            return rank + 1 if rank < 2**31 - 1 else None
        if role in ("finite", "one_edge"):
            value = _dyadic(rank)
            return (value,) if role == "one_edge" and value is not None else value
        raise ValueError(f"Unknown construction argument domain {role}")

    def _atom(self, kind, rank):
        if kind == "int":
            if rank < len(DOMAINS["literal"]):
                return term("const", DOMAINS["literal"][rank])
            return self._value("rect", rank - len(DOMAINS["literal"]))
        if kind == "bool":
            return term("flag", rank) if rank < 2 else None
        if kind == "real":
            value = _dyadic(rank)
            return term("scalar", value) if value is not None else None
        if kind == "seq":
            return term("input") if rank == 0 else None
        return None

    def expression(self, kind, rank):
        """Decode a stable typed structure rank independent of the program root."""
        key = kind, rank
        if key in self._memo:
            return self._memo[key]
        offset = self.width if kind in ("int", "bool", "real") else 0
        if offset and rank < offset:
            node = self._value("raw_bool" if kind == "bool" else "raw", rank)
            if kind == "real":
                node = term("real", node)
        else:
            index, lane = divmod(rank - offset, 2)
            node = self._constructed(kind, index) if lane else self._atom(kind, index)
        if len(self._memo) >= 2048:
            self._memo.popitem(last=False)
        self._memo[key] = node
        return node

    def _constructed(self, kind, rank, *, surface=False):
        recipes = (SURFACE if surface else GRAMMAR).get(kind, ())
        if not recipes:
            return None
        rank, slot = divmod(rank, len(recipes))
        recipe = recipes[slot]
        values = self._ordinary_arguments(recipe.roles, rank, recipe.op)
        if values is None:
            if surface:
                bounds = tuple(self._literal_count(role) for role in recipe.roles)
                if None not in bounds and rank >= prod(bounds):
                    return self._constructed(kind, rank - prod(bounds))
            return None
        if recipe.op == "slice" and values[-1] > self.width:
            return None
        if recipe.op == "sum_window" and sum(values) > self.width:
            return None
        return recipe.build(values)

    def _ordinary_arguments(self, roles, rank, op=None):
        indices = cartesian_at(rank, tuple(map(self._literal_count, roles)))
        if indices is None:
            return None
        if op in COMMUTATIVE and len(roles) == 2 and roles[0] == roles[1] and indices[0] > indices[1]:
            return None
        values = tuple(self._value(role, i) for role, i in zip(roles, indices, strict=True))
        return None if None in values else values

    def _template_args(self, indices, axes):
        args = []
        for (role, bounds), rank in zip(axes, indices, strict=True):
            if role in TYPES:
                args.append(self._mixed(role, rank))
            elif bounds is not None:
                args.append(bounds[0] + rank)
            elif role == "finite":
                args.append(_dyadic(rank))
            else:
                args.append(_signed(rank))
        return tuple(args)

    def _mixed(self, role, rank):
        index, lane = divmod(rank, 3)
        if lane == 0:
            return self._value(role, index)
        kinds = TYPE_DOMAINS.get(role, (role,))
        index, slot = divmod(index, len(kinds))
        kind = kinds[slot]
        if lane == 1:
            symbols = self._by_kind.get(kind, ())
            return symbols[index] if index < len(symbols) else None
        return self.expression(kind, index)

    def _addition_arguments(self, item, roles, slot, rank):
        axes = () if isinstance(item, Expr) else binding_axes(item, self.shape)
        limits = (None,) * (len(roles) - 1) + tuple(
            max(0, bounds[1] - bounds[0]) if bounds is not None else None for _, bounds in axes
        )
        indices = cartesian_at(rank, limits)
        if indices is None:
            return None
        others = iter(indices[:len(roles) - 1])
        values = [self._mixed(role, next(others)) if i != slot else None for i, role in enumerate(roles)]
        if any(value is None for i, value in enumerate(values) if i != slot):
            return None
        if isinstance(item, Expr):
            values[slot] = item
        else:
            args = self._template_args(indices[len(roles) - 1:], axes)
            if None in args:
                return None
            try:
                values[slot] = item.instantiate(args)
            except (ValueError, IndexError, OverflowError):
                return None
            if not node_compatible(values[slot], self.shape):
                return None
            node = values[slot]
            self._origins[node] = item
            self._origins.move_to_end(node)
            if len(self._origins) > 256:
                self._origins.popitem(last=False)
            self.stats["instantiated_templates"] += 1
        return tuple(values)

    def template_origin(self, node):
        return self._origins.get(node)

    def _next(self, channel, forms, extra):
        key = channel, forms
        ordinal = self.cursors.get((key, extra), 0)
        self.cursors[key, extra] = ordinal + 1
        if not extra:
            rank, slot = divmod(ordinal, len(forms))
            form = forms[slot]
            return form, self._ordinary_arguments(form.roles, rank)
        # Each identity keeps its own local rank, so a symbol registered late
        # starts at its initial argument bindings.
        newest = self.cursors.get((key, "new_symbols"), 0)
        if ordinal % 2 == 0 and newest < len(self.symbols):
            symbol = newest
            self.cursors[key, "new_symbols"] = newest + 1
        else:
            symbol, _ = cartesian_at(ordinal // 2, (None, None))
        if symbol >= len(self.symbols):
            return None, None
        item = self.symbols[symbol]
        kind = item.kind if isinstance(item, Expr) else item.prototype.kind
        variants = _variants(forms, kind)
        if not variants:
            return None, None
        local = self.extra_cursors.get((key, symbol), 0)
        self.extra_cursors[key, symbol] = local + 1
        rank, variant = divmod(local, len(variants))
        form, slot = variants[variant]
        return form, self._addition_arguments(item, form.roles, slot, rank)

    def _take(self, channel, forms, limit):
        if not forms or limit <= 0:
            return
        # An attempt is charged even if a structural cell is inadmissible.
        # There is no loop waiting for a rare valid combination.
        ordinal = self.cursors.get((channel, forms, "service"), 0)
        for i in range(limit):
            extra = bool(self.symbols and (ordinal + i) % 3 == 2)
            self.stats["recipe_slots"] += 1
            form, values = self._next(channel, forms, extra)
            if values is not None:
                yield form, values
        self.cursors[channel, forms, "service"] = ordinal + limit

    def moves(self, site, task, *, conditional=True, limit=16, channel="root"):
        role = "fallback" if site.fallback else "key" if site.key else "prediction"
        forms = _forms(task, site.node.kind, role, conditional, len(self.shape) == 2)
        result = []
        for form, values in self._take(channel, forms, limit):
            move = form.move(values)
            if move is not None:
                if (move.method == "substitute" and move.source.kind == site.node.kind
                        and move.source.width != site.node.width):
                    continue
                self.stats["moves"] += 1
                self.recipes[move.method] += 1
                complexity = max((node.units for node in move_operands(move)
                                  if isinstance(node, Expr)), default=0)
                self.stats["max_operand_units"] = max(self.stats["max_operand_units"], complexity)
                result.append(move)
        return result

    def take_gates(self, limit, channel="gate"):
        """Use the typed frontier to construct gates for branch fitting."""
        forms = (Form("gate", ("paired_bool",)), Form("gate", ("derived_bool",)))
        result = [values[0] for _, values in self._take(channel, forms, limit)]
        self.stats["gate_operands"] += len(result)
        return result

    def snapshot(self):
        return {**self.stats, "moves_by_method": dict(self.recipes),
                "frontier_cursors": len(self.cursors), "addition_cursors": len(self.extra_cursors)}


def _interval(rank):
    # Intervals with endpoint r occupy r consecutive positions.
    end = (1 + isqrt(1 + 8 * rank)) // 2
    return rank - end * (end - 1) // 2, end
