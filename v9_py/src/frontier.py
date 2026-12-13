"""Live typed composition over an append-only pool of structural discoveries."""

from dataclasses import dataclass, field
from itertools import product

from .representation import Application, Slot


def additions(old, new):
    """Visit only the newly available Cartesian tuples, once, in stable order."""
    if not new:
        if old is None:
            yield ()
        return
    old = (0,) * len(new) if old is None else old
    for axis in range(len(new)):
        ranges = [range(old[i]) if i < axis else range(new[i]) for i in range(len(new))]
        ranges[axis] = range(old[axis], new[axis])
        yield from product(*ranges)


@dataclass
class _Recipe:
    sizes: tuple | None = None
    iterator: object = field(default_factory=lambda: iter(()))


class Frontier:
    """One cursor per definition; new operands extend products without replay."""
    def __init__(self, computation):
        self.computation = computation
        self.terms = {}
        self.ordered = []  # Stable ordinal access for incremental evidence acquisition.
        self.buckets = {}
        self.recipes = {}
        self.cursor = 0
        self.revision = 0

    def remember(self, term):
        self.computation.validate(term)
        key = self.computation.structural_key(term)
        if key in self.terms:
            return False
        self.terms[key] = term
        self.ordered.append(term)
        self.buckets.setdefault(term.type, []).append(term)
        self.revision += 1
        return True

    def next(self, available, *, definitions=None, recipes=None):
        ordinary = definitions is None
        recipes = self.recipes if recipes is None else recipes
        # Acquired recipes use the same frontier through scheduled retrieval.
        definitions = self.computation.language.primitives if ordinary else definitions
        for index in range(len(definitions)):
            if not available():
                return None
            definition = definitions[self.cursor % len(definitions)] if ordinary else definitions[index]
            if ordinary:
                self.cursor += 1
            axes = [self.buckets.get(arg.type, []) if arg.role == "operand"
                    else [Slot(i, arg.type, arg.role)] for i, arg in enumerate(definition.inputs)]
            sizes = tuple(map(len, axes))
            recipe = recipes.setdefault(definition.name, _Recipe())
            while available():
                coordinates = next(recipe.iterator, None)
                if coordinates is None:
                    if recipe.sizes == sizes:
                        break
                    recipe.iterator = additions(recipe.sizes, sizes)
                    recipe.sizes = sizes
                    continue
                arguments = tuple(axis[i] for axis, i in zip(axes, coordinates, strict=True))
                # Legality is checked by completion; rejected tuples still consume work.
                return Application(definition.name, arguments, definition.output)
        return None
