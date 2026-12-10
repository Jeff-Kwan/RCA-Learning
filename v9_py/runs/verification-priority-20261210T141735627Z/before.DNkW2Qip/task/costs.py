"""Structural costs shared by the minimal rebuild tasks."""

from ..src.plugins import ComputationalAccess
from ..src.representation import Application, Observations, Term


class StructuralCosts:
    def __init__(self):
        self._descriptions = {}

    def definition_description(self, definition, computation):
        return self.description(definition.schema, computation) + len(definition.relations)

    def description(self, term: Term, computation: ComputationalAccess) -> float:
        if type(self) is not StructuralCosts:  # Overrides may depend on context or mutable state.
            if isinstance(term, Application):
                return 1 + sum(self.description(arg, computation) for arg in term.arguments)
            return 1
        if term not in self._descriptions:
            self._descriptions[term] = (1 + sum(self.description(arg, computation) for arg in term.arguments)
                                       if isinstance(term, Application) else 1)
        return self._descriptions[term]

    def execution(self, term: Term, observations: Observations,
                  computation: ComputationalAccess) -> float:
        return 0.0
