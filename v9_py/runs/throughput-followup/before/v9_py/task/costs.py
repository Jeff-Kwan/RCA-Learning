"""Structural costs shared by the minimal rebuild tasks."""

from ..src.plugins import ComputationalAccess
from ..src.representation import Application, Observations, Term


class StructuralCosts:
    def definition_description(self, definition, computation):
        return self.description(definition.schema, computation) + len(definition.relations)

    def description(self, term: Term, computation: ComputationalAccess) -> float:
        if isinstance(term, Application):
            return 1 + sum(self.description(arg, computation) for arg in term.arguments)
        return 1

    def execution(self, term: Term, observations: Observations,
                  computation: ComputationalAccess) -> float:
        return 0.0
