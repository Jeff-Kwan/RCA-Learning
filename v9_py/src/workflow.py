"""RCA v9 architectural scaffold. No learning algorithm is implemented.

The mathematical objects and lifecycle define responsibilities; concrete
construction, allocation, evidence acquisition and development remain open.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .computation import Computation
from .language import Language
from .plugins import CostModel, Objective, PrimitivePlugin
from .policies import LearningPolicies
from .representation import (
    Assessment, Behavior, Context, Discovery, Hypothesis, Investigation,
    Observations, ObservationScope,
    Requirement, Term, TypeRef, Witness, LanguageModification,
)
from .scheduler import Agenda, Budget, Opportunity, RunBudget


@dataclass(frozen=True, slots=True)
class Task:
    input_type: TypeRef
    target_type: TypeRef
    output_type: TypeRef
    fit: Observations
    verification: Observations
    language: tuple[PrimitivePlugin, ...]  # Composable initial computational knowledge.
    objective: Objective
    budget: Budget
    costs: CostModel  # B and C are task-declared, never implicit defaults.
    initial_program: Term | None = None
    inherited_language: Language | None = None


@dataclass(slots=True)
class LearningState:
    """S = (P, L, E). A revision identifies the current program context."""
    program: Term
    language: Language
    evidence: list[Discovery | Assessment] = field(default_factory=list)
    revision: int = 0


class RCA:
    """One learning lifecycle. No exact/approximate or data-specific dispatch."""

    def __init__(self, task: Task, *, policies: LearningPolicies, agenda: Agenda):
        self.task = task
        self.policies = policies
        self.agenda = agenda
        self.budget: RunBudget | None = None
        self.computation: Computation | None = None
        self.state: LearningState | None = None

    def run(self) -> LearningState:
        """Initialize S; select and service investigations subject to expenditure.

        No initialization search, enumeration strategy, schedule, stopping
        heuristic or mandatory sequence of investigations is chosen here.
        """
        raise NotImplementedError

    def step(self, item: Opportunity) -> None:
        """Investigate, verify applicable changes, update E and develop P/L.

        An investigation may contribute evidence alone. These responsibilities
        do not require every investigation to execute every operation.
        """
        raise NotImplementedError

    # RCA-owned mechanisms. All new contracts are intentionally unimplemented.

    def initialize(self) -> LearningState:
        """Assemble L from task plugins, establish P0 and E0, validate partitions."""
        raise NotImplementedError

    def refresh_investigations(self) -> None:
        """Refresh agenda offers using the internal investigation policy and P, L, E."""
        raise NotImplementedError

    def derive_requirement(self, context: Context, scope: ObservationScope) -> Requirement:
        """Derive the local requirement from the objective and surrounding program.

        Use Computation.pullback or a deferred whole-context requirement.
        """
        raise NotImplementedError

    def construct(self, requirement: Requirement, context: Context | None) -> Iterable[Hypothesis]:
        """Explore the language systematically and through applicable propose capabilities.

        The engine allocates work; domain heuristics propose typed structures.
        """
        raise NotImplementedError

    def complete(self, hypothesis: Hypothesis, requirement: Requirement) -> Iterable[Discovery]:
        """Coordinate binding and applicable completion capabilities under a work limit."""
        raise NotImplementedError

    def observe(self, structure: Term, scope: ObservationScope) -> Behavior:
        """Choose the evidence scope and use Computation.evaluate; record aligned behavior."""
        raise NotImplementedError

    def investigate(self, investigation: Investigation) -> tuple[Discovery, ...]:
        """Coordinate bounded discovery, not a mandatory sequence of every operation.

        Work may be evidence-only, concern partial hypotheses, reconstruction,
        or abstraction. Internal evidence policies govern expenditure.
        Intermediate discoveries need not improve P.
        """
        raise NotImplementedError

    def abstract(self, witnesses: tuple[Witness, ...]) -> Iterable[LanguageModification]:
        """Propose structurally reconstructible definitions from discoveries.

        Structural and relational abstraction, witness selection, and discovery
        methods are open. Witness reconstruction is distinct from utility.
        """
        raise NotImplementedError

    def verify(self, discoveries: tuple[Discovery, ...]) -> tuple[Assessment, ...]:
        """Verify full P' on separate observations or witness reconstruction for L'.

        Use common structural substitution/binding and evaluation; objectives
        supply ranks. Plugins do not decide acceptance.

        Validity, objective comparison and eventual admission are distinct.
        """
        raise NotImplementedError

    def applicable_evidence(self, investigation: Investigation,
                            scope: ObservationScope) -> tuple[Discovery | Assessment, ...]:
        """Expose evidence only under its valid computational/observational conditions.

        Applicability is a semantic constraint; prioritizing applicable evidence
        is a separate policy decision. No blanket invalidation algorithm is chosen.
        """
        raise NotImplementedError

    def record_evidence(self, discoveries: tuple[Discovery, ...], verified: tuple[Assessment, ...]) -> None:
        """Update E with scoped observations, hypotheses, and verification evidence."""
        raise NotImplementedError

    def develop(self, discoveries: tuple[Discovery, ...], verified: tuple[Assessment, ...]) -> tuple[float | None, str]:
        """Choose justified P/L changes and report investigation gain and status.

        Replace and Compose use the same substitution transition. Abstract
        introduces a witness-reconstructible definition. Retention, abstraction
        utility and evidence expenditure remain RCA-owned policy questions.
        Use LearningPolicies to select changes; commit/admit applies them.
        """
        raise NotImplementedError

    def commit(self, candidate: Assessment) -> None:
        """Apply the specified greedy verified program transition.

        For the current program revision and comparable verification evidence,
        accept a valid candidate only when J(P') < J(P), using the declared
        objective (including lexicographic ordering for exact tasks).
        No candidate-ranking, scalar gain, or implementation is supplied.
        """
        raise NotImplementedError

    def admit(self, candidate: Assessment) -> None:
        """Apply a justified Abstract transition to L, distinct from committing P.

        After policy approval and witness verification, retain through Language.
        Both admission policy and witness reconstruction remain unimplemented.
        """
        raise NotImplementedError
