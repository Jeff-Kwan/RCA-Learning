"""Mathematical representations only; no execution, search or fitting."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Literal, Protocol, TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from .plugins import Definition


TypeRef: TypeAlias = Hashable  # Type identities supplied by the language.
Path: TypeAlias = tuple[int, ...]
SlotRole: TypeAlias = Literal["operand", "parameter"]
Rank: TypeAlias = tuple[int | float, ...]  # Ordered by the objective, lower is better.


# One structural vocabulary for programs, hypotheses and acquired definitions.
# Structural identity, hashing and binding contracts live in computation.py.

@dataclass(frozen=True, slots=True, eq=False)
class Input:
    type: TypeRef


@dataclass(frozen=True, slots=True, eq=False)
class Value:
    type: TypeRef
    value: object  # Domain-owned payload; its structural identity must remain stable.


@dataclass(frozen=True, slots=True, eq=False)
class Slot:
    index: int
    type: TypeRef
    role: SlotRole
    # Repeated slot indices in the same hypothesis/schema share one binding.


@dataclass(frozen=True, slots=True, eq=False)
class Application:
    definition: str  # Stable identifier in L.
    arguments: tuple[Term, ...]
    type: TypeRef


Term: TypeAlias = Input | Value | Slot | Application


@dataclass(frozen=True, slots=True)
class Context:
    """An occurrence in P; a region can be represented by its enclosing subtree."""
    revision: int
    path: Path = ()


@dataclass(frozen=True, slots=True, eq=False)
class Hypothesis:
    """H(a, theta): unresolved arguments and parameters are Slots in structure.

    A fully bound structure uses exactly the same representation as a program.
    Context is absent for hypotheses not yet tied to a program occurrence.
    """
    structure: Term
    context: Context | None = None
    requirements: tuple[tuple[int, Requirement], ...] = ()  # Optional operand demands.


@dataclass(frozen=True, slots=True)
class ObservationScope:
    """Identity of a fixed observation partition and its ordered selected rows."""
    partition: Hashable
    rows: tuple[int, ...] | None = None  # Original partition positions; None means all in order.


@dataclass(frozen=True, slots=True, eq=False)
class Observations:
    scope: ObservationScope
    inputs: object
    targets: object
    # Observation identity and alignment must be preserved across evidence acquisition.


class Requirement(Protocol):
    """Observation-scoped demand on a computation.

    An optional priority_rank(behavior) orders fitting evidence in this
    requirement and scope. It may return None and cannot authorize rejection.
    An optional satisfied(behavior) indicates local fitting satisfaction for
    allocation. Whole-program verification still governs commitment.
    An optional dependency_key() returns a hashable identity for equivalent
    demands of this class, type and scope, including their completion semantics.
    Return None if equivalence cannot be established.
    """
    scope: ObservationScope
    output_type: TypeRef

    def rank(self, loss: object, description_cost: float, execution_cost: float) -> Rank:
        """Order local discrepancy and costs for reconstruction assessment."""
        ...

    def loss(self, outputs: object) -> object:
        """Loss or violations aligned to the scope, in the objective's representation."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class Pullback:
    """A derived requirement and its mathematical guarantee under declared semantics.

    Loss preservation, minimizer preservation and surrogate evidence are distinct.
    The contract does not choose which approximation to investigate or when.
    """
    requirement: Requirement
    guarantee: Literal["loss", "minimizer", "surrogate"]


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Behavior:
    structure: Term
    scope: ObservationScope
    values: object


@dataclass(frozen=True, slots=True, eq=False)
class Witness:
    """A concrete computation and its proposed binding to a reusable schema."""
    structure: Term
    bindings: tuple[tuple[int, Term], ...]
    origin: DiscoveryOrigin | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryOrigin:
    """One investigation result in a particular task execution."""
    task: str
    investigation: str
    discovery: tuple[int, int]


@dataclass(frozen=True, slots=True)
class RequirementEvidence:
    requirement: Requirement
    context_key: Hashable
    behavior: Behavior | None = None
    rank: Rank | None = None
    incumbent_rank: Rank | None = None


Evidence: TypeAlias = Behavior | RequirementEvidence | Witness


@dataclass(frozen=True, slots=True, eq=False)
class ProgramModification:
    """R and C both substitute a resolved computation at a program occurrence."""
    context: Context
    replacement: Term
    # Optional provenance only; it does not dispatch learning or imply exclusivity.
    transformation: Literal["replace", "compose"] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class LanguageModification:
    """A proposed acquired definition and the witnesses it must reconstruct."""
    definition: Definition
    witnesses: tuple[Witness, ...]


Modification: TypeAlias = ProgramModification | LanguageModification


@dataclass(frozen=True, slots=True, eq=False)
class Discovery:
    """Investigation may return information, partial hypotheses or proposed changes.

    Each result must retain the conditions of its applicability. Raw behavior,
    contextual requirements, fitted results and witnesses need not have the
    same lifetime. No universal invalidation rule is specified here.
    """
    evidence: tuple[Evidence, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    modifications: tuple[Modification, ...] = ()
    status: Literal["pending", "exhausted"] = "pending"
    work: int = 1  # Mathematical probes represented by this result, including unsuccessful work.
    priority_evidence: RequirementEvidence | None = None
    concrete_source: Hashable | None = None  # Run-local origin of an inherited concrete trial.

    def __post_init__(self):
        if not isinstance(self.work, int) or self.work < 1:
            raise ValueError("Discovery work must be a positive integer")


@dataclass(frozen=True, slots=True)
class AcceptanceConstraint:
    """A mandatory condition or an explicitly independent protectable obligation."""
    key: Hashable
    scope: ObservationScope
    satisfied: Callable[[object, object], bool]
    mandatory: bool = True


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class Assessment:
    """Verification evidence, not a commitment decision.

    A valid program modification has a resolved candidate root and paired
    objective rankings on comparable observations. A language modification
    instead establishes witness reconstruction; its usefulness is a separate
    RCA admission decision, not necessarily immediate predictive gain.
    """
    modification: Modification
    evidence: tuple[Evidence, ...]
    valid: bool
    root: Term | None = None
    incumbent_rank: Rank | None = None
    rank: Rank | None = None
    scope: ObservationScope | None = None
    utility: float | None = None  # Net description saving after the definition charge.
    feasible: bool = True
    established: frozenset = frozenset()


@dataclass(frozen=True, slots=True, eq=False)
class Investigation:
    """A description of bounded work, not a callback owning the learning loop."""
    purpose: Literal["explore", "propose", "complete", "observe", "reconstruct", "abstract", "prepare", "retrieve", "verify"]
    subject: str | Context | Hypothesis | Requirement | Term | Behavior | tuple[Witness, ...]
    revision: Hashable | None = None
    expected: float | None = None
    evidence_method: str | None = None
