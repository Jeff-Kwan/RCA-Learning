"""The investigation cycle shared by exact synthesis and approximate learning."""

from collections import Counter, defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter, process_time
from weakref import proxy
import sys

from .representation import PRIMITIVE_SIGNATURES

TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class Budget:
    wall: float | None = None
    cpu: float | None = None
    started: tuple | None = None
    work: int | None = None


@dataclass(frozen=True, slots=True)
class Task:
    """Observations and per-output targets, ordered as fit, score, validation, and optional promotion."""

    observations: tuple
    targets: tuple
    kinds: tuple
    language: object
    objective: str
    budget: Budget
    name: str | None = None


def peak_rss():
    return getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


class RunBudget:
    def __init__(self, limits):
        self.wall, self.cpu = limits.started or (perf_counter(), process_time())
        self.seconds, self.cpu_seconds, self.work = limits.wall, limits.cpu, limits.work
        self.phases = defaultdict(lambda: {"wall": 0., "cpu": 0.})

    def elapsed(self):
        return perf_counter() - self.wall

    def cpu_elapsed(self):
        return process_time() - self.cpu

    def expired(self, reserve=0.):
        return ((self.seconds is not None and self.elapsed() + reserve >= self.seconds)
                or (self.cpu_seconds is not None and self.cpu_elapsed() + reserve >= self.cpu_seconds))

    def available(self, reserve=.06):
        return peak_rss() < 985. and not self.expired(reserve)

    @property
    def termination(self):
        if peak_rss() >= 985.:
            return "RSS guard"
        return "CPU budget" if self.cpu_seconds is not None and (self.seconds is None or
            self.cpu_elapsed() / self.cpu_seconds >= self.elapsed() / self.seconds) else "wall-clock budget"

    @contextmanager
    def phase(self, name):
        wall, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            self.phases[name]["wall"] += perf_counter() - wall
            self.phases[name]["cpu"] += process_time() - cpu


@dataclass(slots=True)
class Revision:
    identifier: int
    root: object
    anchor: dict


@dataclass(slots=True)
class Program:
    kind: str
    y: tuple
    current: Revision | None = None
    protected: Revision | None = None
    verified: dict | None = None
    best: tuple | None = None
    exact_at: float | None = None


@dataclass(slots=True)
class LearningState:
    task: Task
    language: object
    budget: RunBudget
    goals: tuple = ()
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class Assessment:
    """Whole-program evidence eligible for commitment, ranked within one investigation."""

    root: object
    anchor: dict
    rank: float
    exact_at: float | None = None


@dataclass(slots=True)
class Opportunity:
    kind: str
    investigation: object
    last: float
    gain: float
    cost: float
    runs: int = 0
    exhausted: bool = False


class Agenda:
    """Stable keys retain service history independently of contextual revisions."""

    def __init__(self):
        self.entries = {}
        self.cost = .006
        self.recent = deque(maxlen=31)
        self.waits = deque(maxlen=2048)
        self.maximum_wait = 0.
        self.counts = Counter()
        self.trace = []

    def add(self, kind, investigation, now):
        current = self.entries.get(kind)
        if current is not None:
            if current.exhausted and current.investigation.revision != investigation.revision:
                current.exhausted = False
                self.counts[kind + "_reactivated"] += 1
            current.investigation = investigation
            return
        expected = investigation.expected
        gain = self.cost * (.5 * (median(self.recent) if self.recent else 1.) if expected is None else expected)
        self.entries[kind] = Opportunity(kind, investigation, now, gain, self.cost)
        self.counts[kind + "_created"] += 1

    def remove(self, kind):
        item = self.entries.pop(kind, None)
        if item is not None:
            self.counts[item.kind + ("_removed" if item.runs else "_unserved_removed")] += 1

    def choose(self, now, reserved=None):
        item = self.entries.get(reserved)
        if item is not None and not item.exhausted:
            return item
        eligible = [item for item in self.entries.values() if not item.exhausted]
        if not eligible:
            return None
        scale = max(.001, median(self.recent)) if self.recent else 1.
        cycle = max(.035, self.cost * max(4, min(len(eligible), 16)))

        def priority(item):
            utility = item.gain / (item.cost + 1e-8)
            return utility / (utility + scale) + (now - item.last) / cycle

        return max(eligible, key=priority)

    def finish(self, item, revision, started, ended, gain, status):
        elapsed = max(1e-8, ended - started)
        wait = max(0., started - item.last)
        self.waits.append(wait)
        self.maximum_wait = max(self.maximum_wait, wait)
        item.runs += 1
        item.last = ended
        item.gain = .75 * item.gain + max(0., gain)
        item.cost = .75 * item.cost + elapsed
        self.cost = .9 * self.cost + .1 * elapsed
        if gain > 0:
            self.recent.append(gain / elapsed)
        self.counts[item.kind + "_serviced"] += 1
        self.counts[item.kind + "_" + status] += 1
        if status == "resolved" and item.investigation.revision == revision:
            item.exhausted = True
        if len(self.trace) < 3000:
            self.trace.append({"key": (item.kind,), "kind": item.kind, "cpu": elapsed,
                               "at": ended, "wait": wait, "gain": gain, "status": status})

    def summary(self):
        return {"counts": dict(self.counts), "max_wait_seconds": self.maximum_wait,
                "median_recent_wait_seconds": median(self.waits) if self.waits else 0.,
                "typical_work_seconds": self.cost,
                "unserved_eligible": sum(not item.runs and not item.exhausted for item in self.entries.values()),
                "active_at_end": sum(not item.exhausted for item in self.entries.values()),
                "retained_entries": len(self.entries), "trace": self.trace}


@dataclass(frozen=True, slots=True)
class Investigation:
    """Executable offer with an optional revision and initial utility."""

    observe: Callable | None = None
    apply: Callable[[object, Callable], tuple[float, str]] | None = None
    revision: object = None
    expected: float | None = None
    derive: Callable[[Opportunity, int], object] | None = None
    verify: Callable | None = None


class RCA:
    """Schedule providers that submit keyed investigations or withdraw them with None."""

    primitives = PRIMITIVE_SIGNATURES

    def __init__(self, policy, *providers, state=None, clock=process_time, phase=nullcontext, fixed_work=False):
        self.policy = policy
        self.providers = (policy.offers, *providers)
        self.state = state
        self.agenda = Agenda()
        self.elapsed, self.phase, self.fixed_work = clock, phase, fixed_work
        self.iteration = 0

    @property
    def program(self):
        return self.state.goals

    @property
    def language(self):
        """The acquired language, alongside the typed primitive definitions."""
        return self.state.language

    @property
    def evidence(self):
        return self.state.evidence

    def assess(self, requirement, hypotheses, verify):
        best = None
        for hypothesis in hypotheses:
            candidate = verify(requirement, hypothesis)
            if candidate is not None and (best is None or candidate.rank < best.rank):
                best = candidate
        return best

    def commit(self, goal, candidate):
        revision = 0 if goal.current is None else goal.current.identifier + 1
        goal.current = Revision(revision, candidate.root, candidate.anchor)
        if candidate.exact_at is not None:
            self.promote(goal, candidate.anchor, exact_at=candidate.exact_at)
        return goal.current

    def promote(self, goal, score, *, exact_at=None):
        gain = goal.verified["objective"] - score["objective"] if goal.verified is not None else 0.
        if exact_at is None and goal.verified is not None and gain <= TOLERANCE:
            return 0.
        goal.protected, goal.verified, goal.exact_at = goal.current, score, exact_at
        return gain

    def select(self, goal, validation):
        if goal.best is None or validation["objective"] < goal.best[2]["objective"]:
            goal.best = goal.protected.root, goal.verified, validation

    def retain(self, goal):
        task = self.state.task
        name = task.name if task.objective == "exact" else task.name or task.objective
        if goal.protected is not None and name is not None:
            return self.language.retain(goal.protected.root, name)
        return []

    def clock(self, advance=0):
        return (self.iteration + advance) * .01 if self.fixed_work else self.elapsed()

    def offer(self, key, investigation=None, *, now=None):
        if investigation is None:
            self.agenda.remove(key)
        else:
            self.agenda.add(key, investigation, self.clock() if now is None else now)

    def run(self):
        while (reason := self.policy.prepare(self.iteration)) is None:
            with self.phase("scheduler"):
                now = self.clock(1)
                submit = partial(self.offer, now=now)
                for provider in self.providers:
                    provider(submit)
                item = self.agenda.choose(now, "ordinary" if self.iteration % 4 == 0 else None)
            if item is None:
                return self.policy.finish(self, "agenda exhausted")
            self.iteration += 1
            self.step(item, now)
        return self.policy.finish(self, reason)

    def step(self, item, now):
        work = item.investigation
        if work.derive is None:
            evidence = work.observe(item, self.iteration) if work.observe else None
        else:
            requirement = work.derive(item, self.iteration)
            evidence = requirement, self.assess(requirement, work.observe(requirement), work.verify)
        gain, status = work.apply(evidence, self.offer) if work.apply else (0., "resolved")
        ended = now + .008 if self.fixed_work else self.clock()
        with self.phase("agenda_update"):
            self.agenda.finish(item, work.revision, now, ended, gain, status)


def train(task, **options):
    """Train a declared task using the requirement capability for its objective."""
    from .library import Library

    x, y, kinds = task.observations, task.targets, task.kinds
    partitions = (3,) if task.objective == "exact" else (3, 4)
    if len(x) not in partitions or len(y) != len(kinds) or not kinds:
        raise ValueError("Pass training partitions and one type per output")
    if any(len(target) != len(x) or any(len(part) != len(rows) for part, rows in zip(target, x, strict=True))
           for target in y):
        raise ValueError("A target must align with each observation partition")
    exact = task.objective == "exact"
    if exact:
        from .learner import Search as Capability
    else:
        from .approximate import ApproximatePolicy as Capability, warmup

        if task.budget.started is None:
            warmup()
    budget = RunBudget(task.budget)
    state = LearningState(task, Library() if task.language is None else task.language, budget)
    provider = Capability(state, **options)
    engine = RCA(provider, state=state, clock=budget.cpu_elapsed, phase=nullcontext if exact else budget.phase,
                 fixed_work=budget.work is not None)
    provider.engine = proxy(engine)
    if not exact:
        provider.initialize()
    return engine.run()
