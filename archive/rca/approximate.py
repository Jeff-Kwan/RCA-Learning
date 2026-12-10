"""Objective-verified local optimization of executable programs."""

from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from itertools import islice
from .session import LearningSession, partition_keys
from contextlib import contextmanager
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time
import sys

import numpy as np

from . import consolidation, docking, fitting
from .agenda import Agenda
from .construction import Construction, family, mathematical_arguments
from .context import (NUMERIC, MIN_ROWS, LocalRequirement, Move, Site, fit_constant, loss_values)
from .evidence import AffineMoments, WorkingSample, paired_compare
from .frontier import Frontier
from .incremental import Partition
from .library import Library, Selection, _node_compatible
from .native import compile_native, warmup as warm_native
from .operands import Operands
from .representation import Expr, replace, subterms, term, to_data

CHECKPOINTS = (.2, .5, .8)
SHORTLIST = 3
BATCH = 12
TOLERANCE = 1e-8
_warm = None


def warmup():
    """Compile task-independent kernels before starting a timed experiment."""
    global _warm
    if _warm is None:
        native = warm_native()
        wall, cpu = perf_counter(), process_time()
        fitting.warmup()
        _warm = {"native": native, "fitting_wall_seconds": perf_counter() - wall,
                 "fitting_cpu_seconds": process_time() - cpu}
    return _warm


def peak_rss():
    return getrusage(RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def objective(loss, size_bytes, estimated_us):
    return loss + .02 * size_bytes / 65536 + .02 * estimated_us / 10


def metrics(program, x, y, task):
    plan = compile_native(program)
    outputs, estimated_us = plan.run(x, profile=True)
    return measured_metrics(outputs, y, task, plan.size_bytes, estimated_us)


def measured_metrics(outputs, y, task, size_bytes, estimated_us):
    loss = float(np.mean(loss_values(task, y, outputs)))
    if task == "categorical":
        accuracy = float(np.mean(outputs.argmax(axis=1) == y.argmax(axis=1)))
    elif task == "boolean":
        accuracy = float(np.mean(outputs.reshape(-1) == y))
    else:
        accuracy = None
    return {"loss": loss, "accuracy": accuracy, "size_bytes": int(size_bytes),
            "estimated_us": float(estimated_us),
            "objective": objective(loss, size_bytes, estimated_us)}


class SearchBudget:
    def __init__(self, seconds, started=None, cpu_seconds=None):
        self.wall, self.cpu = started or (perf_counter(), process_time())
        self.seconds, self.cpu_seconds = seconds, cpu_seconds
        self.phases = defaultdict(lambda: {"wall": 0., "cpu": 0.})

    def elapsed(self):
        return perf_counter() - self.wall

    def cpu_elapsed(self):
        return process_time() - self.cpu

    @property
    def fraction(self):
        return self.elapsed() / self.seconds if self.cpu_seconds is None else self.cpu_elapsed() / self.cpu_seconds

    def available(self, reserve=.06):
        return (peak_rss() < 985. and self.elapsed() + reserve < self.seconds
                and (self.cpu_seconds is None or self.cpu_elapsed() + reserve < self.cpu_seconds))

    @property
    def termination(self):
        if peak_rss() >= 985.:
            return "RSS guard"
        return "CPU budget" if self.cpu_seconds is not None and self.cpu_elapsed() / self.cpu_seconds >= (
            self.elapsed() / self.seconds) else "wall-clock budget"

    @contextmanager
    def phase(self, name):
        wall, cpu = perf_counter(), process_time()
        try:
            yield
        finally:
            self.phases[name]["wall"] += perf_counter() - wall
            self.phases[name]["cpu"] += process_time() - cpu


@dataclass(slots=True)
class Proposal:
    move: Move
    expression: Expr
    root: Expr
    anchor: dict
    comparison: object
    opportunity: str | None


@dataclass(slots=True)
class Revision:
    identifier: int
    root: Expr
    anchor: dict


class ApproximateSearch:
    def __init__(self, x, y, library, task, seed, budget, name, *,
                 conditional=True, abstract=True, compiled=True, consolidation_enabled=True,
                 inversion=True, retrieval="selective", initial_program=None,
                 consolidation_only=False,
                 verification="reject", fit_full=False, consolidation_scope="global",
                 docking=True, reuse_evidence=True, ordinary_only=False, deterministic=False):
        self.x, self.y, self.task, self.name = x, y, task, name
        self.library, self.budget = library, budget
        self.conditional, self.abstract, self.compiled = conditional, abstract, compiled
        self.consolidation_enabled, self.consolidation_only = consolidation_enabled, consolidation_only
        self.initial_program = initial_program
        self.consolidation_scope = consolidation_scope
        self.deterministic = deterministic
        self.seed, self.ordinary_only = seed, ordinary_only
        self.verification, self.fit_full = verification, fit_full
        self.construction, self.inversion = Construction(), inversion
        self.retrieval = retrieval
        self.docking, self.reuse_evidence = docking, reuse_evidence
        self.operands, self.partials = Operands(), OrderedDict()
        self.agenda = Agenda()
        self.resources = {}
        self.language_revision = -1
        self.observation_epoch = 0
        self.consolidation_cursor = 0
        self.structure = ()
        self.structure_root = None
        self.seen = OrderedDict()
        self.semantic_generation = -1
        self.semantic_behaviors = set()
        self.current = self.protected = None
        self.best = None
        self.cpu_offset = self.wall_offset = 0.
        self.elapsed_cpu = self.elapsed_wall = 0.
        self.previous_phases = {}
        self.revisit = False
        self.pending_ordinary = {}
        self.activation_visits = OrderedDict()
        self.witnesses = deque(maxlen=24)
        self.witness_revision = 0
        self.edits_index = {}
        self.promoted_sources = {}
        self.compiled_refs = {}
        self.initial_language = len(library) + len(library.language.templates)
        working, order, self.rng = (np.random.default_rng(n) for n in np.random.SeedSequence(seed).spawn(3))
        self.sample = WorkingSample(len(y[0]), working)
        self.fit_partitions, self.comparison_partitions, self.contexts = {}, {}, {}
        self.counts, self.tried, self.cache_reports = Counter(), Counter(), Counter()
        self.edits, self.history = [], []
        self.iteration = 0
        self.assign_scoring(order)
        self.shape = x[0].shape[1:]
        self.columns = self.rng.permutation(int(np.prod(self.shape)))
        self.cursor = 0
        self.frontier = Frontier(self.shape, columns=self.columns.copy())
        self.mean_promotion_time = .006
        self.pilot, self.py = self.fit_partition(512)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["previous_phases"] = self.timings()
        for key in ("x", "y", "comparative", "promotion", "budget", "pilot", "py",
                    "fit_partitions", "comparison_partitions", "contexts", "compiled_refs"):
            state.pop(key)
        return state

    def rebind(self, x, y, budget, *, appended):
        if hasattr(self, "budget"):
            self.previous_phases = self.timings()
        self.x, self.y, self.budget = x, y, budget
        self.cpu_offset, self.wall_offset = self.elapsed_cpu, self.elapsed_wall
        _, order, _ = (np.random.default_rng(n) for n in np.random.SeedSequence(self.seed).spawn(3))
        self.assign_scoring(order)
        self.fit_partitions, self.comparison_partitions, self.contexts, self.compiled_refs = {}, {}, {}, {}
        if appended:
            generation = self.sample.generation
            self.sample = WorkingSample(len(y[0]), self.sample.rng)
            self.sample.generation = generation + 1
            self.observation_epoch += 1
            self.seen.clear()
            self.partials.clear()
            self.history = []
            self.revisit = True
            self.counts["observation_appends"] += 1
            self.verified = self.promotion_metrics(self.protected.root)
            self.best = None
        self.pilot, self.py = self.fit_partition(512)

    def assign_scoring(self, order):
        x, y = self.x, self.y
        if len(x) == 4:
            self.comparative, self.promotion = (x[1], y[1]), (x[3], y[3])
        else:
            if len(y[1]) < 2:
                raise ValueError("At least two scoring observations or an explicit promotion split are required")
            indices = order.permutation(len(y[1]))
            boundary = min(len(indices) - 1, max(1, round(2 * len(indices) / 3)))
            self.comparative = x[1][indices[:boundary]], y[1][indices[:boundary]]
            self.promotion = x[1][indices[boundary:]], y[1][indices[boundary:]]
        shuffled = order.permutation(len(self.comparative[1]))
        self.comparative = tuple(arr[shuffled] for arr in self.comparative)
        self.anchor_size = min(256, len(shuffled))

    def clock(self):
        return self.iteration * .01 if self.deterministic else self.cpu()

    def cpu(self):
        return self.cpu_offset + self.budget.cpu_elapsed()

    def wall(self):
        return self.wall_offset + self.budget.elapsed()

    def read(self):
        if self.cursor == len(self.columns):
            self.cursor = 0
            self.rng.shuffle(self.columns)
        index = int(self.columns[self.cursor])
        self.cursor += 1
        return term("at", index)

    def rectangle(self, parent=None):
        rng = self.rng
        if parent is None:
            h, w = (int(rng.integers(1, min(n, 10) + 1)) for n in self.shape)
            a, b = (int(rng.integers(n - k + 1)) for n, k in zip(self.shape, (h, w), strict=True))
            return term("rect", a, b, a + h, b + w)
        coordinates = list(parent.args)
        slot = int(rng.integers(4))
        a, b, c, d = coordinates
        low, high = ((0, c - 1), (0, d - 1), (a + 1, self.shape[0]), (b + 1, self.shape[1]))[slot]
        coordinates[slot] = int(np.clip(coordinates[slot] + rng.choice((-4, -2, -1, 1, 2, 4)), low, high))
        return term("rect", *coordinates)

    def sync_language(self):
        if self.retrieval == "off":
            return
        revision = self.library.resources_revision()
        if revision == self.language_revision:
            return
        self.language_revision = revision
        for node, _ in self.library.items():
            if _node_compatible(node, self.shape) and self.frontier.remember(node):
                ref = self.library._bound.get(node)
                if node.kind in NUMERIC | {"bool"} and ref is not None:
                    self.operands.remember(node, ref)
        for template in self.library.language.templates.values():
            self.frontier.add_template(template)

    @staticmethod
    def move_operands(move):
        sources = move.source if isinstance(move.source, tuple) else (move.source,)
        return (*sources, move.guard)

    def feedback(self, context, move, stage, gain=0., cpu=0.):
        refs = set(self.operands.provenance(self.move_operands(move)).values())
        if refs:
            self.library.feedback(refs, (context.task, context.role), stage=stage, gain=gain, cpu=cpu)

    def materialize(self, context):
        if self.retrieval == "off":
            return ()
        selection = self.library.select(NUMERIC | {"bool"}, self.shape,
                                        context=(self.task, context.role), preferred=context.site.node,
                                        max_active=4, mode=self.retrieval)
        self.counts["language_definitions_inspected"] += selection.stats.get("definitions_inspected", 0)
        self.counts["language_compatible_retrieved"] += len(selection.refs)
        if not selection.refs:
            return ()
        active = selection.refs[self.iteration % len(selection.refs)]
        if active.identity not in self.activation_visits and len(self.activation_visits) >= 64:
            self.activation_visits.popitem(last=False)
        visited = self.activation_visits.setdefault(active.identity, set())
        if len(visited) >= 256:
            visited.clear()
        self.activation_visits.move_to_end(active.identity)
        one = Selection((active,), {}, selection.context, self.retrieval, 1)
        activation = self.library.complete(one, self.shape, evaluate=context.value, score=context.relevance,
                                           max_proposals=8, rng=self.rng, visited=visited)
        for node, ref in activation.origins.items():
            self.operands.remember(node, ref)
            self.frontier.remember(node)
            self.resources.setdefault(ref.identity, (ref, Counter()))[1]["activated"] += 1
        return activation.nodes

    def priority(self, site, context, limit):
        """Investigate compact semantic shortcuts alongside ordinary construction."""
        with self.budget.phase("retrieval"):
            fresh = self.materialize(context) if self.iteration % 3 == 1 else ()
        kinds = NUMERIC | {"bool"}
        if site.fallback:
            allowed = NUMERIC if site.node.kind == "real" else {site.node.kind}
            return [Move("substitute", n) for n in (*fresh, self.read()) if n.kind in allowed]
        if site.key:
            core = [Move("key", n) for n in (*fresh, self.read()) if n.kind in kinds]
        elif site.predicate or self.task == "boolean":
            core = [Move("predicate", n) for n in (*fresh, self.read(), self.read()) if n.kind in kinds]
        elif self.task == "mse":
            core = [Move("affine", n) for n in (*fresh, self.read()) if n.kind in NUMERIC]
            if core and self.iteration % 2 == 0:
                core.append(Move("affine_extend", core[-1].source))
        else:
            boxes = (self.rectangle(), self.rectangle()) if len(self.shape) == 2 else ()
            simple = (*fresh[:2], *boxes, self.read(), self.read(), self.read())
            method = "table" if self.iteration % 7 == 1 else "extend"
            core = [Move(method, n, bins=(4, 8, 12)[(self.iteration + i) % 3])
                    for i, n in enumerate(simple) if n.kind in kinds]
            if site.node.op == "lookup":
                core.insert(0, Move("refit"))
            if self.conditional and self.iteration % 5 == 0:
                core.insert(1, Move("conditional", self.read(), guard=self.read()))
        if self.docking and len(self.shape) == 1:
            known = self.operands.sample(context, kinds, 20, directed=True)
            raw_count = min(64 if self.task == "mse" else 48, len(self.columns))
            raw = tuple(term("at", int(i)) for i in self.columns[:raw_count])
            near = (n for n in reversed(subterms(site.node)) if n.kind in kinds
                    and n.op not in ("combine", "choose", "scalar", "lookup"))
            pool = tuple(dict.fromkeys((*fresh, *known, *islice(near, 6), *raw)))
            key = context.role, site.path, site.node.kind
            state = self.partials.get(key)
            if state is None:
                state = docking.State()
                self.partials[key] = state
                self.counts["partial_opportunities_created"] += 1
                if len(self.partials) > 24:
                    self.partials.popitem(last=False)
            else:
                self.partials.move_to_end(key)
                self.counts["partial_opportunities_resumed"] += 1
            if site.key:
                operator = "associative"
            elif site.predicate or self.task == "boolean":
                operator = "logical"
            else:
                operator = "conditional" if self.conditional and self.iteration % 3 != 0 else "arithmetic"
            with self.budget.phase("semantic_docking"):
                if operator == "conditional" and self.iteration % 2 == 0:
                    gates = self.frontier.take_gates(16, channel="conditional")
                    candidates = docking._conditional(context, pool, 0, True, 3, self.counts, candidates=gates)
                    self.counts["continued_gate_candidates"] += len(gates)
                else:
                    candidates = docking.moves(context, pool, state, directed=self.inversion, family=operator,
                                               budget=3, counters=self.counts)
            core = [*candidates, *core]
        return core[:limit]

    def site(self, root):
        errors = loss_values(self.task, self.py, self.pilot.current)
        pending = [((), root, None, False)]
        choices, weights = [], []
        while pending:
            path, node, rows, additive = pending.pop()
            n = len(errors) if rows is None else len(rows)
            if n < 2 * MIN_ROWS:
                continue
            weight = (float(np.sum(errors if rows is None else errors[rows])) + .5)
            options = [(Site(path, node, additive), 1.)]
            if node.op == "choose":
                options.append((Site(path + (0,), node.args[0], additive, predicate=True), .7))
                mask = self.pilot.value(node.args[0], rows)
                for i, gate in ((1, mask), (2, ~mask)):
                    pending.append((path + (i,), node.args[i], np.flatnonzero(gate) if rows is None else rows[gate],
                                    additive))
            elif node.op == "combine":
                pending.extend((path + (i,), arg, rows, True) for i, arg in enumerate(node.args))
            elif node.op == "lookup":
                options.append((Site(path + (0,), node.args[0], additive, key=True), .25))
                if node.args[0].op == "key" and node.args[0].args[0].kind in NUMERIC:
                    nested = node.args[0].args[0]
                    options.append((Site(path + (0, 0), nested, fallback=True), .10))
            for candidate, proportion in options:
                choices.append(candidate)
                weights.append(proportion * weight * (4 if not candidate.path else 1)
                               / (1 + self.tried[candidate.path]) ** .55)
        if not choices:
            return None
        array = np.asarray(weights)
        return choices[int(self.rng.choice(len(choices), p=array / array.sum()))]

    def fit_partition(self, size):
        size = min(size, len(self.y[0]))
        if size not in self.fit_partitions:
            if size == len(self.y[0]):
                x, y = self.x[0], self.y[0]
            else:
                rows = self.sample.prefix(size)
                x, y = self.x[0][rows], self.y[0][rows]
            self.fit_partitions[size] = Partition(x, capacity=6 * 1024**2), y
        return self.fit_partitions[size]

    def rotate(self):
        if not self.fit_full and self.sample.advance():
            for partition, _ in self.fit_partitions.values():
                self.cache_reports.update(partition.stats)
            self.counts["observation_rotations"] += 1
            self.contexts.clear()
            self.fit_partitions.clear()
            self.pilot, self.py = self.fit_partition(512)

    def context(self, site, root, size):
        partition, y = self.fit_partition(size)
        current = self.contexts.get(partition)
        if current is not None and current.site == site and current.root == root:
            self.counts["context_hits"] += 1
            return current
        with self.budget.phase("local_context"):
            if partition.current_root != root:
                partition.reset(root)
            current = LocalRequirement(site, root, partition.x, y, partition.current, self.task,
                                       partition, exhaustive=size > 512, compiled=self.compiled,
                                       updates=2 if size <= 2048 else 3)
            self.contexts[partition] = current
            self.counts["context_builds"] += 1
        return current

    def screen(self, member, site, item):
        context = self.context(site, member.root, 512)
        context.surrogates.clear()
        channel = "root" if not site.path else context.role
        pending_key = channel, site.node.kind, site.node.width, site.key, site.fallback
        with self.budget.phase("hypothesis_generation"):
            if site.consolidation is not None:
                moves = self.reconstructions(site, context)
            elif item.kind == "ordinary":
                moves = self.pending_ordinary.pop(pending_key, None)
                if moves is None:
                    moves = self.frontier.moves(site, self.task, conditional=self.conditional,
                                                limit=BATCH, channel=channel)
                for move in moves:
                    for source in self.move_operands(move):
                        if isinstance(source, Expr):
                            for node in subterms(source):
                                template = self.frontier.template_origin(node)
                                if template is not None:
                                    ref = self.library._templates.get(template.identity)
                                    if ref is not None:
                                        self.operands.remember(node, ref)
            else:
                moves = self.priority(site, context, BATCH)
                if self.revisit or item.runs == 0:
                    special = "refit" if site.node.op == "lookup" else "constant"
                    if not (site.predicate or site.key or site.fallback):
                        moves = [Move(special), *moves]
                    self.revisit = False
        results = {}
        seen = self.seen
        with self.budget.phase("pilot_fitting"):
            for index, move in enumerate(moves):
                signature = self.sample.generation, member.identifier, site.path, move
                if signature in seen:
                    self.counts["repeated_contextual_investigations"] += 1
                    continue
                if len(seen) >= 2048:
                    seen.popitem(last=False)
                if not self.budget.available(.11):
                    if item.kind == "ordinary":
                        self.pending_ordinary[pending_key] = moves[index:]
                    break
                seen[signature] = None
                self.counts["generated_" + move.method] += 1
                self.counts[item.kind + "_screened"] += 1
                started = process_time()
                self.counts["fit_observations"] += len(context.y)
                try:
                    candidate = context.fit(move)
                except (ValueError, FloatingPointError, OverflowError):
                    self.counts["invalid_fitted_bindings"] += 1
                    continue
                cpu = process_time() - started
                self.construction.record(context, move, "attempts")
                self.construction.record(context, move, "fitting_cpu", cpu)
                self.feedback(context, move, "evaluated", cpu=cpu)
                if (candidate is None or candidate == site.node
                        or (candidate.kind, candidate.width) != (site.node.kind, site.node.width)):
                    continue
                self.counts["mathematical_arguments"] += mathematical_arguments(move, candidate)
                self.counts["fitted_" + move.method] += 1
                self.construction.record(context, move, "constructed")
                rank = context.quality(candidate) + 1e-6 * candidate.units
                if not np.isfinite(rank):
                    self.counts["invalid_numeric_outputs"] += 1
                    continue
                key = context.signature(candidate).fingerprint()
                if not site.path:
                    if self.semantic_generation != self.sample.generation:
                        self.semantic_generation = self.sample.generation
                        self.semantic_behaviors.clear()
                    if len(self.semantic_behaviors) < 8192:
                        self.semantic_behaviors.add(key)
                current = results.get(key)
                if current is None or current[0] > rank:
                    results[key] = rank, move, candidate
                else:
                    self.counts["duplicate_pilot_behaviors"] += 1
        ranked = sorted(results.values(), key=lambda item: item[0])
        for _, move, _ in ranked[:SHORTLIST]:
            self.counts["shortlisted_" + move.method] += 1
            self.feedback(context, move, "shortlisted")
        return context, ranked[:SHORTLIST]

    def refine(self, context, move, expression, *, promising):
        total = len(self.y[0])
        if total <= 512 or move.method == "substitute" or (move.plan and move.plan.expression is not None):
            return expression
        analytical = move.method in ("affine", "affine_extend")
        if self.fit_full:
            stages = (total,)
        else:
            gain = context.baseline - context.quality(expression)
            threshold = .08 if analytical else .03
            if (analytical or not promising) and gain > threshold * max(context.baseline, 1e-8):
                return expression
            stages = (min(total, 2048), min(total, 8192))
        moments = None
        if analytical and not self.fit_full:
            moments = AffineMoments()
            moments.add(context.value(move.source), context.scalar_target(residual=move.method == "affine_extend"))
        for size in dict.fromkeys(stages):
            if not self.budget.available(.14):
                break
            with self.budget.phase("progressive_fitting"):
                newer = self.context(context.site, context.root, size)
                if moments is not None and size < total:
                    start = len(context.y)
                    values = newer.value(move.source)[start:]
                    target = newer.scalar_target(residual=move.method == "affine_extend")[start:]
                    moments.add(values, target)
                    a, b = moments.fit()
                    new = term("affine", move.source, a, b) if a else term("scalar", b)
                    if move.method == "affine_extend":
                        new = term("combine", context.site.node, new)
                    self.counts["fit_observations"] += len(target)
                    self.counts["affine_prefix_reused_rows"] += start
                else:
                    new = newer.fit(move)
                    self.counts["fit_observations"] += len(newer.y)
                self.counts["fit_looks_" + str(size)] += 1
            if new is None:
                break
            self.counts["mathematical_arguments"] += mathematical_arguments(move, new)
            new_values = np.asarray(context.value(new), dtype=float)
            change = np.mean(np.abs(new_values - context.value(expression)))
            scale = max(.01, float(np.mean(np.abs(new_values))))
            expression = new
            if change < .18 * scale or size == total:
                break
            context = newer
        return expression

    def comparison_partition(self, block):
        key = block.start, block.stop
        if key not in self.comparison_partitions:
            self.comparison_partitions[key] = Partition(self.comparative[0][block], capacity=2 * 1024**2)
        return self.comparison_partitions[key]

    def compare(self, member, site, move, expression):
        program = replace(member.root, site.path, expression)
        if program == member.root:
            return None
        with self.budget.phase("execution_preparation"):
            reference = self.plan(member.root)
            prepared = self.plan(program)
        size = prepared.size_bytes
        structure = move.method in ("conditional", "split", "specialize", "affine_gate", "affine_branches")
        tolerance = 0.
        anchor = None

        def block_values(block):
            nonlocal anchor
            partition = self.comparison_partition(block)
            profiles = partition.stats["native_profile_executions"]
            prior, prior_cost = partition.reference(member.root, plan=reference, reuse=self.reuse_evidence)
            changed_profiles = partition.stats["native_profile_executions"] - profiles
            self.counts["comparison_reference_rows"] += changed_profiles * len(prior)
            output, _, cost = partition.measure(member.root, site.path, expression, program, plan=prepared,
                                                reuse=self.reuse_evidence)
            targets = self.comparative[1][block]
            if block.stop == self.anchor_size and block.start == 0:
                anchor = measured_metrics(output, targets, self.task, size, cost)
            differences = loss_values(self.task, targets, output).astype(float)
            differences -= loss_values(self.task, targets, prior)
            return differences, .002 * (cost - prior_cost)

        with self.budget.phase("paired_comparative"):
            compared = paired_compare(block_values, len(self.comparative[1]), policy=self.verification,
                                      reject_threshold=tolerance,
                                      offset=.02 * (size - reference.size_bytes) / 65536,
                                      stop=lambda: not self.budget.available(.09))
            self.counts["comparative_observations"] += compared.observations
            self.counts["comparative_stages"] += compared.stages
            self.counts["comparative_" + compared.decision] += 1
            if compared.complete:
                self.counts["comparative_full"] += 1
            elif compared.decision != "ambiguous":
                self.counts["comparative_early_" + compared.decision] += 1
            if not compared.observations or (not compared.complete and compared.decision != "favorable"):
                return None
            if anchor is None:
                block_values(slice(0, self.anchor_size))
                self.counts["anchor_observations"] += self.anchor_size
        advantage = (anchor["size_bytes"] <= .90 * member.anchor["size_bytes"]
                     or anchor["estimated_us"] <= .90 * member.anchor["estimated_us"])
        opportunity = "lower deployed cost" if advantage else None
        if opportunity is None and compared.changed >= 12 and structure:
            opportunity = "routed specialization"
        if compared.mean >= -TOLERANCE:
            return None
        return Proposal(move, expression, program, anchor, compared, opportunity)

    def plan(self, root):
        plan = self.compiled_refs.get(root)
        if plan is None:
            plan = compile_native(root)
            if len(self.compiled_refs) >= 24:
                self.compiled_refs.pop(next(iter(self.compiled_refs)))
            self.compiled_refs[root] = plan
            self.counts["native_lowerings"] += 1
        else:
            self.counts["native_plan_hits"] += 1
        return plan

    def complete(self, root, split):
        plan = self.plan(root)
        x, y = split
        outputs, cost = plan.run(x, profile=True)
        return measured_metrics(outputs, y, self.task, plan.size_bytes, cost)

    def promotion_metrics(self, root):
        with self.budget.phase("promotion_verification"):
            start = perf_counter()
            result = self.complete(root, self.promotion)
            self.mean_promotion_time = .7 * self.mean_promotion_time + .3 * (perf_counter() - start)
            self.counts["promotion_attempts"] += 1
            self.counts["promotion_observations"] += len(self.promotion[1])
        return result

    def refresh(self, now):
        if not self.consolidation_only:
            self.agenda.add(("ordinary",), "ordinary", None, now, expected=1.)
            if not self.ordinary_only:
                self.agenda.add(("priority",), "priority", None, now)
            self.sync_language()
        if self.consolidation_enabled and self.structure_root != self.current.root:
            with self.budget.phase("consolidation_discovery"):
                self.structure_root = self.current.root
                self.structure = tuple(consolidation.opportunities(
                    self.current.root, limit=None, scope=self.consolidation_scope, stats=self.counts))
                direct = tuple(g for g in self.structure if g.exact or g.kind == "normalization")
                general = tuple(g for g in self.structure if not (g.exact or g.kind == "normalization"))
                self.direct_groups = len(direct)
                self.structure = direct + general
                self.direct_cursor = 0
        if self.structure:
            self.agenda.add(("consolidation",), "consolidation", None, now, expected=1.)
        else:
            self.agenda.remove(("consolidation",))

    def reconstructions(self, site, context):
        group = site.consolidation
        direct = [p for p in consolidation.plans(group) if p.expression is not None]
        if direct and self.serving_direct:
            return [Move("consolidate", plan=p) for p in direct]
        sketch = self.frontier.moves(Site((), group.group), self.task, limit=6, channel="consolidation")
        plans = []
        for move in sketch:
            source = move.source
            if isinstance(source, Expr) and source.kind in NUMERIC | {"bool"}:
                method = "affine_behavior" if self.task == "mse" and source.kind in NUMERIC else "lookup_behavior"
                plans.append(consolidation.Plan(method, source))
            elif move.method == "affine_joint":
                plans.append(consolidation.Plan("joint_behavior", source))
        if not self.ordinary_only:
            operands = self.operands.sample(context, NUMERIC, 8, directed=True)
            joint = consolidation.semantic_plans(group, context, operands, directed=self.docking, counters=self.counts)
            self.counts["consolidation_semantic_proposals"] += len(joint)
            plans.extend(joint)
            plans.extend(consolidation.plans(group))
        moves = [Move("consolidate", p.source, guard=p.gate, plan=p) for p in dict.fromkeys(plans)]
        self.counts["consolidation_reconstructions_proposed"] += len(moves)
        return moves[:BATCH]

    def queue_promotion(self):
        if self.current.root != self.protected.root:
            self.agenda.add(("promotion",), "promotion", self.current, self.clock(),
                            revision=self.current.identifier, expected=1.)

    def promote(self):
        member = self.current
        if member.root == self.protected.root:
            return 0.
        evidence = self.promotion_metrics(member.root)
        gain = self.verified["objective"] - evidence["objective"]
        if gain <= TOLERANCE:
            return 0.
        self.protected, self.verified = member, evidence
        self.counts["promotions"] += 1
        edit = self.edits_index.get(member.identifier)
        if edit is not None:
            edit["promoted"] = True
        with self.budget.phase("language_maintenance"):
            self.library.retain(member.root, self.name)
            for node, ref in self.operands.provenance(subterms(member.root)).items():
                if (ref.identity, node) in self.promoted_sources:
                    continue
                self.promoted_sources[ref.identity, node] = member.identifier
                self.resources.setdefault(ref.identity, (ref, Counter()))[1]["promoted"] += 1
                self.library.feedback((ref,), (self.task, "prediction"), stage="accepted", gain=gain)
        return gain

    def observe(self, member, child, site, proposal, item):
        move, changed = proposal.move, proposal.expression
        self.counts["accepted_" + move.method] += 1
        self.counts["accepted_" + move.transformation] += 1
        if site.consolidation:
            self.counts["consolidation_accepted"] += 1
        active = set(subterms(changed))
        lineage = self.move_operands(move)
        used = tuple(dict.fromkeys(node for node in lineage if node in active))
        learned = [(node, ref) for node, ref in self.operands.provenance(lineage).items() if node in active]
        if learned:
            self.counts["edits_with_acquired_operand"] += 1
        if len(learned) > 1:
            self.counts["edits_with_multiple_acquired_operands"] += 1
        if move.method == "affine_branches":
            self.counts["coordinated_conditionals_accepted"] += 1
        for n in used:
            if n.kind in NUMERIC | {"bool"} and n.op not in ("at", "read", "const", "scalar", "flag"):
                self.operands.remember(n)
                self.frontier.remember(n)
        template = next((ref.template for _, ref in learned if ref.template is not None), None)
        for _, ref in learned:
            self.resources.setdefault(ref.identity, (ref, Counter()))[1]["accepted"] += 1
        if template is not None:
            self.counts["accepted_template_edit"] += 1
        if self.abstract:
            evidence = list(used)
            if move.method == "affine_branches" and changed.op == "choose":
                evidence.insert(0, changed)
            if site.consolidation:
                evidence.extend(n for n in reversed(subterms(changed)) if n.kind in NUMERIC)
            evidence = tuple(dict.fromkeys(n for n in evidence if n.op not in ("at", "read", "scalar", "const", "flag")))
            if evidence:
                source = "consolidation" if site.consolidation else "developed"
                self.witnesses.append((evidence[:8], child.identifier, 0, source))
                self.witness_revision += 1
                self.agenda.add(("abstraction",), "abstraction", None, self.clock(),
                                revision=self.witness_revision)
        group = site.consolidation
        edit = {"wall_seconds": self.wall(), "cpu_seconds": self.cpu(),
                "family": move.method, "transformation": move.transformation, "path": site.path,
                "before": member.anchor, "after": proposal.anchor, "id": child.identifier,
                "parent": member.identifier, "trajectory": 0, "promoted": False,
                "opportunity": proposal.opportunity, "paired": proposal.comparison.as_dict(),
                "old_operator": site.node.op, "new_operator": changed.op, "operation_family": family(move),
                "template": None if template is None else {"prototype": to_data(template.prototype),
                                                            "formulas": template.formulas,
                                                            "witness_sources": template.witness_sources},
                "consolidation": None if group is None else {"method": move.plan.method, "opportunity": group.kind,
                    "group_size": len(consolidation._bounds(group.group)), "exact_group": group.exact},
                "constructed_sources": [to_data(n) for n in used],
                "acquired_operands": [to_data(n) for n, _ in learned],
                "composition": to_data(changed) if move.method == "affine_branches" else None}
        if group is not None or proposal.comparison.mean >= -TOLERANCE:
            edit.update(original=to_data(site.node), replacement=to_data(changed))
        self.edits.append(edit)
        self.edits_index[child.identifier] = edit

    def generalize(self):
        with self.budget.phase("abstraction"):
            for _ in range(min(4, len(self.witnesses))):
                nodes, identifier, lineage, source = self.witnesses.popleft()
                self.library.language.observe(nodes, self.name, source=source, investigation=(self.name, identifier),
                                              lineage=(self.name, lineage))
        return "promising" if self.witnesses else "resolved"

    def rollback(self):
        if self.current.root != self.protected.root:
            self.current = Revision(self.current.identifier + 1, self.protected.root, self.protected.anchor)
            self.agenda.remove(("promotion",))
            self.counts["rollbacks"] += 1

    def coverage(self):
        return self.frontier.snapshot() | {
            "distinct_root_behaviors_on_current_sample": len(self.semantic_behaviors),
            "semantic_sample_generation": self.semantic_generation,
            "repeated_contextual_investigations": self.counts["repeated_contextual_investigations"],
        }

    def checkpoint(self, scheduled, on_checkpoint=None, *, emit=True):
        root = self.protected.root
        with self.budget.phase("checkpoint_validation"):
            validation = self.complete(root, (self.x[2], self.y[2]))
            fit = self.complete(root, (self.x[0], self.y[0]))
            if self.best is None or validation["objective"] < self.best[2]["objective"]:
                self.best = root, self.verified, validation
            history = {"wall_seconds": self.wall(), "cpu_seconds": self.cpu(), "scheduled": scheduled,
                       "score": self.verified, "validation": validation, "fit": fit,
                       "id": self.protected.identifier, "current_id": self.current.identifier,
                       "developing": self.current.anchor, "population": 1, "units": self.iteration,
                       "library_terms": len(self.library), "abstractions": len(self.library.language.templates),
                       "accepted": len(self.edits), "program": to_data(root),
                       "developing_program": to_data(self.current.root),
                       "selected_program": to_data(self.best[0]), "coverage": self.coverage(),
                       "counts": dict(self.counts), "peak_rss_mib": peak_rss(),
                       "phases": self.timings()}
            if emit:
                self.history.append(history)
        if on_checkpoint is not None:
            with self.budget.phase("checkpoint_serialization"):
                self.elapsed_cpu, self.elapsed_wall = self.cpu(), self.wall()
                on_checkpoint(history)
        return history

    def timings(self):
        return {name: {clock: self.previous_phases.get(name, {}).get(clock, 0.)
                       + self.budget.phases.get(name, {}).get(clock, 0.) for clock in ("cpu", "wall")}
                for name in self.previous_phases.keys() | self.budget.phases.keys()}

    def develop(self, member, site, item):
        context, choices = self.screen(member, site, item)
        best = None
        for index, (_, move, pilot) in enumerate(choices):
            if not self.budget.available(.14):
                break
            try:
                expression = self.refine(context, move, pilot, promising=index == 0)
            except (ValueError, FloatingPointError, OverflowError):
                expression = pilot
            self.counts["verified_" + move.method] += 1
            acquired_operands = self.operands.provenance(self.move_operands(move))
            if acquired_operands:
                self.counts["comparisons_with_acquired_operands"] += 1
            if len(acquired_operands) > 1:
                self.counts["comparisons_with_multiple_acquired_operands"] += 1
            start = process_time()
            compared = self.compare(member, site, move, expression)
            self.construction.record(context, move, "verification_cpu", process_time() - start)
            if compared is not None and (best is None or compared.comparison.mean < best.comparison.mean):
                best = compared
        if best is None:
            return 0.
        self.current = child = Revision(member.identifier + 1, best.root, best.anchor)
        self.observe(member, child, site, best, item)
        # Exact replay preserves the AST's floating point reduction order.
        self.pilot.reset(child.root)
        self.queue_promotion()
        gain = -best.comparison.mean
        self.construction.record(context, best.move, "verified_gain", gain)
        return gain

    def investigate(self, item):
        if item.kind == "abstraction":
            return 0., self.generalize()
        if item.kind == "promotion":
            return self.promote(), "resolved"
        member = self.current
        if item.kind == "consolidation":
            self.serving_direct = self.direct_cursor < self.direct_groups
            if self.serving_direct:
                group = self.structure[self.direct_cursor]
                self.direct_cursor += 1
            else:
                group = self.structure[self.consolidation_cursor % len(self.structure)]
                self.consolidation_cursor += 1
            site = Site(group.path, group.node, group.additive, consolidation=group)
            self.counts["consolidation_attempts"] += 1
        else:
            with self.budget.phase("site_selection"):
                if self.pilot.current_root != member.root:
                    self.pilot.reset(member.root)
                root = Site((), member.root)
                # Keep the root cursor advancing when local sites are available.
                root_service = item.kind == "ordinary" and item.runs % 4 != 3
                site = root if root_service else self.site(member.root) or root
                self.tried[site.path] += 1
        gain = self.develop(member, site, item)
        self.counts["development_work_units"] += 1
        self.rotate()
        return gain, "promising"

    def knowledge_report(self, returned):
        active = set(subterms(returned))
        deployed = Counter(identity for identity, node in self.promoted_sources if node in active)
        report, totals = [], Counter(stored_initial=self.initial_language,
                                     inspected=self.counts["language_definitions_inspected"],
                                     compatible_retrieved=self.counts["language_compatible_retrieved"])
        for index, (identity, (ref, counts)) in enumerate(self.resources.items(), start=1):
            counts = dict(counts) | {"deployed": deployed[identity]}
            totals.update(counts)
            report.append({"id": index, "prototype": to_data(ref.prototype),
                           "template": ref.template is not None, "counts": counts})
        return {"totals": dict(totals), "resources": report}

    def run(self, *, work_units=None, checkpoints=(), callback=None):
        start_work = self.iteration
        if self.current is None:
            with self.budget.phase("initialization"):
                root = fit_constant(self.task, self.y[0]) if self.initial_program is None else self.initial_program
                self.counts["initial_fit_observations"] += len(self.y[0]) if self.initial_program is None else 0
                anchor = self.complete(root, tuple(a[:self.anchor_size] for a in self.comparative))
                self.current = self.protected = Revision(0, root, anchor)
                self.verified = self.promotion_metrics(root)
        if self.best is None:
            self.checkpoint(0., callback if checkpoints else None)
        if checkpoints:
            prior = {row["scheduled"] for row in self.history}
            targets = (tick for tick in sorted(set(checkpoints)) if tick not in prior)
        elif work_units is None:
            duration = self.budget.cpu_seconds or self.budget.seconds
            targets = (self.cpu_offset + duration * f for f in CHECKPOINTS)
        else:
            targets = ()
        ticks = iter(targets)
        tick = next(ticks, None)
        termination = None
        while self.budget.available(max(.19, 3 * self.mean_promotion_time + .09)):
            if work_units is not None and self.iteration - start_work >= work_units:
                termination = "work budget"
                break
            if tick is not None and self.cpu() >= tick:
                self.checkpoint(tick, callback)
                tick = next(ticks, None)
            self.iteration += 1
            with self.budget.phase("scheduler"):
                now = self.clock()
                self.refresh(now)
                item = self.agenda.entries.get(("ordinary",)) if self.iteration % 4 == 1 else None
                item = item or self.agenda.choose(now)
            if item is None:
                termination = "agenda exhausted"
                break
            gain, status = self.investigate(item)
            ended = now + .008 if self.deterministic else self.clock()
            with self.budget.phase("agenda_update"):
                self.agenda.finish(item, now, ended, gain, status)
        final_label = "final"
        if checkpoints and tick is not None and self.cpu() + .5 >= tick:
            final_label = tick
        if work_units is None:
            self.checkpoint(final_label, callback)
            best, record = self.best, self.history[-1]
        else:
            starting_best = self.best
            record = self.checkpoint(final_label, emit=False)
            best, self.best = self.best, starting_best
        self.counts["proposal_batches"] = self.iteration
        self.elapsed_cpu, self.elapsed_wall = self.cpu(), self.wall()
        return {"program": best[0], "history": self.history.copy(), "last_checkpoint": record,
                "edits": self.edits.copy(), "metrics": {"score": best[1], "validation": best[2]},
                "phases": self.timings(), "coverage": self.coverage(),
                "counts": dict(self.counts), "library": self.library.snapshot(),
                "abstractions": self.library.language.snapshot(),
                "development": {"mode": "single", "protected": self.protected.identifier,
                                "current": self.current.identifier},
                "agenda": self.agenda.summary(), "knowledge": self.knowledge_report(best[0]),
                "composition": {"pending_states": len(self.partials), "stored_operands": len(self.operands.entries),
                                "coordinated_edits": sum(bool(e["composition"]) for e in self.edits)},
                "split_rows": {"fit": len(self.y[0]), "comparative": len(self.comparative[1]),
                               "promotion": len(self.promotion[1]), "validation": len(self.y[2])},
                "abstraction_counts": dict(self.library.language.stats),
                "operation_families": self.construction.snapshot(),
                "language_activation": dict(self.library.activation_stats),
                "incremental": {"working_previous_generations": dict(self.cache_reports),
                                "working": {size: part.report() for size, (part, _) in self.fit_partitions.items()},
                                "comparative": {str(k): p.report() for k, p in self.comparison_partitions.items()}},
                "termination": termination or self.budget.termination,
                "wall_seconds": self.elapsed_wall, "cpu_seconds": self.elapsed_cpu, "peak_rss_mib": peak_rss()}


def learn_approx(x_splits, y_splits, library=None, *, task="categorical", seconds=30., cpu_seconds=None,
                 seed=59, started=None, name=None, conditional=True, abstract=True, compiled=True,
                 consolidation=True, inversion=True, retrieval="selective", initial_program=None,
                 consolidation_only=False, population=4, development="greedy", verification="reject",
                 evidence_policy=None, consolidation_scope="global", docking=True, reuse_evidence=True,
                 ordinary_only=False, session=None, work_units=None, checkpoints=(), on_checkpoint=None):
    """Learn on fit, score, validation and optionally explicit promotion arrays."""
    if development != "greedy":
        raise ValueError("v8.5 develops one program. Use frozen earlier source for population experiments.")
    if work_units is not None and (work_units < 1 or checkpoints):
        raise ValueError("Fixed-work replay expects positive work and no timed checkpoints")
    if started is None:
        warmup()
    budget = SearchBudget(seconds, started, cpu_seconds)
    if cpu_seconds is not None and cpu_seconds <= 0:
        raise ValueError("Expected a positive CPU allowance")
    if evidence_policy not in (None, "progressive", "fit_only", "full"):
        raise ValueError("Unknown fitting policy")
    if evidence_policy in ("full", "fit_only"):
        verification = "full"
    if verification not in ("reject", "full", "two_sided"):
        raise ValueError("Unknown verification policy")
    if consolidation_scope not in ("local", "global"):
        raise ValueError("Unknown consolidation scope")
    if task not in ("categorical", "boolean", "mse", "mae") or seconds <= 0:
        raise ValueError("Expected a positive budget and a supported prediction loss")
    if len(x_splits) not in (3, 4) or len(x_splits) != len(y_splits):
        raise ValueError("Pass fitting, scoring, validation, and optionally independent promotion partitions")
    x_splits = tuple(np.asarray(x) for x in x_splits)
    dtype = np.bool_ if task == "boolean" else np.float64
    y_splits = tuple(np.asarray(y, dtype=dtype) for y in y_splits)
    if any(not len(y) or len(x) != len(y) for x, y in zip(x_splits, y_splits, strict=True)):
        raise ValueError("Each data partition must contain aligned observations and targets")
    if task == "categorical":
        if any(y.ndim != 2 or y.shape[1] != y_splits[0].shape[1] for y in y_splits):
            raise ValueError("Categorical requirements expect a consistent probability-vector width")
        if any(y.shape[1] < 2 or not np.isfinite(y).all() or np.any(y < 0) or
               not np.allclose(y.sum(axis=1), 1.) for y in y_splits):
            raise ValueError("Each categorical target must be a probability vector")
    elif any(y.ndim != 1 for y in y_splits):
        raise ValueError("Boolean and scalar requirements expect one target per row")
    if task in ("mse", "mae") and any(not np.isfinite(y).all() for y in y_splits):
        raise ValueError("Scalar targets must be finite")
    options = dict(conditional=conditional, abstract=abstract, compiled=compiled,
                   consolidation_enabled=consolidation, inversion=inversion, retrieval=retrieval,
                   initial_program=initial_program, consolidation_only=consolidation_only,
                   verification=verification, fit_full=evidence_policy == "full",
                   consolidation_scope=consolidation_scope, docking=docking, reuse_evidence=reuse_evidence,
                   ordinary_only=ordinary_only, deterministic=work_units is not None)
    name = name or task
    configuration = task, seed, name, options
    session = LearningSession() if session is None else session
    if session.search is None:
        library = Library() if library is None else library
        session.search = ApproximateSearch(x_splits, y_splits, library, task, seed, budget, name, **options)
        session.configuration = configuration
        session.observations = partition_keys(x_splits, y_splits)
    else:
        if library is not None or configuration != session.configuration:
            raise ValueError("Resume with the same learning options and its stored language")
        if len(y_splits[0]) < session.fit_rows or (
            partition_keys(x_splits, y_splits, session.fit_rows) != session.observations
        ):
            raise ValueError("A resumed session requires unchanged observations or an append-only fitting split")
        appended = len(y_splits[0]) > session.fit_rows
        with budget.phase("checkpoint_reconstruction"):
            session.search.rebind(x_splits, y_splits, budget, appended=appended)
            if appended:
                session.observations = partition_keys(x_splits, y_splits)
    session.fit_rows = len(y_splits[0])
    callback = None if on_checkpoint is None else lambda record: on_checkpoint(record, session)
    return session.search.run(work_units=work_units, checkpoints=checkpoints, callback=callback)
