"""Objective-verified local optimization of executable programs."""

from collections import Counter
from time import perf_counter, process_time

import numpy as np

from . import consolidation, fitting
from .acquisition import EvidenceAcquisition
from .completion import fit_constant
from .construction import Hypotheses
from .context import InvestigationSites
from .knowledge import LanguageDevelopment, Operands
from .native import warmup as warm_native
from .proposal import COORDINATED_BRANCHES, family, move_operands
from .representation import to_data
from .verification import Verification
from .workflow import Assessment, Budget, Investigation, Program, Task, peak_rss, train

CHECKPOINTS = (.2, .5, .8)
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


class ApproximatePolicy:
    """Provide evidence and development work for approximate learning."""

    def __init__(self, state, *, seed=59,
                 conditional=True, abstract=True, compiled=True, consolidation_enabled=True,
                 inversion=True, retrieval="selective", initial_program=None,
                 consolidation_only=False,
                 verification="reject", fit_full=False, consolidation_scope="global",
                 docking=True, reuse_evidence=True, ordinary_only=False,
                 checkpoints=(), callback=None):
        self.state = state
        budget = self.budget = state.budget
        if budget.work is not None and (budget.work < 1 or checkpoints):
            raise ValueError("Fixed-work replay expects positive work and no timed checkpoints")
        if verification not in ("reject", "full", "two_sided"):
            raise ValueError("Unknown verification policy")
        if consolidation_scope not in ("local", "global"):
            raise ValueError("Unknown consolidation scope")
        declaration = state.task
        self.task = task = declaration.objective
        x, y = self.x, self.y = observations(declaration)
        state.goals = (Program(declaration.kinds[0], y),)
        self.goal = state.goals[0]
        self.consolidation_only, self.ordinary_only = consolidation_only, ordinary_only
        self.work_units, self.callback = budget.work, callback
        self.explicit_checkpoints = bool(checkpoints)
        self.edits, self.history, self.edits_index = [], [], {}
        self.counts = Counter()
        working, order, rng = (np.random.default_rng(n) for n in np.random.SeedSequence(seed).spawn(3))
        self.verifier = Verification(x, y, order, task, budget, self.counts,
                                     policy=verification, reuse_evidence=reuse_evidence)
        operands = Operands()
        shape = x[0].shape[1:]
        self.hypotheses = Hypotheses(task, shape, rng, operands, self.counts, budget,
                                     conditional=conditional, docking=docking, inversion=inversion,
                                     ordinary_only=ordinary_only)
        self.language = LanguageDevelopment(state.language, self.hypotheses.frontier, operands, rng, shape,
                                            task, declaration.name or task, budget, self.counts,
                                            abstract=abstract, retrieval=retrieval)
        self.sites = InvestigationSites(task, rng, budget, self.counts,
                                        consolidation_enabled=consolidation_enabled,
                                        consolidation_scope=consolidation_scope)
        self.mean_promotion_time = .006
        self.evidence = state.evidence["fitting"] = EvidenceAcquisition(
            x[0], y[0], task, working, budget, self.counts,
            plan=self.verifier.plan, compiled=compiled, fit_full=fit_full)
        state.evidence.update(verification=self.verifier, witnesses=self.language.witnesses,
                              operands=operands, frontier=self.hypotheses.frontier)
        self.initial_program = initial_program
        if self.explicit_checkpoints:
            targets = sorted(set(checkpoints) - {0.})
        elif self.work_units is None:
            duration = budget.cpu_seconds or budget.seconds
            targets = (duration * fraction for fraction in CHECKPOINTS)
        else:
            targets = ()
        self.ticks = iter(targets)
        self.tick = next(self.ticks, None)

    def initialize(self):
        with self.budget.phase("initialization"):
            root = self.initial_program
            if root is None:
                root = fit_constant(self.task, self.y[0])
                self.counts["initial_fit_observations"] += len(self.y[0])
            anchor = self.verifier.evaluate(root, tuple(a[:self.verifier.anchor_size] for a in self.verifier.comparative))
            self.engine.commit(self.goal, Assessment(root=root, anchor=anchor, rank=anchor["objective"]))
            self.engine.promote(self.goal, self.promotion_metrics(root))
        self.checkpoint(0., 0, self.callback if self.explicit_checkpoints else None)

    @property
    def library(self):
        return self.state.language

    def promotion_metrics(self, root):
        with self.budget.phase("promotion_verification"):
            start = perf_counter()
            result = self.verifier.evaluate(root, self.verifier.promotion)
            self.mean_promotion_time = .7 * self.mean_promotion_time + .3 * (perf_counter() - start)
            self.counts["promotion_attempts"] += 1
            self.counts["promotion_observations"] += len(self.verifier.promotion[1])
        return result

    def offers(self, offer):
        edit = Investigation(self.edit_hypotheses, self.apply_edit, expected=1.,
                             derive=self.edit_requirement, verify=self.verify_edit)
        if not self.consolidation_only:
            offer("ordinary", edit)
            if not self.ordinary_only:
                offer("priority", Investigation(edit.observe, edit.apply, derive=edit.derive, verify=edit.verify))
            self.language.sync()
        has_groups = self.sites.refresh_consolidation(self.goal.current.root, consolidation.opportunities)
        offer("consolidation", edit if has_groups else None)

    def inspect_promotion(self, _item, _iteration):
        root = self.goal.current.root
        if root != self.goal.protected.root:
            return self.promotion_metrics(root)

    def promote(self, evidence, _offer):
        gain = self.engine.promote(self.goal, evidence) if evidence is not None else 0.
        if gain == 0.:
            return 0., "resolved"
        member = self.goal.protected
        self.counts["promotions"] += 1
        edit = self.edits_index.get(member.identifier)
        if edit is not None:
            edit["promoted"] = True
        with self.budget.phase("language_maintenance"):
            self.engine.retain(self.goal)
            self.language.credit(member, gain)
        return gain, "resolved"

    def record_edit(self, member, child, site, proposal, offer):
        move, changed = proposal.move, proposal.expression
        self.counts["accepted_" + move.method] += 1
        self.counts["accepted_" + move.transformation] += 1
        if site.consolidation:
            self.counts["consolidation_accepted"] += 1
        used, learned, template, witness_revision = self.language.observe(move, changed, site, child.identifier)
        if witness_revision is not None:
            offer("abstraction", Investigation(apply=self.language.generalize, revision=witness_revision))
        group = site.consolidation
        edit = {"wall_seconds": self.budget.elapsed(), "cpu_seconds": self.budget.cpu_elapsed(),
                "family": move.method, "transformation": move.transformation, "path": site.path,
                "before": member.anchor, "after": proposal.anchor, "id": child.identifier,
                "parent": member.identifier, "promoted": False,
                "opportunity": proposal.opportunity, "paired": proposal.comparison.as_dict(),
                "old_operator": site.node.op, "new_operator": changed.op, "operation_family": family(move),
                "template": None if template is None else {"prototype": to_data(template.prototype),
                                                            "formulas": template.formulas,
                                                            "witness_sources": template.witness_sources},
                "consolidation": None if group is None else {"method": move.reconstruction, "opportunity": group.kind,
                    "group_size": len(consolidation._bounds(group.group)), "exact_group": group.exact},
                "constructed_sources": [to_data(n) for n in used],
                "acquired_operands": [to_data(n) for n, _ in learned],
                "composition": to_data(changed) if move.method in COORDINATED_BRANCHES else None}
        if group is not None:
            edit.update(original=to_data(site.node), replacement=to_data(changed))
        self.edits.append(edit)
        self.edits_index[child.identifier] = edit

    def checkpoint(self, scheduled, units, on_checkpoint=None, *, emit=True):
        root = self.goal.protected.root
        library = self.library
        with self.budget.phase("checkpoint_validation"):
            validation = self.verifier.evaluate(root, (self.x[2], self.y[2]))
            fit = self.verifier.evaluate(root, (self.x[0], self.y[0]))
            self.engine.select(self.goal, validation)
            history = {"wall_seconds": self.budget.elapsed(), "cpu_seconds": self.budget.cpu_elapsed(), "scheduled": scheduled,
                       "score": self.goal.verified, "validation": validation, "fit": fit,
                       "id": self.goal.protected.identifier, "current_id": self.goal.current.identifier,
                       "developing": self.goal.current.anchor, "units": units,
                       "library_terms": len(library), "abstractions": len(library.language.templates),
                       "accepted": len(self.edits), "program": to_data(root),
                       "developing_program": to_data(self.goal.current.root),
                       "selected_program": to_data(self.goal.best[0]), "coverage": self.hypotheses.frontier.snapshot() | self.evidence.coverage(),
                       "counts": dict(self.counts), "peak_rss_mib": peak_rss(),
                       "phases": self.timings()}
            if emit:
                self.history.append(history)
        if on_checkpoint is not None:
            with self.budget.phase("checkpoint_serialization"):
                on_checkpoint(history)
        return history

    def timings(self):
        return {name: times.copy() for name, times in self.budget.phases.items()}

    def edit_requirement(self, item, iteration):
        member = self.goal.current
        if item.kind == "consolidation":
            site, serving_direct = self.sites.next_consolidation()
        else:
            with self.budget.phase("site_selection"):
                site = self.sites.choose(member.root, self.evidence.pilot, self.evidence.pilot_targets,
                                         root_service=item.kind == "ordinary" and item.runs % 4 != 3)
            serving_direct = False
        context = self.evidence.context(site, member.root)
        return member, context, item, iteration, serving_direct

    def edit_hypotheses(self, requirement):
        member, context, item, iteration, serving_direct = requirement
        moves = self.hypotheses.moves(
            context.site, context, kind=item.kind, first=item.runs == 0, iteration=iteration,
            serving_direct=serving_direct, materialize=self.language.materialize,
            remember_template=self.language.remember_template)
        choices = self.evidence.screen(context, member.identifier, item.kind, moves,
                                       self.hypotheses, self.language.feedback)
        for index, (_, loss, move, pilot) in enumerate(choices):
            if not self.budget.available(.14):
                break
            try:
                expression = self.evidence.refine(context, move, pilot, pilot_loss=loss, promising=index == 0)
            except (ValueError, FloatingPointError, OverflowError):
                expression = pilot
            yield move, expression

    def verify_edit(self, requirement, hypothesis):
        member, context, *_ = requirement
        move, expression = hypothesis
        self.counts["verified_" + move.method] += 1
        acquired = self.language.operands.provenance(move_operands(move))
        if acquired:
            self.counts["comparisons_with_acquired_operands"] += 1
        if len(acquired) > 1:
            self.counts["comparisons_with_multiple_acquired_operands"] += 1
        start = process_time()
        compared = self.verifier.compare(member, context.site, move, expression)
        self.hypotheses.record(context, move, "verification_cpu", process_time() - start)
        return compared

    def apply_edit(self, evidence, offer):
        gain = 0.
        requirement, best = evidence
        if best is not None:
            member, context, *_ = requirement
            child = self.engine.commit(self.goal, best)
            self.record_edit(member, child, context.site, best, offer)
            # Exact replay preserves the AST's floating point reduction order.
            self.evidence.pilot.reset(child.root)
            if child.root != self.goal.protected.root:
                offer("promotion", Investigation(self.inspect_promotion, self.promote,
                                                 revision=child.identifier, expected=1.))
            gain = -best.comparison.mean
            self.hypotheses.record(context, best.move, "verified_gain", gain)
        self.counts["development_work_units"] += 1
        self.evidence.rotate()
        return gain, "promising"

    def prepare(self, iteration):
        if not self.budget.available(max(.19, 3 * self.mean_promotion_time + .09)):
            return self.budget.termination
        if self.work_units is not None and iteration >= self.work_units:
            return "work budget"
        if self.tick is not None and self.budget.cpu_elapsed() >= self.tick:
            self.checkpoint(self.tick, iteration, self.callback)
            self.tick = next(self.ticks, None)

    def finish(self, engine, reason):
        final_label = "final"
        if self.explicit_checkpoints and self.tick is not None and self.budget.cpu_elapsed() + .5 >= self.tick:
            final_label = self.tick
        timed_run = self.work_units is None
        record = self.checkpoint(final_label, engine.iteration, self.callback if timed_run else None, emit=timed_run)
        best = self.goal.best
        library = self.library
        self.counts["proposal_batches"] = engine.iteration
        elapsed_cpu, elapsed_wall = self.budget.cpu_elapsed(), self.budget.elapsed()
        return {"program": best[0], "history": self.history.copy(), "last_checkpoint": record,
                "edits": self.edits.copy(), "metrics": {"score": best[1], "validation": best[2]},
                "phases": self.timings(), "coverage": self.hypotheses.frontier.snapshot() | self.evidence.coverage(),
                "counts": dict(self.counts), "library": library.snapshot(),
                "abstractions": library.language.snapshot(),
                "development": {"protected": self.goal.protected.identifier, "current": self.goal.current.identifier},
                "knowledge": self.language.report(best[0]),
                "composition": {"pending_states": len(self.hypotheses.partials), "stored_operands": len(self.language.operands.entries),
                                "coordinated_edits": sum(bool(e["composition"]) for e in self.edits)},
                "split_rows": {"fit": len(self.y[0]), "comparative": len(self.verifier.comparative[1]),
                               "promotion": len(self.verifier.promotion[1]), "validation": len(self.y[2])},
                "abstraction_counts": dict(library.language.stats),
                "operation_families": self.hypotheses.snapshot(),
                "language_activation": dict(library.activation_stats),
                "incremental": self.evidence.report() | {"comparative": self.verifier.report()},
                "termination": reason, "agenda": engine.agenda.summary(),
                "wall_seconds": elapsed_wall, "cpu_seconds": elapsed_cpu, "peak_rss_mib": peak_rss()}


APPROXIMATE_KINDS = {"categorical": "scores", "boolean": "bool", "mse": "real", "mae": "real"}


def observations(declaration):
    task, budget = declaration.objective, declaration.budget
    if declaration.kinds != (APPROXIMATE_KINDS.get(task),) or task not in APPROXIMATE_KINDS:
        raise ValueError("Expected one typed output for a supported statistical objective")
    if (budget.wall is None and budget.cpu is None or
            any(value <= 0. for value in (budget.wall, budget.cpu) if value is not None)):
        raise ValueError("Expected a positive time budget")
    x_splits, (y_splits,) = declaration.observations, declaration.targets
    x_splits = tuple(np.asarray(x) for x in x_splits)
    dtype = np.bool_ if task == "boolean" else np.float64
    y_splits = tuple(np.asarray(y, dtype=dtype) for y in y_splits)
    if any(not len(y) for y in y_splits):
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
    return x_splits, y_splits


def learn_approx(x_splits, y_splits, library=None, *, task="categorical", seconds=30., cpu_seconds=None,
                 seed=59, started=None, name=None, conditional=True, abstract=True, compiled=True,
                 consolidation=True, inversion=True, retrieval="selective", initial_program=None,
                 consolidation_only=False, verification="reject",
                 evidence_policy=None, consolidation_scope="global", docking=True, reuse_evidence=True,
                 ordinary_only=False, work_units=None, checkpoints=(), on_checkpoint=None):
    """Start a fresh run on fit, score, validation and optional promotion arrays.

    Timed runs call on_checkpoint(record) with portable programs and metrics.
    """
    if evidence_policy not in (None, "progressive", "fit_only", "full"):
        raise ValueError("Unknown fitting policy")
    if evidence_policy in ("full", "fit_only"):
        verification = "full"
    options = dict(conditional=conditional, abstract=abstract, compiled=compiled,
                   consolidation_enabled=consolidation, inversion=inversion, retrieval=retrieval,
                   initial_program=initial_program, consolidation_only=consolidation_only,
                   verification=verification, fit_full=evidence_policy == "full",
                   consolidation_scope=consolidation_scope, docking=docking, reuse_evidence=reuse_evidence,
                   ordinary_only=ordinary_only)
    budget = Budget(seconds, cpu_seconds, started, work_units)
    declaration = Task(x_splits, (y_splits,), (APPROXIMATE_KINDS.get(task),), library, task, budget, name or task)
    return train(declaration, seed=seed, checkpoints=checkpoints, callback=on_checkpoint, **options)
