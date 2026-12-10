"""Approximate candidate verification and native objective measurement."""

from dataclasses import asdict, dataclass
from math import isfinite, sqrt

import numpy as np

from .context import loss_values
from .incremental import Partition
from .native import compile_native
from .proposal import ROUTED_SPECIALIZATION, Move
from .representation import Expr, replace
from .workflow import Assessment, TOLERANCE


COMPARATIVE_LOOKS = (256, 512, 2048)
MIN_CHANGES = 12


def objective(loss, size_bytes, estimated_us):
    return loss + .02 * size_bytes / 65536 + .02 * estimated_us / 10


def measured_metrics(outputs, y, task, size_bytes, estimated_us, *, losses=None):
    loss = float(np.mean(loss_values(task, y, outputs) if losses is None else losses))
    if task == "categorical":
        accuracy = float(np.mean(outputs.argmax(axis=1) == y.argmax(axis=1)))
    elif task == "boolean":
        accuracy = float(np.mean(outputs.reshape(-1) == y))
    else:
        accuracy = None
    return {"loss": loss, "accuracy": accuracy, "size_bytes": int(size_bytes),
            "estimated_us": float(estimated_us),
            "objective": objective(loss, size_bytes, estimated_us)}


@dataclass(frozen=True, slots=True)
class Comparison:
    decision: str
    mean: float | None
    margin: float | None
    observations: int
    stages: int
    changed: int
    complete: bool

    def as_dict(self):
        return asdict(self)


def paired_compare(evaluate_block, size, *, offset, policy, tolerance, min_changes, stop):
    """Screen frozen hypotheses empirically on a fixed representative ordering.

    The callback receives each *new* slice. It returns predictive loss differences
    or a tuple with an additional average dynamic cost difference for that slice.
    The screening margin describes predictive variation only. Sparse predictive
    changes force broader scoring, and the complete pool gives its empirical mean.

    ``reject`` reads the complete pool for surviving candidates.
    """
    if policy not in ("full", "reject", "two_sided"):
        raise ValueError("Unknown paired comparison policy")
    if size <= 0 or not isfinite(offset):
        raise ValueError("Expected positive observation size and finite offset")
    checks = (size,) if policy == "full" else tuple(n for n in COMPARATIVE_LOOKS if n < size) + (size,)
    reject_only = policy == "reject"
    mean = margin = None
    observations = stages = changed = 0
    sum_delta = sum_squared = sum_cost = 0.
    decision = "ambiguous"
    for end in checks:
        if stop():
            break
        differences, cost = evaluate_block(slice(observations, end))
        values = np.asarray(differences, dtype=float)
        new = end - observations
        if values.shape != (new,) or not np.isfinite(values).all() or not isfinite(cost):
            raise ValueError("Expected finite paired losses for all observations in the block")
        changed += int(np.count_nonzero(np.abs(values) > tolerance))
        sum_delta += float(values.sum())
        sum_squared += float(np.dot(values, values))
        sum_cost += cost * new
        observations = end
        stages += 1
        loss_mean = sum_delta / end
        mean = loss_mean + sum_cost / end + offset
        terminal = end == size
        if terminal:
            margin = 0.
        else:
            variance = max(0., (sum_squared - sum_delta * loss_mean) / max(1, end - 1))
            margin = 2 * sqrt(variance / end)
        if terminal or changed >= min_changes:
            if (terminal or not reject_only) and mean + margin < -tolerance:
                decision = "favorable"
                break
            if mean - margin > tolerance:
                decision = "unfavorable"
                break
    return Comparison(decision, mean, margin, observations, stages, changed, observations == size)


@dataclass(frozen=True, slots=True)
class VerifiedEdit(Assessment):
    """An edit passing comparative verification, ready for a development decision."""

    move: Move
    expression: Expr
    comparison: Comparison
    opportunity: str | None


class Verification:
    """Own the scoring splits, native plans, and per-block comparison caches."""

    def __init__(self, x, y, order, task, budget, counts, *, policy, reuse_evidence):
        self.task, self.budget, self.counts = task, budget, counts
        self.policy, self.reuse_evidence = policy, reuse_evidence
        self.compiled_refs = {}
        self.comparison_partitions = {}
        self.reference_losses = {}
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
        self.anchor_size = min(COMPARATIVE_LOOKS[0], len(shuffled))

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
        structure = move.method in ROUTED_SPECIALIZATION
        anchor = None

        def block_values(block):
            nonlocal anchor
            partition = self.comparison_partition(block)
            profiles = partition.stats["native_profile_executions"]
            prior, prior_cost = partition.reference(member.root, plan=reference, reuse=self.reuse_evidence)
            changed_profiles = partition.stats["native_profile_executions"] - profiles
            self.counts["comparison_reference_rows"] += changed_profiles * len(prior)
            output, cost = partition.profile(program, prepared, self.reuse_evidence)
            targets = self.comparative[1][block]
            root, prior_losses = self.reference_losses.get(partition, (None, None))
            if root != member.root or not self.reuse_evidence:
                prior_losses = loss_values(self.task, targets, prior)
                self.reference_losses[partition] = member.root, prior_losses
            losses = loss_values(self.task, targets, output)
            if block.stop == self.anchor_size and block.start == 0:
                anchor = measured_metrics(output, targets, self.task, size, cost, losses=losses)
            return np.subtract(losses, prior_losses, dtype=float), .002 * (cost - prior_cost)

        with self.budget.phase("paired_comparative"):
            compared = paired_compare(block_values, len(self.comparative[1]), policy=self.policy,
                                      tolerance=TOLERANCE, min_changes=MIN_CHANGES,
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
        if opportunity is None and compared.changed >= MIN_CHANGES and structure:
            opportunity = "routed specialization"
        if compared.mean >= -TOLERANCE:
            return None
        return VerifiedEdit(move, expression, compared, opportunity, root=program, anchor=anchor, rank=compared.mean)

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

    def evaluate(self, root, split):
        plan = self.plan(root)
        x, y = split
        outputs, cost = plan.run(x, profile=True)
        return measured_metrics(outputs, y, self.task, plan.size_bytes, cost)

    def report(self):
        return {str(key): part.report() for key, part in self.comparison_partitions.items()}
