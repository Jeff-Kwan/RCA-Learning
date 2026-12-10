"""Replay pending investigations across successful root changes with fixed work."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from benchmarks.records import digest, read_json, write_json
from rca.abstraction import Template
from rca.agenda import Agenda
from rca.native import warmup
from rca.context import LocalRequirement, Site
from rca.incremental import Partition
from rca.representation import term, to_data


ARCHIVE = Path("results/v8/language_transfer_protocol.json")


def data():
    # Orthogonal input columns guarantee that each ordinary affine correction improves fit.
    x = np.asarray([[(-1)**((i & (j + 1)).bit_count() % 2) for j in range(80)] for i in range(256)],
                   dtype=np.int32)
    slopes = np.linspace(.15, 1.1, x.shape[1])
    return x, x @ slopes, slopes


def replay(stable, template, x, y, slopes, total, work_cost, revision_after):
    agenda = Agenda(capacity=8)
    source = template.bind(dict(enumerate(template.arguments(template.supports[0])))).lower()
    fitted = Partition(x)
    working_y = y
    root = term("scalar", 0.)
    root_revision, evidence_revision = 0, 0
    work_units, actual_cpu, root_changes = 0, 0., 0
    last_check = None
    invalidated = 0
    context_refreshed, behavior_reused, rotated_behavior, suppressed = 0, 0, 0, 0
    revisions_serviced = []
    retained_targets = []
    loss = float(np.mean(y * y))
    elapsed = 0.
    key = None
    eligible_since = 0.

    def enqueue():
        nonlocal key, invalidated, actual_cpu, eligible_since
        start = process_time()
        next_key = ("acquired", "contrast", 80) if stable else ("acquired", "contrast", root_revision)
        if key is not None and key != next_key:
            item = agenda.remove(key)
            invalidated += item is not None and not item.runs and not item.exhausted
        key = next_key
        prior = agenda.entries.get(key)
        exhausted_before = prior is not None and prior.exhausted and prior.revision == evidence_revision
        if prior is None or prior.exhausted and prior.revision != evidence_revision:
            eligible_since = elapsed
        resource = agenda.add(key, "acquired", root, elapsed, revision=evidence_revision, expected=.02)
        # Ordinary continuation retains its productivity history across improvements.
        agenda.add(("ordinary",), "ordinary", root, elapsed, expected=1.0)
        actual_cpu += process_time() - start
        return resource, exhausted_before

    for iteration in range(total):
        if iteration == revision_after:
            rng = np.random.default_rng(59)
            subset = rng.permutation(len(x))[:192]
            fitted = Partition(x[subset])
            working_y = y[subset]
            evidence_revision += 1
        resource, exhausted_before = enqueue()
        if exhausted_before:
            assert resource.exhausted
            suppressed += 1
        start = process_time()
        selected = agenda.choose(elapsed)
        actual_cpu += process_time() - start
        if selected is None:
            break
        started = elapsed
        elapsed += work_cost
        if selected.kind == "ordinary":
            previous_loss = loss
            if root_changes == len(slopes):
                break
            i = len(slopes) - 1 - root_changes
            root = term("combine", root, term("affine", term("at", i), float(slopes[i]), 0.))
            # Ground-truth diagnostic work only. The computed program still
            # executes through the ordinary typed native engine when serviced.
            loss -= float(slopes[i] * slopes[i])
            gain = previous_loss - loss
            root_changes += 1
            root_revision += 1
            state = "promising"
        else:
            # A template's stable resource key is independent of the current root.
            target_root = selected.target
            assert target_root == root
            planned = fitted.reset(target_root)
            context = LocalRequirement(Site((), target_root), target_root, fitted.x, working_y,
                                       planned, "mse", fitted)
            values = context.value(source)
            residual = context.scalar_target(residual=True)
            assert np.allclose(residual, working_y - planned)
            if last_check is not None:
                previous_root, previous_values, previous_residual, previous_revision = last_check
                if root != previous_root:
                    context_refreshed += 1
                    if evidence_revision == previous_revision:
                        behavior_reused += int(values is previous_values)
                        assert not np.array_equal(residual, previous_residual)
                    else:
                        rotated_behavior += int(values is not previous_values)
            last_check = root, values, residual, evidence_revision
            retained_targets.append({"root_revision": root_revision, "evidence_revision": evidence_revision,
                                     "prior_services": selected.runs,
                                     "elapsed_since_service": started - selected.last,
                                     "eligible_wait": started - eligible_since,
                                     "fitting_residual_mse": float(np.mean(residual * residual))})
            revisions_serviced.append(evidence_revision)
            work_units += 1
            gain = 0.
            state = "exhausted" if revisions_serviced.count(evidence_revision) >= 2 else "promising"
            eligible_since = elapsed
        start = process_time()
        agenda.finish(selected, started, elapsed, gain, state)
        actual_cpu += process_time() - start
    return {"agenda": agenda.summary(), "provisional_work_cpu": work_units * work_cost,
            "actual_scheduler_cpu": actual_cpu, "simulated_cpu": elapsed, "root_changes": root_changes,
            "retained_development_loss": max(0., loss), "invalidated_unserved": invalidated,
            "evidence_revisions_serviced": revisions_serviced, "context_refreshes": context_refreshed,
            "unchanged_behavior_reuses": behavior_reused, "observation_rotation_invalidations": rotated_behavior,
            "blocks_exhausted_and_unchanged": suppressed, "services": retained_targets,
            "source": to_data(source)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/v81/opportunity_replay.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    warmup()
    template = Template.restore(read_json(ARCHIVE)["supplied_abstraction"])
    x, y, slopes = data()
    fixed_work = {"total": 80, "work_cost": .003, "revision_after": 61}
    data_ = {"bench_sha256": digest(Path(__file__)), "agenda_sha256": digest(Path("rca/agenda.py")),
             "archive_sha256": digest(ARCHIVE), "fixed_work": fixed_work,
             "root_keyed": replay(False, template, x, y, slopes, **fixed_work),
             "stable": replay(True, template, x, y, slopes, **fixed_work)}
    write_json(args.output, data_)


if __name__ == "__main__":
    main()
