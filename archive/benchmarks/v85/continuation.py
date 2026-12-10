"""Measure one continuing RCA trajectory, exact reload, and added fitting rows."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time

import numpy as np

from benchmarks.mnist.evaluate import latency
from benchmarks.records import digest, environment, read_json, write_json
from benchmarks.v7.common import COST, structure
from benchmarks.v8.development import observations
from rca.approximate import learn_approx, metrics, warmup
from rca.native import compile_native, set_operation_costs
from rca.representation import from_data, to_data


SEED = 59
TASK = "mse"
PROBLEM = "nested"
SPLITS = ("fit", "comparative", "validation", "promotion", "heldout")
FIT_INITIAL = 128
FIT_EXPANDED = 4096
APPEND_SEED = 778
DEFAULT_TICKS = (1., 5., 15., 30., 60.)
DEFAULT_WORK = (48, 96)


def inputs(fit_rows=None):
    result = [observations(PROBLEM, SEED, i) for i in range(4)]
    if fit_rows is not None:
        prefix = tuple(a[:FIT_INITIAL] for a in result[0])
        added = observations(PROBLEM, APPEND_SEED, 0)
        result[0] = tuple(np.concatenate((old, new[:fit_rows - FIT_INITIAL]), axis=0)
                          for old, new in zip(prefix, added, strict=True))
    return tuple(zip(*result, strict=True))


def verify_frozen(directory):
    for name, value in read_json(directory / "frozen.json")["files"].items():
        if digest(directory / name) != value:
            raise ValueError(f"Frozen artifact changed: {directory / name}")


def freeze(directory, names):
    write_json(directory / "frozen.json",
               {"files": {name: digest(directory / name) for name in names}})


def normalize_language(report):
    """Remove elapsed-time observations from deterministic state comparison."""
    clock_fields = {"cpu", "acquisition_cpu_seconds", "cpu_seconds", "wall_seconds", "activation_cpu",
                    "fit_cpu", "verification_cpu", "retrieval_cpu", "scored_cpu"}
    def without_clocks(value):
        if isinstance(value, dict):
            return {k: without_clocks(item) for k, item in value.items()
                    if k not in clock_fields and not k.endswith(("_cpu_seconds", "_wall_seconds"))}
        if isinstance(value, (tuple, list)):
            return [without_clocks(item) for item in value]
        return value
    return without_clocks({"definitions": report["library"], "abstractions": report["abstractions"]})


def compact(report):
    return {key: report[key] for key in ("metrics", "coverage", "counts", "split_rows", "phases",
                                         "wall_seconds", "cpu_seconds", "peak_rss_mib", "termination")
            if key in report}


def content(directory, report, *, state_path=None):
    root = report["program"]
    rows = {"model.json": {"task": TASK, "program": to_data(root)},
            "language.json": {"definitions": report["library"], "abstractions": report["abstractions"]},
            "trace.json": {"report": compact(report), "history": report["history"], "edits": report["edits"]}}
    for name, data in rows.items():
        write_json(directory / name, data)
    files = list(rows)
    if state_path is not None:
        files.append(state_path.name)
    freeze(directory, files)
    (directory / "README.md").write_text(
        f"# {directory.name.replace('-', ' ').capitalize()}\n\n[Executable](model.json), "
        "[language](language.json), [learning trace](trace.json) and [checksums](frozen.json).\n"
        + ("\n[Trusted local session](session.pkl).\n" if state_path else ""))


def development_state(session):
    """Compare causal progress independently of proof/evaluation caches and elapsed time."""
    search = session.search
    sample = search.sample
    return {
        "developing": to_data(search.current.root),
        "protected": to_data(search.protected.root),
        "fit_rows": session.fit_rows,
        "sample_generation": sample.generation,
        "sample_cursor": sample._investigations,
        "sample_order_sha256": sha256(sample._order.tobytes()).hexdigest(),
        "sample_rng_state": sample.rng.bit_generator.state,
        "construction_rng_state": search.rng.bit_generator.state,
        "agenda": [{"kind": item.kind, "runs": item.runs, "misses": item.misses,
                    "exhausted": item.exhausted} for item in search.agenda.entries.values()],
        "ordinary_cursors": {repr(key): n for key, n in search.frontier.cursors.items()},
        "language_cursors": {repr(key): n for key, n in search.frontier.extra_cursors.items()},
        "pending_directed": {repr(key): dict(state.visits) for key, state in search.partials.items()},
        "pending_ordinary": {repr(key): [repr(move) for move in batch]
                             for key, batch in search.pending_ordinary.items()},
        "pending_witness_batches": len(search.witnesses),
        "retained_evaluated_context_keys": len(search.seen),
        "iterations": search.iteration,
    }


def fixed_arm(directory, work, *, fit_rows, resume=None):
    from rca.approximate import LearningSession

    xs, ys = inputs(fit_rows)
    directory.mkdir()
    session = LearningSession()
    reload_wall = reload_cpu = 0.
    loaded = None
    if resume is not None:
        now = perf_counter(), process_time()
        session = LearningSession.load(resume)
        reload_wall, reload_cpu = perf_counter() - now[0], process_time() - now[1]
        loaded = development_state(session)
    report = learn_approx(xs, ys, task=TASK, seed=SEED, seconds=180., name="v85-fixed-development",
                          session=session, work_units=work)
    state_path = directory / "session.pkl"
    now = perf_counter(), process_time()
    session.save(state_path)
    serialize = {"wall_seconds": perf_counter() - now[0], "cpu_seconds": process_time() - now[1],
                 "serialized_bytes": state_path.stat().st_size,
                 "reload_cpu_seconds": reload_cpu, "reload_wall_seconds": reload_wall,
                 "python_hash_seed": os.environ.get("PYTHONHASHSEED")}
    content(directory, report, state_path=state_path)
    write_json(directory / "state.json", {"loaded": loaded, "complete": development_state(session)})
    write_json(directory / "io.json", serialize)
    manifest = read_json(directory / "frozen.json")
    freeze(directory, [*manifest["files"], "state.json", "io.json"])
    with (directory / "README.md").open("a") as readme:
        readme.write("\n[State observations](state.json) and [checkpoint timing](io.json).\n")
    print(f"{directory.name}: {report['cpu_seconds']:.3f} CPU s, {report['metrics']['validation']}", flush=True)


def arm_from_frozen(directory):
    verify_frozen(directory)
    record = read_json(directory / "trace.json")
    language = read_json(directory / "language.json")
    return {**record["report"], "history": record["history"], "edits": record["edits"],
            "program": from_data(read_json(directory / "model.json")["program"]),
            "library": language["definitions"], "abstractions": language["abstractions"]}


def fixed_cases(output, work):
    first, next_work = work
    state_path = output / "midpoint" / "session.pkl"
    return (
        ("uninterrupted", first + next_work, FIT_INITIAL, None, 571),
        ("midpoint", first, FIT_INITIAL, None, 571),
        ("resumed", next_work, FIT_INITIAL, state_path, 604),
        ("append-and-continue", next_work, FIT_EXPANDED, state_path, 604),
        ("fresh-full-observations", first + next_work, FIT_EXPANDED, None, 571),
    )


def fixed_worker(output, work, group):
    for key, n, fit_rows, resume, seed in fixed_cases(output, work):
        if group == seed:
            fixed_arm(output / key, n, fit_rows=fit_rows, resume=resume)


def fixed(output, work):
    first, next_work = work
    xs, ys = inputs(FIT_INITIAL)
    appended_xs, appended_ys = inputs(FIT_EXPANDED)
    assert np.array_equal(xs[0], appended_xs[0][:FIT_INITIAL])
    assert np.array_equal(ys[0], appended_ys[0][:FIT_INITIAL])
    assert all(np.array_equal(old, new) for old, new in zip(xs[1:] + ys[1:], appended_xs[1:] + appended_ys[1:]))

    cases = fixed_cases(output, work)
    for hash_seed in (571, 604):
        command = [sys.executable, "-m", "benchmarks.v85.continuation", "fixed-worker", "--output",
                   str(output), "--work", str(first), str(next_work), "--worker-group", str(hash_seed)]
        subprocess.run(command, check=True, env={**os.environ, "PYTHONHASHSEED": str(hash_seed)})
    uninterrupted, resumed = (arm_from_frozen(output / key) for key in ("uninterrupted", "resumed"))
    states = {key: read_json(output / key / "state.json") for key, *_ in cases}
    latest = states["uninterrupted"]["complete"], states["resumed"]["complete"]
    def clock_free_edit(edit):
        return {k: v for k, v in edit.items() if not k.endswith("_seconds")}
    exact = {
        "selected_program": uninterrupted["program"] == resumed["program"],
        "developing_program": latest[0]["developing"] == latest[1]["developing"],
        "protected_program": latest[0]["protected"] == latest[1]["protected"],
        "saved_midpoint_equals_loaded_midpoint": states["midpoint"]["complete"] == states["resumed"]["loaded"],
        "final_state_diagnostics": latest[0] == latest[1],
        "language_ignoring_elapsed_time": normalize_language(uninterrupted) == normalize_language(resumed),
        "edit_sequence_ignoring_elapsed_time": [clock_free_edit(row) for row in uninterrupted["edits"]]
        == [clock_free_edit(row) for row in resumed["edits"]],
        "construction_coverage": uninterrupted["coverage"] == resumed["coverage"],
        "counts": uninterrupted.get("counts") == resumed.get("counts"),
    }
    left, right = uninterrupted["counts"], resumed["counts"]
    count_differences = {key: [left.get(key), right.get(key)] for key in sorted(left.keys() | right.keys())
                         if left.get(key) != right.get(key)}
    timing = {key: read_json(output / key / "io.json") for key, *_ in cases}
    return {"arms": list(timing), "work_units": {"initial": first, "continued": next_work},
            "fitting_rows": {"original": FIT_INITIAL, "expanded": FIT_EXPANDED, "appended_seed": APPEND_SEED},
            "exact_replay": exact, "continued_counter_differences": count_differences, "checkpoint_io": timing}


def timed(output, ticks, wall_factor):
    from rca.approximate import LearningSession

    xs, ys = inputs()
    sample_dir = output / "checkpoints"
    sample_dir.mkdir()
    written = []

    def checkpoint(record, session):
        scheduled = record["scheduled"]
        stem = f"{len(written):03}"
        main = record.copy()
        model = main.pop("program")
        model = to_data(model) if not isinstance(model, (tuple, list, dict)) else model
        write_json(sample_dir / f"{stem}-model.json", {"task": TASK, "program": model})
        write_json(sample_dir / f"{stem}-record.json", main)
        state_file = sample_dir / f"{stem}-session.pkl"
        now = perf_counter(), process_time()
        session.save(state_file)
        written.append({"name": stem, "scheduled": scheduled, "cpu_seconds": record["cpu_seconds"],
                        "state_bytes": state_file.stat().st_size, "save_wall_seconds": perf_counter() - now[0],
                        "save_cpu_seconds": process_time() - now[1]})
        print(f"Checkpoint {scheduled}: {record['cpu_seconds']:.2f} CPU seconds", flush=True)

    kwargs = dict(task=TASK, seed=SEED, seconds=ticks[-1] * wall_factor,
                  cpu_seconds=ticks[-1], checkpoints=ticks, on_checkpoint=checkpoint)
    session = LearningSession()
    report = learn_approx(xs, ys, session=session, name="v85-continual", **kwargs)
    state_path = output / "session.pkl"
    session.save(state_path)
    content(output, report, state_path=state_path)
    if not written:
        raise RuntimeError("No checkpoint callback was invoked")
    write_json(sample_dir / "index.json", {"scheduled_cpu_seconds": ticks, "saved": written})
    files = [p.name for p in sorted(sample_dir.iterdir())]
    freeze(sample_dir, files)
    (sample_dir / "README.md").write_text(
        "# Longitudinal checkpoints\n\n[Checkpoint index and serialization costs](index.json), "
        "[frozen checksums](frozen.json), and protected executables, records and trusted local session files "
        "named by checkpoint.\n")
    return written


def protocol(output, kind, parameter):
    paths = [Path(__file__), Path("benchmarks/v8/development.py"), COST, *sorted(Path("rca").glob("*.py"))]
    p = output / "protocol.json"
    write_json(p, {"kind": kind, "configuration": parameter, "problem": PROBLEM, "seed": SEED,
                   "splits": SPLITS, "environment": environment(), "generic_warmup": warmup(),
                   "sources": {str(path.resolve().relative_to(Path.cwd())): digest(path) for path in paths}})
    return p


def figure(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [r["cpu_seconds"] for r in rows]
    losses = [r["heldout"]["loss"] for r in rows]
    sizes = [r["heldout"]["size_bytes"] for r in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    axes[0].plot(times, losses, "o-", label="Held-out")
    axes[0].plot(times, [r["validation"]["loss"] for r in rows], ".--", label="Validation")
    axes[0].set(xlabel="Learning CPU seconds", ylabel="Mean squared error")
    axes[0].legend(frameon=False)
    axes[1].plot([size / 1024 for size in sizes], losses, "o-")
    for x, y, t in zip(sizes, losses, times, strict=True):
        axes[1].annotate(f"{t:.0f}s", (x / 1024, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1].set(xlabel="Deployed program (KiB)", ylabel="Held-out mean squared error")
    for axis in axes:
        axis.grid(alpha=.25)
    figure.savefig(output / "learning.png", dpi=160)
    plt.close(figure)


def evaluate(output, kind, plan):
    held_x, held_y = observations(PROBLEM, SEED, 4)
    held_digest = sha256(held_x.tobytes() + held_y.tobytes()).hexdigest()
    if kind == "fixed":
        records = {}
        for arm in plan["arms"]:
            directory = output / arm
            verify_frozen(directory)
            saved = read_json(directory / "model.json")
            record = read_json(directory / "trace.json")
            root = from_data(saved["program"])
            records[arm] = {"heldout": metrics(root, held_x, held_y, TASK),
                            "structure": structure(root), **record["report"]}
        plan["evaluated"] = records
    else:
        directory = output / "checkpoints"
        verify_frozen(output)
        verify_frozen(directory)
        history = []
        for item in plan:
            field = item["name"]
            row = read_json(directory / f"{field}-record.json")
            model = from_data(read_json(directory / f"{field}-model.json")["program"])
            native = compile_native(model)
            history.append({**row, "heldout": metrics(model, held_x, held_y, TASK), "structure": structure(model),
                            "inference": latency(native.run, held_x)})
        selected = from_data(read_json(output / "model.json")["program"])
        report = read_json(output / "trace.json")
        plan = {"checkpoints": history, "checkpoint_io": plan, "final": report["report"],
                "selected_heldout": metrics(selected, held_x, held_y, TASK),
                "consolidation": [row for row in report["edits"] if row.get("consolidation")]}
        figure(output, history)
        with (output / "README.md").open("a") as readme:
            readme.write("\n[Protocol](protocol.json), [held-out evaluation](evaluation.json), "
                         "[learning curves](learning.png), and [longitudinal checkpoints](checkpoints/README.md).\n")
    write_json(output / "evaluation.json", {**plan, "heldout_sha256": held_digest,
                                            "protocol_sha256": digest(output / "protocol.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fixed", "timed", "fixed-worker"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=float, nargs="+", default=DEFAULT_TICKS)
    parser.add_argument("--work", type=int, nargs=2, default=DEFAULT_WORK)
    parser.add_argument("--wall-factor", type=float, default=12.)
    parser.add_argument("--worker-group", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--resume", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fit-rows", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--single-work", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    warmup()
    set_operation_costs(read_json(COST))
    if args.kind == "fixed-worker":
        if args.worker_group is None:
            fixed_arm(args.output, args.single_work, fit_rows=args.fit_rows, resume=args.resume)
        else:
            fixed_worker(args.output, args.work, args.worker_group)
        return
    args.output.mkdir(parents=True)
    configuration = {"work_units": args.work} if args.kind == "fixed" else {
        "checkpoints_cpu_seconds": args.checkpoints, "wall_factor": args.wall_factor}
    protocol(args.output, args.kind, configuration)
    plan = fixed(args.output, args.work) if args.kind == "fixed" else timed(
        args.output, args.checkpoints, args.wall_factor)
    evaluate(args.output, args.kind, plan)
    if args.kind == "fixed":
        (args.output / "README.md").write_text(
            "# Interruption and more fitting observations\n\n[Protocol](protocol.json) and "
            "[evaluation](evaluation.json). The five arms contain verified native executables, acquired "
            "language, trusted local session state, and full learning traces.\n")
    print(f"Saved {args.kind} evaluation in {args.output}", flush=True)


if __name__ == "__main__":
    main()
