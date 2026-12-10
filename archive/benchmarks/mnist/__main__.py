"""Freeze and evaluate the common RCA learner on raw MNIST supervision."""

from time import perf_counter, process_time

PROCESS_ENTRY = (perf_counter(), process_time())

import argparse
from pathlib import Path
import os

# The benchmark compares CPU costs on one numerical-library thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from benchmarks.records import digest, environment, read_json, write_json

from . import data, evaluate, teacher
from .runtime import Budget, batched_predict, classification


DEFAULT_ROOT = Path("results/v6")
ARCHIVED_TEACHER = Path("results/v59/teacher")
STAGES = ("direct", "distill", "activations", "transfer")
ACTIVATION_UNITS = (0, 16, 32, 48)
TEACHER_ALPHA = .5


def source_hashes():
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    paths = list(package.glob("*.py")) + list((root / "rca").glob("*.py"))
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(paths)}


def split_sizes(profile):
    counts = data.SMOKE if profile == "smoke" else data.FULL
    return dict(zip(data.SPLITS, counts, strict=True))


def teacher_reference(path, profile):
    """Check the model and observations without requiring archived source files."""
    manifest_path = path / "frozen.json"
    checkpoint = path / "teacher.npz"
    if not (manifest_path.is_file() and checkpoint.is_file()):
        return None
    manifest = read_json(manifest_path)
    if (manifest.get("stage"), manifest["seed"], manifest["profile"], manifest["split_sizes"]) != (
        "teacher", data.SEED, profile, split_sizes(profile),
    ):
        return None
    checksum = manifest["files"]["teacher.npz"]
    if digest(checkpoint) != checksum:
        raise ValueError(f"The saved teacher checksum does not match {manifest_path}")
    return {"path": str(checkpoint), "sha256": checksum}


def fit_teacher(args):
    directory = args.output / "teacher"
    if (directory / "frozen.json").exists():
        raise ValueError("The teacher output is frozen. Choose a fresh directory.")
    directory.mkdir(parents=True, exist_ok=True)
    budget = Budget()
    with budget.phase("local_data_and_partitions"):
        observations = data.training(args.data, data.SEED, args.profile)
    model, history = teacher.train(observations, data.SEED, budget)
    timing = budget.record("ten epochs completed")
    checkpoint = directory / "teacher.npz"
    model.save(checkpoint)
    write_json(directory / "history.json", history)
    write_json(directory / "training.json", timing)
    write_json(directory / "frozen.json", {
        "stage": "teacher", "seed": data.SEED, "profile": args.profile,
        "split_sizes": split_sizes(args.profile),
        "files": {name: digest(directory / name) for name in ("teacher.npz", "history.json", "training.json")},
    })
    return teacher_reference(directory, args.profile)


def choose_teacher(args):
    return (teacher_reference(args.output / "teacher", args.profile)
            or teacher_reference(args.teacher, args.profile) or fit_teacher(args))


def load_teacher(reference):
    checkpoint = Path(reference["path"])
    if digest(checkpoint) != reference["sha256"]:
        raise ValueError(f"The teacher changed after it was selected: {checkpoint}")
    model = teacher.Teacher.load(checkpoint)
    expected = ((784, 64), (64,), (64, 10), (10,))
    if tuple(x.shape for x in model.arrays()) != expected:
        raise ValueError("The saved teacher is incompatible with the 784–64–10 architecture")
    return model


def use_cost_model(root, setup, *, create=False):
    from rca.native import set_operation_costs

    path = root / "cost_model.json"
    if create and not path.exists():
        write_json(path, setup["operation_cost_us"])
    mapping = read_json(path)
    set_operation_costs(mapping)
    return mapping, digest(path)


def load_frozen(root, stage):
    directory = root / stage
    manifest = read_json(directory / "frozen.json")
    if digest(root / "cost_model.json") != manifest["cost_model_sha256"]:
        raise ValueError("The shared execution-cost calibration changed")
    if source_hashes() != manifest["sources"]:
        raise ValueError(f"The {stage} experiment code changed after training")
    for name, checksum in manifest["files"].items():
        if digest(directory / name) != checksum:
            raise ValueError(f"The frozen {stage} file changed: {name}")
    return manifest


def run_activations(x, targets, archive, budget, clock, seconds):
    from rca.learner import learn_approx
    from rca.representation import to_data

    programs, histories, profiles, edits = [], [], [], []
    for position, unit in enumerate(ACTIVATION_UNITS):
        limit = seconds * (position + 1) / len(ACTIVATION_UNITS)
        if budget.wall_elapsed() >= limit or not budget.available(reserve=.05):
            continue
        started = evaluate.timing()
        labels = tuple(t[:, position].copy() for t in targets)
        result = learn_approx(x, labels, archive, task="mse", seconds=limit,
                              seed=data.SEED + unit, started=clock, name=f"activation_{unit}")
        profiles.append({"unit": unit, **evaluate.elapsed(started),
                         "termination": result["termination"], "phases": result["phases"],
                         "counts": result["counts"]})
        programs.append({"unit": unit, "program": to_data(result["program"]),
                         "fit_mean": float(labels[0].mean())})
        histories.append({"unit": unit, "checkpoints": result["history"]})
        edits.append({"unit": unit, "edits": result["edits"]})
    timing = budget.record("selected hidden units processed")
    timing["unit_runs"] = profiles
    timing["unit_count"] = len(programs)
    return {"task": "mse", "units": programs}, histories, timing, edits


def train(args):
    if args.stage == "teacher":
        reference = fit_teacher(args)
        print(f"Teacher frozen at {reference['path']}", flush=True)
        return

    from rca.learner import learn_approx
    from rca.library import Library
    from rca.approximate import warmup
    from rca.representation import to_data

    root = args.output
    directory = root / args.stage
    if (directory / "frozen.json").exists():
        raise ValueError(f"Choose a fresh output directory for {args.stage}")
    directory.mkdir(parents=True, exist_ok=True)
    generic = warmup()
    setup = generic["native"] | {k: v for k, v in generic.items() if k != "native"}
    _, cost_hash = use_cost_model(root, setup, create=args.stage == "direct")
    source = source_hashes()
    teacher_ref = None
    if args.stage in ("distill", "activations"):
        teacher_ref = choose_teacher(args)
    archive = Library()
    prerequisite = None

    budget = Budget(args.seconds)
    clock = (budget.wall_start, budget.cpu_start)
    with budget.phase("local_data_and_partitions"):
        observations = data.training(args.data, data.SEED, args.profile)
        x = tuple(observations[split].images for split in data.SPLITS)
    if args.stage == "transfer":
        with budget.phase("acquired_library_load"):
            previous = load_frozen(root, "activations")
            if previous["profile"] != args.profile or previous["seed"] != data.SEED:
                raise ValueError("Transfer must use the acquisition observation split")
            saved = root / "activations"
            abstract_file = saved / "abstractions.json"
            archive = Library.restore(read_json(saved / "library.json"),
                                      abstractions=read_json(abstract_file) if abstract_file.exists() else ())
            prerequisite = {"acquisition_library_sha256": previous["files"]["library.json"],
                            "acquisition": read_json(root / "activations" / "training.json")}
    initial_library_count = len(archive)
    with budget.phase("training_supervision"):
        observer = load_teacher(teacher_ref) if teacher_ref else None
        if args.stage == "activations":
            targets = tuple(batched_predict(lambda batch: observer.activations(batch)[:, ACTIVATION_UNITS], xs)
                            for xs in x)
        else:
            targets = tuple(evaluate.supervision(
                observations[split].labels, batched_predict(observer.predict, xs) if observer else None,
                TEACHER_ALPHA if observer else 0.,
            ) for split, xs in zip(data.SPLITS, x, strict=True))

    if args.stage == "activations":
        model, history, costs, edits = run_activations(x, targets, archive, budget, clock, args.seconds)
    else:
        result = learn_approx(x, targets, archive, task="categorical", seconds=args.seconds,
                              seed=data.SEED, started=clock, name=args.stage)
        model = {"task": "categorical", "program": to_data(result["program"])}
        history, edits = result["history"], result["edits"]
        costs = {k: result[k] for k in
                 ("termination", "phases", "counts", "wall_seconds", "cpu_seconds", "peak_rss_mib", "metrics")}
    costs["input_phases"] = dict(budget.phases) if args.stage != "activations" else {
        key: value for key, value in budget.phases.items()
        if key in ("local_data_and_partitions", "training_supervision", "acquired_library_load")
    }
    costs["generic_executor_setup"] = setup
    costs["total_cold_through_learning"] = evaluate.elapsed(PROCESS_ENTRY)
    costs["wall_limit_seconds"] = args.seconds
    costs["initial_library_count"] = initial_library_count
    costs["final_library_count"] = len(archive)
    if prerequisite is not None:
        acquired = prerequisite.pop("acquisition")
        costs["acquisition_plus_transfer_wall_seconds"] = acquired["wall_seconds"] + costs["wall_seconds"]
        costs["acquisition_plus_transfer_cpu_seconds"] = acquired["cpu_seconds"] + costs["cpu_seconds"]

    if source != source_hashes():
        raise RuntimeError("Sources changed during training")
    serialization = evaluate.timing()
    write_json(directory / "model.json", model)
    write_json(directory / "history.json", history)
    write_json(directory / "library.json", archive.snapshot())
    write_json(directory / "abstractions.json", archive.language.snapshot())
    write_json(directory / "edits.json", edits)
    costs["serialization"] = evaluate.elapsed(serialization)
    write_json(directory / "training.json", costs)
    files = ("model.json", "history.json", "library.json", "abstractions.json", "edits.json", "training.json")
    write_json(directory / "frozen.json", {
        "stage": args.stage, "seed": data.SEED, "profile": args.profile,
        "split_sizes": split_sizes(args.profile), "teacher": teacher_ref,
        "teacher_target_mixture": TEACHER_ALPHA if args.stage == "distill" else None,
        "selected_units": list(ACTIVATION_UNITS) if args.stage == "activations" else None,
        "prerequisite": prerequisite, "cost_model_sha256": cost_hash,
        "sources": source, "environment": environment(),
        "files": {name: digest(directory / name) for name in files},
    })
    print(f"{args.stage}: {costs['wall_seconds']:.3f}s wall, {costs['cpu_seconds']:.3f}s CPU, "
          f"{costs['peak_rss_mib']:.1f} MiB peak, {costs['termination']}", flush=True)


def score(args):
    from rca.native import compile_native, warmup
    from rca.representation import from_data

    root = args.output
    stages = ("direct", "distill") + tuple(s for s in ("activations", "transfer")
                                          if (root / s / "frozen.json").exists())
    manifests = {stage: load_frozen(root, stage) for stage in stages}
    cohort = {(m["seed"], m["profile"]) for m in manifests.values()}
    if len(cohort) != 1:
        raise ValueError("Every stage must use the same observation split")
    if "transfer" in manifests:
        required = manifests["transfer"]["prerequisite"]["acquisition_library_sha256"]
        if required != manifests["activations"]["files"]["library.json"]:
            raise ValueError("The frozen activation archive changed after transfer")
    reference = manifests["distill"]["teacher"]
    if "activations" in manifests and manifests["activations"]["teacher"]["sha256"] != reference["sha256"]:
        raise ValueError("Distillation and acquisition must use the same frozen teacher")
    observer = load_teacher(reference)
    seed, profile = cohort.pop()
    setup = warmup()
    cost_model, cost_hash = use_cost_model(root, setup)
    started = evaluate.timing()
    observations = data.training(args.data, seed, profile)
    if not args.validation_only:
        observations["test"] = data.official_test(args.data)
    latency_images = observations.get("test", observations["validation"]).images
    teacher_latency = evaluate.latency(observer.predict, latency_images)
    teacher_p = {part: batched_predict(observer.predict, rows.images) for part, rows in observations.items()}
    teacher_score = {part: classification(teacher_p[part], rows.labels) for part, rows in observations.items()}
    counts = np.bincount(observations["fit"].labels, minlength=10) + .5
    prior = counts / counts.sum()
    report = {
        "seed": seed, "profile": profile, "generic_executor_setup": setup,
        "operation_cost_us": cost_model, "cost_model_sha256": cost_hash,
        "class_prior": {part: classification(np.broadcast_to(prior, teacher_p[part].shape), rows.labels)
                        for part, rows in observations.items()},
        "teacher": {"source": reference, "metrics": teacher_score, "epochs": teacher.EPOCHS,
                    "serialized_bytes": Path(reference["path"]).stat().st_size,
                    "parameters": sum(a.size for a in observer.arrays()),
                    "inference": teacher_latency},
    }
    recorded_teacher_training = Path(reference["path"]).with_name("training.json")
    if recorded_teacher_training.exists():
        report["teacher"]["training"] = read_json(recorded_teacher_training)
    for stage, manifest in manifests.items():
        model_path = root / stage / "model.json"
        model = read_json(model_path)
        if stage != "activations":
            prepare_clock = evaluate.timing()
            plan = compile_native(from_data(model["program"]))
            prep = evaluate.elapsed(prepare_clock)
            result = evaluate.classify(plan, observations, teacher_p, alpha=manifest["teacher_target_mixture"] or 0.)
            result["preparation"] = prep
            summary = result["metrics"]["validation" if args.validation_only else "test"]
            print(f"{stage}: accuracy {summary['accuracy']:.3%}, CE {summary['cross_entropy']:.5f}", flush=True)
        else:
            units = {}
            for item in model["units"]:
                unit = item["unit"]
                activate = {part: batched_predict(lambda image: observer.activations(image)[:, unit], rows.images)
                            for part, rows in observations.items()}
                prepare_clock = evaluate.timing()
                plan = compile_native(from_data(item["program"]))
                prep = evaluate.elapsed(prepare_clock)
                units[str(unit)] = evaluate.scalar(plan, observations, activate, item["fit_mean"])
                units[str(unit)]["preparation"] = prep
            result = {"units": units}
        report[stage] = result | {"serialized_bytes": model_path.stat().st_size,
                                  "training": read_json(root / stage / "training.json")}
    report["evaluation"] = evaluate.elapsed(started)
    report_name = "validation_report.json" if args.validation_only else "report.json"
    write_json(root / report_name, report)


def predict(args):
    from rca.native import compile_native
    from rca.representation import from_data

    record = read_json(args.model)
    images = data.image_array(np.load(args.images, allow_pickle=False))
    if record["task"] == "categorical":
        program = record["program"]
    else:
        items = [item for item in record["units"] if item["unit"] == args.unit]
        if not items:
            raise ValueError("Pass --unit for a hidden activation present in this artifact")
        program = items[0]["program"]
    plan = compile_native(from_data(program))
    inference = plan.predict if record["task"] == "categorical" else plan.run
    np.save(args.output, batched_predict(inference, images), allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("train")
    builder.add_argument("stage", choices=(*STAGES, "teacher"))
    builder.add_argument("--profile", choices=("smoke", "full"), default="full")
    builder.add_argument("--seconds", type=float, default=30.)
    builder.add_argument("--teacher", type=Path, default=ARCHIVED_TEACHER)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("--validation-only", action="store_true")
    for command in (builder, evaluator):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--output", type=Path, default=DEFAULT_ROOT)

    predictor = commands.add_parser("predict")
    extractor = commands.add_parser("observe")
    for command in (predictor, extractor):
        command.add_argument("model", type=Path)
        command.add_argument("images", type=Path)
        command.add_argument("output", type=Path)
    predictor.add_argument("--unit", type=int)
    args = parser.parse_args()
    if args.command == "train":
        if not 0 < args.seconds <= 30:
            parser.error("Choose a wall-clock cap in (0, 30] seconds")
        train(args)
    elif args.command == "evaluate":
        score(args)
    elif args.command == "predict":
        predict(args)
    else:
        model = teacher.Teacher.load(args.model)
        np.savez_compressed(args.output, **model.observe(np.load(args.images, allow_pickle=False)))


if __name__ == "__main__":
    main()
