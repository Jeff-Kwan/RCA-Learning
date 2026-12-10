"""Run digest-verified historical learners without changing the active source."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.records import digest, read_json


SOURCE = Path("results/throughput/legacy/recovered-source")
CALIBRATION = Path("results/v6/cost_model.json")
COMMANDS = {
    "v59": (("benchmarks.mnist", "train", "direct"),),
    "v59-search": tuple(("benchmarks.mnist_search", "train", arm)
                        for arm in ("pixels", "rectangles", "convolution")),
    "v6": (("benchmarks.mnist", "train", "direct", "--seconds", "30"),),
    "v61": (("benchmarks.v61", "direct", "--seconds", "30"),),
    "v61-original": (("benchmarks.v61", "direct", "--seconds", "30"),),
    "v65": (("benchmarks.v65", "mnist", "--seconds", "30"),),
    "v7": (("benchmarks.v7", "mnist", "--arm", "mnist"),),
}

# The historical executable scores these frozen programs using its own runtime.
# The old bundled evaluation commands sometimes require unrelated teacher/ablation
# records, so the adapter opens only the selected raw-MNIST arm.
SCORE = """
from pathlib import Path
import sys
from benchmarks.records import digest, read_json, write_json
from benchmarks.mnist import data, evaluate

tag, model_dir, data_dir, costs = sys.argv[1:]
model_dir = Path(model_dir)
frozen = read_json(model_dir / "frozen.json")
for file, expected in frozen["files"].items():
    if digest(model_dir / file) != expected:
        raise ValueError(f"Changed frozen file: {file}")
observations = data.training(data_dir, data.SEED, "full")
observations["test"] = data.official_test(data_dir)
model = read_json(model_dir / "model.json")
if tag == "v59":
    result = evaluate.direct_metrics(model, observations)
    result["bytes"] = (model_dir / "model.json").stat().st_size
    primitive = evaluate.direct_metrics(read_json(model_dir / "primitive.json"), observations)
    primitive["bytes"] = (model_dir / "primitive.json").stat().st_size
    primitive["frozen_sha256"] = digest(model_dir / "frozen.json")
    write_json(model_dir / "primitive-evaluation.json", primitive)
else:
    from rca.native import compile_native, set_operation_costs, warmup
    from rca.representation import from_data, subterms
    if digest(Path(costs)) != frozen["cost_model_sha256"]:
        raise ValueError("Scoring calibration differs from the frozen training run")
    warmup()
    set_operation_costs(read_json(Path(costs)))
    root = from_data(model["program"])
    nodes = subterms(root)
    result = evaluate.classify(compile_native(root), observations, dict.fromkeys(observations))
    result["structure"] = {
        "nodes": len(nodes), "conditional_count": sum(x.op == "choose" for x in nodes),
        "lookup_count": sum(x.op == "lookup" for x in nodes),
    }
result["frozen_sha256"] = digest(model_dir / "frozen.json")
write_json(model_dir / "evaluation.json", result)
print(tag, result["metrics"]["test"]["accuracy"], flush=True)
"""


def restore(tag, destination):
    row = read_json(SOURCE / "sources.json")[tag]
    manifest = Path(row["published_manifest"])
    if digest(manifest) != row["manifest_sha256"] or read_json(manifest)["sources"] != row["sources"]:
        raise ValueError("The published source manifest changed")
    archive = SOURCE / row["archive"]
    if digest(archive) != row["archive_sha256"]:
        raise ValueError("The recovered source archive changed")
    with ZipFile(archive) as bundle:
        checksums = row["sources"] | row["support_files"]
        if set(bundle.namelist()) != set(checksums):
            raise ValueError("Unexpected files in recovered archive")
        for name, expected in checksums.items():
            data = bundle.read(name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Recovered source mismatch: {name}")
            file = destination / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=COMMANDS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--fresh-calibration", action="store_true", help="Use v6's own calibration rather than the archive")
    args = parser.parse_args()
    version = args.version
    output, dataset = args.output.resolve(), args.data.resolve()
    calibration = CALIBRATION.resolve()
    if args.fresh_calibration and version != "v6":
        parser.error("--fresh-calibration applies only to v6")
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
    # The historical package is first in both normal and namespace imports.
    env["PYTHONPATH"] = os.pathsep.join(str(path.resolve()) for item in env.get("PYTHONPATH", "").split(os.pathsep)
                                       if item and (path := Path(item)).resolve() != Path.cwd())
    with TemporaryDirectory(prefix=f"rca-legacy-{version}-") as directory:
        scratch = Path(directory)
        restore(version, scratch)
        shared = scratch / "results"
        (shared / "v6").mkdir(parents=True)
        shutil.copyfile(calibration, shared / "v6" / "cost_model.json")
        # v6.1's standalone reporting adapter expects the original fitted teacher
        # even though direct supervision is one-hot.
        teacher = Path("results/v59/teacher").resolve()
        (shared / "v59").mkdir()
        (shared / "v59" / "teacher").symlink_to(teacher, target_is_directory=True)
        if version == "v6":
            if not args.score_only and not args.fresh_calibration:
                output.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(calibration, output / "cost_model.json")
            calibration = output / "cost_model.json"
        common = ("--data", str(dataset), "--output", str(output))
        if not args.score_only:
            for module, *arguments in COMMANDS[version]:
                subprocess.run([sys.executable, "-m", module, *arguments, *common], cwd=scratch, env=env, check=True)
        if version == "v59-search":
            subprocess.run([sys.executable, "-m", "benchmarks.mnist_search", "evaluate", *common],
                           cwd=scratch, env=env, check=True)
        else:
            arm = "mnist" if version in ("v65", "v7") else "direct"
            subprocess.run([sys.executable, "-c", SCORE, version, str(output / arm), str(dataset), str(calibration)],
                           cwd=scratch, env=env, check=True)


if __name__ == "__main__":
    main()
