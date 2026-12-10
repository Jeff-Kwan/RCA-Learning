"""Fit raw MNIST for 30 process CPU seconds and score the saved programs."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median
from struct import unpack
from time import perf_counter, process_time

import numpy as np

from ..approximate import learn_approx, warmup
from ..native import compile_native, set_operation_costs
from ..representation import from_data, to_data
from ..verification import measured_metrics


SEED = 59
BUDGET = 30.
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def read_idx(path, shape):
    with path.open("rb") as compressed:
        if file_digest(compressed, "sha256").hexdigest() != CHECKSUMS[path.name]:
            raise ValueError(f"Incorrect MNIST checksum: {path}")
    with gzip.open(path, "rb") as stream:
        fields = len(shape) + 1
        header = unpack(">" + "I" * fields, stream.read(4 * fields))
        if header != (0x800 + len(shape), *shape):
            raise ValueError(f"Unexpected MNIST IDX header: {path}")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def evaluate(program, images, targets):
    plan = compile_native(from_data(program))
    outputs = []
    total_cost = 0.
    for start in range(0, len(images), 1024):
        scores, cost = plan.run(images[start:start + 1024], profile=True)
        outputs.append(scores)
        total_cost += cost * len(scores)
    result = measured_metrics(np.concatenate(outputs), targets, "categorical",
                              plan.size_bytes, total_cost / len(images))
    batch = images[:512]
    plan.predict(batch)
    samples = []
    for _ in range(5):
        start = process_time()
        for _ in range(8):
            plan.predict(batch)
        samples.append((process_time() - start) * 1e6 / (8 * len(batch)))
    return result | {"warm_batch512_cpu_us_per_image": median(samples)}


def write_json(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fit(dataset, output):
    output.mkdir(parents=True, exist_ok=False)
    costs_path = Path(__file__).with_name("mnist-costs.json")
    costs = costs_path.read_bytes()
    warmup()
    set_operation_costs(json.loads(costs))
    started = perf_counter(), process_time()
    images = read_idx(dataset / "train-images-idx3-ubyte.gz", (60_000, 28, 28))
    labels = read_idx(dataset / "train-labels-idx1-ubyte.gz", (60_000,))
    parts = np.split(np.random.default_rng(SEED).permutation(len(labels)), (48_000, 54_000))
    one_hot = np.eye(10, dtype=np.float32)
    xs = tuple(images[rows] for rows in parts)
    ys = tuple(one_hot[labels[rows]] for rows in parts)
    del images, labels
    result = learn_approx(xs, ys, seed=SEED, name="mnist", started=started,
                          seconds=8 * BUDGET, cpu_seconds=BUDGET, checkpoints=(10., BUDGET))
    checkpoint = result["last_checkpoint"]
    selected = to_data(result["program"])
    write_json(output / "model.json", {"task": "categorical", "program": selected})
    write_json(output / "checkpoint.json", checkpoint)

    test_x = read_idx(dataset / "t10k-images-idx3-ubyte.gz", (10_000, 28, 28))
    test_y = one_hot[read_idx(dataset / "t10k-labels-idx1-ubyte.gz", (10_000,))]
    protected_test = evaluate(checkpoint["program"], test_x, test_y)
    selected_test = (protected_test if checkpoint["program"] == selected
                     else evaluate(selected, test_x, test_y))
    report = {
        "seed": SEED, "cpu_budget": BUDGET, "cpu_seconds": result["cpu_seconds"],
        "wall_seconds": result["wall_seconds"], "termination": result["termination"],
        "cost_sha256": sha256(costs).hexdigest(), "dataset_sha256": CHECKSUMS,
        "split_rows": result["split_rows"], "protected": {
            "cpu_seconds": checkpoint["cpu_seconds"], "wall_seconds": checkpoint["wall_seconds"],
            "fit": checkpoint["fit"], "validation": checkpoint["validation"], "test": protected_test,
            "peak_rss_mib": checkpoint["peak_rss_mib"],
        },
        "selected": result["metrics"] | {"test": selected_test},
        "selected_is_protected": selected == checkpoint["program"],
    }
    write_json(output / "metrics.json", report)
    print(f"{result['cpu_seconds']:.2f} CPU s, {result['wall_seconds']:.2f} wall s, "
          f"{selected_test['accuracy']:.2%} selected test accuracy")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory containing the four MNIST IDX gzip files")
    parser.add_argument("--output", type=Path, required=True, help="new directory for programs and measurements")
    args = parser.parse_args()
    fit(args.data, args.output)


if __name__ == "__main__":
    main()
