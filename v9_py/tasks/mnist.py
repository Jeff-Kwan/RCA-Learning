"""Fit raw MNIST with unified RCA and score the final verified executable."""

import argparse
from dataclasses import replace
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from struct import unpack
from time import perf_counter, process_time

import numpy as np

from ..src.computation import Computation
from ..src.language import Language
from ..src.objectives.categorical import Categorical, class_prior, cross_entropy
from ..src.plugins import Argument, Definition
from ..src.policies import LearningPolicies
from ..src.primitives.image import IMAGE, PIXEL_READ, RECT_SUM, SIDE, image, rectangles as rectangle_primitives
from ..src.primitives.scores import ADD, BIN, CLASSES, CONSTANT, LOOKUP, RECT_BIN, SCORES, image_scores
from ..src.representation import Application, Input, Observations, ObservationScope, Slot, Value
from ..src.scheduler import Budget
from ..src.telemetry import Telemetry
from ..src.workflow import RCA, Task
from ..task.costs import StructuralCosts

SEED = 59
FORMAT = "rca-src-mnist-v1"
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _language(local_extensions, rectangles, key_docking):
    inputs = (image, rectangle_primitives) if rectangles else (image,)
    return (*inputs, image_scores(local_extensions=local_extensions, with_rectangles=rectangles,
                                 key_docking=key_docking))


LANGUAGE = _language(False, True, False)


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


class MnistCosts(StructuralCosts):
    """Estimated deployed microseconds per image using frozen native operation costs."""

    def __init__(self, costs):
        super().__init__()
        self.costs = costs
        self.weights = {
            PIXEL_READ: costs["at"],
            RECT_SUM: costs["rect"],
            CONSTANT: costs["constant"] + CLASSES * costs["vector_value"],
            BIN: costs["key"],
            RECT_BIN: costs["key"],
            LOOKUP: costs["lookup"] + CLASSES * costs["vector_value"],
            ADD: costs["add"] + CLASSES * costs["vector_value"],
        }

    def execution(self, term, observations, computation):
        def visit(node):
            if not isinstance(node, Application):
                return 0.
            if node.definition not in self.weights:
                return visit(computation.instantiate(node))
            return self.weights[node.definition] + sum(map(visit, node.arguments))

        return self.costs["row_base"] + visit(term)


def declare_task(inputs, targets, budget, costs, *, key_docking=False, local_extensions=False, rectangles=True):
    def observations(split, index):
        return Observations(ObservationScope(split), inputs[index], targets[index])

    prior = Application(CONSTANT, (Value(SCORES, class_prior(targets[0])),), SCORES)
    language = _language(local_extensions, rectangles, key_docking)
    return Task(IMAGE, SCORES, SCORES, observations("fit", 0), observations("verification", 1),
                language, Categorical(), budget, MnistCosts(costs), prior)


def write_json(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def encode(term):
    if isinstance(term, Application):
        return {"apply": term.definition, "type": term.type, "arguments": [encode(arg) for arg in term.arguments]}
    if isinstance(term, Value):
        return {"value": term.value, "type": term.type}
    if isinstance(term, Slot):
        return {"slot": term.index, "type": term.type, "role": term.role}
    return {"input": term.type}


def _literal(value):
    return tuple(map(_literal, value)) if isinstance(value, list) else value


def decode(record):
    if "apply" in record:
        return Application(record["apply"], tuple(map(decode, record["arguments"])), record["type"])
    if "value" in record:
        return Value(record["type"], _literal(record["value"]))
    if "slot" in record:
        return Slot(record["slot"], record["type"], record["role"])
    return Input(record["input"])


def save_model(path, program, computation):
    language = computation.language
    required = {}

    def include(term):
        for _, node in computation.occurrences(term):
            if not isinstance(node, Application) or node.definition in required:
                continue
            definition = language.definition(node.definition)
            if definition.schema is None:
                continue
            if definition.relations:
                raise ValueError("MNIST has no portable parameter relations")
            include(definition.schema)
            required[definition.name] = {"name": definition.name, "output": definition.output,
                "inputs": [{"type": arg.type, "role": arg.role} for arg in definition.inputs],
                "schema": encode(definition.schema)}

    include(program)
    write_json(path, {"format": FORMAT, "program": encode(program), "definitions": list(required.values())})


def load_model(path):
    model = json.loads(path.read_text())
    if model["format"] != FORMAT:
        raise ValueError("Unsupported MNIST model format")
    language = Language.assemble(LANGUAGE)
    for record in model["definitions"]:
        language.retain(Definition(record["name"], tuple(Argument(**arg) for arg in record["inputs"]),
                                   record["output"], schema=decode(record["schema"])))
    computation = Computation(language, IMAGE)
    program = decode(model["program"])
    if computation.validate(program) != SCORES:
        raise ValueError("Expected a ten-class score program")
    return computation, program


def predict(computation, program, images):
    return computation.evaluate(program, Observations(ObservationScope("inference"), images, None)).values


def metrics(logits, targets):
    return {"accuracy": float(np.mean(logits.argmax(axis=1) == targets.argmax(axis=1))),
            "cross_entropy": float(cross_entropy(logits, targets).mean())}


def warmup(costs):
    images = np.zeros((32, SIDE, SIDE), dtype=np.uint8)
    labels = np.arange(32) % 2
    images[:, 0, 0] = 255 * labels
    targets = np.eye(CLASSES, dtype=np.float32)[labels]
    task = declare_task((images, images), (targets, targets), Budget(work=8), costs)
    engine = RCA(task)
    state = engine.run()
    if not state.revision:
        raise RuntimeError("MNIST kernel warmup did not commit a correction")
    metrics(predict(engine.computation, state.program, images), targets)


def fit(dataset, output, cpu_seconds=30, *, seed=SEED, key_docking=False, local_extensions=False, rectangles=True,
        pilot_candidates=False):
    output.mkdir(parents=True, exist_ok=False)
    cost_bytes = Path(__file__).with_name("mnist-costs.json").read_bytes()
    costs = json.loads(cost_bytes)
    warmup(costs)
    wall_start, cpu_start = perf_counter(), process_time()
    images = read_idx(dataset / "train-images-idx3-ubyte.gz", (60_000, SIDE, SIDE))
    labels = read_idx(dataset / "train-labels-idx1-ubyte.gz", (60_000,))
    order = np.random.default_rng(seed).permutation(len(labels))
    parts = np.split(order, (48_000, 54_000))
    one_hot = np.eye(CLASSES, dtype=np.float32)
    xs = tuple(images[rows] for rows in parts)
    ys = tuple(one_hot[labels[rows]] for rows in parts)
    del images, labels
    task = declare_task(xs, ys, Budget(), costs, key_docking=key_docking,
                        local_extensions=local_extensions, rectangles=rectangles)
    telemetry = Telemetry()
    setup_cpu, setup_wall = process_time() - cpu_start, perf_counter() - wall_start
    task = replace(task, budget=Budget(cpu=max(0., cpu_seconds - setup_cpu),
                                       wall=max(0., 8 * cpu_seconds - setup_wall)))
    engine = RCA(task, telemetry=telemetry, policies=LearningPolicies(pilot_candidates=pilot_candidates))
    state = engine.run()
    elapsed_cpu, elapsed_wall = process_time() - cpu_start, perf_counter() - wall_start
    peak_rss = getrusage(RUSAGE_SELF).ru_maxrss / 1024  # Linux reports KiB.
    learning = telemetry.report()

    model = output / "model.json"
    save_model(model, state.program, engine.computation)
    reloaded, program = load_model(model)
    test_x = read_idx(dataset / "t10k-images-idx3-ubyte.gz", (10_000, SIDE, SIDE))
    test_y = one_hot[read_idx(dataset / "t10k-labels-idx1-ubyte.gz", (10_000,))]
    partitions = dict(zip(("fit", "verification", "validation", "test"), zip((*xs, test_x), (*ys, test_y))))
    results = {}
    for name, (x, y) in partitions.items():
        fitted = predict(reloaded, program, x)
        if not np.array_equal(fitted, predict(engine.computation, state.program, x)):
            raise RuntimeError(f"Reloaded program changed {name} predictions")
        initial = predict(engine.computation, task.initial_program, x)
        results[name] = {"rows": len(y), "initial": metrics(initial, y), "final": metrics(fitted, y)}
    report = {
        "format": FORMAT, "seed": seed, "cpu_budget": cpu_seconds, "key_docking": key_docking,
        "local_extensions": local_extensions, "rectangles": rectangles,
        "pilot_candidates": pilot_candidates,
        "cpu_seconds": elapsed_cpu, "wall_seconds": elapsed_wall,
        "setup_cpu_seconds": setup_cpu, "setup_wall_seconds": setup_wall,
        "process_peak_rss_mib_at_training_end": peak_rss,
        "termination": learning["run"]["termination"], "revisions": state.revision,
        "contextual_batch_commits": sum(key == ("propose", "contextual") for key, *_ in state.contributions),
        "rectangle_occurrences": sum(isinstance(term, Application) and term.definition == RECT_SUM
                                     for _, term in engine.computation.occurrences(state.program)),
        "cost_sha256": sha256(cost_bytes).hexdigest(), "dataset_sha256": CHECKSUMS,
        "split_order_sha256": sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "environment": {name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONHASHSEED")},
        "partitions": results, "prediction_reload_exact": True,
        "program_description_units": task.costs.description(state.program, engine.computation),
        "estimated_execution_us_per_image": task.costs.execution(state.program, task.verification, engine.computation),
        "telemetry": learning,
    }
    write_json(output / "metrics.json", report)
    print(f"{elapsed_cpu:.2f} CPU s, {elapsed_wall:.2f} wall s, {state.revision} commits, "
          f"{results['test']['final']['accuracy']:.2%} test accuracy")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory containing the four IDX gzip files")
    parser.add_argument("--output", type=Path, required=True, help="new directory for model and measurements")
    parser.add_argument("--cpu-seconds", type=int, choices=(30, 60, 120), default=30)
    parser.add_argument("--seed", type=int, default=SEED, help="seed for the training partition permutation")
    parser.add_argument("--key-docking", action="store_true", help="enable experimental lookup-key proposals")
    parser.add_argument("--local-extensions", action=argparse.BooleanOptionalAction, default=False,
                        help="also fit score corrections at compatible local occurrences")
    parser.add_argument("--rectangles", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pilot-candidates", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    fit(args.data, args.output, args.cpu_seconds, seed=args.seed, key_docking=args.key_docking,
        local_extensions=args.local_extensions, rectangles=args.rectangles, pilot_candidates=args.pilot_candidates)


if __name__ == "__main__":
    main()
