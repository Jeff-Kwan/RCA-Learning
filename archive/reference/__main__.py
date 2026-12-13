"""Train the standalone RCA engine or execute its JSON output."""

import argparse
import json
from pathlib import Path

import numpy as np

from .representation import from_data, to_data
from .learner import Config, learn, learn_approx
from .library import Library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("observations", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--kind", required=True, choices=("bool", "int", "seq", "categorical", "boolean", "mse", "mae"))
    fit.add_argument("--task", default="task")
    fit.add_argument("--seconds", type=float)
    fit.add_argument("--library", type=Path)
    predict = sub.add_parser("predict")
    predict.add_argument("model", type=Path)
    predict.add_argument("inputs", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--definition", type=int)
    args = parser.parse_args()
    if args.command == "train":
        with np.load(args.observations, allow_pickle=False) as values:
            splits = ("fit", "score", "validation")
            xs = tuple(values[f"x_{key}"] for key in splits)
            ys = tuple(values[f"y_{key}"] for key in splits)
        stored = json.loads(args.library.read_text()) if args.library else {}
        library = Library.restore(stored.get("definitions", ()), abstractions=stored.get("abstractions", ()))
        if args.kind in ("bool", "int", "seq"):
            seconds = .52 if args.seconds is None else args.seconds
            learned, cost = learn(xs, (ys,), (args.kind,), library, Config(seconds=seconds), task=args.task)
            record = learned[0] | cost | {"definitions": library.snapshot(),
                                          "abstractions": library.language.snapshot()}
        else:
            from .approximate import warmup

            preparation = warmup()
            seconds = 30. if args.seconds is None else args.seconds
            result = learn_approx(xs, ys, library, task=args.kind, seconds=seconds, name=args.task)
            record = result | {"program": to_data(result["program"]), "definitions": result["library"],
                               "native_setup": preparation}
        args.output.write_text(json.dumps(record, indent=2) + "\n")
    else:
        record = json.loads(args.model.read_text())
        if args.definition is None:
            model = record["program"]
        elif 0 <= args.definition < len(record["definitions"]):
            model = record["definitions"][args.definition]["term"]
        else:
            parser.error("Choose an existing library definition.")
        if model is None:
            parser.error("The model file has no executable program.")
        from .native import compile_native

        plan = compile_native(from_data(model))
        apply = plan.predict if plan.kind == "scores" else plan.run
        np.save(args.output, apply(np.load(args.inputs, allow_pickle=False)), allow_pickle=False)


if __name__ == "__main__":
    main()
