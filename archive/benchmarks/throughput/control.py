"""Audit the cost and trajectory effect of the existing consolidation switch."""

import argparse
from functools import partial
from pathlib import Path

from .train import approx, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    approx.learn_approx = partial(approx.learn_approx, consolidation=False)
    train(args.output, args.data, "v8.5 consolidation off", profile=False)


if __name__ == "__main__":
    main()
