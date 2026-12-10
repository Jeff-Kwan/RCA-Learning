"""Run the phase timers and counters without continuous Python call profiling."""

import argparse
from pathlib import Path

from . import instrument
from .train import train


class PhaseMonitor(instrument.Monitor):
    def install(self):
        super().install()
        self.profiler.disable()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    instrument.Monitor = PhaseMonitor
    train(args.output, args.data, "v8.5 phase timers", profile=True)


if __name__ == "__main__":
    main()
