"""Run the active RCA acceptance protocol from the repository root."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[2] / "runs" / "incremental-refinement" / sys.argv[1]
root.mkdir(parents=True, exist_ok=False)
env = os.environ | dict.fromkeys(
    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"), "1"
) | {"PYTHONHASHSEED": "0"}
commands = [["v9_py.tasks", "--panel", "all", "--exact-suite", "all", "--output", str(root / "synthetic.jsonl")]]
commands += [
    ["v9_py.tasks.mnist", "--pilot-candidates", "--data", "/tmp/rca-mnist-30",
     "--output", str(root / f"mnist-{seed}"), "--seed", str(seed)]
    for seed in (59, 60)
]
for args in commands:
    cmd = ["taskset", "-c", "1", sys.executable, "-B", "-m", *args]
    start = perf_counter()
    code = subprocess.call(cmd, env=env)
    with (root / "commands.jsonl").open("a") as log:
        print(json.dumps({"command": cmd, "exit_code": code, "wall": perf_counter() - start}), file=log)
    if code or (args[0].endswith("mnist") and
                json.loads((root / f"mnist-{args[-1]}" / "metrics.json").read_text())
                ["partitions"]["test"]["final"]["accuracy"] <= .89):
        raise SystemExit(1)
