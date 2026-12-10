#!/usr/bin/env bash
# Archive restoration runs under /tmp and uses the current audit harness.
set -euo pipefail
repo="$(pwd)"
version="${1:?Pass v8, v8.1, or v8.2}"
output="${2:?Pass an absolute output path}"
action="${3:-train}"
scratch="$(mktemp -d /tmp/rca-throughput-source.XXXXXX)"
python -m zipfile -e results/v85/v82-source.zip "$scratch"
case "$version" in
  v8.2) manifest=results/v85/v82-source.json ;;
  v8.1|v8)
    (cd "$scratch" && patch --quiet -p1 < "$repo/results/v82/v81_source_snapshot.patch")
    manifest=results/v82/mnist/v81-greedy/frozen.json
    if [[ "$version" == v8 ]]; then
      (cd "$scratch" && patch --quiet -p1 < "$repo/results/v81/v8_source_snapshot.patch")
      manifest=results/v81/mnist/v8-one/frozen.json
    fi ;;
  *) exit 2 ;;
esac
python - "$scratch" "$manifest" <<'PY'
from pathlib import Path
from hashlib import sha256
import json
import sys

scratch = Path(sys.argv[1])
record = json.loads(Path(sys.argv[2]).read_text())
sources = {name: value if isinstance(value, str) else value["sha256"]
           for name, value in record.get("sources", record["files"]).items() if name.startswith("rca/")}
assert sources
for name, value in sources.items():
    assert sha256((scratch / name).read_bytes()).hexdigest() == value, name
assert set(sources) == {str(path.relative_to(scratch)) for path in (scratch / "rca").glob("*.py")}
PY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH="$scratch:$repo${PYTHONPATH:+:$PYTHONPATH}"
ln -s "$repo/results" "$scratch/results"
cd "$scratch"
if [[ "$action" == replay ]]; then
  python -m benchmarks.throughput.replay run --version "$version" --output "$output" --data "$repo/data"
  exit
fi
python - "$version" "$output" "$repo/data" <<'PYTHON'
from functools import partial
from pathlib import Path
import sys

from benchmarks.throughput.train import approx, train

version, output, dataset = sys.argv[1:]
if version == "v8":
    approx.learn_approx = partial(approx.learn_approx, population=1)
train(Path(output), Path(dataset), version, False)
PYTHON
