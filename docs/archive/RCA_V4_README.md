# RCA v4 reproduction

> Historical instructions kept for context. The commands below refer to retired code. See the [maintained RCA README](../../archive/README.md) for current commands.

Run from the RCA Learning directory with the existing `requirements.txt` dependencies. The v4 modules use the v2 expression format and v3 numerical evaluator. The older experiment source and frozen results are available for comparison.

## Main synthesis suite and ablations

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=results/v4-reproduction
python -m unittest discover -s tests

python -m rca_v4.experiment train --cpu .5 --output "$base/main"
python -m rca_v4.experiment evaluate --output "$base/main"

python -m rca_v4.experiment train --groups fresh --tasks narrow_xor2 and_comparisons \
  --modes v3 directed explore_random explore_diverse random_hybrid hybrid \
  --bootstrap 4 --cpu .5 --output "$base/stepping"
python -m rca_v4.experiment evaluate --output "$base/stepping"

for cap in 256 1200 5200; do
  out="$base/capacity_$cap"
  python -m rca_v4.experiment train --groups fresh --tasks narrow_parity3 narrow_parity4 \
    --modes hybrid random_hybrid --cpu .5 --capacity "$cap" --output "$out"
  python -m rca_v4.experiment evaluate --output "$out"
done
python -m rca_v4.experiment train --groups fresh \
  --tasks narrow_xor2 narrow_parity3 conditional nested_arithmetic --modes v3 hybrid \
  --vocabulary minimal --cpu .5 --output "$base/minimal"
python -m rca_v4.experiment evaluate --output "$base/minimal"

for mode in v3 directed explore_diverse hybrid; do
  out="$base/isolated/$mode"
  python -m rca_v4.experiment train --groups fresh --seeds 149 --tasks narrow_parity3 \
    --modes "$mode" --cpu .5 --output "$out"
  python -m rca_v4.experiment evaluate --output "$out"
done
```

`train` writes checkpoints and source and model hashes. `evaluate` verifies them before evaluating the final examples. The default CPU comparators use half a second per synthesis problem with a six-second elapsed guard. The clock can change how many steps finish. The replay examples are the original v3 replay cases. Fresh tasks have independent fitting, scoring, validation, and final samples, with a wider final integer range.

## Target-blind prelude, task streams, and statistical graph

```sh
python -m rca_v4.prelude train --output "$base/prelude"
python -m rca_v4.prelude evaluate --output "$base/prelude"
python -m rca_v4.stream stream --output "$base/stream"
python -m rca_v4.stream evaluate --output "$base/stream"
python -m rca_v4.stream statistical --output "$base/statistical"
python -m rca_v4.stream evaluate --output "$base/statistical"
python -m rca_v4.analyze "$base"
```

The stream compares reset, persistent functions, cached signatures within the same input context, executable calls, learned relational proposals, and both abstraction modes. The statistical study compares v4 with binned CPU tree learners. Full phase, archive, requirement, acceptance, and timing records are in each profile. [Research report](RCA_V4_REPORT.md)

## Execute a saved program or library entry

```sh
python -m rca_v4.experiment predict results/v4/examples/narrow_parity4.json inputs.npy parity.npy
python -m rca_v4.experiment predict results/v4/examples/relational_call.json inputs.npy contrast.npy
python -m rca_v4.experiment predict results/v4/examples/noisy_gate.json inputs.npy probabilities.npy
python -m rca_v4.library results/v4/examples/persistent_library.json
python -m rca_v4.library results/v4/examples/persistent_library.json \
  --index 0 --inputs inputs.npy --outputs entry.npy
```

Inputs are signed 32-bit integer NumPy arrays of shape `(N, 16)`. The narrow parity fixtures vary only the first eight columns. The learned gate returns two categorical probabilities per row. Libraries store portable expression definitions. Signatures are regenerated for new arrays.
