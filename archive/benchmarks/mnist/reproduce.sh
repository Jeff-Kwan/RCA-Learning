#!/usr/bin/env bash
set -euo pipefail
output=${1:-results/v6-reproduction}
data_dir=${2:-data}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

for stage in direct distill activations transfer; do
  python -m benchmarks.mnist train "$stage" --data "$data_dir" --output "$output"
done
python -m benchmarks.mnist evaluate --data "$data_dir" --output "$output"
python -m benchmarks.mnist.plot --output "$output"
