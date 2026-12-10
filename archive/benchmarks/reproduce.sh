#!/usr/bin/env bash
set -euo pipefail
output=${1:-results/v55-current}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$output/profiles"

for panel in historical fresh; do
  python -m benchmarks.bench train --panel "$panel" --output "$output/main-$panel"
done
for panel in historical fresh; do
  python -m benchmarks.bench evaluate --output "$output/main-$panel"
done

ablation() {
  local label=$1
  shift
  python -m benchmarks.bench train --suites standalone curricula overlap depth \
    --output "$output/ablation-$label" "$@"
  python -m benchmarks.bench evaluate --output "$output/ablation-$label"
}
ablation staged --ordering staged
ablation first --alias-policy first
ablation distinct --representatives 2 --alias-policy distinct
ablation checked --representatives 2 --alias-policy checked
ablation unpacked --no-fast-pairs
ablation small --capacity 2 --workspace 2
ablation archive2 --capacity 2
ablation workspace2 --workspace 2
ablation reset --reset
ablation uncached --no-cache

python -m benchmarks.transfer train --reference "$output/main-historical" --output "$output/transfer"
python -m benchmarks.transfer evaluate --output "$output/transfer"
for profile in startup instrument algebra; do
  python -m benchmarks.diagnostics "$profile" --output "$output/profiles/$profile.json"
done
python -m benchmarks.analyze --root "$output"
