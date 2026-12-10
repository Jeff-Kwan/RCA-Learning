# RCA v8 benchmarks

These commands refer to the final-v8 source revision. Restore that revision in a scratch copy using the [v8.1 baseline replay guide](../v81/README.md#exact-final-v8-baseline-replay).

Run from the repository root with the [research dependencies](../../requirements.txt) and a single numerical-library thread. Supply fresh output paths to preserve frozen results. The [report](../../../docs/archive/V8.md) explains the protocols and limitations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s tests -q
python -m benchmarks.v8.construction_diagnostics --output /tmp/rca-v8-study
python -m benchmarks.v8.evidence_diagnostics --output /tmp/rca-v8-study
python -m benchmarks.v8.development run --wall-factor 6 --output /tmp/rca-v8-study/development
python -m benchmarks.v8.organization frontier --output /tmp/rca-v8-study
python -m benchmarks.v8.organization trajectories --output /tmp/rca-v8-study
python -m benchmarks.v8.language_diagnostics --output /tmp/rca-v8-study
python -m benchmarks.v8.language_transfer --output /tmp/rca-v8-study
python -m benchmarks.v8.language_consolidation --output /tmp/rca-v8-study
python -m benchmarks.v8.language_oracle_recheck --output /tmp/rca-v8-study
python -m benchmarks.v8.mnist train --arms full-cpu one-cpu full30 one30 evidence30 full60 --output /tmp/rca-v8-study/mnist
python -m benchmarks.v8.mnist evaluate --arms full-cpu one-cpu full30 one30 evidence30 full60 --output /tmp/rca-v8-study/mnist
python -m benchmarks.v8.figures --output /tmp/rca-v8-study
```

The MNIST commands use the [verified IDX data](../mnist/README.md). For a smoke test pass `--smoke --arms full30` and use a separate output. CPU-controlled experiments have a separate wall ceiling to accommodate shared hosts. The exact development-study source snapshot and replay instructions are in the [development records](../../../results/v8/development/README.md). Generic native and fitting warmup is measured separately. The [frozen records](../../../results/v8/README.md) include the actual budget used and model hashes.
