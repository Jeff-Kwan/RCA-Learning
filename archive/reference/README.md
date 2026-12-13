# Frozen RCA Python reference

This frozen snapshot contains the exact and approximate learners, their CLI, the synthetic and MNIST task runners, and the MNIST operation costs. Use [the active Python package](../../v9_py/README.md) for implementation changes. See the [baseline report](../../docs/reports/rca-python-reference-baseline.md) for past measurements.

From the repository root, check the snapshot and view the CLI.

```sh
(cd archive/reference && sha256sum -c SHA256SUMS)
python -B -m archive.reference --help
```

Copy the snapshot to a writable directory before running the synthetic suite.

```sh
reference_run=$(mktemp -d)
cp -R archive/reference "$reference_run/reference"
(cd "$reference_run" && python -B -m reference.tasks --panel all --exact-suite all)
```

The MNIST runner accepts an explicit output path. Point it to a new directory outside the snapshot and provide the four original MNIST IDX gzip files.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python -B -m archive.reference.tasks.mnist --data /path/to/mnist --output v9_py/runs/reference-mnist-30s
```
