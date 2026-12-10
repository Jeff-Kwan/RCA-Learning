# Frozen RCA Python reference

This is the post-cleanup `v9_py` snapshot captured on 2026-12-10. It contains the exact and approximate learners, their CLI, the synthetic and MNIST task runners, and the frozen MNIST operation costs. Make future implementation changes in the parent `v9_py` package and keep this baseline fixed. The recorded baseline solved 477 of 477 synthetic outputs and reached 88.85% and 89.18% official-test accuracy in two nominal 30-process-CPU-second MNIST runs. [Verification and saved runs](../runs/cleanup-verification.md)

From the directory containing `v9_py`, check the snapshot and view the CLI.

```sh
(cd v9_py/reference && sha256sum -c SHA256SUMS)
python -B -m v9_py.reference --help
```

The recorded runs used Python 3.14.7, NumPy 2.5.3, and Numba 0.68.1. To run the synthetic suite and keep its output in a separate directory, copy the snapshot there first.

```sh
reference_run=$(mktemp -d)
cp -R v9_py/reference "$reference_run/reference"
(cd "$reference_run" && python -B -m reference.tasks --panel all --exact-suite all)
```

The MNIST runner accepts an explicit output path. Point it to a new directory outside the snapshot and provide the four original MNIST IDX gzip files.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python -B -m v9_py.reference.tasks.mnist --data /path/to/mnist --output v9_py/runs/reference-mnist-30s
```
