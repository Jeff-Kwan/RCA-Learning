# Frozen RCA Python reference 2

This snapshot captures the active `v9_py` learner on 2026-12-10, after the source consolidation and cleanup of the bounded exact search and legacy approximate options. It contains all 20 learner modules, the package entry points, the bundled synthetic and MNIST task runners, and the MNIST operation costs. Future implementation changes belong in the parent package.

Run these commands from the directory containing `v9_py` to verify the snapshot and view the CLI.

```sh
(cd v9_py/reference2 && sha256sum -c SHA256SUMS)
python -B -m v9_py.reference2 --help
```

The synthetic runner writes a `runs` directory inside its package. Use a writable copy for experiments.

```sh
reference_run=$(mktemp -d)
cp -R v9_py/reference2 "$reference_run/reference2"
chmod u+w "$reference_run/reference2"
(cd "$reference_run" && python -B -m reference2.tasks --panel all --exact-suite all)
```

The MNIST runner takes an explicit output directory. Supply the original MNIST IDX gzip files and direct the output outside the snapshot.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python -B -m v9_py.reference2.tasks.mnist --data /path/to/mnist --output v9_py/runs/reference2-mnist-30s
```
