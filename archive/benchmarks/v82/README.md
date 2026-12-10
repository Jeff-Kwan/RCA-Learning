# RCA v8.2 benchmarks

These commands reproduce the historical v8.2 study. Extract the [frozen v8.2 source](../../../results/v85/v82-source.zip) into a scratch checkout. The [report](../../../docs/archive/V82.md) explains the comparisons and which controls received supplied operands. Use the [v8.5 commands](../v85/README.md) for the maintained learner.

```sh
rca_project="$PWD"
rca_frozen="$(mktemp -d)"
python -m zipfile -e "$rca_project/results/v85/v82-source.zip" "$rca_frozen"
cp -R "$rca_project/benchmarks" "$rca_frozen/benchmarks"
ln -s "$rca_project/results" "$rca_frozen/results"
ln -s "$rca_project/data" "$rca_frozen/data"
cd "$rca_frozen"
```

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p /tmp/rca-v82-study
python -m benchmarks.v82.docking_diagnostics --output /tmp/rca-v82-study/docking
python -m benchmarks.v82.composition --cpu-seconds 4 --output /tmp/rca-v82-study/composition
python -m benchmarks.v82.composition_intervention --primary /tmp/rca-v82-study/composition --output /tmp/rca-v82-study/composition_intervention
python -m benchmarks.v82.composition_curves --output /tmp/rca-v82-study/composition
python -m benchmarks.v82.retrieval --output /tmp/rca-v82-study/retrieval
python -m benchmarks.v82.persistence --output /tmp/rca-v82-study/partial
python -m benchmarks.v81.trajectories run --cpu-seconds 4 --wall-factor 8 --output /tmp/rca-v82-study/development
python -m benchmarks.v81.consolidation run --wall-factor 8 --output /tmp/rca-v82-study/consolidation-final
python -m benchmarks.v82.reconstruction --output /tmp/rca-v82-study/reconstruction
python -m benchmarks.v82.reconstruction_followup --output /tmp/rca-v82-study/reconstruction
python -m benchmarks.v82.abstraction --composition /tmp/rca-v82-study/composition --output /tmp/rca-v82-study/abstraction
python -m benchmarks.v82.cumulative --output /tmp/rca-v82-study/cumulative
python -m benchmarks.v82.evidence run --output /tmp/rca-v82-study/evidence
python -m benchmarks.v82.mnist train --output /tmp/rca-v82-study/mnist
python -m benchmarks.v82.mnist train --arms single --cpu-seconds 60 --output /tmp/rca-v82-study/mnist-extended
```

Use the [v8.1 reverse patch](../../../results/v82/v81_source_snapshot.patch) in a scratch copy for the older composition baseline and MNIST reference. It restores the measured v8.1 core without installing another production learner. Apply the [composition snapshot patch](../../../results/v82/composition_source_snapshot.patch) in a separate v8.2 scratch copy for exact B and cumulative-transfer source provenance. Both patches apply from the source root with `patch -p1`.

```sh
rca_root="$PWD"
rca_scratch="$(mktemp -d)"
cp -R rca benchmarks "$rca_scratch"
ln -s "$rca_root/results" "$rca_scratch/results"
ln -s "$rca_root/data" "$rca_scratch/data"
cd "$rca_scratch"
patch -p1 < "$rca_root/results/v82/v81_source_snapshot.patch"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python "$rca_root/benchmarks/v82/baseline_composition.py" --output /tmp/rca-v82-study
python "$rca_root/benchmarks/v82/mnist.py" train --arms v81-greedy --output /tmp/rca-v82-study/mnist
cd "$rca_root"
```

After model freeze, evaluate MNIST and generate its learning and complexity curves.

```sh
python -m benchmarks.v82.mnist evaluate --arms v81-greedy single full-native --output /tmp/rca-v82-study/mnist
python -m benchmarks.v82.mnist evaluate --arms single --output /tmp/rca-v82-study/mnist-extended
python -m benchmarks.v82.figures --output /tmp/rca-v82-study
```
