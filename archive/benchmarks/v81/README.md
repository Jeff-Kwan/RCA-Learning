# RCA v8.1 benchmarks

For exact v8.1 measurements, restore the [final-v8.1 core snapshot](../../../results/v82/v81_source_snapshot.patch) in a scratch copy. The v8.2 experiments also reuse the structural and trajectory harnesses.

Run from the repository root with the [research dependencies](../../requirements.txt). The [v8.1 report](../../../docs/archive/V81.md) describes the protocols. Use fresh directories when repeating a study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest discover -s tests -q
mkdir -p /tmp/rca-v81-study
python -m benchmarks.v81.activation --cpu-seconds 4 --conditional --output /tmp/rca-v81-study/activation
python -m benchmarks.v81.persistence --output /tmp/rca-v81-study/opportunity_replay.json
python -m benchmarks.v81.trajectories run --cpu-seconds 6 --wall-factor 7 --output /tmp/rca-v81-study/trajectories
python -m benchmarks.v81.verification replay --output /tmp/rca-v81-study/verification
python -m benchmarks.v81.verification run --cpu-seconds 4 --wall-factor 7 --output /tmp/rca-v81-study/verification
python -m benchmarks.v81.consolidation run --wall-factor 7 --output /tmp/rca-v81-study/consolidation
python -m benchmarks.v81.abstraction --wall-factor 7 --output /tmp/rca-v81-study/abstraction
python -m benchmarks.v81.mnist train --output /tmp/rca-v81-study/mnist
python -m benchmarks.v81.mnist train --arms greedy --cpu-seconds 60 --output /tmp/rca-v81-study/mnist-extended
```

The held-out protocol keeps test data outside training. After the v8 baseline and the v8.1 training arms freeze, score them and generate the curves.

```sh
python -m benchmarks.v81.mnist evaluate --arms v8-one greedy nonmonotonic dynamic greedy-full --output /tmp/rca-v81-study/mnist
python -m benchmarks.v81.mnist evaluate --arms greedy --output /tmp/rca-v81-study/mnist-extended
python -m benchmarks.v81.figures --output /tmp/rca-v81-study
```

## Exact final-v8 baseline replay

Use a scratch directory. The patch restores the final-v8 sources from the active v8.1 sources and the benchmark commands use the same data, costs and frozen protocol. The exact source digests are in the [v8 activation baseline protocol](../../../results/v81/activation_v8_protocol.json).

```sh
rca_root="$PWD"
rca_scratch="$(mktemp -d)"
cp -R rca benchmarks "$rca_scratch"
ln -s "$rca_root/results" "$rca_scratch/results"
ln -s "$rca_root/data" "$rca_scratch/data"
cd "$rca_scratch"
patch -p1 < "$rca_root/results/v81/v8_source_snapshot.patch"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python "$rca_root/benchmarks/v81/activation_v8.py" --output /tmp/rca-v81-study/activation-v8
python "$rca_root/benchmarks/v81/mnist.py" train --arms v8-one --output /tmp/rca-v81-study/mnist
cd "$rca_root"
```

The v8 patch is an archival reproduction artifact. v8.1 is the active learner. All program snapshots can run with the maintained native prediction command.
