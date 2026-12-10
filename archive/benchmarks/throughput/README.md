# RCA throughput audit

Run from the repository root with the project's numerical dependencies. This diagnostic uses the existing default learner. It does not modify production source.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
root="$PWD/results/throughput"
python -m benchmarks.throughput.train train --output "$root/current"
bash benchmarks/throughput/historical.sh v8.2 "$root/v82"
bash benchmarks/throughput/historical.sh v8.1 "$root/v81"
bash benchmarks/throughput/historical.sh v8 "$root/v8"
python -m benchmarks.throughput.phase_run --output "$root/phase"
python -m benchmarks.throughput.train train --profile --output "$root/profile"
python -m benchmarks.throughput.control --output "$root/consolidation-off"
for arm in current v82 v81 v8 phase profile consolidation-off; do
  python -m benchmarks.throughput.train score --output "$root/$arm"
done
python -m benchmarks.throughput.replay freeze --output "$root/fixture.json"
python -m benchmarks.throughput.replay complete --output "$root/candidates.json"
python -m benchmarks.throughput.replay run --memory --output "$root/replay-current.json"
bash benchmarks/throughput/historical.sh v8.2 "$root/replay-v82.json" replay
bash benchmarks/throughput/historical.sh v8.1 "$root/replay-v81.json" replay
bash benchmarks/throughput/historical.sh v8 "$root/replay-v8.json" replay
python -m benchmarks.throughput.interventions --output "$root/interventions.json"
```

Use fresh destinations or a scratch copy so the commands preserve frozen results. For a custom root outside this repository, explicitly supply the matching paths to the replay's trajectory, fixture and completed-candidate files. The historical shell runner expects the recorded raw-data and legacy protocol archives. It extracts source in temporary directories, checks each recorded source digest, and never replaces the active learner. Test scoring verifies every frozen file before loading the official split. The deterministic Python call profile is deliberately separate from the clean timed comparison.

## Earlier versions

The v5.9 through v7 commands use the [recovered source snapshots](../../../results/throughput/legacy/recovered-source/README.md), the archived partitions and the original wall allowances. Use `--score-only` for an already frozen training run.

```sh
for version in v59 v59-search v6 v61-original v61 v65 v7; do
  case "$version" in
    v6) destination="v6-frozen-cost-rerun" ;;
    *) destination="$version-rerun" ;;
  esac
  python -m benchmarks.throughput.rerun_legacy "$version" --output "$root/legacy/$destination"
done
python -m benchmarks.throughput.rerun_legacy v6 --fresh-calibration --output "$root/legacy/v6-rerun"
```

Regenerate the tables and figures after the learning runs are available.

```sh
python -m benchmarks.throughput.historical --output "$root"
python -m benchmarks.throughput.figures --output "$root"
```

The fixed-work diagnostics have independent commands.

```sh
python -m benchmarks.throughput.legacy exact --directory "$root/legacy/v55"
python -m benchmarks.throughput.legacy portable --directory "$root/legacy"
for mode in reference compiled compare; do
  python -m benchmarks.v65.fixed_work "$mode" --output "$root/legacy/v65-fixed"
done
python -m benchmarks.v7.inversion --output "$root/legacy/v7-inversion"
```

The v5.5 directory supplies its standalone source zip and exact Boolean task. Portable execution uses archived models and the current native runtime. The [report](../../../docs/THROUGHPUT.md) gives the protocols and [results](../../../results/throughput/README.md) index the measurements.
