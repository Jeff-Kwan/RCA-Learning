# RCA run artifacts

Raw metrics, traces, logs and trained models live locally under `v9_py/runs/`. The repository tracks the benchmark reports and runner source. Links to raw run files below work when those files are available locally.

The [acceptance scripts](../../v9_py/diagnostics/) are runnable from the repository root. To write a fixed-work trace to standard output, run `python -B -m v9_py.diagnostics.consolidation.trace zero`. Use `counted` or `expensive-verify` for the other clocks.

## Reproduce from a checkout

Use the [pinned Python setup](../../v9_py/README.md#set-up-and-run) and the [task commands](../../v9_py/tasks/README.md). The synthetic protocol, fast tests, and fixed-work trace generator use the tracked source and generate their own inputs. MNIST needs the four external gzip files listed in the task guide. The archived Reference2 CLI has separate dependencies and instructions.

For a deterministic comparison, generate traces from both the candidate and a checkout or `git archive` of the reference commit, using the same Python and NumPy environment. Commit `803d135` contains the verified resolution and edit-emission implementation and the tracked trace runner. Run the following from the root of each checkout, using a distinct output directory for each.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0
trace_dir=$(mktemp -d)
for clock in zero counted expensive-verify; do
  python -B -m v9_py.diagnostics.consolidation.trace "$clock" > "$trace_dir/$clock.json" || exit 1
done
printf '%s\n' "$trace_dir"
```

Use `diff -r` on the two trace directories. Previously saved traces under `v9_py/runs/` are local outputs. Timed protocol runs reproduce the inputs and budgets. CPU timings and the final programs can vary with the host.

## Clean export check

The export was populated with `git checkout-index` and started without local run outputs, datasets, or a custom `PYTHONPATH`. With Python 3.14.7 and NumPy 2.5.3, all three examples and 201 fast tests passed. The full synthetic protocol solved 477/477 outputs across all declared partitions. With the four externally supplied, checksum-verified MNIST files, the seed-59 run reached 89.86% official-test accuracy in 30.006 process CPU seconds and reproduced predictions after reloading its model. All three fixed-work trace clocks also matched the saved reference byte for byte.

## Reports

- [Fresh Reference2 comparison](rca-reference2-head-to-head.md) reports the full synthetic suite and serial 30- and 60-second MNIST fits for both learners.
- [First frozen Python reference baseline](rca-python-reference-baseline.md) summarizes the earlier snapshot.
- [Frozen Reference2 baseline](rca-reference2-baseline.md) contains the three reference trials and snapshot checksums.
- [Current synthetic protocol](../../v9_py/runs/memory-management/synthetic.jsonl) contains all 477 outputs from the memory-management validation.
- [MNIST local off](../../v9_py/runs/memory-management/local-off-30s/metrics.json) and [MNIST local on](../../v9_py/runs/memory-management/local-on-30s/metrics.json) contain the 30-second measurements and reloadable models. The matching pre-change metrics are [local off](../../v9_py/runs/memory-management/before-local-off-30s.json) and [local on](../../v9_py/runs/memory-management/before-local-on-30s.json).
- [120-second MNIST stress run](../../v9_py/runs/memory-management/local-on-120s/metrics.json) includes a reloadable model and [memory samples](../../v9_py/runs/memory-management/stress-memory.jsonl).
- [Pilot acquisition comparison](../../v9_py/runs/memory-management/pilot-30s.json) and the earlier [local-off profile](../../v9_py/runs/memory-management/before-local-off-profile.jsonl), [local-on profile](../../v9_py/runs/memory-management/before-local-on-profile.jsonl), and [release experiment](../../v9_py/runs/memory-management/before-release-profile.jsonl) record the separate acquisition and ownership investigations.

## Historical artifacts

Superseded and interrupted runs are available at commit `78771c0`. To inspect an old file named in a historical report, substitute its original path in `git show 78771c0:v9_py/runs/<directory>/<file>`.

Run outputs that were previously tracked are available at commit `39b7c35`. For example, inspect the structured comparison with `git show 39b7c35:v9_py/runs/reference2-head-to-head/comparison.json`. The historical prediction examples under `archive/examples/` also use local models and input arrays that can be recovered from that commit.
