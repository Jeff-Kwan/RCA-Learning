# RCA run artifacts

Raw metrics, traces, logs and trained models live locally under `v9_py/runs/`. The repository tracks the benchmark reports and runner source. Links to raw run files below work when those files are available locally.

The [acceptance scripts](../../v9_py/diagnostics/) are runnable from the repository root. To write a fixed-work trace to standard output, run `python -B -m v9_py.diagnostics.consolidation.trace zero`. Use `counted` or `expensive-verify` for the other clocks.

- [Fresh Reference2 comparison](rca-reference2-head-to-head.md) reports the full synthetic suite and serial 30- and 60-second MNIST fits for both learners.
- [Frozen Reference2 baseline](rca-reference2-baseline.md) contains the three reference trials and snapshot checksums.
- [Current synthetic protocol](../../v9_py/runs/memory-management/synthetic.jsonl) contains all 477 outputs from the memory-management validation.
- [MNIST local off](../../v9_py/runs/memory-management/local-off-30s/metrics.json) and [MNIST local on](../../v9_py/runs/memory-management/local-on-30s/metrics.json) contain the 30-second measurements and reloadable models. The matching pre-change metrics are [local off](../../v9_py/runs/memory-management/before-local-off-30s.json) and [local on](../../v9_py/runs/memory-management/before-local-on-30s.json).
- [120-second MNIST stress run](../../v9_py/runs/memory-management/local-on-120s/metrics.json) includes a reloadable model and [memory samples](../../v9_py/runs/memory-management/stress-memory.jsonl).
- [Pilot acquisition comparison](../../v9_py/runs/memory-management/pilot-30s.json) and the earlier [local-off profile](../../v9_py/runs/memory-management/before-local-off-profile.jsonl), [local-on profile](../../v9_py/runs/memory-management/before-local-on-profile.jsonl), and [release experiment](../../v9_py/runs/memory-management/before-release-profile.jsonl) record the separate acquisition and ownership investigations.

## Historical artifacts

Superseded and interrupted runs are available at commit `78771c0`. To inspect an old file named in a historical report, substitute its original path in `git show 78771c0:v9_py/runs/<directory>/<file>`.

Run outputs that were previously tracked are available at commit `39b7c35`. For example, inspect the structured comparison with `git show 39b7c35:v9_py/runs/reference2-head-to-head/comparison.json`. The historical prediction examples under `archive/examples/` also use local models and input arrays that can be recovered from that commit.
