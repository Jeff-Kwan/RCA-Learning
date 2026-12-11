# Saved RCA runs

- [Fresh Reference2 comparison](reference2-head-to-head/README.md) reports the full synthetic suite and serial 30- and 60-second MNIST fits for both learners.
- [Frozen Reference2 baseline](reference2-baseline/README.md) contains the three reference trials and snapshot checksums.
- [Current synthetic protocol](memory-management/synthetic.jsonl) contains all 477 outputs from the memory-management validation.
- [MNIST local off](memory-management/local-off-30s/metrics.json) and [MNIST local on](memory-management/local-on-30s/metrics.json) contain the 30-second measurements and reloadable models. The matching pre-change metrics are [local off](memory-management/before-local-off-30s.json) and [local on](memory-management/before-local-on-30s.json).
- [120-second MNIST stress run](memory-management/local-on-120s/metrics.json) includes a reloadable model and [memory samples](memory-management/stress-memory.jsonl).
- [Pilot acquisition comparison](memory-management/pilot-30s.json) and the earlier [local-off profile](memory-management/before-local-off-profile.jsonl), [local-on profile](memory-management/before-local-on-profile.jsonl), and [release experiment](memory-management/before-release-profile.jsonl) record the separate acquisition and ownership investigations.

## Historical artifacts

Superseded and interrupted runs are available at commit `78771c0`. To inspect an old file named in a historical report, substitute its original path in `git show 78771c0:v9_py/runs/<directory>/<file>`.
