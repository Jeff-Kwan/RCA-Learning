# RCA documentation

- [Run reports and artifact index](reports/rca-run-index.md) for synthetic and MNIST measurements and historical artifacts.
- [Structural consolidation](reports/rca-structural-consolidation.md) and [algorithmic complexity audit](reports/rca-algorithmic-complexity-audit.md) for the current learner's development and validation.
- [Historical documentation](archive/README.md) for earlier implementations and reproduction guides.
- [Python learner](../v9_py/README.md) and [task runner guide](../v9_py/tasks/README.md) for current usage.

## Canonical method reference

[**RCA_METHOD.md**](RCA_METHOD.md) describes the meta-learner algorithm and the available plugin modules. The canonical implementation is currently [`v9_py/src`](../v9_py/src/).

Update `RCA_METHOD.md` in the same change whenever the canonical pipeline, policies, plugin contracts, or available modules change. Verify both sections against the active source. If the canonical implementation moves, update this link and the method reference together. Store benchmark results and experimental discussion in [the run reports](reports/rca-run-index.md).
