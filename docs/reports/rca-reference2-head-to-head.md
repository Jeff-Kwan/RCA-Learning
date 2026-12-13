# Reference2 and active RCA comparison

The migration is a **provisional success**. The active Python learner acceptably restores Reference2’s demonstrated learning capability on the bundled synthetic tasks and MNIST. Synthetic search throughput remains below Reference2.

| Full synthetic suite | Reference2 | Active `src` |
|---|---:|---:|
| Exact outputs on fit, score, validation, and held-out rows | 477/477 | 477/477 |
| Timeouts | 0 | 0 |
| Total learner CPU | 9.23 s | 27.79 s |
| End-to-end wall time | 10.11 s | 29.69 s |

The same cases and budgets produced 453 learner runs in each implementation. Shared multi-output runs count once toward timing. Curricula accounted for 10.30 s of the 18.57 s CPU difference.

| MNIST budget | Learner | Actual CPU | Validation accuracy / cross-entropy | Official-test accuracy / cross-entropy |
|---|---|---:|---:|---:|
| 30 s | Reference2 | 30.68 s | 88.53% / 0.3739 | 89.15% / 0.3537 |
| 30 s | Active `src` | 30.01 s | 90.28% / 0.3471 | 90.21% / 0.3418 |
| 60 s | Reference2 | 60.67 s | 89.83% / 0.3314 | 90.60% / 0.3201 |
| 60 s | Active `src` | 60.01 s | 91.17% / 0.3104 | 91.10% / 0.3047 |

The active learner exercised packed Boolean matching, vectorized integer construction, and definition acquisition on synthetic tasks. Its MNIST plugin exercised pilot screening, grouped Newton fitting, and pixel and rectangle features through the unified verification path. Both active MNIST models reproduced their predictions after reload. The resource-management changes keep the recomputable numerical cache within 512 MiB in these runs. The active process peaked at 683 MiB at 30 s and 763 MiB at 60 s.

Each measurement is one fresh serial trial on the same host with one computational thread. Both MNIST implementations used the same seed-59 data split and operation-cost file. Reference2 used its validation-selected protected checkpoint. The active learner used its final verified incumbent. Reference2 retains specialized exact search and staged comparative verification, so the measurements compare the shipped learning pipelines as a whole. All 189 fast tests passed before the commit.

[Machine-readable comparison, partition metrics, and source fingerprints](../../v9_py/runs/reference2-head-to-head/comparison.json)
