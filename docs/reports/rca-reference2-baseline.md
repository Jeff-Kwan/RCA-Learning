# RCA reference2 benchmark standard

Three serial trials used an isolated copy of the frozen `reference2` snapshot. All 27 runtime files matched the active learner byte for byte at the start. The measured snapshot and its checksums are the source of this baseline.

| Reference measure | Result |
| --- | ---: |
| Exact synthetic outputs in every trial | 477/477 |
| Median synthetic learner CPU | 8.595 s |
| Synthetic learner CPU range | 8.063–8.631 s |
| Median synthetic command wall | 9.357 s |
| Mean MNIST official-test accuracy | 89.3567% |
| MNIST official-test accuracy range | 88.87%–89.69% |
| Mean MNIST validation cross-entropy | 0.3677 |
| Mean MNIST official-test cross-entropy | 0.3475 |

| Trial | Synthetic exact | Learner CPU s | Synthetic command wall s | MNIST CPU s | Fit accuracy / CE | Validation accuracy / CE | Official-test accuracy / CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](../../v9_py/runs/reference2-baseline/run-1/metrics.json) | 477/477 | 8.595 | 9.620 | 30.56 | 89.41% / 0.3506 | 88.60% / 0.3700 | 88.87% / 0.3670 |
| [2](../../v9_py/runs/reference2-baseline/run-2/metrics.json) | 477/477 | 8.063 | 8.716 | 30.47 | 89.48% / 0.3394 | 88.42% / 0.3772 | 89.51% / 0.3424 |
| [3](../../v9_py/runs/reference2-baseline/run-3/metrics.json) | 477/477 | 8.631 | 9.357 | 30.55 | 89.71% / 0.3297 | 89.52% / 0.3559 | 89.69% / 0.3331 |

CE is cross-entropy. Each synthetic trial verified the fit, score, validation and held-out partitions, including 520,704 held-out values. Its learner CPU total sums 453 distinct training calls. Command wall includes process startup and the complete protocol.

The serial trials ran on an AMD EPYC 7B13 host with Python 3.14.7, NumPy 2.5.3, and Numba 0.68.1. Each used logical CPU 1, one OpenBLAS, OpenMP, and Numba thread, and `PYTHONHASHSEED=0`. The synthetic command was `python -B -m v9_py.tasks --panel all --exact-suite all`. MNIST used the original IDX files, seed 59, the established split and warmup, frozen operation costs, and a nominal 30-process-CPU-second budget. Official-test scoring followed validation selection.

[Machine-readable baseline](../../v9_py/runs/reference2-baseline/comparison.json) · [Snapshot checksums](../../v9_py/runs/reference2-baseline/reference2-SHA256SUMS) · [Frozen source](../../v9_py/reference2/README.md)
