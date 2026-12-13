# First frozen Python reference baseline

The post-cleanup Python snapshot was captured on 2026-12-10 and is now under [`archive/reference`](../../archive/reference/README.md). The recorded runs used Python 3.14.7, NumPy 2.5.3, and Numba 0.68.1.

| Measure | Recorded result |
| --- | ---: |
| Synthetic outputs solved | 477/477 |
| MNIST official-test accuracy, first nominal 30-process-CPU-second run | 88.85% |
| MNIST official-test accuracy, second nominal 30-process-CPU-second run | 89.18% |

These are the measurements recorded in the snapshot README at commit `803d135`. View the original note with `git show 803d135:archive/reference/README.md`. The [Reference2 baseline](rca-reference2-baseline.md) covers the later snapshot.
