# Full synthetic protocol by unique task

The saved run contains **50 task groups** across 477 output attempts. **36** task groups timed out on every attempt and **11** timed out on some attempts. Exact means exact on fit, score, validation, and held-out observations. A timeout means the learner reported budget termination.

Task identity is suite plus case, with separate Boolean and integer overlap tasks. Curriculum groups and depth budgets are pooled in the first table and split in the second. Seed counts refer to distinct seeds, while exact and timeout fractions use output attempts. Overlap outputs share one learner batch per seed and type.

## By task

| Suite | Task | Seeds | Exact | Timed out |
|---|---|---:|---:|---:|
| curricula | `and_comparisons` | 6 | 0/6 | **6/6** (all) |
| curricula | `base2` | 6 | 0/18 | **18/18** (all) |
| curricula | `base3` | 6 | 0/18 | **18/18** (all) |
| curricula | `changed` | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | 6 | 0/30 | **30/30** (all) |
| curricula | `client4` | 6 | 0/30 | **30/30** (all) |
| curricula | `conditional` | 6 | 0/30 | **30/30** (all) |
| curricula | `hard4` | 6 | 0/30 | **30/30** (all) |
| curricula | `nested_arithmetic` | 6 | 0/6 | **6/6** (all) |
| curricula | `sequence` | 6 | 27/30 | **3/30** |
| curricula | `unrelated` | 6 | 0/6 | **6/6** (all) |
| depth | `parity2` | 6 | 0/18 | **18/18** (all) |
| depth | `parity3` | 6 | 0/18 | **18/18** (all) |
| depth | `parity4` | 6 | 0/18 | **18/18** (all) |
| overlap | `bool / root_0` | 6 | 0/6 | **6/6** (all) |
| overlap | `int / root_0` | 6 | 0/6 | **6/6** (all) |
| overlap | `bool / root_1` | 6 | 0/6 | **6/6** (all) |
| overlap | `int / root_1` | 6 | 0/6 | **6/6** (all) |
| overlap | `bool / root_2` | 6 | 0/6 | **6/6** (all) |
| overlap | `int / root_2` | 6 | 0/6 | **6/6** (all) |
| standalone | `and_comparisons` | 6 | 0/6 | **6/6** (all) |
| standalone | `conditional` | 6 | 0/6 | **6/6** (all) |
| standalone | `mix_arithmetic` | 3 | 0/3 | **3/3** (all) |
| standalone | `narrow_parity3` | 6 | 0/6 | **6/6** (all) |
| standalone | `narrow_parity4` | 6 | 0/6 | **6/6** (all) |
| standalone | `narrow_xor2` | 6 | 0/6 | **6/6** (all) |
| standalone | `nested_arithmetic` | 6 | 0/6 | **6/6** (all) |
| standalone | `parity3` | 6 | 0/6 | **6/6** (all) |
| standalone | `parity4` | 6 | 0/6 | **6/6** (all) |
| standalone | `sequence` | 6 | 6/6 | 0/6 |
| streams | `changed_gap` | 6 | 1/6 | **5/6** |
| streams | `conditional` | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_parity3` | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_parity4` | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_xor2` | 6 | 0/6 | **6/6** (all) |
| streams | `related_0` | 6 | 4/6 | **2/6** |
| streams | `related_1` | 6 | 5/6 | **1/6** |
| streams | `related_2` | 6 | 4/6 | **2/6** |
| streams | `related_3` | 6 | 2/6 | **4/6** |
| streams | `related_4` | 6 | 0/6 | **6/6** (all) |
| streams | `related_5` | 6 | 0/6 | **6/6** (all) |
| streams | `related_6` | 6 | 0/6 | **6/6** (all) |
| streams | `source_0` | 6 | 6/6 | 0/6 |
| streams | `source_1` | 6 | 6/6 | 0/6 |
| streams | `source_2` | 6 | 4/6 | **2/6** |
| streams | `source_3` | 6 | 2/6 | **4/6** |
| streams | `source_4` | 6 | 4/6 | **2/6** |
| streams | `source_5` | 6 | 1/6 | **5/6** |
| streams | `source_6` | 6 | 2/6 | **4/6** |
| streams | `unrelated_minimum` | 6 | 0/6 | **6/6** (all) |

## By protocol configuration

| Suite | Task | Group | CPU budget (s) | Seeds | Exact | Timed out |
|---|---|---|---:|---:|---:|---:|
| curricula | `and_comparisons` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base2` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base2` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base2` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base3` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base3` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `base3` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `changed` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client3` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client4` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client4` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client4` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client4` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `client4` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `conditional` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `conditional` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `conditional` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `conditional` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `conditional` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `hard4` | hard_first | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `hard4` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `hard4` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `hard4` | ordered | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `hard4` | shuffled | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `nested_arithmetic` | missing | 0.52 | 6 | 0/6 | **6/6** (all) |
| curricula | `sequence` | hard_first | 0.52 | 6 | 5/6 | **1/6** |
| curricula | `sequence` | misleading | 0.52 | 6 | 6/6 | 0/6 |
| curricula | `sequence` | missing | 0.52 | 6 | 5/6 | **1/6** |
| curricula | `sequence` | ordered | 0.52 | 6 | 5/6 | **1/6** |
| curricula | `sequence` | shuffled | 0.52 | 6 | 6/6 | 0/6 |
| curricula | `unrelated` | misleading | 0.52 | 6 | 0/6 | **6/6** (all) |
| depth | `parity2` | depth_2 | 0.12 | 6 | 0/6 | **6/6** (all) |
| depth | `parity2` | depth_2 | 0.26 | 6 | 0/6 | **6/6** (all) |
| depth | `parity2` | depth_2 | 0.52 | 6 | 0/6 | **6/6** (all) |
| depth | `parity3` | depth_3 | 0.12 | 6 | 0/6 | **6/6** (all) |
| depth | `parity3` | depth_3 | 0.26 | 6 | 0/6 | **6/6** (all) |
| depth | `parity3` | depth_3 | 0.52 | 6 | 0/6 | **6/6** (all) |
| depth | `parity4` | depth_4 | 0.12 | 6 | 0/6 | **6/6** (all) |
| depth | `parity4` | depth_4 | 0.26 | 6 | 0/6 | **6/6** (all) |
| depth | `parity4` | depth_4 | 0.52 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_0` | bool | 0.65 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_0` | int | 0.65 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_1` | bool | 0.65 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_1` | int | 0.65 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_2` | bool | 0.65 | 6 | 0/6 | **6/6** (all) |
| overlap | `root_2` | int | 0.65 | 6 | 0/6 | **6/6** (all) |
| standalone | `and_comparisons` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `conditional` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `mix_arithmetic` | arithmetic_extra | 0.52 | 3 | 0/3 | **3/3** (all) |
| standalone | `narrow_parity3` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `narrow_parity4` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `narrow_xor2` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `nested_arithmetic` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `parity3` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `parity4` | independent | 0.52 | 6 | 0/6 | **6/6** (all) |
| standalone | `sequence` | independent | 0.52 | 6 | 6/6 | 0/6 |
| streams | `changed_gap` | ordered | 0.32 | 6 | 1/6 | **5/6** |
| streams | `conditional` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_parity3` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_parity4` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `narrow_xor2` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `related_0` | ordered | 0.32 | 6 | 4/6 | **2/6** |
| streams | `related_1` | ordered | 0.32 | 6 | 5/6 | **1/6** |
| streams | `related_2` | ordered | 0.32 | 6 | 4/6 | **2/6** |
| streams | `related_3` | ordered | 0.32 | 6 | 2/6 | **4/6** |
| streams | `related_4` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `related_5` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `related_6` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
| streams | `source_0` | ordered | 0.32 | 6 | 6/6 | 0/6 |
| streams | `source_1` | ordered | 0.32 | 6 | 6/6 | 0/6 |
| streams | `source_2` | ordered | 0.32 | 6 | 4/6 | **2/6** |
| streams | `source_3` | ordered | 0.32 | 6 | 2/6 | **4/6** |
| streams | `source_4` | ordered | 0.32 | 6 | 4/6 | **2/6** |
| streams | `source_5` | ordered | 0.32 | 6 | 1/6 | **5/6** |
| streams | `source_6` | ordered | 0.32 | 6 | 2/6 | **4/6** |
| streams | `unrelated_minimum` | ordered | 0.32 | 6 | 0/6 | **6/6** (all) |
