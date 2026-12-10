# Synthetic tasks on src.RCA

From `RCA Learning`:

```sh
python -B -m v9_py.tasks --panel all --exact-suite all
python -B -m v9_py.tasks --panel historical --exact-suite standalone --seed 401 --case sequence
python -B -m v9_py.tasks --panel historical --exact-suite overlap --seed 401 --max-batches 1
```

The default full protocol contains 477 outputs. The generator preserves its seeds, target expressions, distributions, curriculum order and four observation partitions. Frozen Reference2 expressions generate labels only. All learning and prediction use `src.RCA` and the new primitive plugins.

Fit observations supply construction evidence. Score and validation observations form the verification partition, weighted equally despite their different sizes. Held-out observations are evaluated only after training. The initial incumbent is false for Boolean output, zero for integer output, and the input for sequence output. The task uses the current structural cost model and exact-match objective.

Overlap outputs form one product-valued program with a shared frontier and one training budget. The runner carries the acquired language between tasks within stream/curriculum groups. Standalone tasks start independently. Current RCA stopping and commitment policies apply; this adapter does not reproduce historical per-goal protection or search scheduling.

`--cpu-seconds` overrides each batch's process-CPU allowance without removing protocol cases, including repeated depth trials. The original allowance is retained as `protocol_cpu_budget`. `--case` filters names; matching any overlap component keeps its whole batch. `--max-batches` limits training runs. Wall allowances are twelve times the CPU allowance.

Results default to a new `v9_py/runs/src-protocol-*.jsonl` file. `--output PATH` chooses a fresh file and never overwrites an existing one. Records use format `rca-src-synthetic-v1`, including exactness/error/loss on all four partitions, actual learner CPU and wall time, service/revision counts, the selected term, and acquired schemas. Timings exclude task generation, declaration and final evaluation. Product programs and their batch timings repeat across component records: aggregate CPU/wall once per `batch_id`, not once per output. These records are a new diagnostic format, not the retired learner's saved-model format.

Exit status is nonzero if any requested output fails exactness on any partition, or if no tasks match. Failure still leaves the completed JSONL records available. A runnable protocol does not imply that the current learner solves all cases or matches historical runtime.
