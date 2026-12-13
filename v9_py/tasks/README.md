# Synthetic tasks on src.RCA

Complete the [Python setup](../README.md#set-up-and-run) and run these commands from the repository root.

```sh
python -B -m v9_py.tasks --panel all --exact-suite all
python -B -m v9_py.tasks --panel historical --exact-suite standalone --seed 401 --case sequence
python -B -m v9_py.tasks --panel historical --exact-suite overlap --seed 401 --max-batches 1
```

The full protocol defines 477 outputs. The generator preserves its seeds, target expressions, distributions, curriculum order and four observation partitions. Frozen Reference2 expressions generate labels only. All learning and prediction use `src.RCA` and the new primitive plugins.

Fit observations supply construction evidence. Score and validation observations form the verification partition, weighted equally despite their different sizes. Held-out observations are evaluated only after training. The initial incumbent is false for Boolean output, zero for integer output, and the input for sequence output. The task uses the current structural cost model and exact-match objective.

The runner enables staged acquisition with 64 rows. Fitting capabilities can start with a prefix, and eligible verification candidates are assessed in blocks of up to 64 rows. Commitment still requires full verification.

Completed edits enter a verification queue. An optional fitting rank can move a candidate ahead of others with the same requirement, scope, and program context. Older and unranked edits receive turns. A commitment can rebase compatible queued edits, and tied fitting ranks preserve all candidates. Each verification service can acquire several blocks for one edit, stopping early when the objective supplies a valid rejection bound.

Overlap outputs form one product-valued program with a shared frontier and one training budget. The runner carries the acquired language between tasks within stream/curriculum groups. Standalone tasks start independently. Current RCA stopping and commitment policies apply; this adapter does not reproduce historical per-goal protection or search scheduling.

`--inherit` selects what crosses task boundaries. The default `all` carries concrete computations, structural witnesses, abstract definitions and their use history. `fresh` starts with the primitive language on every task. `concrete` carries concrete terms whose dependencies are all primitive. `abstract` carries definitions, witnesses and support history. All four modes can learn and use knowledge within an individual task.

`--cpu-seconds` overrides each batch's process-CPU allowance without removing protocol cases, including repeated depth trials. The original allowance is retained as `protocol_cpu_budget`. `--case` filters names; matching any overlap component keeps its whole batch. `--max-batches` limits training runs. Wall allowances are twelve times the CPU allowance.

Results default to a new `v9_py/runs/src-protocol-*.jsonl` file. `--output PATH` chooses a fresh file and never overwrites an existing one. Records use format `rca-src-synthetic-v1`, including exactness/error/loss on all four partitions, actual learner CPU and wall time, service/revision counts, the selected term, and acquired schemas. Timings exclude task generation, declaration and final evaluation. Product programs and their batch timings repeat across component records: aggregate CPU/wall once per `batch_id`, not once per output. These records are a new diagnostic format, not the retired learner's saved-model format.

Exit status is nonzero if any requested output fails exactness on any partition, or if no tasks match. Completed JSONL records remain available after a failed run.

Each record now also contains the optional learner collector's `telemetry` summary. The runner enables it during training, so its overhead consumes the same declared budget. Like batch timings, this summary repeats across overlap outputs and should be counted once per `batch_id`. `telemetry.run.termination` records the actual engine exit branch; the existing `stop` field remains for compatibility. Accuracy, losses and held-out evaluation remain runner-owned and are computed after the collector finishes. No observation arrays or programs are embedded in telemetry traces.

## Raw MNIST

Download the four [original MNIST IDX gzip files](https://github.com/cvdfoundation/mnist/blob/master/README.md) into the ignored local data directory. Keep the files compressed and retain their original names.

```sh
mkdir -p data/mnist
for file in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
            t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -fL "https://storage.googleapis.com/cvdf-datasets/mnist/$file" -o "data/mnist/$file" || exit 1
done
```

The runner checks the [tracked SHA-256 digests](mnist.py#L31) and uses 48,000 fitting, 6,000 verification and 6,000 validation rows. The default permutation seed is 59. Use `--seed` to select another permutation with the same partition sizes. Validation and the official 10,000 test rows are only scored after training. RCA returns the final verified program.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python -B -m v9_py.tasks.mnist --data data/mnist \
  --cpu-seconds 30 --seed 59 --pilot-candidates --output v9_py/runs/mnist-src-30s
```

For the second acceptance split, repeat the command with `--seed 60` and a new output directory. Use `--cpu-seconds 60` or `--cpu-seconds 120` for a longer fresh run and choose a new output directory. The budget begins after a kernel warmup and charges training data loading and task setup. The wall guard is eight times the nominal CPU budget. Scoring and model writes follow the timed interval.

The initial class scores come from smoothed fitting-set frequencies. The score plugin screens pixel reads and rectangle sums in the same bounded batch, with up to eight quantile bins and a zero fallback. Shortlisted corrections refit on the fitting partition and RCA verifies the resulting program on the separate verification split. Use `--no-rectangles` for pixel-only features. Use `--local-extensions` to also fit corrections at compatible local score occurrences. Those fits use the current whole-program scores on the active fitting rows.

Use `--key-docking` to opt in to dedicated lookup-key proposals. The score plugin holds the table and fallback fixed, propagates fitting loss through the surrounding score additions, and ranks alternative pixels and bin boundaries on the declared 512-row pilot. Those candidates enter the same verification queue as new corrections.

`--pilot-candidates` enables an acquisition experiment. It evaluates eligible completed candidates on the declared priority rows before queueing verification. Parameter fitting and whole-program verification still use their declared partitions.

The runner saves `model.json` and `metrics.json`. Metrics include accuracy and cross-entropy for the class prior and final program, timings, process peak RSS at training end, dataset and split identifiers, and RCA telemetry. Executable cost is an estimate in microseconds per image. It sums mapped constants from `mnist-costs.json`, including row overhead and vector charges for score constants, lookups and additions. Description cost counts term nodes. These costs break ties in cross-entropy and are separate from the measured training CPU.

```python
from pathlib import Path
from v9_py.tasks.mnist import load_model, predict

computation, program = load_model(Path("v9_py/runs/mnist-src-30s/model.json"))
logits = predict(computation, program, images)  # uint8 array of shape (rows, 28, 28)
```

For timing comparisons on Linux, prefix the training command with `taskset -c 1` when CPU 1 is available. See the [run report index](../../docs/reports/rca-run-index.md) for measured results.
