# RCA v3 reproduction

> Historical instructions kept for context. The commands below refer to retired code. See the [maintained RCA README](../../archive/README.md) for current commands.

Run from the RCA Learning directory with the dependencies in `requirements.txt`. This experiment adds `rca_v3` and keeps the v1 and v2 learners and recorded results available as baselines. The commands below use the published profiles and write new artifacts to a separate directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=results/v3-reproduction
python -m unittest discover -s tests
python -m rca_v3.audit_v2 --output "$base/v2_audit.json"
python -m rca_v3.experiment run --output "$base/main"
python -m rca_v3.experiment run --tasks boolean-xor arithmetic-nested xor2 parity3 parity4 nested_arithmetic conditional \
  --modes enumerate scan inverse backprop bidirectional --cpu 0.5 --wall 8 --output "$base/cpu"
python -m rca_v3.experiment run --groups fresh --tasks xor2 parity3 nested_arithmetic conditional \
  --modes enumerate scan inverse bidirectional --cpu 8 --wall 1.25 --output "$base/wall_1250"
python -m rca_v3.experiment run --groups fresh --tasks xor2 parity3 nested_arithmetic conditional \
  --modes enumerate scan inverse bidirectional --cpu 5 --wall 0.35 --output "$base/wall"
python -m rca_v3.scaling --output "$base/scaling.json"
python -m rca_v3.edits --output "$base/edits"
python -m rca_v3.prior --output "$base/prior.json"
python -m rca_v3.analyze "$base"
```

The CPU profile has a generous wall guard. The wall profiles have a generous CPU guard. Wall results depend on CPU contention. Run the commands sequentially for an elapsed-time comparison. The full initial profile uses both a 0.9-second CPU guard and a 2-second wall guard, plus a ceiling of 160,000 full-program proposals. It uses the original three v2 seeds for retrospective tasks and fresh seeds 71, 109, and 137 for the new tasks. The bank and proposal policies are deterministic inside time budgets. Cut-off points can vary with scheduling.

## Ablations

```sh
python -m rca_v3.experiment run --groups fresh --tasks xor2 and_comparisons conditional \
  --modes inverse --observations 12 --output "$base/one_rep"
python -m rca_v3.experiment run --groups fresh --tasks xor2 and_comparisons conditional \
  --modes inverse --observations 12 --representatives 2 --output "$base/two_reps"
python -m rca_v3.experiment run --groups fresh --tasks parity3 parity4 nested_arithmetic \
  --modes bidirectional --no-memo --output "$base/no_memo"
python -m rca_v3.experiment run --groups fresh --tasks parity4 --modes enumerate scan inverse backprop bidirectional \
  --cpu 0.5 --wall 8 --program-units 24 --output "$base/parity4_24"
python -m rca_v3.experiment run --groups fresh --tasks xor2 parity3 nested_arithmetic \
  --modes inverse bidirectional --cpu 0.5 --wall 8 --original-vocabulary --output "$base/original_vocabulary"
for mode in enumerate scan inverse bidirectional; do
  python -m rca_v3.experiment run --groups fresh --seeds 71 --tasks xor2 --modes "$mode" \
    --cpu 0.5 --wall 8 --output "$base/memory/$mode"
done
python -m rca_v3.analyze "$base"
```

## Execute a learned artifact

```sh
python -m rca_v3.experiment predict results/v3/examples/learned_three_way_parity.json inputs.npy outputs.npy
python -m rca_v3.experiment predict results/v3/examples/learned_noisy_graph.json inputs.npy probabilities.npy
```

Use NumPy integer input of shape `(N, 16)) within the signed 32-bit range. The first program emits one Boolean value per example. The second executes a symbolic gate linked to a v2 probability graph and emits two probabilities per example. The published examples are collected in [results/v3/examples](../../results/v3/examples).

The [research report](RCA_V3_REPORT.md) documents the exact and approximate learning contracts, CPU and wall comparisons, and limitations. The results directory contains JSON traces with term ASTs and backward requirements, the plotted PDFs, and a flattened per-run CSV.
