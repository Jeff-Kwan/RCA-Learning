# RCA v2

> Historical instructions kept for context. The commands below refer to retired code. See the [maintained RCA README](../../archive/README.md) for current commands.

The v2 experiments use an editable typed graph with conditional branches and categorical prediction nodes. The MNIST study controls the available scalar features. The generated-task study uses a separate typed synthesis experiment to test whether a discovered library improves later search.

## Reproduce routing on MNIST

Run from this directory with the dependencies in `requirements.txt`. The first commands replay the v1 search and retain its final exploratory feature beam. They use only the original training data. The v2 router fits 16-bin scalar quantizers from the fitting partition.

```sh
python -m unittest discover -s tests
python -m rca_v2.mnist prepare --profile smoke --seed 17 --output results/v2/banks/smoke/17
for seed in 17 31 53; do
  python -m rca_v2.mnist prepare --profile full --seed "$seed" --output "results/v2/banks/full/$seed"
done

python run_v2.py train --suite smoke --seeds 17 --output results/v2/my-smoke
python run_v2.py freeze --suite smoke --seeds 17 --output results/v2/my-smoke

python run_v2.py train --suite main --output results/v2/my-main --workers 2
python run_v2.py freeze --suite main --output results/v2/my-main
python run_v2.py test --output results/v2/my-main
python analyze_v2.py results/v2/my-smoke results/v2/my-main
```

The smoke profile uses 2,000 fitting, 1,000 structural-scoring, and 1,000 validation examples. Each main seed uses 36,000, 12,000, and 12,000 respectively. Treat the official test split as a retrospective benchmark because RCA v1 has already reported results on it. The `test` command verifies the frozen training records, code, feature bank, and saved models before evaluation.

## Reproduce the CPU ablations

Use one worker for wall-budget comparisons. Each search process caps numerical thread pools at one. Phase and checkpoint timings include pilot screening, histogram fitting, and validation evaluation as well as structural scoring.

```sh
python run_v2.py train --suite wall --methods list uniform guided conjunction entropy guided_cost --output results/v2/my-wall
python run_v2.py freeze --suite wall --methods list uniform guided conjunction entropy guided_cost --output results/v2/my-wall

python run_v2.py train --suite diagnostic --seeds 17 --methods guided guided_uncached guided_full_eval guided_cost --output results/v2/my-diagnostic
python run_v2.py freeze --suite diagnostic --seeds 17 --methods guided guided_uncached guided_full_eval guided_cost --output results/v2/my-diagnostic
python analyze_v2.py results/v2/my-wall results/v2/my-diagnostic
```

Each suite contains model files, training JSON, complete checkpoint logs, seed-level and aggregate CSVs, and matched-budget comparisons. The PNG and PDF curves show validation metrics against wall time, candidate counts, and graph description units.

## Execute a learned MNIST graph

```sh
python -m rca_v2.mnist predict results/v2/main/17/guided/program.json images.npy probabilities.npy
```

The program JSON bundles the compact graph, quantizer cuts, used expression recipes and referenced macro definitions. Use a `uint8` NumPy array shaped `(N, 28, 28)`. The output contains a ten-class probability vector per image.

## Reproduce controlled synthesis and transfer

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m rca_v2.transfer run --output results/v2/my-transfer
python -m rca_v2.transfer predict results/v2/transfer/programs/37_heldout_contrast_1_relational.json sequences.npy output.npy
```

The transfer program accepts arrays of 16-element integer sequences. Source and target tasks are separate, and each task has disjoint fitting, structural-scoring, validation, and final example sets. The controlled tasks use integer and exact-match metrics and record executable JSON alongside the trials.

## Inspect a program and reproduce the size-matched tree control

```sh
python inspect_v2.py results/v2/main/17/conjunction/program.json results/v2/main/program_example.md
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnose_v2_tree.py
```

The size-matched tree diagnostic fits a conventional log-loss tree on the same bins and fitting labels. It translates the finished tree to the native IR for common description accounting and compares validation checkpoints within each guided program's total graph-plus-feature description budget.
