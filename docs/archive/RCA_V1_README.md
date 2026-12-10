# Replace–Compose–Abstract learning on MNIST

> Historical instructions kept for context. The commands below refer to retired code. See the [maintained RCA README](../../archive/README.md) for current commands.

RCA learns an executable probability program by fitting small tables from counts and choosing conditional edits by discrete search. The program evaluates a learned list of predicates and executes the specialist at the first matching branch. The only neural model is the separately trained MLP reference.

## Reproduce the experiments

Use Python 3.11 or later with the dependencies in `requirements.txt`. The recorded runs used Python 3.14.7, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, threadpoolctl 3.8.0 and Matplotlib 3.11.2. Each training record includes the numerical package versions and CPU affinity. The loader caches SHA-256-verified IDX files in `data/` from the [CVDF mirror of original MNIST](https://github.com/cvdfoundation/mnist).

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py train --profile smoke --seeds 17 --output results/my-smoke
python run.py freeze --profile smoke --seeds 17 --output results/my-smoke
python analyze.py results/my-smoke

python run.py train --profile full --seeds 17 31 53 --output results/my-full
python run.py freeze --profile full --seeds 17 31 53 --output results/my-full
python run.py test --output results/my-full
python analyze.py results/my-full
```

`train` reads only the original training split. `freeze` records the protocol, run artifacts, and source hashes. `test` verifies those hashes before reading the official test split and evaluating the frozen models. Each model runs in its own process with numerical libraries limited to one thread. The suite also supports `--workers` for concurrent processes. Use a fresh output directory for each experiment.

The smoke profile uses 2,000 fitting, 1,000 structural-scoring and 1,000 validation examples. The full profile uses 36,000, 12,000 and 12,000 respectively, stratified independently for each seed. The prior uses the fitting set. The standalone trees and MLP fit on the combined fitting and structural-scoring data, matching RCA's total access to training labels. All methods reserve the same validation examples for checkpoint or capacity selection.

## Read the results and run a program

- [Research report](RCA_V1_REPORT.md) describes the learning signal, comparisons, failure modes and next experiments.
- The run folders contain `training.json`, `history.json` for RCA, and `test.json` when final evaluation has run.
- `analyze.py` exports the per-run and aggregate metrics, the checkpoint CSV, learning curves, a learned-feature visualization and a program walkthrough.
- RCA checkpoints are standalone JSON programs executable with NumPy. `feature_pool.joblib` is a replayable training artifact for the feature-matched tree.

```sh
python predict.py results/full/17/full/program.json images.npy probabilities.npy
```

Use a nonempty `uint8` array of shape `(N, 28, 28)`. The output is a probability array of shape `(N, 10)`, in digit order.

## Additional validation experiments

The extended profile keeps the full data sizes and runs the same search for 240 rounds. The no-prune profile leaves the 100-round schedule intact and disables deletion proposals.

```sh
python run.py train --profile extended --seeds 17 --methods compose full --output results/my-extended
python run.py freeze --profile extended --seeds 17 --methods compose full --output results/my-extended
python analyze.py results/my-extended

python run.py train --profile no-prune --seeds 17 --methods full --output results/my-no-prune
python run.py freeze --profile no-prune --seeds 17 --methods full --output results/my-no-prune
python analyze.py results/my-no-prune
```

After both diagnostics have frozen, regenerate the main figures with the scaling comparison.

```sh
python analyze.py results/my-full --extended results/my-extended --no-prune results/my-no-prune
```

The paired probes use the frozen main checkpoints and evaluate only on training-side partitions.

```sh
python diagnose_tree_budget.py --results results/my-full --seeds 17 31 53 --output results/my-tree-budget.json

for seed in 17 31 53; do
  python diagnose_conjunctions.py --run "results/my-full/${seed}/full" \
    --output "results/my-conjunctions/${seed}.json"
done
```
