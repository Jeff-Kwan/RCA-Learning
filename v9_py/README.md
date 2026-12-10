# RCA learner


The [frozen reference2 snapshot](reference2/README.md) and its [three-trial baseline](runs/reference2-baseline/README.md) define the current benchmark standard.

Run the bundled synthetic protocol from the directory containing `v9_py`.

```sh
python -m v9_py.tasks --panel all --exact-suite all
```

Use `python -m v9_py train --help` for the training command. It reads fitting, scoring, and validation arrays named `x_fit`, `x_score`, `x_validation` and `y_fit`, `y_score`, `y_validation` from an NPZ file.

The Python adapters `learn` and `learn_approx` build the same task declaration. A direct task supplies one tuple of targets per output, in the same partition order as the observations.

```python
from v9_py import Budget, Task, train

result = train(Task(xs, (ys,), ("real",), library, "mse", Budget(wall=60., cpu=30.)))
```

### Raw MNIST

Put the four original MNIST IDX gzip files in a local directory. The runner checks their SHA-256 hashes and uses the v8.5 seed-59 split and frozen operation costs. The 30 process CPU seconds include loading the training files. Generic Numba warmup and official-test evaluation happen outside that allowance.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python -m v9_py.tasks.mnist --data /path/to/mnist --output v9_py/runs/mnist-30s
```

The output directory contains the validation-selected program, the final protected checkpoint, and official-test metrics for both programs.

### Approximate learner checkpoints

Each `learn_approx` call starts a fresh run. During a timed run, `on_checkpoint(record)` receives a JSON-ready record with the protected executable in `program`, the best executable so far by validation objective in `selected_program`, and their run measurements. Explicit `checkpoints` specify elapsed CPU seconds.

```python
import json
from pathlib import Path

from v9_py.learner import learn_approx
from v9_py.library import Library

library = Library()

def save_checkpoint(record):
    saved = dict(record)
    saved["definitions"] = library.snapshot()
    saved["abstractions"] = library.language.snapshot()
    Path(f"checkpoint-{record['scheduled']}.json").write_text(json.dumps(saved))

result = learn_approx(xs, ys, library, task="mse", seconds=30,
                      checkpoints=(2, 5, 10), on_checkpoint=save_checkpoint)
```

Use a saved checkpoint with `python -m v9_py predict` or pass its language to fresh CLI training with `--library`.
