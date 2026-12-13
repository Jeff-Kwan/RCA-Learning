# Reference2 CLI and checkpoints

These interfaces belong to the [frozen Python snapshot](../../v9_py/reference2/README.md). For the active learner, use [the current Python API and task runners](../../v9_py/README.md).

## CLI and Python API

Use the [snapshot instructions](../../v9_py/reference2/README.md) to run the bundled synthetic protocol in a scratch copy.

Use `python -m v9_py.reference2 train --help` for the training command. It reads fitting, scoring, and validation arrays named `x_fit`, `x_score`, `x_validation` and `y_fit`, `y_score`, `y_validation` from an NPZ file.

The Python adapters `learn` and `learn_approx` build the same task declaration. A direct task supplies one tuple of targets per output, in the same partition order as the observations.

```python
from v9_py.reference2 import Budget, Task, train

result = train(Task(xs, (ys,), ("real",), library, "mse", Budget(wall=60., cpu=30.)))
```

### Approximate learner checkpoints

Each `learn_approx` call starts a fresh run. During a timed run, `on_checkpoint(record)` receives a JSON-ready record with the protected executable in `program`, the best executable so far by validation objective in `selected_program`, and their run measurements. Explicit `checkpoints` specify elapsed CPU seconds.

```python
import json
from pathlib import Path

from v9_py.reference2.learner import learn_approx
from v9_py.reference2.library import Library

library = Library()

def save_checkpoint(record):
    saved = dict(record)
    saved["definitions"] = library.snapshot()
    saved["abstractions"] = library.language.snapshot()
    Path(f"checkpoint-{record['scheduled']}.json").write_text(json.dumps(saved))

result = learn_approx(xs, ys, library, task="mse", seconds=30,
                      checkpoints=(2, 5, 10), on_checkpoint=save_checkpoint)
```

Use a saved checkpoint with `python -m v9_py.reference2 predict` or pass its language to fresh CLI training with `--library`.
