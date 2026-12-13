# RCA Learning

RCA develops typed executable programs from observations. The active Python learner and its task runners are in [`v9_py/`](v9_py/README.md).

After [installing the Python dependency](v9_py/README.md#set-up-and-run), run a minimal learning task or the fast test suite:

```sh
python -B -m v9_py.task.negation
python -B -m unittest discover -s v9_py/tests -v
```

- [Python learner](v9_py/README.md) for setup, API usage, and source layout.
- [Task runners](v9_py/tasks/README.md) for the synthetic protocol, MNIST, and model loading.
- [Documentation](docs/README.md) for reports, implementation notes, and historical material.
- [Archived learners and tools](archive/README.md) for legacy usage.
