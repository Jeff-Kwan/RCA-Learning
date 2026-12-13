# MNIST experiments

RCA v6 learns raw-pixel executable score programs using an independently verified representation and CPU cost objective. Direct learning and teacher-output distillation share the same learner. The activation experiment passes four teacher hidden responses to the scalar learner under a single shared allowance.

## Run

Put the four [MNIST IDX gzip files](../../../v9_py/tasks/README.md#raw-mnist) in a local `data/` directory and install [the dependencies](../../requirements.txt). The full experiment reuses the archived ten-epoch MLP after verifying its checksum and split. If a compatible teacher is unavailable, the harness trains a fresh 784–64–10 MLP and accounts for it separately.

```sh
bash benchmarks/mnist/reproduce.sh results/v6-reproduction data
```

The script runs direct learning, output distillation, activation acquisition, and a separate classifier using the acquired library. Official test evaluation follows all four freezes. Each RCA stage gets 30 seconds of wall time and an approximately 1 GiB memory guard. One thread runs numerical kernels. The split is seed 59 with 48,000 fitting, 6,000 structural-scoring, and 6,000 validation examples. Generic executor setup is timed separately. The direct calibration is frozen and reused for every matched objective. Use a fresh output directory.

A validation-only smoke run uses smaller partitions and shorter allowances.

```sh
out=results/v6-smoke
for stage in direct distill; do
  python -m benchmarks.mnist train "$stage" --profile smoke --seconds 3 --output "$out"
done
python -m benchmarks.mnist evaluate --validation-only --output "$out"
```

## Execute frozen programs

```sh
python -m benchmarks.mnist predict results/v6/direct/model.json examples/mnist/images.npy /tmp/rca-v6.npy
python -m benchmarks.mnist predict results/v6/distill/model.json examples/mnist/images.npy /tmp/rca-v6-student.npy
python -m benchmarks.mnist observe results/v59/teacher/teacher.npz examples/mnist/images.npy /tmp/rca-v6-teacher.npz
```

Inputs are uint8 arrays of shape `(N, 28, 28)`. Classification output contains ten probabilities per row. Use `--unit` with an activation model to get a scalar prediction. The observer returns pre-activations, post-activations, logits, probabilities, and predicted labels.

[data.py](data.py) reads the shared partitions. [teacher.py](teacher.py) implements the MLP. [evaluate.py](evaluate.py) measures losses and cold and warm inference. [The research report](../../../docs/archive/V6.md) explains the learning algorithm and recorded results.
