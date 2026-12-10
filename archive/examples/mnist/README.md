# MNIST inference example

[images.npy](images.npy) contains eight uint8 images from the validation partition. Run the [frozen v8 program](../../../results/v8/mnist/full60/model.json) or the older v6 image programs from the repository root.

```sh
python -m rca predict results/v8/mnist/full60/model.json examples/mnist/images.npy /tmp/rca-v8.npy
python -m benchmarks.mnist predict results/v6/direct/model.json examples/mnist/images.npy /tmp/rca-v6.npy
python -m benchmarks.mnist predict results/v6/distill/model.json examples/mnist/images.npy /tmp/rca-v6-student.npy
python -m benchmarks.mnist observe results/v59/teacher/teacher.npz examples/mnist/images.npy /tmp/rca-v6-teacher.npz
```

The three prediction files contain ten probabilities per image. The teacher observation archive contains pre-activations, post-activations, logits, probabilities, and predicted labels. See the [MNIST experiment guide](../../benchmarks/mnist/README.md).
