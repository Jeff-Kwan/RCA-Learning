# Executable examples

[donor.json](donor.json) contains the learned four-component parity program and its archive. [client.json](client.json) contains a later program and the library after transfer. Both came from the recorded v5.5 study. [inputs.npy](inputs.npy) contains eight rows from the client's fitting context.

From the repository root:

```sh
python -m rca predict examples/client.json examples/inputs.npy /tmp/rca-client.npy
python -m rca predict examples/donor.json examples/inputs.npy /tmp/rca-definition.npy --definition 0
```

See the [transfer findings](../../docs/RESEARCH.md#acquired-executable-reuse) and the [original witness bundle](../../results/v55/transfer/witnesses.json).

The [v6.1 results](../../results/v61/README.md) include frozen native MNIST programs, learned components, and example prediction traces.

The [MNIST examples](mnist/README.md) run the v8 and v6 image classifiers and teacher observation interface.

The [v7 frozen programs](../../results/v7/README.md) use the standard native prediction entry point.

The [v6.5 frozen examples](../../results/v65/README.md) include native MNIST programs, conditional scalar programs, and automatically acquired construction templates.
