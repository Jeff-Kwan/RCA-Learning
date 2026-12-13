# Executable examples

[donor.json](donor.json) contains the learned four-component parity program and its archive. [client.json](client.json) contains a later program and the library after transfer. [inputs.npy](inputs.npy) contains eight rows from the client's fitting context.

Run from the [archive directory](../README.md). The model files and input array are local artifacts. See the [artifact index](../../docs/reports/rca-run-index.md#historical-artifacts) for recovery instructions.

```sh
python -m rca predict examples/client.json examples/inputs.npy /tmp/rca-client.npy
python -m rca predict examples/donor.json examples/inputs.npy /tmp/rca-definition.npy --definition 0
```

See the [transfer findings](../../docs/archive/RESEARCH.md#acquired-executable-reuse).

The [v6.1 results](../../docs/archive/V61.md) include frozen native MNIST programs, learned components, and example prediction traces.

The [MNIST examples](mnist/README.md) run the v8 and v6 image classifiers and teacher observation interface.

The [v7 frozen programs](../../docs/archive/V7.md) use the standard native prediction entry point.

The [v6.5 frozen examples](../../docs/archive/V65.md) include native MNIST programs, conditional scalar programs, and automatically acquired construction templates.
