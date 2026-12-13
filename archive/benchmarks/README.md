# Benchmarks

- [Statistical learning throughput audit](throughput/README.md)

The [v8.5 benchmarks](v85/README.md) exercise the maintained learner. The [v8.2 benchmarks](v82/README.md) preserve the previous comparison protocol and use an archived source snapshot for exact replay. The [v8.1 study](v81/README.md) records its developmental baseline. The archived [v8 benchmarks](v8/README.md) cover stochastic evidence, developmental populations, program organization, language acquisition, and raw MNIST. The [v7 index](v7/README.md) links to historical results.

The [v6.5 records](v65/README.md) preserve fixed-work fitting, conditional specialization, and abstraction transfer. The [v6.1 diagnostics](v61/README.md) link to archived evidence and reusable program inspection.

The [v6 MNIST experiments](mnist/README.md) use the same approximate learner for raw labels, teacher output distributions, and numeric activation observations. Earlier fixed-head experiments are documented in the [historical MNIST report](../../docs/archive/MNIST.md).

The synthetic benchmark package generates synthetic tasks, freezes learned programs, and evaluates them on separate held-out observations. It imports the maintained [RCA learner](../rca/README.md).

| Tool | Purpose |
|---|---|
| [protocol.py](protocol.py) | Task families, seeds, CPU ceilings, and observation splits |
| [bench.py](bench.py) | Training, manifest verification, and held-out scoring |
| [transfer.py](transfer.py) | Cross-context transfer replay with a withheld definition |
| [diagnostics.py](diagnostics.py) | Startup timing, CPU profiling, and a GF(2) control |
| [analyze.py](analyze.py) | Metrics, curves, and run verification |

The lightweight exact regressions run with `python -m unittest discover -s tests -q`. See [results](../results/README.md) for archived research comparisons.
