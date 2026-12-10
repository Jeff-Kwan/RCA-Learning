# RCA v5.5 original study instructions

> Historical instructions kept for context. Use the [project README](../../archive/README.md) for current commands.

The recorded comparison trained original v3, persistent v3, v5 memoized synthesis, and v5.5 on the historical and fresh panels. It froze all selection artifacts before held-out evaluation. It also ran ten targeted ablations, a transfer replay, CPU profiles, and a legacy noisy-statistics compatibility run. The original comparison runner was invoked as `bash rca_v55/reproduce.sh results/v55-reproduction`.

The original learner CLI used `python -m rca_v55 train` and `python -m rca_v55 predict`. Training took six NumPy arrays for fitting, structural scoring, and validation. Each input had 16 signed 32-bit-compatible integer columns. The output stored the program and the retained definition library. The separate artifact command executed the archived donor or client and individual retained definitions.

The [research report](../RESEARCH.md) and [recorded claims and artifacts](../../results/v55/README.md) document the original comparison. The [benchmark README](../../archive/benchmarks/README.md) gives the current v5.5-only experiment commands. The [examples](../../archive/examples/README.md) execute the original donor and client through the maintained package.
