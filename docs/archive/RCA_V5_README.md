# RCA v5 · Persistent program synthesis

> Historical instructions kept for context. The commands below refer to retired code. See the [maintained RCA README](../../archive/README.md) for current commands.

The study compares persistent v3, the v4 hybrid, and a bounded v5 synthesizer with two interchangeable ways to match intermediate requirements. See the [research report](RCA_V5_REPORT.md) for the findings and architecture, and [the metrics](../../results/v5/summary.csv) for final accuracy, loss, time, memory, complexity, reuse and requirement counts.

## Run the experiments

From the `RCA Learning` directory, install `requirements.txt` and run the tests. The archived experiments used a single scheduling thread on Linux with Python 3.14.7 and NumPy 2.5.3. Software versions and affinity are recorded in the main experiment manifests.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
```

Training freezes the selection artifacts before the separate evaluation command generates held-out observations. Each study needs a fresh output directory. The commands below reproduce the runs in priority order. The main study uses seeds 401, 503 and 607. The independent difficulty sweep uses 701, 809 and 907.

```sh
out=results/v5-reproduction

python -m rca_v5.study train --stage a-standalone --output "$out/a-standalone"
python -m rca_v5.study evaluate --output "$out/a-standalone"
python -m rca_v5.study train --stage a-stream --cpu .32 --output "$out/a-stream"
python -m rca_v5.study evaluate --output "$out/a-stream"

python -m rca_v5.batch train --output "$out/batch_final"
python -m rca_v5.batch evaluate --output "$out/batch_final"

python -m rca_v5.study train --stage c --output "$out/c"
python -m rca_v5.study evaluate --output "$out/c"
python -m rca_v5.retention removal --reference "$out/c" --output "$out/retention"
python -m rca_v5.retention evaluate --output "$out/retention"
python -m rca_v5.retention templates --output "$out/templates"
python -m rca_v5.retention evaluate --output "$out/templates"
python -m rca_v5.aliases train --reference "$out/c" --output "$out/aliases"
python -m rca_v5.aliases evaluate --output "$out/aliases"
python -m rca_v5.depth train --output "$out/depth"
python -m rca_v5.depth evaluate --output "$out/depth"

for rate in 0 .04 .12; do
  python -m rca_v5.study train --stage allocation --curricula hard_first missing \
    --modes ecosystem --explore "$rate" --output "$out/allocation_$rate"
  python -m rca_v5.study evaluate --output "$out/allocation_$rate"
done
python -m rca_v5.study train --stage allocation --curricula hard_first missing \
  --modes ecosystem --policy cost --explore .04 --output "$out/allocation_cost"
python -m rca_v5.study evaluate --output "$out/allocation_cost"
python -m rca_v5.study train --stage ablation --curricula hard_first --modes core \
  --library-limit 2 --output "$out/archive_2"
python -m rca_v5.study evaluate --output "$out/archive_2"

python -m rca_v5.analyze --root "$out"
python -m rca_v5.profile --output "$out/cpu_profile.json"
python -m rca_v5.artifacts export --study "$out/c" --output "$out/example"
```

The analysis validates recorded training code and artifact hashes, then generates `summary.csv`, `learning_curves.png`, `depth_scaling.png`, and `verification.json`. Time-limited outcomes can vary with CPU conditions. To use a smaller budget, pass `--seeds 401 --curricula hard_first --modes recursive core` to C training and choose a new output folder. The full analyzer expects all final study directories.

## Execute an acquired program

The example bundle contains learned executable ASTs from the seed-503 hard-first stream, plus the final retained library. Inference accepts a NumPy array with 16 signed-32-bit-compatible integer columns. Each program returns a Boolean, integer, or sequence output for each row according to its recorded type.

```sh
bundle=results/v5/example
python -m rca_v5.artifacts predict "$bundle/programs.json" "$bundle/sample_inputs.npy" \
  /tmp/rca-v5-client3.npy --task client3
python -m rca_v5.artifacts predict "$bundle/programs.json" "$bundle/sample_inputs.npy" \
  /tmp/rca-v5-definition.npy --definition 0
```

- [Executable bundle](../../results/v5/example/programs.json) · [Published requirement and future reuse trace](../../results/v5/example/dependency_trace.json)
