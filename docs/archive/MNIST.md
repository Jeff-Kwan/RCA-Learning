# RCA v5.9 on MNIST

Historical study. The current learner uses the [v6 objective and executable programs](archive/V6.md).

Direct RCA reached **88.76%** retrospective test accuracy, compared with **86.17%** for a width-matched primitive head and **96.38%** for a ten-epoch MLP. Quantized activation approximations supported an **83.02%** refitted student. With the original teacher head, the same approximations reached **53.71%**. The extracted computations carried useful class information. Direct substitution preserved a smaller share of the teacher's decision behavior.

[Full metrics](../results/v59/report.json) · [Frozen models and profiles](../results/v59/README.md) · [Current MNIST experiments](../archive/benchmarks/mnist/README.md)

## Protocol

All three stages used seed 59 and the same 48,000 fitting, 6,000 structural-scoring, and 6,000 validation images. The pipelines passed a smaller validation-only smoke test before the full run. Final artifacts were frozen before reading the official test set. These are retrospective measurements on 10,000 test images. [MNIST source](https://github.com/cvdfoundation/mnist#download)

The teacher divided the common uint8 intensities by 255. RCA used an integer encoding of those intensities, including rounded-down rectangle means. The code ran on CPU with one numerical-library thread. The final timing repeat used the same presets and counted reading and splitting the local IDX files, image preparation, loading the frozen teacher, training, and verification inside the respective learning clocks. The timing repeat recovered the same reported test scores. Serialization and retrospective scoring were timed separately.

## Direct learning and teacher

| Model | Fitting accuracy / CE | Validation accuracy / CE | Test accuracy / CE |
|---|---:|---:|---:|
| Direct RCA | 88.61% / 0.400 | 88.87% / 0.404 | **88.76% / 0.391** |
| Primitive-only head | 85.12% / 0.536 | 84.67% / 0.537 | 86.17% / 0.514 |
| MLP teacher | 97.61% / 0.086 | 96.17% / 0.138 | **96.38% / 0.125** |

Direct RCA started with generic pixel accesses and means over uniform 7×7, 4×4, and 2×2 tilings. It cached 2,277 primitive and typed composition signatures on a fixed 2,048-row fitting pilot. Numerical and Boolean expressions competed by their association with the ten one-hot class residuals. Shortlisted expressions were evaluated on the full partitions. The separate head used an analytical, regularized least-squares fit on one-hot labels and a fixed softmax mapping. Categorical cross-entropy governed structural eligibility and validation checkpoint selection. The primitive reference used the same head and feature count and selected its features once by marginal fitting-side association.

The chosen direct program had 192 features, including 154 compositions. For example, a learned Boolean expression checks whether the mean of rows 18–19 and columns 4–5 is smaller than the mean of rows 0–3 and columns 16–19. These are zero-based coordinates from the generic image bank. The head weights this event along with the other computed signals. Composition added **2.59 percentage points** over the primitive comparator in this run. Validation accuracy rose from 68.88% with the first 16 features to 88.87% with 192. The finite construction schedule ended after 1.98 s. Additional growth up to the 30-second ceiling remains untested.

The 784–64–10 ReLU teacher used Adam and categorical cross-entropy for exactly 10 epochs, with 1,880 optimizer steps. Its saved archive has weights and biases for both layers. The observation interface returns pre- and post-activations, logits, probabilities, and predictions over arbitrary image batches. [Direct program](../results/v59/direct/model.json) · [Teacher arrays](../results/v59/teacher/teacher.npz)

![Direct validation progress, teacher epochs, and activation acquisition](../results/v59/learning_curves.png)

## Activation extraction and student behavior

Every one of the **64 hidden units** was attempted in both encodings under one shared budget. RCA's existing exact learner ran first on deterministic pilots and a fixed 16-region input context. It proposed typed Boolean and integer expressions using semantic indexes, inverses, and memoized composition. A bounded shortlist could then apply one small empirical lookup table to a typed image expression. Fitting data set the bin edges and table values, the full structural split ranked proposals, and the independent validation split had to confirm improvement over the constant. Candidate construction used observed activations as its teacher signal.

| Activation result on the official test set | Boolean | Quantized |
|---|---:|---:|
| Attempted / accepted on training-side checks | 64 / 50 | 64 / 63 |
| Fitting-constant level accuracy | 73.13% | 26.15% |
| Predicted level accuracy, all units | **83.12%** | **43.84%** |
| Level MAE / constant level MAE | 0.169 / 0.269 | 0.810 / 1.169 |
| Reconstructed activation MAE / fitting-median baseline | 0.909 / 1.012 | 0.756 / 1.012 |
| Reconstructed activation RMSE | 1.234 | 1.098 |

All 113 accepted approximations still beat their corresponding constant under the held-out selection metric. Boolean balanced accuracy was 67.11% for units with both states on test, versus 50.00% for the fitting-majority predictor. The mean fitting activation frequency was 68.51%, with individual frequencies ranging from 0.05% to 99.96%. The only three exact native pilot matches came from Boolean units near those extremes. Native expressions supplied seven final Boolean approximations and one quantized approximation. Quantized outputs used a zero bin and up to four positive bins fitted from activation quantiles. Fitting-bin means restored the teacher's activation scale. Unresolved units supplied their fitting mean to the original head. The refit used only accepted units.

| Student on the official test set | Accuracy | Cross-entropy | Agreement with teacher |
|---|---:|---:|---:|
| Boolean, original head | 28.55% | 2.708 | 28.72% |
| Boolean, refitted head | 75.26% | 0.818 | 75.78% |
| Quantized, original head | 53.71% | 1.487 | 54.04% |
| Quantized, refitted head | **83.02%** | **0.597** | **83.97%** |

The original-head students are partially translated hybrids and retain the teacher's final numerical layer. The refitted students use analytical heads trained on ground-truth labels over the extracted activations. All four student configurations run on the saved image programs and head parameters.

For Boolean unit 49, the extracted feature compares pixel (14, 4) with the 2×2 mean starting at (18, 20). Its fitted Boolean table reached 80.38% test activity accuracy versus 51.46% for the constant. For quantized unit 34, RCA subtracts two 2×2 means starting at (10, 18) and (24, 24). A seven-entry table maps this difference to quantized levels. Its test activation MAE was 1.049 versus 1.612 for the fitting-median constant. Across both encodings, 113 accepted approximations used 72 distinct bound image expressions. Nine Boolean and 32 quantized selections reused an expression already selected for another unit or encoding. The native archive held seven definitions and logged one reuse from an earlier retained native computation. The effect of reuse on training speed remains unmeasured. [Per-unit acquisition and reuse](../results/v59/distill/study.json)

## Cost and implications for v6

| Run | Learning wall / CPU | Peak RSS | Termination |
|---|---:|---:|---|
| Direct RCA | 1.98 s / 1.74 s | 349.3 MiB | Finite feature schedule completed |
| Teacher | 2.86 s / 2.85 s | 244.8 MiB | Ten epochs completed |
| Entire distillation | 9.74 s / 9.71 s | 226.2 MiB | Both encodings processed for all units |

Direct RCA spent 0.50 s on image primitives and 0.54 s on analytical head fitting. Distillation spent 6.02 s in native typed search, with about 1.08 million memoized pair candidates, and 2.14 s verifying the approximate shortlist against the full splits. Teacher activation extraction took 0.11 s. All runs completed below the time and memory limits.

| Executable artifact | File bytes | Feature description units | CPU µs per example, batch 1 / 512 |
|---|---:|---:|---:|
| Direct RCA | 112,828 | 1,936 | 1,601 / 13.60 |
| Teacher | 190,090 | — | 34.97 / 2.06 |
| Boolean student with refitted head | 83,445 | 562 | 682 / 7.24 |
| Quantized student with refitted head | 102,423 | 480 | 1,215 / 9.19 |

Each student JSON stores both output heads. Description units account for regions, bindings, and expressions. The metrics file also counts approximate feature operations, lookup entries, and head parameters. The direct and quantized refit heads use 1,920 and 630 multiply-adds per example respectively, versus 50,816 for the teacher. These counts omit much of the image projection and interpreter work. The saved programs were smaller on disk and substantially slower at inference than the optimized dense MLP.

The clearest v6 experiment is to surface approximate requirements before enumerating exact pairs. The exact path consumed most of the distillation budget and produced only eight accepted unit approximations. The second priority is to measure candidate utility against downstream classification or logit fidelity. The original-head gap shows that improving per-unit error alone leaves important joint structure unresolved. A batched executor for shared image projections and expressions is a separate prerequisite for a useful latency comparison.

## Follow-up raw-pixel feature search

The original v5.9 results remain historical controls. The fixed-grid primitive program scored **86.17%** and the fixed-grid program with arithmetic and Boolean compositions scored **88.76%**. This experiment removes the predefined patch grid and compares three nested vocabularies starting from all 784 raw pixels.

| Matched arm | Fitting accuracy | Validation accuracy / CE | Test accuracy / CE | Wall / CPU | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Pixels only | 84.36% | 83.87% / 0.569 | 84.95% / 0.545 | 1.59 / 1.56 s | 257.2 MiB |
| Pixels and searched rectangles | 84.04% | 83.55% / 0.580 | 84.62% / 0.553 | 9.86 / 9.67 s | 282.8 MiB |
| Pixels, searched rectangles, and searched kernels | 84.79% | 84.47% / 0.526 | **85.29% / 0.507** | 13.64 / 13.60 s | 292.8 MiB |

All three arms used seed 59, the original 48,000 / 6,000 / 6,000 training partitions, a 2,048-image fitting pilot, the same one-hot ridge head and fixed probability mapping, and **192 features**. They began with the same 16 selected pixels. Later candidates competed by their association with fitting-side class residuals. Three full-width replacement attempts followed growth, and structural-scoring cross-entropy decided whether to keep a replacement. Training and validation checkpoints were recorded before freezing each arm. Evaluation verified all three freezes before opening the official test set.

Each arm received the same **30-second end-to-end wall-clock ceiling**, including loading the local IDX files. All three exhausted the fixed proposal and refinement schedule before the ceiling. The arms had different active candidate vocabularies and actual search times. The old fixed-grid programs used a different starting dictionary and composition schedule, so their accuracy and time are historical comparisons rather than equal-work ablations.

The rectangle search sampled integer bounds across the image and edited the endpoints of promising candidates. It retained 62 pixels and 130 searched rectangles spanning 85 distinct height–width combinations. One retained rectangle averages rows 25–26 and columns 5–22 in zero-based coordinates.

The convolution search also sampled and edited kernels with two or three nonzero coefficients from −2, −1, +1, and +2, at distinct positions in the 3×3 neighborhood. It searched the response-aggregation rectangle as well. The operator uses valid neighborhoods, cross-correlation offsets, and divides the pooled sum by the tap magnitudes' sum and the box area before rounding down. Summed-area tables evaluate the same expression without storing a dense response image per kernel. The final model retained 32 pixels, 45 unfiltered rectangles, and 115 convolution expressions using 62 different kernels. Of those expressions, 105 pooled over more than one response and 95 had both positive and negative coefficients. One learned expression places +2 at offset (0, 1) and −2 at offset (1, 1), then pools the resulting differences over response rows 1–24 and columns 6–24.

| Pilot signature evaluations | Pixels | Rectangles | Convolutions |
|---|---:|---:|---:|
| Pixels only | 10,128 | — | — |
| Searched rectangles | 11,178 | 32,060 | — |
| Searched kernels | 11,389 | 32,203 | 32,117 |

The signatures table counts evaluations across rounds, including pixels rescored against new residuals. The rectangle arm proposed 24,396 distinct rectangles. The kernel arm proposed 24,542 distinct unfiltered rectangles and 30,614 distinct kernel-and-region combinations involving 5,441 kernels. Full-partition feature execution was the largest timed phase for both spatial arms, at 6.82 s for rectangles and 7.20 s for kernels.

In this run, rectangles reduced test accuracy by 0.33 percentage points relative to pixels, while adding searched kernels improved accuracy by 0.34 points and lowered test cross-entropy from 0.545 to 0.507. Those are single-seed retrospective comparisons. The results show that the learner can acquire coordinate-specific regions and signed response filters from pixels. Their accuracy gain under this shortlist and head was modest for the additional learning and inference cost.

![Validation curves for the three raw-pixel search arms](../results/v59-search/validation_curves.png)

[Measured results and executable models](../results/v59-search/README.md) · [Current MNIST experiments](../archive/benchmarks/mnist/README.md)
