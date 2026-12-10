# RCA v5.5 frozen evaluation criteria

Compare original v3, persistent v3, v5 memoized recursion, and v5.5 on matched examples and CPU ceilings. Start with the historical panel and its training-side observations. The fresh panel uses seeds 1009, 1103 and 1201. Fit, structural scoring and validation use 80, 96 and 112 independently sampled observations, respectively. The final widened test uses 512 independent observations per goal. Select default mechanisms using historical training-side results and freeze all main model artifacts before inspecting fresh test labels.

Report the following acceptance checks by panel and also on the fresh panel alone.

- The fresh standalone, ordered streams, mixed curricula and concurrent Boolean panels should each match or exceed the strongest measured historical implementation on those same observations. Report per-family exact scores and any regressions, including concurrent integer and sequences, even when an overall score improves.
- The default should preserve verified cross-context reuse. Record a complete donor/client pair and compare against a replay that withholds the acquired compound while retaining the donor program.
- Compare total training CPU, wall time and exact tasks per CPU second with all unsuccessful runs included. Report time to a verified solution for solved tasks and show the full cost of unresolved tasks under each ceiling. Faster completion at lower exactness is a trade-off.
- Use the two-, three- and four-component legacy depth targets at fixed input width. They all fit the 28-unit representation. Test CPU budgets of 0.12 s, 0.26 s and 0.52 s.
- Compare smaller library and workspace budgets without using final fresh results to tune capacity. Compare exactness and compute for the unified and staged order, representative policies, and the optimized composition kernel. Charge setup, persistence and matching work to each run.
- Leave noisy statistical fitting as a compatibility check of the historical path. The v5.5 learner is evaluated on executable computational tasks.

Fixed quality means comparing CPU at the same exact solution count or showing a curve over attainable quality if no common single match exists. Report CPU timings separately from process startup and inference. Compare peak RSS with the same interpreter and launcher. Separate index payload estimates from process RSS.
