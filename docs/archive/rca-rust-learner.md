# Historical Rust learner

This guide describes the earlier Rust crate. The current learner is in [`v9_py`](../../v9_py/README.md).

RCA learns integer expression trees from input/output observations. It starts
with input variables, the constants 0 and 1, and checked addition, subtraction,
and multiplication. Supply at least one observation, with the same input width
in every row.

```rust
use rca::{eval::evaluate, learn, Observation};

let observations = (-3..=3)
    .map(|x| Observation { inputs: vec![x], output: x * x + 1 })
    .collect();
let state = learn(observations, 200).unwrap();

assert_eq!(state.incumbent.objective.error, 0);
assert_eq!(
    evaluate(&state.incumbent.expression, &[9], &state.language),
    Some(82),
);
```

**Compose** tries ordered calls over the candidates and operations present at
the start of a round. Each attempt spends one unit of budget, including repeats
and invalid calls. The evidence keeps all distinct candidates that evaluate
successfully on every observation.

**Replace** updates the incumbent when total absolute error improves, breaking
error ties by the size of the expression with acquired definitions inlined.

**Abstract** compares successive composite incumbents. It appends reusable
parameterized definitions when the programs share enough primitive structure.
The next round can call these definitions alongside the starting primitives.

The crate uses only the Rust standard library. Run `cargo test --offline` to
verify the learner and its individual operations.
