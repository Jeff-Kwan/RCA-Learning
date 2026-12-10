use std::collections::HashMap;

use super::{boolean::b05, Dataset, Task};

enum Corruption {
    Output,
    Input,
}

pub(super) fn tasks() -> [Task; 2] {
    [
        noisy_task("N01", Corruption::Output),
        noisy_task("N02", Corruption::Input),
    ]
}

fn noisy_task(id: &'static str, noise: Corruption) -> Task {
    let clean = Dataset::truth_table(5, b05);
    let mut seed = 0x6c61_6e67_7561_6765u64;
    let mut rows = Vec::with_capacity(8 * clean.rows.len());
    for repetition in 0..8 {
        for &(mut input, mut output) in &clean.rows {
            if repetition == 0 {
                match noise {
                    Corruption::Output => output ^= 1,
                    Corruption::Input => {
                        // Xorshift64. The low three input indices participate in B05.
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        input ^= 1 << (seed % 3);
                    }
                }
            }
            rows.push((input, output));
        }
    }
    let mut groups = HashMap::<u64, [usize; 2]>::new();
    for &(input, output) in &rows {
        groups.entry(input).or_default()[output as usize] += 1;
    }
    let floor = groups.values().map(|counts| counts[0].min(counts[1])).sum();
    let mut task = Task::new(
        id,
        Dataset {
            input_count: clean.input_count,
            output_count: clean.output_count,
            rows,
        },
    );
    task.clean = Some(clean);
    task.irreducible_error = Some(floor);
    task
}
