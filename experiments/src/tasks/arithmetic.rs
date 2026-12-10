use super::{Dataset, Task};

pub(super) fn task() -> Task {
    let mut task = Task::new(
        "A01",
        Dataset {
            input_count: 4,
            output_count: 3,
            rows: (0..16).map(|x| (x, (x & 3) + (x >> 2))).collect(),
        },
    );
    task.numerical = true;
    task
}
