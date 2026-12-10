use super::{bit, Dataset, Task};

pub(super) fn task() -> Task {
    Task::new(
        "G01",
        Dataset::truth_table(4, |x| (bit(x, 0) & bit(x, 1)) | (bit(x, 2) & bit(x, 3))),
    )
}
