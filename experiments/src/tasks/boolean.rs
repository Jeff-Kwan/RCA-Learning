use super::{bit, Dataset, Task};

pub(super) fn b05(inputs: u64) -> bool {
    (bit(inputs, 0) & bit(inputs, 1)) ^ bit(inputs, 2)
}

pub(super) fn tasks() -> [Task; 5] {
    [
        Task::new("B01", Dataset::truth_table(2, |x| bit(x, 0) ^ bit(x, 1))),
        Task::new(
            "B02",
            Dataset::truth_table(4, |x| bit(x, 0) ^ bit(x, 1) ^ bit(x, 2) ^ bit(x, 3)),
        ),
        Task::new(
            "B03",
            Dataset::truth_table(3, |x| if bit(x, 0) { bit(x, 1) } else { bit(x, 2) }),
        ),
        Task::new(
            "B04",
            Dataset::truth_table(5, |x| {
                if bit(x, 0) {
                    bit(x, 1) ^ bit(x, 2)
                } else {
                    bit(x, 3) & bit(x, 4)
                }
            }),
        ),
        Task::new("B05", Dataset::truth_table(5, b05)),
    ]
}
