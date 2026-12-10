use super::{bit, Dataset, Task};

pub fn transfer() -> [Task; 3] {
    [
        ("L01-T1", [0, 1, 2, 3]),
        ("L01-T2", [1, 2, 3, 4]),
        ("L01-T3", [0, 3, 4, 5]),
    ]
    .map(|(id, [a, b, c, d])| {
        Task::new(
            id,
            Dataset::truth_table(6, |x| (bit(x, a) ^ bit(x, b)) & (bit(x, c) ^ bit(x, d))),
        )
    })
}
