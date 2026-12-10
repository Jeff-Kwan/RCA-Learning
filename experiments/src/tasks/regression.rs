use super::{Dataset, Task};

pub(super) fn tasks() -> [Task; 2] {
    let complete = Dataset {
        input_count: 4,
        output_count: 8,
        rows: (0..16).map(|x| (x, x * x)).collect(),
    };
    let (test_rows, train_rows) = complete
        .rows
        .iter()
        .copied()
        .partition(|(x, _)| matches!(x, 3 | 7 | 11 | 14));
    let mut complete_task = Task::new("F01-complete", complete);
    complete_task.numerical = true;
    let mut incomplete_task = Task::new(
        "F01-incomplete",
        Dataset {
            input_count: 4,
            output_count: 8,
            rows: train_rows,
        },
    );
    incomplete_task.numerical = true;
    incomplete_task.test = Some(Dataset {
        input_count: 4,
        output_count: 8,
        rows: test_rows,
    });
    [complete_task, incomplete_task]
}
