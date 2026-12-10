mod arithmetic;
mod boolean;
mod graph;
mod noise;
mod regression;
mod transfer;

pub use transfer::transfer;

#[derive(Clone)]
pub struct Dataset {
    pub input_count: usize,
    pub output_count: usize,
    /// One input bit mask and one expected output bit mask per observation.
    pub rows: Vec<(u64, u64)>,
}

impl Dataset {
    fn truth_table(input_count: usize, target: impl Fn(u64) -> bool) -> Self {
        Self {
            input_count,
            output_count: 1,
            rows: (0..1 << input_count)
                .map(|inputs| (inputs, u64::from(target(inputs))))
                .collect(),
        }
    }

    pub fn pack_inputs(&self) -> Vec<Vec<u64>> {
        (0..self.input_count)
            .map(|bit| self.pack(|(input, _)| input, bit))
            .collect()
    }

    pub fn pack_target(&self, bit: usize) -> Vec<u64> {
        assert!(bit < self.output_count);
        self.pack(|(_, output)| output, bit)
    }

    fn pack(&self, column: impl Fn((u64, u64)) -> u64, bit: usize) -> Vec<u64> {
        self.rows
            .chunks(64)
            .map(|rows| {
                rows.iter().enumerate().fold(0, |packed, (index, &row)| {
                    packed | (((column(row) >> bit) & 1) << index)
                })
            })
            .collect()
    }
}

pub struct Task {
    pub id: &'static str,
    pub train: Dataset,
    pub clean: Option<Dataset>,
    pub test: Option<Dataset>,
    pub irreducible_error: Option<usize>,
    pub numerical: bool,
}

impl Task {
    fn new(id: &'static str, train: Dataset) -> Self {
        Self {
            id,
            train,
            clean: None,
            test: None,
            irreducible_error: None,
            numerical: false,
        }
    }
}

fn bit(inputs: u64, index: usize) -> bool {
    inputs & (1 << index) != 0
}

pub fn standard() -> Vec<Task> {
    boolean::tasks()
        .into_iter()
        .chain([arithmetic::task()])
        .chain(regression::tasks())
        .chain(noise::tasks())
        .chain([graph::task()])
        .collect()
}
