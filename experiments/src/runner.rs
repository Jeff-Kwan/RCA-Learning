use std::collections::HashSet;
use std::error::Error;
use std::fmt::Write;
use std::io;
use std::time::{Duration, Instant};

use rca::evidence::Evidence;
use rca::execution::Executor;
use rca::language::{Definition, Language, OperationId, Primitive};
use rca::learner::{
    Advance, Investigation, Learner, LearnerOptions, Mechanism, PauseReason, ReplacementEvent,
};
use rca::objective::{discrepancy, Objective};
use rca::program::{Node, NodeId, Traversal};

use crate::tasks::{Dataset, Task};

#[derive(Default)]
pub struct Metrics {
    pub compose_attempts: usize,
    pub compose_discoveries: usize,
    pub compose_duplicates: usize,
    pub semantic_signatures: usize,
    pub replacement_attempts: usize,
    pub improving_replacements: usize,
    pub root_attempts: usize,
    pub non_root_attempts: usize,
    pub root_replacements: usize,
    pub non_root_replacements: usize,
    pub abstract_attempts: usize,
    pub acquired_definitions: usize,
    pub acquired_applications: usize,
    pub acquired_discoveries: usize,
    pub inherited_applications: usize,
    pub inherited_discoveries: usize,
    pub compose_time: Duration,
    pub replace_time: Duration,
    pub abstract_time: Duration,
}

impl Metrics {
    fn time(&mut self, mechanism: Mechanism, elapsed: Duration) {
        match mechanism {
            Mechanism::Compose => self.compose_time += elapsed,
            Mechanism::Replace => self.replace_time += elapsed,
            Mechanism::Abstract => self.abstract_time += elapsed,
        }
    }
}

#[derive(Default)]
struct Activity {
    attempts: usize,
    frontier: usize,
    new_nodes: usize,
}

pub struct OperationActivity {
    pub bit: usize,
    pub operation: usize,
    pub name: String,
    pub attempts: usize,
    pub frontier: usize,
    pub new_nodes: usize,
    pub acquired: bool,
    pub inherited: bool,
}

pub struct Evaluation {
    pub error: usize,
    pub mae: Option<f64>,
    pub exact_accuracy: Option<f64>,
}

pub struct OutputResult {
    pub bit: usize,
    pub program: String,
    pub best_discovery_error: usize,
    pub definitions: Vec<DefinitionResult>,
    pub first_elementary: Option<Duration>,
    pub first_join: Option<Duration>,
    pub incumbent_acquired_nodes: usize,
}

pub struct DefinitionResult {
    pub operation: usize,
    pub inherited: bool,
    pub body: String,
}

pub struct TraceEvent {
    pub elapsed: Duration,
    pub bit: Option<usize>,
    pub error: usize,
    pub cost: usize,
    pub kind: &'static str,
    pub detail: String,
}

pub struct RunResult {
    pub initial_error: usize,
    pub final_error: usize,
    pub initial_cost: usize,
    pub final_cost: usize,
    pub train: Evaluation,
    pub clean: Option<Evaluation>,
    pub test: Option<Evaluation>,
    pub irreducible_error: Option<usize>,
    pub elapsed: Duration,
    pub first_zero: Option<Duration>,
    pub peak_rss_bytes: u64,
    pub stop_reason: &'static str,
    pub metrics: Metrics,
    pub outputs: Vec<OutputResult>,
    pub trace: Vec<TraceEvent>,
    pub operations: Vec<OperationActivity>,
}

struct TracePoint {
    elapsed: Duration,
    objective: Objective,
    event: Event,
}

enum Event {
    Initial,
    Replaced {
        bit: usize,
        previous: NodeId,
        selected: NodeId,
        inserted: NodeId,
        program: NodeId,
    },
    Acquired {
        bit: usize,
        operation: OperationId,
    },
    Finished,
}

pub fn run(
    task: &Task,
    initial_language: Language,
    options: LearnerOptions,
    limit: Duration,
    finish_memory: impl FnOnce() -> io::Result<u64>,
) -> Result<(RunResult, Language), Box<dyn Error>> {
    let training: Vec<_> = (0..task.train.output_count)
        .map(|bit| (task.train.pack_inputs(), task.train.pack_target(bit)))
        .collect();
    let initial_operation_count = initial_language.len();
    let start = Instant::now();
    let deadline = start
        .checked_add(limit)
        .ok_or("learning deadline out of range")?;
    let languages = (1..training.len())
        .map(|_| initial_language.clone())
        .collect::<Vec<_>>();
    let mut learners = training
        .into_iter()
        .zip(languages.into_iter().chain([initial_language]))
        .map(|((inputs, target), language)| {
            Learner::with_language(inputs, target, task.train.rows.len(), language, options)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut per_bit: Vec<_> = learners.iter().map(Learner::objective).collect();
    let initial = Objective {
        error: per_bit.iter().map(|score| score.error).sum(),
        cost: per_bit.iter().map(|score| score.cost).sum(),
    };
    let initial_elapsed = start.elapsed();
    let mut current = initial;
    let mut first_zero = (initial.error == 0).then_some(initial_elapsed);
    let mut trace = vec![TracePoint {
        elapsed: initial_elapsed,
        objective: initial,
        event: Event::Initial,
    }];
    let mut metrics = Metrics::default();
    let mut activity: Vec<Vec<Activity>> = learners.iter().map(|_| Vec::new()).collect();

    let mut first_elementary = vec![None; learners.len()];
    let mut first_join = vec![None; learners.len()];
    let mut acquired_ranges = vec![Vec::<(usize, usize)>::new(); learners.len()];

    let stop_reason = 'learning: loop {
        let mut did_work = false;
        for (bit, learner) in learners.iter_mut().enumerate() {
            match learner.advance(deadline) {
                Advance::Idle => continue,
                Advance::Paused {
                    reason,
                    interrupted,
                } => {
                    if let Some((mechanism, elapsed)) = interrupted {
                        metrics.time(mechanism, elapsed);
                    }
                    break 'learning match reason {
                        PauseReason::Deadline => "time limit",
                        PauseReason::Memory => "memory limit",
                    };
                }
                Advance::Performed {
                    investigation,
                    elapsed,
                } => {
                    did_work = true;
                    let event = match investigation {
                        Investigation::Compose {
                            operation,
                            new_nodes,
                            frontier,
                            joins_composites,
                        } => {
                            metrics.time(Mechanism::Compose, elapsed);
                            metrics.compose_attempts += 1;
                            metrics.compose_discoveries += new_nodes;
                            metrics.compose_duplicates += usize::from(new_nodes == 0);
                            let end = learner.arena().len();
                            let begin = end - new_nodes;
                            if new_nodes > 0 {
                                if first_elementary[bit].is_none()
                                    && learner
                                        .arena()
                                        .ids()
                                        .skip(begin)
                                        .any(|id| learner.arena().depth(id) == 1)
                                {
                                    first_elementary[bit] = Some(start.elapsed());
                                }
                                if joins_composites && first_join[bit].is_none() {
                                    first_join[bit] = Some(start.elapsed());
                                }
                            }
                            if learner.language().definition(operation).is_some() {
                                metrics.acquired_applications += 1;
                                metrics.acquired_discoveries += new_nodes;
                                if operation.index() < initial_operation_count {
                                    metrics.inherited_applications += 1;
                                    metrics.inherited_discoveries += new_nodes;
                                }
                                if new_nodes > 0 {
                                    let ranges = &mut acquired_ranges[bit];
                                    if let Some(last) =
                                        ranges.last_mut().filter(|last| last.1 == begin)
                                    {
                                        last.1 = end;
                                    } else {
                                        if ranges.try_reserve(1).is_err() {
                                            break 'learning "memory limit";
                                        }
                                        ranges.push((begin, end));
                                    }
                                }
                            }
                            let entry = &mut activity[bit];
                            if entry.len() <= operation.index() {
                                let added = operation.index() + 1 - entry.len();
                                if entry.try_reserve(added).is_err() {
                                    break 'learning "memory limit";
                                }
                                entry.resize_with(operation.index() + 1, Activity::default);
                            }
                            let activity = &mut entry[operation.index()];
                            activity.attempts += 1;
                            activity.frontier = frontier;
                            activity.new_nodes += new_nodes;
                            None
                        }
                        Investigation::Replace {
                            root_site,
                            accepted,
                        } => {
                            metrics.time(Mechanism::Replace, elapsed);
                            metrics.replacement_attempts += 1;
                            if root_site {
                                metrics.root_attempts += 1;
                            } else {
                                metrics.non_root_attempts += 1;
                            }
                            accepted.map(
                                |ReplacementEvent {
                                     previous,
                                     selected,
                                     inserted,
                                 }| {
                                    let updated = learner.objective();
                                    current.error =
                                        current.error - per_bit[bit].error + updated.error;
                                    current.cost = current.cost - per_bit[bit].cost + updated.cost;
                                    per_bit[bit] = updated;
                                    if current.error == 0 && first_zero.is_none() {
                                        first_zero = Some(start.elapsed());
                                    }
                                    metrics.improving_replacements += 1;
                                    if root_site {
                                        metrics.root_replacements += 1;
                                    } else {
                                        metrics.non_root_replacements += 1;
                                    }
                                    Event::Replaced {
                                        bit,
                                        previous,
                                        selected,
                                        inserted,
                                        program: learner.program(),
                                    }
                                },
                            )
                        }
                        Investigation::Abstract { acquired } => {
                            metrics.time(Mechanism::Abstract, elapsed);
                            metrics.abstract_attempts += 1;
                            acquired.map(|operation| {
                                metrics.acquired_definitions += 1;
                                Event::Acquired { bit, operation }
                            })
                        }
                    };
                    if let Some(event) = event {
                        if trace.try_reserve(1).is_err() {
                            break 'learning "memory limit";
                        }
                        trace.push(TracePoint {
                            elapsed: start.elapsed(),
                            objective: current,
                            event,
                        });
                    }
                }
            }
        }
        if !did_work {
            break "no pending investigations";
        }
    };
    let elapsed = start.elapsed();
    let peak_rss_bytes = finish_memory()?;
    for learner in &learners {
        for mechanism in [Mechanism::Compose, Mechanism::Replace, Mechanism::Abstract] {
            metrics.time(mechanism, learner.idle_time(mechanism));
        }
    }
    trace.push(TracePoint {
        elapsed,
        objective: current,
        event: Event::Finished,
    });

    // Everything below evaluates or describes the retained state for the report.
    let train = evaluate(&task.train, &learners, task.numerical);
    let clean = task
        .clean
        .as_ref()
        .map(|data| evaluate(data, &learners, task.numerical));
    let test = task
        .test
        .as_ref()
        .map(|data| evaluate(data, &learners, task.numerical));
    let mut signatures = HashSet::new();
    let mut traversal = Traversal::default();
    let mut outputs = Vec::new();
    let mut operations = Vec::new();
    for (bit, learner) in learners.iter().enumerate() {
        let evidence = learner.evidence();
        let mut best_discovery_error = learner.objective().error;
        for node in learner.arena().ids() {
            let signature = evidence.signature(node);
            signatures.insert(signature);
            best_discovery_error =
                best_discovery_error.min(discrepancy(signature, evidence.target()));
        }
        let language = learner.language();
        let mut definitions = Vec::new();
        for operation in language.operation_ids() {
            let index = operation.index();
            let inherited = index < initial_operation_count;
            let definition = language.definition(operation);
            if let Some(definition) = definition {
                definitions.push(DefinitionResult {
                    operation: index,
                    inherited,
                    body: render_definition(language, definition),
                });
            }
            let counts = activity[bit].get(index);
            operations.push(OperationActivity {
                bit,
                operation: index,
                name: operation_name(language, operation),
                attempts: counts.map_or(0, |counts| counts.attempts),
                frontier: counts.map_or(0, |counts| counts.frontier),
                new_nodes: counts.map_or(0, |counts| counts.new_nodes),
                acquired: definition.is_some(),
                inherited: definition.is_some() && inherited,
            });
        }
        let incumbent_acquired_nodes = traversal
            .reachable(learner.arena(), learner.program())
            .iter()
            .filter(|id| {
                let index = acquired_ranges[bit].partition_point(|range| range.1 <= id.index());
                acquired_ranges[bit]
                    .get(index)
                    .is_some_and(|range| range.0 <= id.index())
            })
            .count();
        outputs.push(OutputResult {
            bit,
            program: render_program(learner, learner.program(), &mut traversal),
            best_discovery_error,
            definitions,
            first_elementary: first_elementary[bit],
            first_join: first_join[bit],
            incumbent_acquired_nodes,
        });
    }
    metrics.semantic_signatures = signatures.len();
    let trace = trace
        .into_iter()
        .map(|point| report_event(point, &learners, &mut traversal, stop_reason))
        .collect();
    drop(signatures);
    let language = learners.swap_remove(0).into_language();
    Ok((
        RunResult {
            initial_error: initial.error,
            final_error: current.error,
            initial_cost: initial.cost,
            final_cost: current.cost,
            train,
            clean,
            test,
            irreducible_error: task.irreducible_error,
            elapsed,
            first_zero,
            peak_rss_bytes,
            stop_reason,
            metrics,
            outputs,
            trace,
            operations,
        },
        language,
    ))
}

fn evaluate(data: &Dataset, learners: &[Learner], numerical: bool) -> Evaluation {
    let blocks = data.rows.len().div_ceil(64);
    let evidence = Evidence::new(data.pack_inputs(), vec![0; blocks], data.rows.len())
        .expect("valid packed external evaluation data");
    let mut executor = Executor::default();
    let mut predictions = vec![0_u64; data.rows.len()];
    for (bit, learner) in learners.iter().enumerate() {
        let signature = executor.evaluate(
            learner.arena(),
            learner.language(),
            &evidence,
            learner.program(),
            None,
        );
        for (row, prediction) in predictions.iter_mut().enumerate() {
            *prediction |= ((signature[row / 64] >> (row % 64)) & 1) << bit;
        }
    }
    let mut error = 0;
    let mut absolute_error = 0.0;
    let mut exact = 0;
    for (prediction, &(_, desired)) in predictions.into_iter().zip(&data.rows) {
        error += (prediction ^ desired).count_ones() as usize;
        if numerical {
            absolute_error += prediction.abs_diff(desired) as f64;
            exact += usize::from(prediction == desired);
        }
    }
    let rows = data.rows.len() as f64;
    Evaluation {
        error,
        mae: numerical.then(|| absolute_error / rows),
        exact_accuracy: numerical.then(|| exact as f64 / rows),
    }
}

fn report_event(
    point: TracePoint,
    learners: &[Learner],
    traversal: &mut Traversal,
    stop_reason: &str,
) -> TraceEvent {
    let (bit, kind, detail) = match point.event {
        Event::Initial => (None, "initialized", String::new()),
        Event::Finished => (None, "stopped", stop_reason.to_owned()),
        Event::Acquired { bit, operation } => (
            Some(bit),
            "acquired",
            operation_name(learners[bit].language(), operation),
        ),
        Event::Replaced {
            bit,
            previous,
            selected,
            inserted,
            program,
        } => {
            let learner = &learners[bit];
            let detail = format!(
                "previous=n{} | selected={} | inserted={} | incumbent={}",
                previous.index(),
                render_program(learner, selected, traversal),
                render_program(learner, inserted, traversal),
                render_program(learner, program, traversal)
            );
            let site = if selected == previous {
                "replaced root"
            } else {
                "replaced non-root"
            };
            (Some(bit), site, detail)
        }
    };
    TraceEvent {
        elapsed: point.elapsed,
        bit,
        error: point.objective.error,
        cost: point.objective.cost,
        kind,
        detail,
    }
}

fn operation_name(language: &Language, operation: OperationId) -> String {
    match operation {
        Language::NOT => "NOT".into(),
        Language::SELECT => "SELECT".into(),
        Language::AND => "AND".into(),
        Language::OR => "OR".into(),
        Language::XOR => "XOR".into(),
        _ => match language.primitive(operation) {
            Some(Primitive::Lut2(table)) => format!("LUT2[0x{table:X}]"),
            Some(Primitive::Lut3(table)) => format!("LUT3[0x{table:02X}]"),
            Some(Primitive::Not | Primitive::Select) => {
                unreachable!("named primitives handled above")
            }
            None => format!("def{}", operation.index()),
        },
    }
}

fn render_program(learner: &Learner, root: NodeId, traversal: &mut Traversal) -> String {
    let arena = learner.arena();
    render(
        learner.language(),
        traversal
            .reachable(arena, root)
            .iter()
            .map(|&id| (id.index(), arena.node(id))),
        |id| arena.node(id),
        "x",
    )
}

fn render_definition(language: &Language, definition: &Definition) -> String {
    let nodes = definition.nodes();
    render(
        language,
        nodes.iter().copied().enumerate(),
        |id| nodes[id.index()],
        "p",
    )
}

fn render(
    language: &Language,
    nodes: impl IntoIterator<Item = (usize, Node)>,
    lookup: impl Fn(NodeId) -> Node,
    input_prefix: &str,
) -> String {
    let mut body = String::new();
    let mut root = None;
    for (id, computation) in nodes {
        root = Some((id, computation));
        if let Node::Primitive {
            operation,
            operands,
        } = computation
        {
            write!(body, "n{id} = {}(", operation_name(language, operation)).unwrap();
            for (position, &operand) in operands.as_slice().iter().enumerate() {
                if position != 0 {
                    body.push_str(", ");
                }
                write_reference(&mut body, operand.index(), lookup(operand), input_prefix);
            }
            body.push_str("); ");
        }
    }
    let (id, computation) = root.expect("nonempty computational body");
    write_reference(&mut body, id, computation, input_prefix);
    body
}

fn write_reference(body: &mut String, id: usize, computation: Node, input_prefix: &str) {
    match computation {
        Node::Input(index) => write!(body, "{input_prefix}{index}").unwrap(),
        Node::Constant(value) => body.push_str(if value { "1" } else { "0" }),
        Node::Primitive { .. } => write!(body, "n{id}").unwrap(),
    }
}
