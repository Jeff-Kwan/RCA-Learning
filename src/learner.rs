use crate::compose::Composition;
use crate::evidence::{Evidence, PackingError};
use crate::language::{Language, OperationId};
use crate::objective::{discrepancy, Objective};
use crate::program::{Arena, NodeId};
use crate::r#abstract::Abstraction;
use crate::replace::{Replacement, Step};
use crate::resource::Checkpoint;

pub use crate::resource::PauseReason;

#[derive(Clone, Copy, Debug)]
pub struct LearnerOptions {
    pub abstract_enabled: bool,
    pub root_only_replace: bool,
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{Advance, Investigation, Learner, PauseReason};
    use crate::language::Language;

    #[test]
    fn deadline_pause_preserves_the_incumbent_and_construction_cursor() {
        let mut learner = Learner::new(vec![vec![1]], vec![2], 2).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert!(matches!(
            learner.advance(deadline),
            Advance::Performed {
                investigation: Investigation::Compose {
                    operation: Language::NOT,
                    ..
                },
                ..
            }
        ));
        let incumbent = learner.program();
        let discoveries = learner.arena().len();
        assert!(matches!(
            learner.advance(Instant::now()),
            Advance::Paused {
                reason: PauseReason::Deadline,
                ..
            }
        ));
        assert_eq!(learner.program(), incumbent);
        assert_eq!(learner.arena().len(), discoveries);
        assert!(matches!(
            learner.advance(deadline),
            Advance::Performed {
                investigation: Investigation::Replace { .. },
                ..
            }
        ));
        assert!(matches!(
            learner.advance(deadline),
            Advance::Performed {
                investigation: Investigation::Compose {
                    operation: Language::SELECT,
                    ..
                },
                ..
            }
        ));
    }
}

impl Default for LearnerOptions {
    fn default() -> Self {
        Self {
            abstract_enabled: true,
            root_only_replace: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Mechanism {
    Compose,
    Replace,
    Abstract,
}

#[derive(Clone, Copy, Debug)]
pub struct ReplacementEvent {
    pub previous: NodeId,
    pub selected: NodeId,
    pub inserted: NodeId,
}

#[derive(Clone, Copy, Debug)]
pub enum Investigation {
    Compose {
        operation: OperationId,
        new_nodes: usize,
        /// Maximum operand depth on the construction cursor for this application.
        frontier: usize,
        joins_composites: bool,
    },
    Replace {
        root_site: bool,
        accepted: Option<ReplacementEvent>,
    },
    Abstract {
        acquired: Option<OperationId>,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum Advance {
    Performed {
        investigation: Investigation,
        elapsed: Duration,
    },
    Paused {
        reason: PauseReason,
        interrupted: Option<(Mechanism, Duration)>,
    },
    Idle,
}

pub struct Learner {
    program: NodeId,
    objective: Objective,
    language: Language,
    evidence: Evidence,
    arena: Arena,
    compose: Composition,
    replace: Replacement,
    abstraction: Abstraction,
    next_investigation: Mechanism,
    abstract_enabled: bool,
    idle_times: [Duration; 3],
}

impl Learner {
    /// Each input column and the target contain one bit per observation, least significant first.
    pub fn new(
        inputs: Vec<Vec<u64>>,
        target: Vec<u64>,
        observations: usize,
    ) -> Result<Self, PackingError> {
        Self::with_language(
            inputs,
            target,
            observations,
            Language::new(),
            LearnerOptions::default(),
        )
    }

    /// Start a fresh problem using an existing primitive and acquired language.
    pub fn with_language(
        inputs: Vec<Vec<u64>>,
        target: Vec<u64>,
        observations: usize,
        language: Language,
        options: LearnerOptions,
    ) -> Result<Self, PackingError> {
        let mut evidence = Evidence::new(inputs, target, observations)?;
        let mut arena = Arena::new();
        for index in 0..evidence.input_count() {
            arena.input(u32::try_from(index).expect("input ID space exhausted"));
        }
        arena.constant(false);
        arena.constant(true);
        evidence.sync(&arena, &language);
        let (program, error) = arena
            .ids()
            .map(|id| (id, discrepancy(evidence.signature(id), evidence.target())))
            .min_by_key(|&(_, error)| error)
            .expect("the Boolean constants always provide atomic programs");

        Ok(Self {
            program,
            objective: Objective { error, cost: 0 },
            language,
            evidence,
            arena,
            compose: Composition::default(),
            replace: Replacement::new(options.root_only_replace),
            abstraction: Abstraction::default(),
            next_investigation: Mechanism::Compose,
            abstract_enabled: options.abstract_enabled,
            idle_times: [Duration::ZERO; 3],
        })
    }

    pub fn program(&self) -> NodeId {
        self.program
    }

    pub fn objective(&self) -> Objective {
        self.objective
    }

    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    pub fn language(&self) -> &Language {
        &self.language
    }

    pub fn into_language(self) -> Language {
        self.language
    }

    pub fn evidence(&self) -> &Evidence {
        &self.evidence
    }

    pub fn register_lut3(&mut self, table: u8) -> OperationId {
        self.language.register_lut3(table)
    }

    /// Time spent checking enabled mechanisms that had no investigation ready.
    pub fn idle_time(&self, mechanism: Mechanism) -> Duration {
        self.idle_times[mechanism as usize]
    }

    /// Advance one investigation, skipping mechanisms with no pending work.
    /// Pass a new deadline after a pause to resume from the current search cursors.
    pub fn advance(&mut self, deadline: Instant) -> Advance {
        let checkpoint = Checkpoint::until(deadline);
        for _ in 0..3 {
            let started = Instant::now();
            if started >= deadline {
                return Advance::Paused {
                    reason: PauseReason::Deadline,
                    interrupted: None,
                };
            }
            let mechanism = self.next_investigation;
            match self.step(mechanism, checkpoint) {
                Err(reason) => {
                    return Advance::Paused {
                        reason,
                        interrupted: Some((mechanism, started.elapsed())),
                    };
                }
                Ok(investigation) => {
                    self.next_investigation = match mechanism {
                        Mechanism::Compose => Mechanism::Replace,
                        Mechanism::Replace => Mechanism::Abstract,
                        Mechanism::Abstract => Mechanism::Compose,
                    };
                    if let Some(investigation) = investigation {
                        return Advance::Performed {
                            investigation,
                            elapsed: started.elapsed(),
                        };
                    }
                    if self.abstract_enabled || !matches!(mechanism, Mechanism::Abstract) {
                        self.idle_times[mechanism as usize] += started.elapsed();
                    }
                }
            }
        }
        Advance::Idle
    }

    fn step(
        &mut self,
        mechanism: Mechanism,
        checkpoint: Checkpoint,
    ) -> Result<Option<Investigation>, PauseReason> {
        let investigation = match mechanism {
            Mechanism::Compose => self
                .compose
                .try_step(
                    &mut self.arena,
                    &self.language,
                    &mut self.evidence,
                    checkpoint,
                )?
                .map(|construction| Investigation::Compose {
                    operation: construction.operation,
                    new_nodes: construction.new_nodes,
                    frontier: construction.frontier,
                    joins_composites: construction.joins_composites,
                }),
            Mechanism::Replace => match self.replace.step(
                &mut self.arena,
                &self.language,
                &mut self.evidence,
                self.program,
                self.objective,
                checkpoint,
            )? {
                Step::Idle => None,
                Step::Compared(selected) => Some(Investigation::Replace {
                    root_site: selected == self.program,
                    accepted: None,
                }),
                Step::Improved {
                    root,
                    selected,
                    inserted,
                    objective,
                } => {
                    let previous = self.program;
                    self.program = root;
                    self.objective = objective;
                    Some(Investigation::Replace {
                        root_site: selected == previous,
                        accepted: Some(ReplacementEvent {
                            previous,
                            selected,
                            inserted,
                        }),
                    })
                }
            },
            Mechanism::Abstract if self.abstract_enabled => self
                .abstraction
                .try_step(&self.arena, &mut self.language, checkpoint)?
                .map(|acquired| Investigation::Abstract { acquired }),
            Mechanism::Abstract => None,
        };
        Ok(investigation)
    }
}
use std::time::{Duration, Instant};
