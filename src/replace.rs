use crate::evidence::Evidence;
use crate::execution::Executor;
use crate::language::Language;
use crate::objective::{self, Objective};
use crate::program::{Arena, NodeId, Substitution, Traversal};
use crate::requirement::Requirement;
use crate::resource::{Checkpoint, PauseReason};

#[derive(Default)]
pub(crate) struct Replacement {
    root_only: bool,
    sites: Vec<(NodeId, Option<Requirement>)>,
    site: usize,
    candidate: usize,
    sweep_start: usize,
    sweep_end: usize,
    executor: Executor,
    traversal: Traversal,
    substitution: Substitution,
}

pub(crate) enum Step {
    Idle,
    Compared(NodeId),
    Improved {
        root: NodeId,
        selected: NodeId,
        inserted: NodeId,
        objective: Objective,
    },
}

impl Replacement {
    pub(crate) fn new(root_only: bool) -> Self {
        Self {
            root_only,
            ..Self::default()
        }
    }

    pub(crate) fn step(
        &mut self,
        arena: &mut Arena,
        language: &Language,
        evidence: &mut Evidence,
        incumbent: NodeId,
        objective: Objective,
        checkpoint: Checkpoint,
    ) -> Result<Step, PauseReason> {
        if self.sites.is_empty() {
            if self.root_only {
                self.sites.try_reserve(1)?;
                self.sites.push((incumbent, None));
            } else {
                let sites = self.traversal.try_reachable(arena, incumbent, checkpoint)?;
                self.sites.try_reserve(sites.len())?;
                self.sites.extend(sites.iter().rev().map(|&id| (id, None)));
            }
            self.site = 0;
            self.candidate = 0;
            self.sweep_start = 0;
            self.sweep_end = arena.len();
        }
        if self.site == self.sites.len() {
            if self.sweep_end == arena.len() {
                return Ok(Step::Idle);
            }
            self.site = 0;
            self.sweep_start = self.sweep_end;
            self.sweep_end = arena.len();
            self.candidate = self.sweep_start;
        }

        let (site, requirement) = &mut self.sites[self.site];
        let site = *site;
        let candidate = NodeId::from_index(self.candidate);
        if candidate != site {
            if requirement.is_none() {
                *requirement = Some(Requirement::try_derive(
                    &mut self.executor,
                    arena,
                    language,
                    evidence,
                    incumbent,
                    site,
                    checkpoint,
                )?);
            }
            let error = requirement
                .as_ref()
                .expect("requirement derived")
                .try_error(evidence.signature(candidate), evidence.target(), checkpoint)?;
            if error <= objective.error {
                let initial_len = arena.len();
                let proposal = (|| -> Result<_, PauseReason> {
                    let root = self
                        .substitution
                        .apply(arena, incumbent, site, candidate, checkpoint)?;
                    let proposed = Objective {
                        error,
                        cost: objective::try_cost(arena, root, &mut self.traversal, checkpoint)?,
                    };
                    if proposed < objective {
                        evidence.try_sync(arena, language, checkpoint)?;
                        Ok(Some((root, proposed)))
                    } else {
                        checkpoint.check()?;
                        Ok(None)
                    }
                })();
                if let Ok(Some((root, proposed))) = proposal {
                    self.sites.clear();
                    return Ok(Step::Improved {
                        root,
                        selected: site,
                        inserted: candidate,
                        objective: proposed,
                    });
                }
                arena.truncate(initial_len);
                proposal?;
            }
        }

        checkpoint.check()?;
        self.candidate += 1;
        // Finish a fixed range at every site even as Compose adds new candidates.
        if self.candidate == self.sweep_end {
            self.site += 1;
            self.candidate = self.sweep_start;
        }
        Ok(Step::Compared(site))
    }
}
