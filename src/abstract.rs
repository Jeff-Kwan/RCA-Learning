//! Structural anti-unification over pairs of discovered computations.

use std::collections::HashMap;

use crate::language::{Definition, Language, OperationId};
use crate::program::{Arena, Node, NodeId};
use crate::resource::{Checkpoint, PauseReason};
use crate::semantic::Verification;

/// Generalizes two DAGs, retaining matching primitive operations and constants.
/// Each distinct ordered pair at a disagreement or input becomes a parameter,
/// numbered by depth-first, left-to-right occurrence.
pub fn generalize(arena: &Arena, first: NodeId, second: NodeId) -> Definition {
    try_generalize(arena, first, second, Checkpoint::default()).expect("generalizing program")
}

fn try_generalize(
    arena: &Arena,
    first: NodeId,
    second: NodeId,
    checkpoint: Checkpoint,
) -> Result<Definition, PauseReason> {
    let mut body = Arena::new();
    let mut arity = 0;
    let mut generalized = HashMap::new();
    let mut pending = Vec::new();
    pending.try_reserve(1)?;
    pending.push(((first, second), false));

    // A second visit to a matching operation builds it after its operands.
    let mut worked = 0;
    while let Some((pair, operands_ready)) = pending.pop() {
        checkpoint.every(worked)?;
        worked += 1;
        if generalized.contains_key(&pair) {
            continue;
        }
        let result = match (arena.node(pair.0), arena.node(pair.1)) {
            (
                Node::Primitive {
                    operation: left_operation,
                    operands: left,
                },
                Node::Primitive {
                    operation: right_operation,
                    operands: right,
                },
            ) if left_operation == right_operation => {
                let arguments = left
                    .as_slice()
                    .iter()
                    .copied()
                    .zip(right.as_slice().iter().copied());
                if !operands_ready {
                    pending.try_reserve(left.as_slice().len() + 1)?;
                    pending.push((pair, true));
                    pending.extend(arguments.rev().map(|argument| (argument, false)));
                    continue;
                }
                let mut operands = [NodeId::from_index(0); 3];
                for (slot, argument) in operands.iter_mut().zip(arguments) {
                    *slot = generalized[&argument];
                }
                body.try_primitive(left_operation, &operands[..left.as_slice().len()])?
            }
            (Node::Constant(left), Node::Constant(right)) if left == right => {
                body.try_intern(Node::Constant(left))?
            }
            _ => {
                let parameter = u32::try_from(arity).expect("too many formal parameters");
                arity += 1;
                body.try_intern(Node::Input(parameter))?
            }
        };
        generalized.try_reserve(1)?;
        generalized.insert(pair, result);
    }

    checkpoint.check()?;
    Ok(Definition::new(body.into_nodes(), arity))
}

#[derive(Default)]
pub struct Abstraction {
    by_operation: HashMap<OperationId, Vec<NodeId>>,
    next_discovery: usize,
    next_partner: usize,
    verification: Option<Verification>,
}

impl Abstraction {
    /// Investigates one pair of compatible discoveries, if available. A pair
    /// counts as work even if it yields no new definition.
    pub fn step(&mut self, arena: &Arena, language: &mut Language) -> bool {
        self.try_step(arena, language, Checkpoint::default())
            .expect("abstracting discoveries")
            .is_some()
    }

    /// The outer option distinguishes an idle search from a pair that was examined.
    pub(crate) fn try_step(
        &mut self,
        arena: &Arena,
        language: &mut Language,
        checkpoint: Checkpoint,
    ) -> Result<Option<Option<OperationId>>, PauseReason> {
        while self.next_discovery < arena.len() {
            checkpoint.check()?;
            let discovery = NodeId::from_index(self.next_discovery);
            if let Node::Primitive { operation, .. } = arena.node(discovery) {
                if !self.by_operation.contains_key(&operation) {
                    self.by_operation.try_reserve(1)?;
                }
                let previous = self.by_operation.entry(operation).or_default();
                if let Some(&partner) = previous.get(self.next_partner) {
                    if self.verification.is_none() {
                        let definition = try_generalize(arena, partner, discovery, checkpoint)?;
                        self.verification = Some(Verification::new(definition));
                    }
                    let acquired = self
                        .verification
                        .as_mut()
                        .unwrap()
                        .advance(language, checkpoint)?;
                    self.verification = None;
                    self.next_partner += 1;
                    return Ok(Some(acquired));
                }
                previous.try_reserve(1)?;
                previous.push(discovery);
                self.next_partner = 0;
            }
            self.next_discovery += 1;
        }
        Ok(None)
    }
}
