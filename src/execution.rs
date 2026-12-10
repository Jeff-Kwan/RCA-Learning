//! Topological evaluation of executable DAGs over packed observations.

use crate::evidence::{Evidence, InputColumns};
use crate::language::{Language, Primitive};
use crate::program::{Arena, Node, NodeId, Traversal};
use crate::resource::{Checkpoint, PauseReason};

#[derive(Default)]
pub struct Executor {
    traversal: Traversal,
    positions: Vec<usize>,
    values: Vec<u64>,
}

impl Executor {
    /// Evaluate a root with an optional forced value at a single node.
    pub fn evaluate(
        &mut self,
        arena: &Arena,
        language: &Language,
        evidence: &Evidence,
        root: NodeId,
        forced: Option<(NodeId, bool)>,
    ) -> &[u64] {
        self.try_evaluate(
            arena,
            language,
            evidence,
            root,
            forced,
            Checkpoint::default(),
        )
        .expect("evaluating program")
    }

    pub(crate) fn try_evaluate(
        &mut self,
        arena: &Arena,
        language: &Language,
        evidence: &Evidence,
        root: NodeId,
        forced: Option<(NodeId, bool)>,
        checkpoint: Checkpoint,
    ) -> Result<&[u64], PauseReason> {
        let order = self.traversal.try_reachable(arena, root, checkpoint)?;
        let blocks = evidence.target().len();
        self.positions
            .try_reserve(arena.len().saturating_sub(self.positions.len()))?;
        self.positions.resize(arena.len(), 0);
        let needed = order.len().checked_mul(blocks).ok_or(PauseReason::Memory)?;
        self.values
            .try_reserve(needed.saturating_sub(self.values.len()))?;
        self.values.resize(needed, 0);
        for (position, &node) in order.iter().enumerate() {
            checkpoint.every(position)?;
            let computation = match forced {
                Some((selected, value)) if selected == node => Node::Constant(value),
                _ => arena.node(node),
            };
            let (evaluated, pending) = self.values.split_at_mut(position * blocks);
            fill_signature(
                computation,
                language,
                &evidence.inputs,
                |operand| {
                    let start = self.positions[operand.index()] * blocks;
                    &evaluated[start..start + blocks]
                },
                &mut pending[..blocks],
                checkpoint,
            )?;
            mask_tail(&mut pending[..blocks], evidence.tail_mask());
            self.positions[node.index()] = position;
        }
        let start = self.positions[root.index()] * blocks;
        Ok(&self.values[start..start + blocks])
    }
}

pub(crate) fn fill_signature<'a>(
    node: Node,
    language: &Language,
    inputs: &InputColumns,
    signature: impl Fn(NodeId) -> &'a [u64],
    output: &mut [u64],
    checkpoint: Checkpoint,
) -> Result<(), PauseReason> {
    for (chunk, result) in output.chunks_mut(64).enumerate() {
        checkpoint.check()?;
        let start = chunk * 64;
        let range = start..start + result.len();
        fill_chunk(
            node,
            language,
            |index| &inputs.column(index)[range.clone()],
            |id| &signature(id)[range.clone()],
            result,
        );
    }
    Ok(())
}

pub(crate) fn fill_chunk<'a>(
    node: Node,
    language: &Language,
    input: impl Fn(usize) -> &'a [u64],
    signature: impl Fn(NodeId) -> &'a [u64],
    output: &mut [u64],
) {
    match node {
        Node::Input(index) => output.copy_from_slice(input(index as usize)),
        Node::Constant(value) => output.fill(if value { u64::MAX } else { 0 }),
        Node::Primitive {
            operation,
            operands,
        } => {
            let primitive = language
                .primitive(operation)
                .expect("executable nodes contain primitive operations");
            let operands = operands.as_slice();
            let a = signature(operands[0]);
            match primitive {
                Primitive::Not => {
                    for (block, &a) in output.iter_mut().zip(a) {
                        *block = !a;
                    }
                }
                Primitive::Lut2(table) => {
                    let b = signature(operands[1]);
                    for ((block, &a), &b) in output.iter_mut().zip(a).zip(b) {
                        *block = match table {
                            0b1000 => a & b,
                            0b1110 => a | b,
                            0b0110 => a ^ b,
                            _ => lut2(table, a, b),
                        };
                    }
                }
                Primitive::Select | Primitive::Lut3(_) => {
                    let b = signature(operands[1]);
                    let c = signature(operands[2]);
                    for (index, block) in output.iter_mut().enumerate() {
                        *block = match primitive {
                            Primitive::Select => select(a[index], b[index], c[index]),
                            Primitive::Lut3(table) => select(
                                a[index],
                                lut2(table >> 4, b[index], c[index]),
                                lut2(table, b[index], c[index]),
                            ),
                            _ => unreachable!(),
                        };
                    }
                }
            }
        }
    }
}

pub(crate) fn mask_tail(blocks: &mut [u64], tail_mask: u64) {
    if let Some(last) = blocks.last_mut() {
        *last &= tail_mask;
    }
}

fn select(condition: u64, if_true: u64, if_false: u64) -> u64 {
    (condition & if_true) | (!condition & if_false)
}

fn truth_bit(table: u8, index: u32) -> u64 {
    0_u64.wrapping_sub(u64::from((table >> index) & 1))
}

fn lut2(table: u8, a: u64, b: u64) -> u64 {
    let low = select(b, truth_bit(table, 1), truth_bit(table, 0));
    let high = select(b, truth_bit(table, 3), truth_bit(table, 2));
    select(a, high, low)
}
