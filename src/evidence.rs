//! Packed observations and cached signatures of discovered nodes.

use std::fmt;

use crate::execution::{fill_signature, mask_tail};
use crate::language::Language;
use crate::program::{Arena, NodeId};
use crate::resource::{Checkpoint, PauseReason};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackingError {
    InputLength {
        column: usize,
        expected: usize,
        actual: usize,
    },
    TargetLength {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for PackingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InputLength {
                column,
                expected,
                actual,
            } => write!(
                formatter,
                "input column {column} has {actual} blocks, expected {expected}"
            ),
            Self::TargetLength { expected, actual } => {
                write!(formatter, "target has {actual} blocks, expected {expected}")
            }
        }
    }
}

impl std::error::Error for PackingError {}

pub(crate) struct InputColumns {
    packed: Vec<u64>,
    count: usize,
    blocks: usize,
}

impl InputColumns {
    pub(crate) fn column(&self, index: usize) -> &[u64] {
        assert!(index < self.count, "input column {index} is absent");
        let start = index * self.blocks;
        &self.packed[start..start + self.blocks]
    }
}

pub struct Evidence {
    pub(crate) inputs: InputColumns,
    target: Vec<u64>,
    observations: usize,
    tail_mask: u64,
    signatures: Vec<u64>,
    signed_nodes: usize,
}

impl Evidence {
    /// Observation i occupies bit i % 64 of block i / 64 in every column.
    pub fn new(
        inputs: Vec<Vec<u64>>,
        mut target: Vec<u64>,
        observations: usize,
    ) -> Result<Self, PackingError> {
        let blocks = observations.div_ceil(64);
        if target.len() != blocks {
            return Err(PackingError::TargetLength {
                expected: blocks,
                actual: target.len(),
            });
        }
        let tail_bits = observations % 64;
        let tail_mask = if tail_bits == 0 {
            u64::MAX
        } else {
            (1 << tail_bits) - 1
        };
        mask_tail(&mut target, tail_mask);
        let count = inputs.len();
        let mut packed = Vec::with_capacity(count * blocks);
        for (column, mut input) in inputs.into_iter().enumerate() {
            if input.len() != blocks {
                return Err(PackingError::InputLength {
                    column,
                    expected: blocks,
                    actual: input.len(),
                });
            }
            mask_tail(&mut input, tail_mask);
            packed.extend(input);
        }
        Ok(Self {
            inputs: InputColumns {
                packed,
                count,
                blocks,
            },
            target,
            observations,
            tail_mask,
            signatures: Vec::new(),
            signed_nodes: 0,
        })
    }

    pub fn observations(&self) -> usize {
        self.observations
    }

    pub fn input_count(&self) -> usize {
        self.inputs.count
    }

    pub fn input(&self, index: usize) -> &[u64] {
        self.inputs.column(index)
    }

    pub fn target(&self) -> &[u64] {
        &self.target
    }

    pub(crate) fn tail_mask(&self) -> u64 {
        self.tail_mask
    }

    pub fn signature(&self, node: NodeId) -> &[u64] {
        let index = node.index();
        assert!(index < self.signed_nodes, "node has no signature");
        let blocks = self.inputs.blocks;
        &self.signatures[index * blocks..(index + 1) * blocks]
    }

    /// Evaluate the nodes added to the arena since the previous synchronization.
    /// Successive calls use the same arena and language.
    pub fn sync(&mut self, arena: &Arena, language: &Language) {
        self.try_sync(arena, language, Checkpoint::default())
            .expect("evaluating discoveries");
    }

    pub(crate) fn try_sync(
        &mut self,
        arena: &Arena,
        language: &Language,
        checkpoint: Checkpoint,
    ) -> Result<(), PauseReason> {
        assert!(self.signed_nodes <= arena.len(), "arena lost signed nodes");
        let blocks = self.inputs.blocks;
        let needed = arena.len().checked_mul(blocks).ok_or(PauseReason::Memory)?;
        self.signatures
            .try_reserve(needed.saturating_sub(self.signatures.len()))?;
        self.signatures.resize(needed, 0);
        let evaluation = (|| {
            for index in self.signed_nodes..arena.len() {
                checkpoint.every(index - self.signed_nodes)?;
                let (existing, pending) = self.signatures.split_at_mut(index * blocks);
                fill_signature(
                    arena.node(NodeId::from_index(index)),
                    language,
                    &self.inputs,
                    |operand| {
                        let start = operand.index() * blocks;
                        &existing[start..start + blocks]
                    },
                    &mut pending[..blocks],
                    checkpoint,
                )?;
                mask_tail(&mut pending[..blocks], self.tail_mask);
            }
            checkpoint.check()
        })();
        if evaluation.is_err() {
            self.signatures.truncate(self.signed_nodes * blocks);
        }
        evaluation?;
        self.signed_nodes = arena.len();
        Ok(())
    }
}
