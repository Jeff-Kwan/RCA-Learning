//! Primitive operations and reusable definitions for constructing executable nodes.

use std::collections::HashMap;
use std::sync::Arc;

use crate::program::{Arena, Node, NodeId};
use crate::resource::{Checkpoint, PauseReason};
use crate::semantic::Verification;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct OperationId(u32);

impl OperationId {
    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) fn from_index(index: usize) -> Self {
        Self(u32::try_from(index).expect("operation ID overflow"))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Primitive {
    Not,
    /// The operands are the condition, true branch, and false branch.
    Select,
    /// The output for `(a, b)` is bit `2*a + b`.
    Lut2(u8),
    /// The output for `(a, b, c)` is bit `4*a + 2*b + c`.
    Lut3(u8),
}

impl Primitive {
    pub const fn arity(self) -> usize {
        match self {
            Self::Not => 1,
            Self::Lut2(_) => 2,
            Self::Select | Self::Lut3(_) => 3,
        }
    }
}

/// A structurally interned body in topological order, ending at its output.
/// Operand IDs are local to the body, and input numbers name formal parameters.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Definition {
    nodes: Arc<Vec<Node>>,
    arity: usize,
}

impl Definition {
    pub(crate) fn new(nodes: Vec<Node>, arity: usize) -> Self {
        Self {
            nodes: Arc::new(nodes),
            arity,
        }
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn arity(&self) -> usize {
        self.arity
    }
}

#[derive(Clone, Debug)]
enum Operation {
    Primitive(Primitive),
    Acquired(Definition, Arc<Vec<u64>>),
}

// These are the two-input truth tables that depend on both operands.
const BINARY_TABLES: [u8; 10] = [0x1, 0x2, 0x4, 0x6, 0x7, 0x8, 0x9, 0xb, 0xd, 0xe];

const fn binary_id(table: u8) -> OperationId {
    let mut i = 0;
    while i < BINARY_TABLES.len() {
        if BINARY_TABLES[i] == table {
            return OperationId(2 + i as u32);
        }
        i += 1;
    }
    panic!("truth table is not in the initial language");
}

#[derive(Clone, Debug)]
pub struct Language {
    operations: Vec<Operation>,
    ternary_ids: HashMap<u8, OperationId>,
}

impl Default for Language {
    fn default() -> Self {
        Self::new()
    }
}

impl Language {
    pub const NOT: OperationId = OperationId(0);
    pub const SELECT: OperationId = OperationId(1);
    pub const AND: OperationId = binary_id(0x8);
    pub const OR: OperationId = binary_id(0xe);
    pub const XOR: OperationId = binary_id(0x6);

    pub fn new() -> Self {
        let mut operations = vec![
            Operation::Primitive(Primitive::Not),
            Operation::Primitive(Primitive::Select),
        ];
        operations.extend(
            BINARY_TABLES
                .into_iter()
                .map(|table| Operation::Primitive(Primitive::Lut2(table))),
        );
        Self {
            operations,
            ternary_ids: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.operations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.operations.is_empty()
    }

    pub fn operation_ids(&self) -> impl ExactSizeIterator<Item = OperationId> {
        (0..self.operations.len()).map(OperationId::from_index)
    }

    pub fn arity(&self, operation: OperationId) -> usize {
        match &self.operations[operation.index()] {
            Operation::Primitive(primitive) => primitive.arity(),
            Operation::Acquired(definition, _) => definition.arity(),
        }
    }

    pub fn primitive(&self, operation: OperationId) -> Option<Primitive> {
        match self.operations.get(operation.index())? {
            Operation::Primitive(primitive) => Some(*primitive),
            Operation::Acquired(..) => None,
        }
    }

    pub fn definition(&self, operation: OperationId) -> Option<&Definition> {
        match self.operations.get(operation.index())? {
            Operation::Acquired(definition, _) => Some(definition),
            Operation::Primitive(_) => None,
        }
    }

    pub fn register_lut3(&mut self, table: u8) -> OperationId {
        if let Some(&operation) = self.ternary_ids.get(&table) {
            return operation;
        }
        let operation = OperationId::from_index(self.operations.len());
        self.operations
            .push(Operation::Primitive(Primitive::Lut3(table)));
        self.ternary_ids.insert(table, operation);
        operation
    }

    /// Registers a mathematically novel definition over its formal Boolean arguments.
    pub fn register_definition(&mut self, definition: Definition) -> Option<OperationId> {
        Verification::new(definition)
            .advance(self, Checkpoint::default())
            .expect("verifying definition")
    }

    pub(crate) fn formal_table(&self, operation: OperationId) -> Option<(usize, &[u64])> {
        match &self.operations[operation.index()] {
            Operation::Acquired(definition, table) => Some((definition.arity(), table)),
            Operation::Primitive(_) => None,
        }
    }

    pub(crate) fn reserve_definition(&mut self, checkpoint: Checkpoint) -> Result<(), PauseReason> {
        self.operations.try_reserve(1)?;
        checkpoint.check()
    }

    pub(crate) fn admit(&mut self, definition: Definition, table: Arc<Vec<u64>>) -> OperationId {
        let operation = OperationId::from_index(self.operations.len());
        self.operations.push(Operation::Acquired(definition, table));
        operation
    }

    /// Applies an operation to nodes in the arena. Acquired bodies are expanded
    /// into primitive nodes and share any matching structures already interned.
    ///
    /// Panics when the operation or operands are invalid or the arity is wrong.
    pub fn apply(&self, arena: &mut Arena, operation: OperationId, operands: &[NodeId]) -> NodeId {
        self.try_apply(arena, operation, operands, Checkpoint::default())
            .expect("applying operation")
    }

    pub(crate) fn try_apply(
        &self,
        arena: &mut Arena,
        operation: OperationId,
        operands: &[NodeId],
        checkpoint: Checkpoint,
    ) -> Result<NodeId, PauseReason> {
        assert_eq!(
            operands.len(),
            self.arity(operation),
            "incorrect operation arity"
        );
        for (index, operand) in operands.iter().enumerate() {
            checkpoint.every(index)?;
            assert!(operand.index() < arena.len());
        }
        match &self.operations[operation.index()] {
            Operation::Primitive(_) => arena.try_primitive(operation, operands),
            Operation::Acquired(definition, _) => {
                let mut instantiated = Vec::<NodeId>::new();
                instantiated.try_reserve_exact(definition.nodes().len())?;
                for (index, &node) in definition.nodes().iter().enumerate() {
                    checkpoint.every(index)?;
                    let id = match node {
                        Node::Input(parameter) => operands[parameter as usize],
                        Node::Constant(_) => arena.try_intern(node)?,
                        Node::Primitive {
                            operation,
                            operands,
                        } => {
                            let mut arguments = [NodeId::from_index(0); 3];
                            let operands = operands.as_slice();
                            for (argument, operand) in arguments.iter_mut().zip(operands) {
                                *argument = instantiated[operand.index()];
                            }
                            arena.try_primitive(operation, &arguments[..operands.len()])?
                        }
                    };
                    instantiated.push(id);
                }
                Ok(*instantiated.last().expect("definition has an output node"))
            }
        }
    }
}
