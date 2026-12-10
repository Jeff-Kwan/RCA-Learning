use std::collections::HashMap;

use crate::language::OperationId;
use crate::resource::{Checkpoint, PauseReason};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NodeId(u32);

impl NodeId {
    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) fn from_index(index: usize) -> Self {
        Self(u32::try_from(index).expect("node ID space exhausted"))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Operands {
    nodes: [NodeId; 3],
    len: u8,
}

impl Operands {
    fn new(operands: &[NodeId]) -> Self {
        let mut nodes = [NodeId(0); 3];
        nodes[..operands.len()].copy_from_slice(operands);
        Self {
            nodes,
            len: operands.len() as u8,
        }
    }

    pub fn as_slice(&self) -> &[NodeId] {
        &self.nodes[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Node {
    Input(u32),
    Constant(bool),
    Primitive {
        operation: OperationId,
        operands: Operands,
    },
}

/// Nodes are immutable and refer only to earlier entries in the arena.
#[derive(Default)]
pub struct Arena {
    nodes: Vec<Node>,
    depths: Vec<u32>,
    interned: HashMap<Node, NodeId>,
}

impl Arena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, id: NodeId) -> Node {
        self.nodes[id.index()]
    }

    pub fn depth(&self, id: NodeId) -> usize {
        self.depths[id.index()] as usize
    }

    pub fn ids(&self) -> impl ExactSizeIterator<Item = NodeId> {
        (0..self.len()).map(NodeId::from_index)
    }

    pub(crate) fn into_nodes(self) -> Vec<Node> {
        self.nodes
    }

    pub fn input(&mut self, index: u32) -> NodeId {
        self.try_intern(Node::Input(index))
            .expect("interning input")
    }

    pub fn constant(&mut self, value: bool) -> NodeId {
        self.try_intern(Node::Constant(value))
            .expect("interning constant")
    }

    pub(crate) fn try_primitive(
        &mut self,
        operation: OperationId,
        operands: &[NodeId],
    ) -> Result<NodeId, PauseReason> {
        assert!(operands.iter().all(|id| id.index() < self.len()));
        self.try_intern(Node::Primitive {
            operation,
            operands: Operands::new(operands),
        })
    }

    pub(crate) fn try_intern(&mut self, node: Node) -> Result<NodeId, PauseReason> {
        if let Some(&id) = self.interned.get(&node) {
            return Ok(id);
        }
        let depth = match node {
            Node::Primitive { operands, .. } => {
                1 + operands
                    .as_slice()
                    .iter()
                    .map(|id| self.depths[id.index()])
                    .max()
                    .unwrap_or(0)
            }
            _ => 0,
        };
        self.nodes.try_reserve(1)?;
        self.depths.try_reserve(1)?;
        self.interned.try_reserve(1)?;
        let id = NodeId::from_index(self.nodes.len());
        self.nodes.push(node);
        self.depths.push(depth);
        self.interned.insert(node, id);
        Ok(id)
    }

    /// Replace every occurrence of `selected` in the original reachable DAG.
    pub fn substitute(&mut self, root: NodeId, selected: NodeId, replacement: NodeId) -> NodeId {
        Substitution::default()
            .apply(self, root, selected, replacement, Checkpoint::default())
            .expect("substituting node")
    }

    /// Discard a trial's appended nodes without disturbing any earlier IDs.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.depths.truncate(len);
        for node in self.nodes.drain(len..) {
            self.interned.remove(&node);
        }
    }
}

/// Reusable scratch for a traversal in operand-before-user order.
#[derive(Default)]
pub struct Traversal {
    seen: Vec<bool>,
    stack: Vec<(NodeId, bool)>,
    ordered: Vec<NodeId>,
}

impl Traversal {
    pub fn reachable(&mut self, arena: &Arena, root: NodeId) -> &[NodeId] {
        self.try_reachable(arena, root, Checkpoint::default())
            .expect("traversing program")
    }

    pub(crate) fn try_reachable(
        &mut self,
        arena: &Arena,
        root: NodeId,
        checkpoint: Checkpoint,
    ) -> Result<&[NodeId], PauseReason> {
        for node in self.ordered.drain(..) {
            self.seen[node.index()] = false;
        }
        self.seen
            .try_reserve(arena.len().saturating_sub(self.seen.len()))?;
        self.seen.resize(arena.len(), false);
        self.stack.try_reserve(1)?;
        self.stack.push((root, false));
        let walked = self.walk(arena, checkpoint);
        if walked.is_err() {
            for (id, expanded) in self.stack.drain(..) {
                if expanded {
                    self.seen[id.index()] = false;
                }
            }
        }
        walked?;
        Ok(&self.ordered)
    }

    fn walk(&mut self, arena: &Arena, checkpoint: Checkpoint) -> Result<(), PauseReason> {
        let mut iterations = 0;
        while let Some(&(id, expanded)) = self.stack.last() {
            checkpoint.every(iterations)?;
            iterations += 1;
            if expanded {
                self.ordered.try_reserve(1)?;
                self.stack.pop();
                self.ordered.push(id);
            } else if self.seen[id.index()] {
                self.stack.pop();
            } else {
                let node = arena.node(id);
                self.stack.try_reserve(3)?;
                *self.stack.last_mut().unwrap() = (id, true);
                self.seen[id.index()] = true;
                if let Node::Primitive { operands, .. } = node {
                    self.stack.extend(
                        operands
                            .as_slice()
                            .iter()
                            .rev()
                            .map(|&child| (child, false)),
                    );
                }
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Substitution {
    traversal: Traversal,
    changed: HashMap<NodeId, NodeId>,
}

impl Substitution {
    pub(crate) fn apply(
        &mut self,
        arena: &mut Arena,
        root: NodeId,
        selected: NodeId,
        replacement: NodeId,
        checkpoint: Checkpoint,
    ) -> Result<NodeId, PauseReason> {
        assert!(replacement.index() < arena.len());
        if selected == replacement {
            return Ok(root);
        }
        if root == selected {
            return Ok(replacement);
        }

        self.changed.clear();
        self.changed.try_reserve(1)?;
        self.changed.insert(selected, replacement);
        for (index, &id) in self
            .traversal
            .try_reachable(arena, root, checkpoint)?
            .iter()
            .enumerate()
        {
            checkpoint.every(index)?;
            if id == selected {
                continue;
            }
            if let Node::Primitive {
                operation,
                mut operands,
            } = arena.node(id)
            {
                let mut affected = false;
                for operand in &mut operands.nodes[..usize::from(operands.len)] {
                    if let Some(&new) = self.changed.get(operand) {
                        *operand = new;
                        affected = true;
                    }
                }
                if affected {
                    self.changed.try_reserve(1)?;
                    let rewritten = arena.try_primitive(operation, operands.as_slice())?;
                    self.changed.insert(id, rewritten);
                }
            }
        }
        Ok(self.changed.get(&root).copied().unwrap_or(root))
    }
}
