use crate::program::{Arena, Node, NodeId, Traversal};
use crate::resource::{Checkpoint, PauseReason};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Objective {
    pub error: usize,
    pub cost: usize,
}

pub fn discrepancy(prediction: &[u64], target: &[u64]) -> usize {
    assert_eq!(prediction.len(), target.len());
    prediction
        .iter()
        .zip(target)
        .map(|(prediction, target)| (prediction ^ target).count_ones() as usize)
        .sum()
}

pub fn cost(arena: &Arena, root: NodeId, traversal: &mut Traversal) -> usize {
    try_cost(arena, root, traversal, Checkpoint::default()).expect("measuring program cost")
}

pub(crate) fn try_cost(
    arena: &Arena,
    root: NodeId,
    traversal: &mut Traversal,
    checkpoint: Checkpoint,
) -> Result<usize, PauseReason> {
    let mut cost = 0;
    for (index, &id) in traversal
        .try_reachable(arena, root, checkpoint)?
        .iter()
        .enumerate()
    {
        checkpoint.every(index)?;
        cost += usize::from(matches!(arena.node(id), Node::Primitive { .. }));
    }
    Ok(cost)
}
