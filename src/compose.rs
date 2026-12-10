use std::collections::VecDeque;

use crate::{
    evidence::Evidence,
    language::{Language, OperationId},
    program::{Arena, NodeId},
    resource::{Checkpoint, PauseReason},
};

#[derive(Default)]
pub struct Composition {
    cursors: VecDeque<Cursor>,
    buckets: Vec<Vec<NodeId>>,
    indexed: usize,
    operands: Vec<NodeId>,
}

impl Composition {
    pub fn step(
        &mut self,
        arena: &mut Arena,
        language: &Language,
        evidence: &mut Evidence,
    ) -> bool {
        self.try_step(arena, language, evidence, Checkpoint::default())
            .expect("constructing discoveries")
            .is_some()
    }

    pub(crate) fn try_step(
        &mut self,
        arena: &mut Arena,
        language: &Language,
        evidence: &mut Evidence,
        checkpoint: Checkpoint,
    ) -> Result<Option<Construction>, PauseReason> {
        while self.indexed < arena.len() {
            checkpoint.every(self.indexed)?;
            let id = NodeId::from_index(self.indexed);
            let depth = arena.depth(id);
            if depth >= self.buckets.len() {
                self.buckets.try_reserve(depth + 1 - self.buckets.len())?;
                self.buckets.resize_with(depth + 1, Vec::new);
            }
            self.buckets[depth].try_reserve(1)?;
            self.buckets[depth].push(id);
            self.indexed += 1;
        }
        for index in self.cursors.len()..language.len() {
            checkpoint.every(index)?;
            self.cursors.try_reserve(1)?;
            self.cursors.push_back(Cursor {
                operation: OperationId::from_index(index),
                tiers: Vec::new(),
            });
        }
        for _ in 0..self.cursors.len() {
            checkpoint.check()?;
            let cursor = self.cursors.front_mut().unwrap();
            let operation = cursor.operation;
            if let Some((depth, pattern)) =
                cursor.pending(&self.buckets, language.arity(operation), checkpoint)?
            {
                let joins_composites = pattern
                    .depths
                    .iter()
                    .filter(|&&depth| depth > 0)
                    .take(2)
                    .count()
                    == 2;
                self.operands.clear();
                self.operands.try_reserve(pattern.depths.len())?;
                self.operands.extend(
                    pattern
                        .depths
                        .iter()
                        .zip(&pattern.position)
                        .map(|(&depth, &index)| self.buckets[depth][index]),
                );
                let start = arena.len();
                if let Err(reason) = language
                    .try_apply(arena, operation, &self.operands, checkpoint)
                    .and_then(|_| evidence.try_sync(arena, language, checkpoint))
                {
                    arena.truncate(start);
                    return Err(reason);
                }
                cursor.tiers[depth].commit();
                self.cursors.rotate_left(1);
                return Ok(Some(Construction {
                    operation,
                    new_nodes: arena.len() - start,
                    frontier: depth,
                    joins_composites,
                }));
            }
            self.cursors.rotate_left(1);
        }
        Ok(None)
    }
}

pub(crate) struct Construction {
    pub(crate) operation: OperationId,
    pub(crate) new_nodes: usize,
    pub(crate) frontier: usize,
    pub(crate) joins_composites: bool,
}

struct Cursor {
    operation: OperationId,
    tiers: Vec<Tier>,
}

impl Cursor {
    fn pending(
        &mut self,
        buckets: &[Vec<NodeId>],
        arity: usize,
        checkpoint: Checkpoint,
    ) -> Result<Option<(usize, &Pattern)>, PauseReason> {
        let tiers = if arity == 0 { 1 } else { buckets.len() };
        for depth in 0..tiers {
            checkpoint.every(depth)?;
            if depth == self.tiers.len() {
                self.tiers.try_reserve(1)?;
                self.tiers.push(Tier {
                    generator: Some(zeroes(arity)?),
                    patterns: Vec::new(),
                    next: 0,
                    prepared: false,
                });
            }
            if self.tiers[depth].prepare(depth, buckets, checkpoint)? {
                let tier = &self.tiers[depth];
                return Ok(Some((depth, &tier.patterns[tier.next])));
            }
        }
        Ok(None)
    }
}

struct Tier {
    generator: Option<Vec<usize>>,
    patterns: Vec<Pattern>,
    next: usize,
    prepared: bool,
}

impl Tier {
    fn prepare(
        &mut self,
        depth: usize,
        buckets: &[Vec<NodeId>],
        checkpoint: Checkpoint,
    ) -> Result<bool, PauseReason> {
        if self.prepared {
            return Ok(true);
        }
        // Give each new depth pattern its first turn before returning to earlier patterns.
        while let Some(digits) = &mut self.generator {
            checkpoint.check()?;
            if !digits.contains(&depth) {
                if let Some(last) = digits.last_mut() {
                    *last = depth;
                }
            }
            let arity = digits.len();
            let mut depths = zeroes(arity)?;
            depths.copy_from_slice(digits);
            let mut pattern = Pattern {
                depths,
                old: zeroes(arity)?,
                end: zeroes(arity)?,
                position: zeroes(arity)?,
                axis: arity,
                nullary_pending: arity == 0,
            };
            self.patterns.try_reserve(1)?;
            let available = pattern.prepare(buckets);
            self.patterns.push(pattern);
            if !increment(digits, depth) {
                self.generator = None;
            }
            if available {
                self.next = self.patterns.len() - 1;
                self.prepared = true;
                return Ok(true);
            }
        }
        for i in 0..self.patterns.len() {
            checkpoint.every(i)?;
            if self.patterns[self.next].prepare(buckets) {
                self.prepared = true;
                return Ok(true);
            }
            self.next = (self.next + 1) % self.patterns.len();
        }
        Ok(false)
    }

    fn commit(&mut self) {
        self.prepared = false;
        self.patterns[self.next].advance();
        self.next = (self.next + 1) % self.patterns.len();
    }
}

struct Pattern {
    depths: Vec<usize>,
    old: Vec<usize>,
    end: Vec<usize>,
    position: Vec<usize>,
    axis: usize,
    nullary_pending: bool,
}

impl Pattern {
    fn prepare(&mut self, buckets: &[Vec<NodeId>]) -> bool {
        if self.depths.is_empty() {
            return self.nullary_pending;
        }
        if self.axis < self.depths.len() {
            return true;
        }
        if !self
            .depths
            .iter()
            .zip(&self.old)
            .any(|(&d, &n)| buckets[d].len() > n)
        {
            return false;
        }
        for (size, &depth) in self.end.iter_mut().zip(&self.depths) {
            *size = buckets[depth].len();
        }
        self.axis = 0;
        self.start_rectangle()
    }

    // Partition the growth since the previous snapshot by the last newly added operand.
    fn start_rectangle(&mut self) -> bool {
        while self.axis < self.depths.len() {
            if self.old[self.axis] < self.end[self.axis]
                && self.end[..self.axis].iter().all(|&n| n != 0)
                && self.old[self.axis + 1..].iter().all(|&n| n != 0)
            {
                self.position.fill(0);
                self.position[self.axis] = self.old[self.axis];
                return true;
            }
            self.axis += 1;
        }
        self.old.copy_from_slice(&self.end);
        false
    }

    fn advance(&mut self) {
        self.nullary_pending = false;
        for i in (0..self.position.len()).rev() {
            let limit = if i <= self.axis {
                self.end[i]
            } else {
                self.old[i]
            };
            self.position[i] += 1;
            if self.position[i] < limit {
                return;
            }
            self.position[i] = if i == self.axis { self.old[i] } else { 0 };
        }
        self.axis += 1;
        self.start_rectangle();
    }
}

fn zeroes(len: usize) -> Result<Vec<usize>, PauseReason> {
    let mut digits = Vec::new();
    digits.try_reserve_exact(len)?;
    digits.resize(len, 0);
    Ok(digits)
}

fn increment(digits: &mut [usize], max: usize) -> bool {
    for digit in digits.iter_mut().rev() {
        if *digit < max {
            *digit += 1;
            return true;
        }
        *digit = 0;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns_interleave_and_bucket_growth_only_visits_new_tuples() {
        let mut buckets = vec![
            vec![NodeId::from_index(0), NodeId::from_index(1)],
            vec![NodeId::from_index(2)],
        ];
        let mut cursor = Cursor {
            operation: Language::XOR,
            tiers: Vec::new(),
        };
        let mut seen = std::collections::HashSet::new();
        let mut tier_one = Vec::new();
        while let Some((tier, pattern)) =
            cursor.pending(&buckets, 2, Checkpoint::default()).unwrap()
        {
            if tier == 1 {
                tier_one.push(pattern.depths.clone());
            }
            let tuple: Vec<_> = pattern
                .depths
                .iter()
                .zip(&pattern.position)
                .map(|(&depth, &index)| buckets[depth][index])
                .collect();
            assert!(seen.insert(tuple));
            cursor.tiers[tier].commit();
        }
        assert_eq!(&tier_one[..3], &[vec![0, 1], vec![1, 0], vec![1, 1]]);
        assert_eq!(seen.len(), 9);

        buckets[1].push(NodeId::from_index(3));
        while let Some((tier, pattern)) =
            cursor.pending(&buckets, 2, Checkpoint::default()).unwrap()
        {
            let tuple: Vec<_> = pattern
                .depths
                .iter()
                .zip(&pattern.position)
                .map(|(&depth, &index)| buckets[depth][index])
                .collect();
            assert!(tuple.contains(&NodeId::from_index(3)));
            assert!(seen.insert(tuple));
            cursor.tiers[tier].commit();
        }
        assert_eq!(seen.len(), 16);
    }
}
