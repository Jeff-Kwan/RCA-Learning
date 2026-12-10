//! Admission by exact truth tables over a definition's formal arguments.
use std::sync::Arc;

use crate::execution::fill_chunk;
use crate::language::{Definition, Language, OperationId, Primitive};
use crate::program::Node;
use crate::resource::{Checkpoint, PauseReason};

pub(crate) struct Verification {
    definition: Definition,
    validated: usize,
    values: Vec<u64>,
    evaluated: usize,
    table: Vec<u64>,
    relevant: Vec<usize>,
    parameter: usize,
    comparison_block: usize,
    reduced: Vec<u64>,
    operation: usize,
    matched: usize,
    rewritten: Vec<Node>,
}

impl Verification {
    pub(crate) fn new(definition: Definition) -> Self {
        Self {
            definition,
            validated: 0,
            values: Vec::new(),
            evaluated: 0,
            table: Vec::new(),
            relevant: Vec::new(),
            parameter: 0,
            comparison_block: 0,
            reduced: Vec::new(),
            operation: 0,
            matched: 0,
            rewritten: Vec::new(),
        }
    }

    pub(crate) fn advance(
        &mut self,
        language: &mut Language,
        checkpoint: Checkpoint,
    ) -> Result<Option<OperationId>, PauseReason> {
        let nodes = self.definition.nodes();
        let arity = self.definition.arity();
        if nodes.is_empty() {
            return Ok(None);
        }
        while self.validated < nodes.len() {
            checkpoint.every(self.validated)?;
            let valid = match nodes[self.validated] {
                Node::Input(id) => (id as usize) < arity,
                Node::Constant(_) => true,
                Node::Primitive {
                    operation,
                    operands,
                } => language.primitive(operation).is_some_and(|primitive| {
                    primitive.arity() == operands.as_slice().len()
                        && operands
                            .as_slice()
                            .iter()
                            .all(|id| id.index() < self.validated)
                }),
            };
            if !valid {
                return Ok(None);
            }
            self.validated += 1;
        }

        // A table too large to index cannot fit in memory. Stream blocks until
        // the allocator or the deadline pauses us, without bounding the arity.
        let total = block_count(arity);
        self.values.try_reserve(nodes.len() - self.values.len())?;
        self.values.resize(nodes.len(), 0);
        while Some(self.table.len()) != total {
            checkpoint.check()?;
            let block = self.table.len();
            while self.evaluated < nodes.len() {
                let index = self.evaluated;
                checkpoint.every(index)?;
                let (prior, pending) = self.values.split_at_mut(index);
                if let Node::Input(p) = nodes[index] {
                    pending[0] = input_word(p as usize, block);
                } else {
                    fill_chunk(
                        nodes[index],
                        language,
                        |_| unreachable!("formal inputs handled above"),
                        |operand| &prior[operand.index()..][..1],
                        &mut pending[..1],
                    );
                }
                self.evaluated += 1;
            }
            self.table.try_reserve(1)?;
            self.table
                .push(self.values[nodes.len() - 1] & tail_mask(arity));
            self.evaluated = 0;
        }

        while self.parameter < arity {
            let p = self.parameter;
            while self.comparison_block < self.table.len() {
                let i = self.comparison_block;
                checkpoint.every(i)?;
                let varies = if p < 6 {
                    let mask = input_word(p, 0);
                    ((self.table[i] ^ (self.table[i] >> (1 << p))) & !mask) != 0
                } else {
                    let bit = 1 << (p - 6);
                    i & bit == 0 && self.table[i] != self.table[i | bit]
                };
                if varies {
                    self.relevant.try_reserve(1)?;
                    self.relevant.push(p);
                    break;
                }
                self.comparison_block += 1;
            }
            self.parameter += 1;
            self.comparison_block = 0;
        }
        let effective = self.relevant.len();
        if effective == 0 || (effective == 1 && self.table[0] & 1 == 0) {
            return Ok(None);
        }

        if effective != arity {
            let total = block_count(effective).expect("effective table fits original table");
            while self.reduced.len() < total {
                checkpoint.check()?;
                let block = self.reduced.len();
                let rows = if effective < 6 { 1 << effective } else { 64 };
                let mut word = 0;
                for bit in 0..rows {
                    let row = block * 64 + bit;
                    let source = self
                        .relevant
                        .iter()
                        .enumerate()
                        .fold(0, |mask, (i, p)| mask | (((row >> i) & 1) << p));
                    word |= ((self.table[source / 64] >> (source % 64)) & 1) << bit;
                }
                self.reduced.try_reserve(1)?;
                self.reduced.push(word);
            }
        }
        let table = if effective == arity {
            &self.table
        } else {
            &self.reduced
        };
        while self.operation < language.len() {
            checkpoint.every(self.operation)?;
            let operation = OperationId::from_index(self.operation);
            if let Some(primitive) = language.primitive(operation) {
                if effective <= 3 && primitive_table(primitive) == (effective, table[0]) {
                    return Ok(None);
                }
            } else if let Some((n, existing)) = language.formal_table(operation) {
                if n == effective {
                    while self.matched < table.len() {
                        checkpoint.every(self.matched)?;
                        if table[self.matched] != existing[self.matched] {
                            break;
                        }
                        self.matched += 1;
                    }
                    if self.matched == table.len() {
                        return Ok(None);
                    }
                }
            }
            self.operation += 1;
            self.matched = 0;
        }
        while self.rewritten.len() < nodes.len() {
            let index = self.rewritten.len();
            checkpoint.every(index)?;
            self.rewritten.try_reserve(1)?;
            self.rewritten.push(match nodes[index] {
                Node::Input(p) => match self.relevant.binary_search(&(p as usize)) {
                    Ok(number) => Node::Input(number as u32),
                    Err(_) => Node::Constant(false),
                },
                node => node,
            });
        }
        // Reserve the operation slot before moving either retained buffer out of verifier state.
        language.reserve_definition(checkpoint)?;
        let table = if effective == arity {
            &mut self.table
        } else {
            &mut self.reduced
        };
        let definition = Definition::new(std::mem::take(&mut self.rewritten), effective);
        Ok(Some(
            language.admit(definition, Arc::new(std::mem::take(table))),
        ))
    }
}

fn block_count(arity: usize) -> Option<usize> {
    u32::try_from(arity.saturating_sub(6))
        .ok()
        .and_then(|shift| 1_usize.checked_shl(shift))
}

fn tail_mask(arity: usize) -> u64 {
    if arity < 6 {
        (1_u64 << (1 << arity)) - 1
    } else {
        u64::MAX
    }
}

fn input_word(p: usize, block: usize) -> u64 {
    const MASKS: [u64; 6] = [
        0xaaaa_aaaa_aaaa_aaaa,
        0xcccc_cccc_cccc_cccc,
        0xf0f0_f0f0_f0f0_f0f0,
        0xff00_ff00_ff00_ff00,
        0xffff_0000_ffff_0000,
        0xffff_ffff_0000_0000,
    ];
    if p < 6 {
        MASKS[p]
    } else if u32::try_from(p - 6)
        .ok()
        .and_then(|shift| block.checked_shr(shift))
        .unwrap_or(0)
        & 1
        == 1
    {
        u64::MAX
    } else {
        0
    }
}

fn primitive_table(primitive: Primitive) -> (usize, u64) {
    let n = primitive.arity();
    let eval = |row: usize| {
        let a = row & 1;
        let b = (row >> 1) & 1;
        let c = (row >> 2) & 1;
        match primitive {
            Primitive::Not => a == 0,
            Primitive::Select => {
                if a == 1 {
                    b == 1
                } else {
                    c == 1
                }
            }
            Primitive::Lut2(table) => table & (1 << (2 * a + b)) != 0,
            Primitive::Lut3(table) => table & (1 << (4 * a + 2 * b + c)) != 0,
        }
    };
    let mut active = [0; 3];
    let mut size = 0;
    for p in 0..n {
        if (0..1 << n).any(|row| eval(row) != eval(row ^ (1 << p))) {
            active[size] = p;
            size += 1;
        }
    }
    let mut table = 0;
    for row in 0..1 << size {
        let original = active[..size]
            .iter()
            .enumerate()
            .fold(0, |mask, (i, p)| mask | (((row >> i) & 1) << p));
        table |= u64::from(eval(original)) << row;
    }
    (size, table)
}
