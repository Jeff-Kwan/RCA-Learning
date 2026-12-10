use crate::evidence::Evidence;
use crate::execution::Executor;
use crate::language::Language;
use crate::program::{Arena, NodeId};
use crate::resource::{Checkpoint, PauseReason};

pub struct Requirement {
    when_false: Vec<u64>,
    when_true: Vec<u64>,
}

impl Requirement {
    pub fn derive(
        executor: &mut Executor,
        arena: &Arena,
        language: &Language,
        evidence: &Evidence,
        root: NodeId,
        selected: NodeId,
    ) -> Self {
        Self::try_derive(
            executor,
            arena,
            language,
            evidence,
            root,
            selected,
            Checkpoint::default(),
        )
        .expect("deriving contextual requirement")
    }

    pub(crate) fn try_derive(
        executor: &mut Executor,
        arena: &Arena,
        language: &Language,
        evidence: &Evidence,
        root: NodeId,
        selected: NodeId,
        checkpoint: Checkpoint,
    ) -> Result<Self, PauseReason> {
        let mut evaluate = |value| {
            let source = executor.try_evaluate(
                arena,
                language,
                evidence,
                root,
                Some((selected, value)),
                checkpoint,
            )?;
            let mut output = Vec::new();
            output.try_reserve_exact(source.len())?;
            for chunk in source.chunks(64) {
                checkpoint.check()?;
                output.extend_from_slice(chunk);
            }
            Ok::<_, PauseReason>(output)
        };
        let when_false = evaluate(false)?;
        let when_true = evaluate(true)?;
        Ok(Self {
            when_false,
            when_true,
        })
    }

    pub fn prediction<'a>(&'a self, replacement: &'a [u64]) -> impl Iterator<Item = u64> + 'a {
        assert_eq!(replacement.len(), self.when_false.len());
        replacement
            .iter()
            .zip(self.when_false.iter().zip(&self.when_true))
            .map(|(&g, (&f0, &f1))| (g & f1) | (!g & f0))
    }

    pub fn error(&self, replacement: &[u64], target: &[u64]) -> usize {
        self.try_error(replacement, target, Checkpoint::default())
            .expect("scoring contextual replacement")
    }

    pub(crate) fn try_error(
        &self,
        replacement: &[u64],
        target: &[u64],
        checkpoint: Checkpoint,
    ) -> Result<usize, PauseReason> {
        assert_eq!(target.len(), self.when_false.len());
        let mut error = 0;
        for (index, (prediction, target)) in self.prediction(replacement).zip(target).enumerate() {
            checkpoint.every(index)?;
            error += (prediction ^ target).count_ones() as usize;
        }
        Ok(error)
    }
}
