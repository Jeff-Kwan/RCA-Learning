use std::collections::TryReserveError;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PauseReason {
    Deadline,
    Memory,
}

impl From<TryReserveError> for PauseReason {
    fn from(_: TryReserveError) -> Self {
        Self::Memory
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Checkpoint(Option<Instant>);

impl Checkpoint {
    pub(crate) fn until(deadline: Instant) -> Self {
        Self(Some(deadline))
    }

    pub(crate) fn check(self) -> Result<(), PauseReason> {
        if self.0.is_some_and(|deadline| Instant::now() >= deadline) {
            Err(PauseReason::Deadline)
        } else {
            Ok(())
        }
    }

    pub(crate) fn every(self, index: usize) -> Result<(), PauseReason> {
        if index.is_multiple_of(64) {
            self.check()?;
        }
        Ok(())
    }
}
