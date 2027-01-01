//! Anti-gaming and reward-hacking audit rules for agent trajectories.

#![deny(missing_docs)]

pub(crate) mod extract;
pub mod test_tampering;

pub use test_tampering::TestTamperingRule;
