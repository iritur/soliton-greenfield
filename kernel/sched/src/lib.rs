//! Scheduling: run queues and policies.
//!
//! Owns: per-CPU run queues with work stealing, the `Policy` trait, the EEVDF
//! default class, the refusing real-time class, background lending, and the
//! admission arithmetic.
//!
//! Must not: touch hardware, or hold a reference to a thread (it sees tasks
//! through `Policy` only). A profile selects the policy; two policies are never
//! linked at once.
//! Status: M1 1.4 in progress — the EEVDF core on a local injected clock
//! (`docs/plan/21-roadmap.md`); sol-core integration (the dispatcher that
//! feeds it) and the schbench tail gate on the reference VM land in later
//! waves.

#![no_std]

mod bore;
mod eevdf;
mod env;
mod policy;
mod queue;
mod rt;
mod steal;
mod task;

pub use bore::{BOOST_MAX, BOOST_STEP, SLEEP_GRACE};
pub use eevdf::{EevdfKey, deadline_increment, is_eligible, key, lag_units, weighted_avg};
pub use env::{FixedEnv, SchedEnv};
pub use policy::{EevdfPolicy, Policy};
pub use queue::{AdvanceOutcome, RunQueue};
pub use rt::{RtAdmission, RtRequest, inherit_deadline};
pub use steal::{StealOutcome, steal_between};
pub use task::{Class, RtGrant, SchedTask, TaskId};
