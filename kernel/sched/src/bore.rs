// SPDX-License-Identifier: Apache-2.0 OR MIT
//! BORE-style burst refinement over EEVDF (M1.4 policy slice).
//!
//! BORE (Burst-Oriented Response Enhancer) rides EEVDF upstream: it tracks
//! each task's burst shape — consecutive short sleeps between short runs —
//! and positions the task's wake vruntime closer to the queue's minimum,
//! so interactive-shaped tasks are served sooner at a negligible fairness
//! cost. Soliton adopts the same two bounded ideas, expressed in logical
//! ticks (invariant I6: no ambient clocks):
//!
//! - a **ramp**: each short-sleep wake raises the task's boost one step,
//!   up to [`BOOST_MAX`]; one long sleep resets it to zero (the burst is
//!   gone, and a task cannot bank boost by sleeping long);
//! - a **position clamp**: the wake vruntime never moves below the queue's
//!   minimum, so boosted tasks cannot starve their peers.
//!
//! Status: M1.4 policy slice — host-tested; the driver's picks consume it
//! through [`crate::queue::RunQueue::insert_wake`].

/// The ramp ceiling. Sixteen qualifying wakes fill it; the wake-position
/// pull scales by `boost / BOOST_MAX`.
pub const BOOST_MAX: u32 = 16;

/// The per-qualifying-wake ramp step.
pub const BOOST_STEP: u32 = 1;

/// A sleep at most this many logical ticks long counts as bursty. Longer
/// sleeps reset the ramp: the task's burst shape is gone.
pub const SLEEP_GRACE: u64 = 2;

// The bounds, pinned at compile time: the ramp has headroom over its step
// and stays cheap to clamp. (BOOST_STEP == 1 makes the modulo pin trivial,
// so it is only asserted when the step is larger.)
const _: () = {
    assert!(BOOST_MAX > BOOST_STEP, "the ramp must have headroom");
    assert!(BOOST_MAX <= 1024, "the ramp must stay cheap to clamp");
};
