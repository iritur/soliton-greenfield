// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The schedulable entity: classes, weights and per-thread slice requests
//! (ADR-007).
//!
//! sol-sched never sees a thread: sol-core hands it [`SchedTask`] values —
//! plain data with an id, a class, a weight, a slice request, and (real-time
//! only) an admitted absolute deadline. Real-time tasks additionally carry an
//! [`RtGrant`], which only [`crate::rt::RtAdmission::admit`] can mint — the
//! type state makes "running real-time without admission" unrepresentable.

/// Kernel-side identity of a schedulable thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u64);

/// The four classes of architecture §3.5 (ADR-007).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Earliest-deadline-first over admitted reservations. A request the
    /// arithmetic cannot meet is refused at admission, never granted late.
    RealTime,
    /// EEVDF with weights and per-thread slice requests; everything
    /// interactive.
    Default,
    /// EEVDF at a fixed low weight — indexing, package verification, caches.
    Background,
    /// Runs when nothing else is eligible — reclamation, compaction.
    Idle,
}

/// Weight constants for the classes that do not choose their own.
pub mod weight {
    /// Minimum admissible EEVDF weight.
    pub const MIN: u32 = 1;
    /// Maximum admissible EEVDF weight (`2^20 - 1`).
    pub const MAX: u32 = 1_048_575;
    /// Weight of the reference task (nice 0 in Linux's scale).
    pub const BASE: u32 = 1024;
    /// Idle class weight.
    pub const IDLE: u32 = 3;
    /// Background class weight (nice 19 in Linux's scale — the measured low
    /// end of the scale ADR-007 adopts).
    pub const BACKGROUND: u32 = 15;
}

/// A schedulable task, as sol-core presents it to the scheduler.
///
/// Non-`Copy`/non-`Clone` so a task (and any real-time admission grant it
/// carries) has a single live owner and cannot be duplicated across CPUs.
#[derive(Debug, PartialEq, Eq)]
pub struct SchedTask {
    /// Identity (ties break by id).
    id: TaskId,
    /// Scheduling class.
    class: Class,
    /// EEVDF weight; heavier tasks accrue virtual time slower.
    weight: u32,
    /// Requested slice in ticks — mandatory for latency-sensitive work
    /// (architecture §3.5, edos E8 evidence). Zero requests are clamped to a
    /// one-tick minimum.
    slice: u64,
    /// Absolute deadline (real-time only; set from an [`RtGrant`]).
    deadline: Option<u64>,
    /// Accumulated virtual runtime — the EEVDF state sol-core re-presents on
    /// every enqueue.
    vruntime: i64,
    /// Real-time admission proof; `Some` only for admitted RT tasks.
    grant: Option<RtGrant>,
    /// BORE burst ramp (0..=`bore::BOOST_MAX`): consecutive short sleeps
    /// raise it, one long sleep resets it. Positions the wake vruntime
    /// toward the queue's minimum so bursty (interactive-shaped) tasks are
    /// served sooner; never below the minimum, so it cannot starve peers.
    boost: u32,
    /// The logical tick the task blocked at — stamped by the driver at
    /// dequeue; the wake reads it to classify the sleep length.
    blocked_at: u64,
}

/// Linear real-time admission proof; minted only by `RtAdmission::admit`.
/// No `Copy`/`Clone`: one admitted reservation backs at most one task at a time
/// and is returned to `RtAdmission::release` via [`SchedTask::into_rt_grant`]
/// once the task exits.
#[derive(Debug, PartialEq, Eq)]
pub struct RtGrant {
    /// Admission state; opaque to everyone but `rt.rs`.
    pub(crate) token: u64,
}

impl SchedTask {
    /// Default-class task with the base weight and a slice request.
    #[must_use]
    pub const fn default_class(id: TaskId, slice: u64) -> Self {
        Self {
            id,
            class: Class::Default,
            weight: weight::BASE,
            slice: if slice == 0 { 1 } else { slice },
            deadline: None,
            vruntime: 0,
            grant: None,
            boost: 0,
            blocked_at: 0,
        }
    }

    /// Background-class task: EEVDF at the fixed low weight, lending capacity
    /// freely (ADR-007).
    #[must_use]
    pub const fn background(id: TaskId, slice: u64) -> Self {
        Self {
            id,
            class: Class::Background,
            weight: weight::BACKGROUND,
            slice: if slice == 0 { 1 } else { slice },
            deadline: None,
            vruntime: 0,
            grant: None,
            boost: 0,
            blocked_at: 0,
        }
    }

    /// Idle-class task: picked only when nothing else is eligible.
    #[must_use]
    pub const fn idle(id: TaskId, slice: u64) -> Self {
        Self {
            id,
            class: Class::Idle,
            weight: weight::IDLE,
            slice: if slice == 0 { 1 } else { slice },
            deadline: None,
            vruntime: 0,
            grant: None,
            boost: 0,
            blocked_at: 0,
        }
    }

    /// Real-time task from an admission grant, with its absolute deadline.
    #[must_use]
    pub const fn real_time(id: TaskId, grant: RtGrant, deadline: u64) -> Self {
        Self {
            id,
            class: Class::RealTime,
            weight: weight::BASE,
            slice: 1, // RT runs to its deadline; EDF orders it, not the slice
            deadline: Some(deadline),
            vruntime: 0,
            grant: Some(grant),
            boost: 0,
            blocked_at: 0,
        }
    }

    /// Override the weight (1..=1_048_575, clamped). Latency-sensitive work
    /// raises it; the request itself stays explicit at the call site.
    #[must_use]
    pub const fn with_weight(self, weight: u32) -> Self {
        let clamped = if weight < weight::MIN {
            weight::MIN
        } else if weight > weight::MAX {
            weight::MAX
        } else {
            weight
        };
        Self {
            weight: clamped,
            ..self
        }
    }

    /// Advance the accumulated virtual runtime (weight-normalized) by
    /// `units`; saturating on overflow — determinism beats a wraparound.
    #[must_use]
    pub const fn advance_vruntime(self, units: u64) -> Self {
        let sum = self.vruntime as i128 + units as i128;
        let clamped = if sum > i64::MAX as i128 {
            i64::MAX
        } else if sum < i64::MIN as i128 {
            i64::MIN
        } else {
            sum as i64
        };
        Self {
            vruntime: clamped,
            ..self
        }
    }

    /// Set the accumulated virtual runtime (used by the run queue's insert
    /// credit clamp; the caller derives it from queue-wide state).
    #[must_use]
    pub const fn with_vruntime(self, vruntime: i64) -> Self {
        Self { vruntime, ..self }
    }

    /// Stamps the logical tick this task blocked at (the driver's clock;
    /// the wake classifies the sleep length against it).
    #[must_use]
    pub const fn mark_blocked_at(self, now: u64) -> Self {
        Self {
            blocked_at: now,
            ..self
        }
    }

    /// The tick the task blocked at.
    #[must_use]
    pub const fn blocked_at(&self) -> u64 {
        self.blocked_at
    }

    /// The BORE burst ramp value.
    #[must_use]
    pub const fn boost(&self) -> u32 {
        self.boost
    }

    /// Re-arms the burst ramp for a wake: a short sleep (within
    /// [`crate::bore::SLEEP_GRACE`]) ramps the boost up one step; a long
    /// sleep resets it (the burst is gone).
    #[must_use]
    pub const fn ramp_boost_for_wake(self, slept: u64) -> Self {
        let sum = self.boost + crate::bore::BOOST_STEP;
        let boost = if slept <= crate::bore::SLEEP_GRACE {
            if sum > crate::bore::BOOST_MAX {
                crate::bore::BOOST_MAX
            } else {
                sum
            }
        } else {
            0
        };
        Self { boost, ..self }
    }

    /// Positions the wake vruntime BORE-style: compresses the gap to the
    /// queue minimum by the boost fraction, plus one slice of credit below
    /// it at full boost — a fully boosted bursty task runs one slice before
    /// its peers catch up, and the `min − credit` floor keeps the boost
    /// from starving anyone.
    #[must_use]
    pub const fn position_wake(self, min: i64, credit: i64) -> Self {
        let v = self.vruntime;
        let floor = min - credit;
        if self.boost == 0 || v <= floor {
            return self;
        }
        let gap = v - floor;
        let pulled = ((gap as i128 * self.boost as i128) / crate::bore::BOOST_MAX as i128) as i64;
        let placed = v - pulled;
        if placed < floor {
            Self {
                vruntime: floor,
                ..self
            }
        } else {
            Self {
                vruntime: placed,
                ..self
            }
        }
    }

    /// The task's id.
    #[must_use]
    pub const fn id(&self) -> TaskId {
        self.id
    }

    /// The task's class.
    #[must_use]
    pub const fn class(&self) -> Class {
        self.class
    }

    /// The task's weight.
    #[must_use]
    pub const fn weight(&self) -> u32 {
        self.weight
    }

    /// The requested slice in ticks.
    #[must_use]
    pub const fn slice(&self) -> u64 {
        self.slice
    }

    /// The absolute deadline, real-time only.
    #[must_use]
    pub const fn deadline(&self) -> Option<u64> {
        self.deadline
    }

    /// Accumulated virtual runtime.
    #[must_use]
    pub const fn vruntime(&self) -> i64 {
        self.vruntime
    }

    /// Consume the task and extract its linear real-time admission grant (if
    /// any) so the caller can return it to `RtAdmission::release` after
    /// dequeuing the exiting task.
    #[must_use]
    pub const fn into_rt_grant(self) -> Option<RtGrant> {
        self.grant
    }

    /// Set the absolute deadline (crate-only: inheritance in `rt.rs`; the
    /// admitted RT constructor derives it from the grant instead).
    pub(crate) const fn set_deadline_for_inheritance(&mut self, deadline: u64) {
        self.deadline = Some(deadline);
    }

    /// Test-only: an RT-class task with no grant, for verifying that the run
    /// queue refuses it at the boundary.
    #[cfg(test)]
    pub(crate) const fn real_time_ungranted(id: TaskId, deadline: u64) -> Self {
        Self {
            id,
            class: Class::RealTime,
            weight: weight::BASE,
            slice: 1,
            deadline: Some(deadline),
            vruntime: 0,
            grant: None,
            boost: 0,
            blocked_at: 0,
        }
    }

    /// Whether this is an admitted real-time task.
    ///
    /// Used by the run queue to refuse an RT task that arrives without a
    /// grant — the type state can't be bypassed here because [`RtGrant`]'s
    /// token is `pub(crate)`.
    #[must_use]
    pub const fn is_admitted_rt(&self) -> bool {
        matches!(self.class, Class::RealTime) && matches!(self.grant, Some(RtGrant { .. }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T1: TaskId = TaskId(1);

    #[test]
    fn slice_requests_clamp_to_a_one_tick_minimum() {
        assert_eq!(SchedTask::default_class(T1, 0).slice(), 1, "no zero slices");
        assert_eq!(SchedTask::default_class(T1, 250).slice(), 250);
        assert_eq!(SchedTask::default_class(T1, 0).class(), Class::Default);
    }

    #[test]
    fn class_constructors_pin_their_weights() {
        assert_eq!(SchedTask::default_class(T1, 10).weight(), weight::BASE);
        assert_eq!(SchedTask::background(T1, 10).weight(), weight::BACKGROUND);
        assert_eq!(SchedTask::idle(T1, 10).weight(), weight::IDLE);
        assert_eq!(SchedTask::background(T1, 10).class(), Class::Background);
        assert_eq!(SchedTask::idle(T1, 10).class(), Class::Idle);
    }

    #[test]
    fn weights_clamp_to_the_documented_range() {
        assert_eq!(
            SchedTask::default_class(T1, 10).with_weight(0).weight(),
            weight::MIN
        );
        assert_eq!(SchedTask::default_class(T1, 10).with_weight(1).weight(), 1);
        assert_eq!(
            SchedTask::default_class(T1, 10).with_weight(2048).weight(),
            2048
        );
        assert_eq!(
            SchedTask::default_class(T1, 10)
                .with_weight(weight::MAX)
                .weight(),
            weight::MAX
        );
        assert_eq!(
            SchedTask::default_class(T1, 10)
                .with_weight(weight::MAX + 1)
                .weight(),
            weight::MAX
        );
        assert_eq!(
            SchedTask::default_class(T1, 10)
                .with_weight(u32::MAX)
                .weight(),
            weight::MAX
        );
    }

    #[test]
    fn vruntime_advances_and_saturates_instead_of_wrapping() {
        let t = SchedTask::default_class(T1, 10);
        assert_eq!(t.advance_vruntime(500).vruntime(), 500);
        let saturated = SchedTask::default_class(T1, 10)
            .with_vruntime(i64::MAX - 1)
            .advance_vruntime(10);
        assert_eq!(saturated.vruntime(), i64::MAX, "saturation, not wraparound");
    }

    #[test]
    fn plain_tasks_carry_no_rt_grant_or_deadline() {
        for task in [
            SchedTask::default_class(T1, 10),
            SchedTask::background(T1, 10),
            SchedTask::idle(T1, 10),
        ] {
            assert!(!task.is_admitted_rt());
            assert_eq!(task.deadline(), None);
        }
        // The admitted path is exercised in rt.rs's tests — the only place a
        // grant exists is admission itself (RtGrant is pub(crate)).
    }
}
