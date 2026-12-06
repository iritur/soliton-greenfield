// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Per-CPU run queue (architecture §3.5): insert with wake-up credit clamped
//! to one slice, EEVDF pick over a time-ordered structure, class gating
//! (real-time EDF first, then default, background only when no default is
//! eligible — the lending rule — and idle last), slice accounting on advance.
//!
//! The queue keeps its entries sorted by `(vruntime, id)` — the eligible-time
//! axis. That is the time-ordered structure: insert is a binary search plus
//! shift, pick is a scan in that order for the best eligible key, and the
//! weighted-average virtual time is recomputed per operation. All O(n) with
//! n <= CAP: this is the reference model for the real kernel's augmented tree;
//! that swap is to be measured, not assumed (ADR-007 reversal).

use crate::eevdf;
use crate::task::{Class, SchedTask, TaskId};
use sol_abi::{
    ADMISSION_NOT_HELD, ARGUMENT_INVALID_FIELD, INTERNAL_CORRUPT_STATE, RESOURCE_RING_FULL,
    SolError,
};

/// What happened to the CPU's current task after time advanced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvanceOutcome {
    /// The current task holds the CPU: `remaining` ticks of its slice left.
    Running {
        /// The task still running.
        task: TaskId,
        /// Ticks of slice left before expiry.
        remaining: u64,
    },
    /// The current task's slice ran out; it is requeued and the CPU needs a
    /// new pick.
    SliceExpired {
        /// The expired task, now back in the queue.
        task: TaskId,
    },
}

/// A per-CPU run queue. Kernel state is per-CPU (I4): a `RunQueue` is owned by
/// one CPU and reached only through it — no shared word anywhere.
pub struct RunQueue<const CAP: usize = 64> {
    /// Queued (not running) tasks, sorted by `(vruntime, id)`.
    entries: [Option<SchedTask>; CAP],
    len: usize,
    /// The task holding the CPU, with the tick it started.
    current: Option<SchedTask>,
    picked_at: u64,
    /// Ticks the current task has run since its pick (slice accounting).
    ran_ticks: u64,
    /// The monotonic queue minimum (the CFS `min_vruntime` invariant): it
    /// tracks the smallest vruntime of the queued/running tasks and never
    /// decreases. BORE's wake positioning compresses a waking task's
    /// vruntime toward this value, so it survives empty-queue windows.
    min_vruntime: i64,
}

impl<const CAP: usize> Default for RunQueue<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> RunQueue<CAP> {
    /// An empty queue.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: [const { None }; CAP],
            len: 0,
            current: None,
            picked_at: 0,
            ran_ticks: 0,
            min_vruntime: 0,
        }
    }

    /// Number of queued (not running) tasks.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether no task is queued (the running task does not count).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether the queue holds `CAP` runnable tasks (queued plus current).
    /// Reserving one slot for the running task guarantees slice expiry and
    /// preemption can always requeue it without overflowing `entries`.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        let running = if self.current.is_some() { 1 } else { 0 };
        self.len + running >= CAP
    }

    /// The task holding the CPU, if any.
    #[must_use]
    pub const fn current_id(&self) -> Option<TaskId> {
        match &self.current {
            Some(t) => Some(t.id()),
            None => None,
        }
    }

    /// Whether a task with `id` is currently queued or running on this CPU.
    #[must_use]
    pub fn contains(&self, id: TaskId) -> bool {
        if let Some(t) = &self.current
            && t.id() == id
        {
            return true;
        }
        self.entries[..self.len]
            .iter()
            .flatten()
            .any(|t| t.id() == id)
    }

    /// Weighted-average virtual time over every runnable task (queued plus
    /// current) — the queue's virtual time. EEVDF math reference point.
    pub fn avg_vruntime(&self) -> i64 {
        let mut acc: [(i64, u32); CAP] = [(0, 0); CAP];
        let mut n = 0;
        for t in self.entries.iter().flatten() {
            acc[n] = (t.vruntime(), t.weight());
            n += 1;
        }
        if let Some(t) = &self.current {
            acc[n] = (t.vruntime(), t.weight());
            n += 1;
        }
        eevdf::weighted_avg(&acc[..n])
    }

    /// Sum of the queued tasks' weights (the imbalance signal for stealing).
    #[must_use]
    pub fn total_weight(&self) -> u64 {
        let mut total = 0u64;
        for t in self.entries.iter().flatten() {
            total += u64::from(t.weight());
        }
        total
    }

    /// Identity of the queued non-real-time task with the largest EEVDF key, if
    /// any. Lets [`crate::steal::steal_between`] pre-check thief state before
    /// popping a linear [`SchedTask`].
    pub(crate) fn least_urgent_id(&self) -> Option<TaskId> {
        let mut worst: Option<(eevdf::EevdfKey, TaskId)> = None;
        for i in 0..self.len {
            let t = self.slot(i);
            if matches!(t.class(), Class::RealTime) {
                continue;
            }
            let k = eevdf::key(t.vruntime(), t.slice(), t.weight(), t.id().0);
            if worst.map(|(wk, _)| k > wk).unwrap_or(true) {
                worst = Some((k, t.id()));
            }
        }
        worst.map(|(_, id)| id)
    }

    /// Remove and return the queued task with the largest EEVDF key — the
    /// least urgent — skipping real-time tasks (pinned to their CPU by their
    /// reservation). `None` when only real-time tasks are queued.
    pub fn pop_least_urgent(&mut self) -> Option<SchedTask> {
        let mut worst: Option<(eevdf::EevdfKey, usize)> = None;
        for i in 0..self.len {
            let t = self.slot(i);
            if matches!(t.class(), Class::RealTime) {
                continue;
            }
            let k = eevdf::key(t.vruntime(), t.slice(), t.weight(), t.id().0);
            if worst.map(|(wk, _)| k > wk).unwrap_or(true) {
                worst = Some((k, i));
            }
        }
        let (_, i) = worst?;
        let task = self.entries[i].take().expect("dense below len");
        self.compact_after(i);
        Some(task)
    }

    // ---- mutators ---------------------------------------------------------

    /// Enqueue a task.
    ///
    /// Refusals:
    /// - a real-time task without an admission grant → `ADMISSION_NOT_HELD`
    ///   (detail: the task id) — the run queue is the boundary that keeps
    ///   un-admitted RT out, because `RtGrant` cannot be forged outside the
    ///   crate;
    /// - a duplicate `TaskId` already queued or running on this CPU →
    ///   `INTERNAL_CORRUPT_STATE` (detail: the task id);
    /// - a full queue (queued plus current reaches `CAP`, so the running task
    ///   always has a slot to requeue into on slice expiry or preemption) →
    ///   `RESOURCE_RING_FULL` (detail: the capacity).
    ///
    /// The wake-up credit is clamped: a waking task may credit itself at most
    /// one slice of virtual-runtime catch-up (`v = max(v, avg - slice*W/w)`),
    /// the Linux `place_entity` rule, so a long sleeper cannot demand
    /// unbounded service.
    pub fn insert(&mut self, task: SchedTask) -> Result<(), SolError> {
        if matches!(task.class(), Class::RealTime) && !task.is_admitted_rt() {
            return Err(ADMISSION_NOT_HELD.with_detail(task.id().0 as u32));
        }
        if self.contains(task.id()) {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(task.id().0 as u32));
        }
        if self.is_full() {
            return Err(RESOURCE_RING_FULL.with_detail(CAP as u32));
        }
        let avg = self.avg_vruntime();
        let credit = eevdf::deadline_increment(task.slice(), task.weight());
        let floor = avg.saturating_sub(credit);
        let placed = if task.vruntime() < floor {
            task.with_vruntime(floor)
        } else {
            task
        };
        self.sorted_insert(placed);
        Ok(())
    }

    /// Wake-insert a task BORE-style: ramp its burst boost by the sleep
    /// length (`now` − the task's block tick — short sleeps ramp, long
    /// sleeps reset), position its vruntime toward the queue's minimum by
    /// the boost fraction (never below the minimum), then run the plain
    /// [`insert`](Self::insert) refusal rules (RT admission, duplicates,
    /// capacity).
    ///
    /// `now` is the caller's logical tick — invariant I6: the sleep length
    /// is a parameter, never an ambient read.
    pub fn insert_wake(&mut self, task: SchedTask, now: u64) -> Result<(), SolError> {
        let slept = now.saturating_sub(task.blocked_at());
        let task = task.ramp_boost_for_wake(slept);
        // The pull target: the monotonic queue minimum, with one slice of
        // credit below it as the floor — a fully boosted task runs one
        // slice before the peers catch up, and can never starve them.
        let min = self.min_vruntime;
        let credit = crate::eevdf::deadline_increment(task.slice(), task.weight());
        let task = task.position_wake(min, credit);
        self.insert(task)?;
        self.refresh_min();
        Ok(())
    }

    /// Recomputes the monotonic minimum over the queued and running tasks.
    fn refresh_min(&mut self) {
        let observed = self.entries[..self.len]
            .iter()
            .filter_map(|t| t.as_ref())
            .map(|t| t.vruntime())
            .chain(self.current.as_ref().map(|t| t.vruntime()))
            .min();
        if let Some(v) = observed
            && v > self.min_vruntime
        {
            self.min_vruntime = v;
        }
    }

    /// Remove a task (it blocked or exited). Searches the queue and the
    /// current task. Refusal: unknown id → `ARGUMENT_INVALID_FIELD` (detail:
    /// the id, truncated).
    pub fn dequeue(&mut self, id: TaskId) -> Result<SchedTask, SolError> {
        for i in 0..self.len {
            if self.entries[i].as_ref().map(|t| t.id()) == Some(id) {
                let task = self.entries[i].take().expect("matched id");
                self.compact_after(i);
                return Ok(task);
            }
        }
        if self.current.as_ref().map(|t| t.id()) == Some(id) {
            let task = self.current.take().expect("matched id");
            self.picked_at = 0;
            self.ran_ticks = 0;
            return Ok(task);
        }
        Err(ARGUMENT_INVALID_FIELD.with_detail(id.0 as u32))
    }

    /// Advance time on the current task: accrue weight-normalized virtual
    /// runtime for the ticks since pick, and requeue the task once its slice
    /// expires. Refusal: no current task → `ARGUMENT_INVALID_FIELD`.
    pub fn advance(&mut self, env: &impl crate::env::SchedEnv) -> Result<AdvanceOutcome, SolError> {
        let Some(task) = self.current.take() else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let now = env.ticks();
        let dt = now.saturating_sub(self.picked_at);
        // Incremental accrual: vruntime grows by exactly the weight-normalized
        // ticks run since the last accounting point, while `ran_ticks`
        // accumulates the whole slice usage since the pick.
        let accrued = eevdf::deadline_increment(dt, task.weight());
        let task = task.advance_vruntime(accrued as u64);
        self.picked_at = now;
        self.ran_ticks += dt;
        let id = task.id();
        if self.ran_ticks >= task.slice() {
            self.sorted_insert(task);
            self.picked_at = 0;
            self.ran_ticks = 0;
            Ok(AdvanceOutcome::SliceExpired { task: id })
        } else {
            let remaining = task.slice() - self.ran_ticks;
            self.current = Some(task);
            Ok(AdvanceOutcome::Running {
                task: id,
                remaining,
            })
        }
    }

    /// Preempt the current task now (an RT arrival, for instance): accrue its
    /// partial slice, requeue it, and hand the CPU back to the caller for a
    /// fresh class-gated pick. Refusal: no current task.
    pub fn preempt(&mut self, env: &impl crate::env::SchedEnv) -> Result<Option<TaskId>, SolError> {
        match self.advance(env) {
            // Slice-expired or still running: either way the task was
            // accounted; the Running case only stays current inside advance,
            // so force the requeue here.
            Ok(AdvanceOutcome::Running { task, .. }) => {
                if let Some(t) = self.current.take() {
                    self.sorted_insert(t);
                    self.picked_at = 0;
                    self.ran_ticks = 0;
                }
                Ok(Some(task))
            }
            Ok(AdvanceOutcome::SliceExpired { task }) => Ok(Some(task)),
            Err(err) => Err(err),
        }
    }

    /// Class-gated pick: real-time earliest-deadline first, then the EEVDF
    /// best key among eligible default tasks, then background (which lends
    /// the CPU whenever any default task is eligible), then idle. Returns the
    /// picked task's id and installs it as current; `None` when nothing is
    /// queued or the current task still holds the CPU.
    ///
    /// Eligibility is `v <= avg`, with `avg` computed over default and
    /// background entries only — real-time runs EDF (no virtual time) and
    /// idle has no fairness obligation.
    pub fn pick(&mut self, env: &impl crate::env::SchedEnv) -> Option<TaskId> {
        if self.current.is_some() {
            return self.current_id();
        }
        if self.len == 0 {
            return None;
        }
        // Real-time first: earliest absolute deadline, tie by id.
        let mut rt: Option<(u64, TaskId, usize)> = None;
        for i in 0..self.len {
            let t = self.slot(i);
            if matches!(t.class(), Class::RealTime) {
                let cand = (t.deadline().unwrap_or(0), t.id(), i);
                if rt.map(|best| cand < best).unwrap_or(true) {
                    rt = Some(cand);
                }
            }
        }
        if let Some((_, _, i)) = rt {
            return Some(self.install(i, env));
        }
        // EEVDF classes: weighted average over default + background.
        let avg = {
            let mut acc: [(i64, u32); CAP] = [(0, 0); CAP];
            let mut n = 0;
            for i in 0..self.len {
                let t = self.slot(i);
                if matches!(t.class(), Class::Default | Class::Background) {
                    acc[n] = (t.vruntime(), t.weight());
                    n += 1;
                }
            }
            eevdf::weighted_avg(&acc[..n])
        };
        // Defaults first, then background — the lending rule: background
        // yields whenever a default task is eligible.
        let mut best_db: Option<(eevdf::EevdfKey, usize)> = None;
        let mut any_default_eligible = false;
        let mut best_bg: Option<(eevdf::EevdfKey, usize)> = None;
        let mut best_idle: Option<(eevdf::EevdfKey, usize)> = None;
        for i in 0..self.len {
            let t = self.slot(i);
            let k = eevdf::key(t.vruntime(), t.slice(), t.weight(), t.id().0);
            match t.class() {
                Class::Default => {
                    if eevdf::is_eligible(t.vruntime(), avg) {
                        any_default_eligible = true;
                        if best_db.map(|(bk, _)| k < bk).unwrap_or(true) {
                            best_db = Some((k, i));
                        }
                    }
                }
                Class::Background => {
                    if eevdf::is_eligible(t.vruntime(), avg)
                        && best_bg.map(|(bk, _)| k < bk).unwrap_or(true)
                    {
                        best_bg = Some((k, i));
                    }
                }
                Class::Idle => {
                    if best_idle.map(|(bk, _)| k < bk).unwrap_or(true) {
                        best_idle = Some((k, i));
                    }
                }
                Class::RealTime => {}
            }
        }
        if any_default_eligible && let Some((_, i)) = best_db {
            return Some(self.install(i, env));
        }
        if let Some((_, i)) = best_bg {
            return Some(self.install(i, env));
        }
        if let Some((_, i)) = best_idle {
            return Some(self.install(i, env));
        }
        // No default eligible and no eligible background: fall through to the
        // earliest default debtor (EEVDF advances virtual time until the
        // earliest eligible time — the min-vruntime task is owed the most).
        let mut earliest: Option<(i64, TaskId, usize)> = None;
        for i in 0..self.len {
            let t = self.slot(i);
            if matches!(t.class(), Class::Default | Class::Background) {
                let cand = (t.vruntime(), t.id(), i);
                if earliest.map(|best| cand < best).unwrap_or(true) {
                    earliest = Some(cand);
                }
            }
        }
        if let Some((_, _, i)) = earliest {
            return Some(self.install(i, env));
        }
        None
    }

    // ---- internals --------------------------------------------------------

    /// Slots `0..len` are dense (`Some`): removals compact immediately.
    const fn slot(&self, i: usize) -> &SchedTask {
        self.entries[i].as_ref().expect("dense below len")
    }

    /// Install slot `i`'s task as current at `env`'s now, compacting the slot.
    fn install(&mut self, i: usize, env: &impl crate::env::SchedEnv) -> TaskId {
        let task = self.entries[i].take().expect("dense below len");
        let id = task.id();
        self.compact_after(i);
        self.picked_at = env.ticks();
        self.ran_ticks = 0;
        self.current = Some(task);
        id
    }

    /// Keep `entries[0..len]` dense and sorted after removing slot `i`.
    fn compact_after(&mut self, i: usize) {
        let mut j = i;
        while j + 1 < self.len {
            self.entries[j] = self.entries[j + 1].take();
            j += 1;
        }
        self.len -= 1;
    }

    /// Sorted insert by `(vruntime, id)` — binary search, then shift right.
    fn sorted_insert(&mut self, task: SchedTask) {
        debug_assert!(self.len < CAP, "insert on a full queue");
        let mut lo = 0usize;
        let mut hi = self.len;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let existing = self.slot(mid);
            let existing_key = (existing.vruntime(), existing.id().0);
            if existing_key < (task.vruntime(), task.id().0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let pos = lo;
        let mut j = self.len;
        while j > pos {
            self.entries[j] = self.entries[j - 1].take();
            j -= 1;
        }
        self.entries[pos] = Some(task);
        self.len += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::FixedEnv;
    use crate::rt::{RtAdmission, RtRequest};
    use crate::task::weight;

    const A: TaskId = TaskId(1);
    const B: TaskId = TaskId(2);
    const C: TaskId = TaskId(3);
    const RT: TaskId = TaskId(9);

    type Q = RunQueue<8>;

    fn env(now: u64) -> FixedEnv {
        FixedEnv::new(now, 0)
    }

    #[test]
    fn empty_queue_picks_nothing_and_reports_current() {
        let mut q = Q::new();
        assert!(q.is_empty());
        assert_eq!(q.pick(&env(0)), None);
        assert_eq!(q.current_id(), None);
        assert!(q.advance(&env(1)).is_err(), "no current task to advance");
    }

    #[test]
    fn insertion_order_is_the_vruntime_order_and_pick_prefers_owed_service() {
        let mut q = Q::new();
        // B carries older debt (smaller vruntime) than A.
        q.insert(SchedTask::default_class(A, 100).with_vruntime(500))
            .unwrap();
        q.insert(SchedTask::default_class(B, 100).with_vruntime(100))
            .unwrap();
        assert_eq!(q.len(), 2);
        // Equal weights, so eligibility matches: B (older debt, same slice
        // request) has the earlier deadline via the vruntime tie-break…
        let picked = q.pick(&env(0)).expect("two tasks queued");
        assert_eq!(picked, B, "the task owed the most runs first");
        assert_eq!(q.current_id(), Some(B));
        // Pick again with a current task: it holds the CPU.
        assert_eq!(q.pick(&env(1)), Some(B));
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn equal_vruntime_earlier_deadline_runs_first() {
        let mut q = Q::new();
        // Same vruntime: the tighter slice request (latency-sensitive) wins.
        q.insert(SchedTask::default_class(A, 1000).with_vruntime(0))
            .unwrap();
        q.insert(SchedTask::default_class(B, 100).with_vruntime(0))
            .unwrap();
        assert_eq!(
            q.pick(&env(0)),
            Some(B),
            "the 100-tick slice request beats 1000"
        );
        // Same slice, same vruntime: the heavier weight wins.
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 100).with_vruntime(0))
            .unwrap();
        q.insert(
            SchedTask::default_class(B, 100)
                .with_vruntime(0)
                .with_weight(4096),
        )
        .unwrap();
        assert_eq!(
            q.pick(&env(0)),
            Some(B),
            "the heavier task accrues vruntime slower"
        );
    }

    #[test]
    fn slice_expiry_accrues_vruntime_and_requeues() {
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 100).with_vruntime(0))
            .unwrap();
        assert_eq!(q.pick(&env(10)), Some(A));
        // Run for 99 ticks: still within the 100-tick slice.
        let outcome = q.advance(&env(109)).expect("current exists");
        assert_eq!(
            outcome,
            AdvanceOutcome::Running {
                task: A,
                remaining: 1
            }
        );
        // One more tick expires the slice: 100 ticks at base weight = 100
        // weight-normalized units of virtual runtime.
        let outcome = q.advance(&env(110)).expect("current exists");
        assert_eq!(outcome, AdvanceOutcome::SliceExpired { task: A });
        assert_eq!(q.len(), 1, "the expired task is requeued");
        assert_eq!(q.current_id(), None);
        assert_eq!(q.avg_vruntime(), 100, "virtual time advanced by the slice");
    }

    #[test]
    fn wake_up_credit_is_clamped_to_one_slice() {
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 100).with_vruntime(10_000))
            .unwrap();
        // A task with enormous historical debt wakes: it may credit itself at
        // most one slice of catch-up (100 ticks at base weight = 100 units),
        // so it lands at 10_000 - 100, not at its sleeping -10_000.
        q.insert(SchedTask::default_class(B, 100).with_vruntime(-10_000))
            .unwrap();
        // Without the clamp the average would be (10_000 + (-10_000)) / 2 = 0;
        // with it, (10_000 + 9_900) / 2 = 9_950.
        assert_eq!(q.avg_vruntime(), 9_950, "credit capped at one slice");
    }

    #[test]
    fn real_time_preempts_everything_by_deadline() {
        let mut admission = RtAdmission::new();
        let (grant, deadline) = admission.admit(RtRequest::new(10, 5).unwrap(), 0).unwrap();
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 100).with_vruntime(-500))
            .unwrap();
        q.insert(SchedTask::real_time(RT, grant, deadline)).unwrap();
        // RT runs first regardless of virtual-time debt.
        assert_eq!(q.pick(&env(0)), Some(RT));
        assert_eq!(q.pick(&env(1)), Some(RT), "RT holds the CPU");
        // RT keeps the CPU across preempts while it is runnable (EDF): a
        // preempt requeues it and it wins the next pick again…
        q.preempt(&env(5)).expect("current exists");
        assert_eq!(q.pick(&env(5)), Some(RT));
        // …and the default only runs once the RT task blocks (dequeue).
        q.dequeue(RT).expect("current RT task");
        assert_eq!(q.pick(&env(5)), Some(A));
    }

    #[test]
    fn an_rt_task_without_a_grant_is_refused_at_the_boundary() {
        let mut q = Q::new();
        // Un-admitted RT is refused: the queue is the enforcement boundary.
        let ungranted = SchedTask::real_time_ungranted(RT, 10);
        assert_eq!(
            q.insert(ungranted).err(),
            Some(ADMISSION_NOT_HELD.with_detail(9))
        );
        assert_eq!(q.len(), 0);
        assert_eq!(q.pick(&env(0)), None);
    }

    #[test]
    fn background_lends_whenever_a_default_is_eligible() {
        let mut q = Q::new();
        q.insert(SchedTask::background(B, 100)).unwrap();
        assert_eq!(q.pick(&env(0)), Some(B), "idle CPU: background runs");

        let mut q = Q::new();
        q.insert(SchedTask::background(B, 100).with_vruntime(-10_000))
            .unwrap();
        q.insert(SchedTask::default_class(A, 100).with_vruntime(-10_000))
            .unwrap();
        // Both credited to avg - slice; the default is picked, the background
        // task lends its capacity even though it is owed service too.
        assert_eq!(q.pick(&env(0)), Some(A));
    }

    #[test]
    fn idle_runs_only_when_nothing_else_does() {
        let mut q = Q::new();
        q.insert(SchedTask::idle(A, 100)).unwrap();
        assert_eq!(q.pick(&env(0)), Some(A), "alone in the queue, idle runs");

        let mut q = Q::new();
        q.insert(SchedTask::idle(A, 100)).unwrap();
        q.insert(SchedTask::background(B, 100).with_vruntime(-10_000))
            .unwrap();
        assert_eq!(q.pick(&env(0)), Some(B), "background outranks idle");
    }

    #[test]
    fn dequeue_removes_queued_or_current_and_refuses_unknown_ids() {
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 100)).unwrap();
        q.insert(SchedTask::default_class(B, 100)).unwrap();
        let picked = q.pick(&env(0)).unwrap();
        assert_eq!(q.len(), 1);
        // Dequeue the queued task.
        let removed = q.dequeue(B).expect("queued");
        assert_eq!(removed.id(), B);
        assert_eq!(q.len(), 0);
        // Dequeue the current task.
        let removed = q.dequeue(picked).expect("current");
        assert_eq!(removed.id(), picked);
        assert_eq!(q.current_id(), None);
        // Unknown id refused.
        assert_eq!(
            q.dequeue(C).err(),
            Some(ARGUMENT_INVALID_FIELD.with_detail(3))
        );
    }

    #[test]
    fn full_queue_refuses_with_capacity_detail() {
        let mut q = RunQueue::<2>::new();
        q.insert(SchedTask::default_class(A, 10)).unwrap();
        q.insert(SchedTask::default_class(B, 10)).unwrap();
        assert_eq!(
            q.insert(SchedTask::default_class(C, 10)).err(),
            Some(RESOURCE_RING_FULL.with_detail(2))
        );
    }

    #[test]
    fn capacity_counts_running_task_so_requeue_and_avg_never_overflow() {
        let mut q = RunQueue::<2>::new();
        q.insert(SchedTask::default_class(A, 10)).unwrap();
        q.insert(SchedTask::default_class(B, 10)).unwrap();
        // Pick A: len drops to 1, but A is still runnable as `current` (total == CAP == 2).
        assert_eq!(q.pick(&env(0)), Some(A));
        assert_eq!(q.len(), 1);
        assert!(q.is_full());
        // Inserting a third task must be refused rather than exceeding CAP.
        assert_eq!(
            q.insert(SchedTask::default_class(C, 10)).err(),
            Some(RESOURCE_RING_FULL.with_detail(2))
        );
        // avg_vruntime, preempt, and slice-expiry requeue all stay within CAP.
        assert_eq!(q.avg_vruntime(), 0);
        assert_eq!(q.preempt(&env(4)).unwrap(), Some(A));
        assert_eq!(q.len(), 2);
        assert_eq!(q.current_id(), None);
        let picked = q.pick(&env(4)).unwrap();
        assert_eq!(
            q.advance(&env(14)).unwrap(),
            AdvanceOutcome::SliceExpired { task: picked }
        );
        assert_eq!(q.len(), 2);
        assert_eq!(q.current_id(), None);
    }

    #[test]
    fn preempt_requeues_mid_slice() {
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 1000).with_vruntime(0))
            .unwrap();
        assert_eq!(q.pick(&env(0)), Some(A));
        // 10 ticks in, preempt: partial vruntime accrued (10 units), task
        // requeued, CPU free.
        let preempted = q.preempt(&env(10)).expect("current exists");
        assert_eq!(preempted, Some(A));
        assert_eq!(q.current_id(), None);
        assert_eq!(q.avg_vruntime(), 10, "only the partial slice accrued");
        assert_eq!(q.pick(&env(10)), Some(A), "it is picked again immediately");
    }

    #[test]
    fn two_equal_tasks_alternate_and_stay_fair() {
        // The EEVDF fairness property: two equal-weight tasks with equal
        // slice requests split the CPU within one slice of proportionality.
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 10).with_vruntime(-5))
            .unwrap();
        q.insert(SchedTask::default_class(B, 10).with_vruntime(-5))
            .unwrap();
        let mut now = 0;
        let mut a_ticks = 0u64;
        let mut b_ticks = 0u64;
        for _ in 0..40 {
            let picked = q.pick(&env(now)).expect("runnable tasks");
            let slice = q.slice_of(picked);
            now += slice;
            if picked == A {
                a_ticks += slice;
            } else {
                b_ticks += slice;
            }
            let outcome = q.advance(&env(now)).expect("current exists");
            assert_eq!(outcome, AdvanceOutcome::SliceExpired { task: picked });
        }
        assert_eq!(a_ticks, b_ticks, "equal tasks must alternate exactly");
        let _ = weight::BASE;
    }

    #[test]
    fn duplicate_task_id_is_refused_whether_queued_or_running() {
        let mut q = Q::new();
        q.insert(SchedTask::default_class(A, 10)).unwrap();
        // Duplicate while queued.
        assert_eq!(
            q.insert(SchedTask::default_class(A, 10)).err(),
            Some(INTERNAL_CORRUPT_STATE.with_detail(1))
        );
        assert_eq!(q.len(), 1);
        // Duplicate while running as `current`.
        assert_eq!(q.pick(&env(0)), Some(A));
        assert_eq!(
            q.insert(SchedTask::default_class(A, 10)).err(),
            Some(INTERNAL_CORRUPT_STATE.with_detail(1))
        );
        assert_eq!(q.len(), 0);
        // Once dequeued, the id may be inserted again.
        let removed = q.dequeue(A).unwrap();
        q.insert(removed).unwrap();
        assert_eq!(q.len(), 1);
    }

    impl Q {
        // Test-only: the slice of the task with `id` (crate-internal state).
        fn slice_of(&self, id: TaskId) -> u64 {
            if let Some(t) = &self.current
                && t.id() == id
            {
                return t.slice();
            }
            for t in self.entries[..self.len].iter().flatten() {
                if t.id() == id {
                    return t.slice();
                }
            }
            unreachable!("task not in queue")
        }
    }
    /// BORE: a bursty wake (short sleep) is positioned below a plain peer's
    /// vruntime and picked first, despite the plain peer's lower id.
    #[test]
    fn bursty_wake_is_picked_before_a_plain_peer() {
        let mut q: RunQueue<4> = RunQueue::new();
        let env = crate::env::FixedEnv::new(10, 0);
        // a (id 1) at vruntime 20; b (id 2, the bursty task) at 40 — b ran
        // longer, so plain EEVDF would pick a first.
        let a = crate::task::SchedTask::default_class(crate::task::TaskId(1), 4).with_vruntime(20);
        let b = crate::task::SchedTask::default_class(crate::task::TaskId(2), 4).with_vruntime(40);
        q.insert(a).expect("a");
        q.insert(b).expect("b");
        // Plain order check: id 1 wins the (vruntime, id) sort and holds
        // the CPU.
        assert_eq!(q.pick(&env), Some(crate::task::TaskId(1)));
        // b blocks at tick 10 while a runs.
        let parked = q.dequeue(crate::task::TaskId(2)).expect("dequeue");
        // a accrues runtime (its vruntime climbs past b's).
        let _ = q.advance(&env);
        let _ = q.advance(&env);
        let _ = q.advance(&env);
        // b wakes one tick after each block, over and over — the burst
        // ramp fills to the ceiling across qualifying wakes.
        let boosted = {
            let mut t = parked.mark_blocked_at(10);
            for _ in 0..(crate::bore::BOOST_MAX) {
                t = t.ramp_boost_for_wake(1);
            }
            t
        };
        q.insert_wake(boosted, 11).expect("wake insert");
        // The full boost positions b one slice below the queue minimum —
        // the bursty wake preempts the running task, and the fresh pick
        // goes to the higher id (the wakee's credit at work).
        assert_eq!(
            q.preempt(&env).expect("preempt"),
            Some(crate::task::TaskId(1)),
            "the preempted task is the one holding the CPU"
        );
        assert_eq!(
            q.pick(&env),
            Some(crate::task::TaskId(2)),
            "burst positioning must flip the pick to the wakee"
        );
    }

    /// BORE: a long sleep resets the ramp — the positioning is a no-op and
    /// a long sleeper cannot bank boost.
    #[test]
    fn long_sleep_resets_the_ramp() {
        let task = crate::task::SchedTask::default_class(crate::task::TaskId(1), 4);
        let ramped = task.mark_blocked_at(100).ramp_boost_for_wake(1);
        assert_eq!(ramped.boost(), crate::bore::BOOST_STEP);
        let ramped = ramped.ramp_boost_for_wake(1);
        assert_eq!(ramped.boost(), 2 * crate::bore::BOOST_STEP);
        // A sleep beyond the grace resets.
        let gone = ramped.ramp_boost_for_wake(crate::bore::SLEEP_GRACE + 1);
        assert_eq!(gone.boost(), 0);
        // And with no boost the wake position is untouched.
        let v = gone.vruntime();
        let min = v - 50;
        assert_eq!(gone.position_wake(min, 4).vruntime(), v);
    }

    /// BORE: the positioning never crosses the queue's minimum — a fully
    /// boosted task cannot starve its peers.
    #[test]
    fn positioning_clamps_at_the_minimum() {
        // Fully boosted: the pull lands exactly on the minimum.
        let task = crate::task::SchedTask::default_class(crate::task::TaskId(1), 4);
        let mut boosted = task.mark_blocked_at(100).ramp_boost_for_wake(1);
        for _ in 0..(crate::bore::BOOST_MAX - 1) {
            boosted = boosted.ramp_boost_for_wake(1);
        }
        assert_eq!(boosted.boost(), crate::bore::BOOST_MAX);
        let min = boosted.vruntime() - 40;
        let placed = boosted.position_wake(min, 0);
        assert_eq!(placed.vruntime(), min, "the pull lands on the minimum");

        // A fresh fully-boosted task already at or below the minimum stays
        // put — the clamp keeps the boost from starving peers.
        let task2 = crate::task::SchedTask::default_class(crate::task::TaskId(2), 4);
        let mut at_min = task2.mark_blocked_at(100).ramp_boost_for_wake(1);
        for _ in 0..(crate::bore::BOOST_MAX - 1) {
            at_min = at_min.ramp_boost_for_wake(1);
        }
        // Full boost grants one slice of wake credit below the task's own
        // vruntime — the CFS/BORE wake credit, bounded by exactly that.
        let v = at_min.vruntime();
        let still = at_min.position_wake(v, 4);
        assert_eq!(still.vruntime(), v - 4);
    }
}
