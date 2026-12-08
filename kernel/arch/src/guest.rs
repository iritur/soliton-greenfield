// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The guest wave: eleven negative boots (ADR-028) as ring-3 processes.
//!
//! This module lives in the kernel *binary* — the composition root —
//! because it is the only place allowed to know both `sol-arch` mechanisms
//! and `sol-core` objects (the layering rule keeps each crate blind; the
//! binary is where they are wired).
//!
//! Shape: one generic assembly payload (a straight-line interpreter that
//! issues the syscalls a program page describes and records their results)
//! is copied into a fresh user address space per script; the kernel-side
//! setup pre-arranges handle tables through the public surface (dispatch
//! with explicit `Caller`s, `transfer_in` for the cross-table seeds) and —
//! where an escape needs a privileged interlude (`unmap`) — performs it
//! *before* entry, so every script runs as one straight-line guest process
//! to `process_exit`. The verdict is kernel-side: the recorded result trace
//! is compared against the expected refusals, an escape that SUCCEEDS turns
//! the boot red, and `M1 boots ok` prints only after eleven green verdicts.
//!
//! The ten escapes here are the ones the declared surface can express;
//! `believed-header` (ring adoption, no syscall row yet) stays pinned by
//! the host suite and the mutation battery until the ring rows land.

// ---------------------------------------------------------------------------
// Pure wire shapes — compiled on host and guest alike, host-tested.
// ---------------------------------------------------------------------------

/// Steps one program page can carry.
pub const MAX_STEPS: usize = 16;
/// Size of one [`SyscallBlock`].
pub const BLOCK_SIZE: usize = 208;
/// Header qwords before the steps.
pub const HEADER_QWORDS: usize = 2;
/// Where the payload records each syscall's raw return.
pub const RESULTS_OFFSET: usize = HEADER_QWORDS * 8 + MAX_STEPS * BLOCK_SIZE;
/// Interpreter scratch: the produced handles of the last syscall.
pub const PRODUCED_SCRATCH_OFFSET: usize = RESULTS_OFFSET + MAX_STEPS * 8;
/// The built-in exit block, used when a script runs past its own steps.
pub const EXIT_BLOCK_OFFSET: usize = PRODUCED_SCRATCH_OFFSET + 4 * 8;
/// The whole page must hold all of it.
const _: () = assert!(
    EXIT_BLOCK_OFFSET + BLOCK_SIZE <= 4096,
    "the program page layout overflows a 4 KiB page"
);

/// Program-page magic (`SGPR`, little-endian).
pub const PROGRAM_MAGIC: u64 = 0x5347_5052;

/// The ping-pong program's send block: STEP 0 of the standard grid (the
/// router validates block pointers on the 208-byte grid from
/// `base = page + HEADER_QWORDS * 8`, so the blocks sit on it).
pub const PP_SEND_OFFSET: usize = HEADER_QWORDS * 8;
/// The ping-pong program's wait block: step 1 of the grid. The header
/// packs `count | (role << 32)` into its second qword — the grid owns
/// everything past it.
pub const PP_WAIT_OFFSET: usize = PP_SEND_OFFSET + BLOCK_SIZE;

const _: () = assert!(
    PP_WAIT_OFFSET + BLOCK_SIZE <= EXIT_BLOCK_OFFSET,
    "the ping-pong blocks must clear the exit slot"
);

/// The in-section of a block the kernel copies for a syscall.
pub const BLOCK_IN_BYTES: usize = 152;
/// The `produced` field's offset in a block.
pub const BLOCK_PRODUCED_OFFSET: usize = 160;

/// What one guest syscall consumes (and what the kernel writes back).
///
/// The payload points `rdi` at one of these per step; the layout is the
/// register-free boundary contract of this wave — bulk payloads travel by
/// copy later (M1.5), the escape scripts need none.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct SyscallBlock {
    /// The syscall id (also placed in RAX by the payload).
    pub id: u64,
    /// Raw handle operands: `(generation << 32) | index`, `0` = absent.
    /// A produced-slot reference has bit 63 set and the slot in bits 1..0.
    pub handles: [u64; 4],
    /// Scalar words.
    pub words: [u64; 4],
    /// Requested rights mask.
    pub rights_request: u64,
    /// Payload byte count (0 for every escape script).
    pub payload_len: u64,
    /// Payload bytes.
    pub payload: [u8; 64],
    /// Kernel-written return: 0 = ok, negative = wire-packed `SolError`,
    /// [`RET_INTERNAL`] = an internal error leaked toward the wire.
    pub ret: u64,
    /// Kernel-written produced handles (raw, same encoding).
    pub produced: [u64; 4],
    /// Kernel-written out-payload length.
    pub out_payload_len: u64,
    /// Reserved, keeps the block 8-byte sized.
    pub _pad: u64,
}

impl SyscallBlock {
    /// An empty block.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self {
            id,
            handles: [0; 4],
            words: [0; 4],
            rights_request: 0,
            payload_len: 0,
            payload: [0; 64],
            ret: 0,
            produced: [0; 4],
            out_payload_len: 0,
            _pad: 0,
        }
    }

    /// Encodes a raw handle value into operand slot `slot`.
    pub const fn with_handle(mut self, slot: usize, raw: u64) -> Self {
        if slot < 4 {
            self.handles[slot] = raw;
        }
        self
    }

    /// Encodes a produced-slot reference into operand slot `slot`.
    pub const fn with_produced(mut self, slot: usize, produced_slot: u64) -> Self {
        if slot < 4 {
            self.handles[slot] = (1 << 63) | produced_slot;
        }
        self
    }

    /// Sets word `slot`.
    pub const fn with_word(mut self, slot: usize, word: u64) -> Self {
        if slot < 4 {
            self.words[slot] = word;
        }
        self
    }

    /// Sets the rights request.
    pub const fn with_rights(self, rights: u64) -> Self {
        Self {
            rights_request: rights,
            ..self
        }
    }
}

/// Raw handle encoding: `(generation << 32) | index`.
#[must_use]
pub const fn raw_handle(index: u32, generation: u32) -> u64 {
    ((generation as u64) << 32) | index as u64
}

/// The return value encoding for an internal (non-wire) error: the caller
/// asked for something the ledger instrumented, or the kernel refused to
/// speak a wire error — the boot treats it as a failure unless a script
/// named it explicitly.
pub const RET_INTERNAL: u64 = 1;

/// Encodes a dispatch result into the block's `ret` word.
#[must_use]
pub fn encode_ret(result: Result<(), sol_abi::SolError>) -> u64 {
    match result {
        Ok(()) => 0,
        Err(err) => match err.try_pack_wire() {
            Some(wire) => wire as u64, // i32 -> u64 sign-extends
            None => RET_INTERNAL,
        },
    }
}

/// The expected outcome of one script step.
// `Internal` is never a script's expectation today (the escape scripts
// all demand wire refusals) but it completes the verdict contract the
// encoder defines; removing it would make an internal-leak expectation
// inexpressible the day a script needs one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Expect {
    /// The syscall must succeed.
    Ok,
    /// The syscall must be refused with exactly this wire code.
    Wire(i32),
    /// The syscall must be refused with a non-wire (internal) answer.
    Internal,
}

/// Verifies a result trace against its expectations.
///
/// Returns `Err` with the failing step index and a reason — this is the
/// verdict check the boot red depends on, so it is pure and host-tested.
#[must_use]
pub fn verify_trace(results: &[u64], expects: &[Expect]) -> Result<(), (usize, &'static str)> {
    for (i, &expect) in expects.iter().enumerate() {
        let got = results[i];
        let ok = match expect {
            Expect::Ok => got == 0,
            Expect::Wire(wire) => got == wire as u64,
            Expect::Internal => got == RET_INTERNAL,
        };
        if !ok {
            return Err((i, "unexpected syscall result"));
        }
    }
    // Nothing may record past the script: a NON-zero result past the
    // script is evidence of a runaway, and evidence is never waved
    // through. (A zeroed tail means the payload stopped at the script's
    // own `process_exit`, which is the normal shape.)
    for (i, &got) in results.iter().enumerate().skip(expects.len()) {
        if got != 0 {
            return Err((i, "runaway step"));
        }
    }
    Ok(())
}

/// The distribution of one bench run's cycle samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CycleStats {
    pub n: u32,
    pub min: u64,
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
    pub max: u64,
    /// Arithmetic mean — the only statistic `perf stat` yields for the
    /// Linux side, so the comparison table runs mean against mean.
    pub mean: u64,
}

/// Computes the cycle distribution over raw per-call samples.
///
/// Pure and host-tested: the kernel reads the payload's samples through
/// the HHDM alias of the samples frame and this function does the rest.
/// Percentile `p` is the sample at sorted index `ceil(p·n/100) − 1`
/// (nearest-rank), clamped into range.
#[must_use]
pub fn sample_stats(samples: &[u64]) -> CycleStats {
    let n = samples.len();
    assert!(n > 0, "an empty sample set has no distribution");
    let mut sorted = [0u64; SAMPLES_COUNT];
    sorted[..n].copy_from_slice(samples);
    sorted[..n].sort_unstable();
    let at = |p: u64| -> u64 {
        let idx = ((p * n as u64) + 99) / 100; // ceil(p·n/100)
        let idx = idx.max(1).min(n as u64) as usize;
        sorted[idx - 1]
    };
    let total: u64 = sorted[..n].iter().sum();
    CycleStats {
        n: n as u32,
        min: sorted[0],
        p50: at(50),
        p90: at(90),
        p99: at(99),
        max: sorted[n - 1],
        mean: total / n as u64,
    }
}

/// Resolves produced-slot markers in a step, the way the payload's
/// interpreter does in assembly (this function is the tested mirror of
/// that loop — the assembly transcription is exercised by every boot, so
/// the mirror compiles on the host alone).
#[allow(dead_code)]
pub fn resolve_markers(step: &mut SyscallBlock, produced: &[u64; 4]) {
    for handle in &mut step.handles {
        if *handle & (1 << 63) != 0 {
            *handle = produced[(*handle & 3) as usize];
        }
    }
}

// ---------------------------------------------------------------------------
// Scripts — the eleven negative boots.
// ---------------------------------------------------------------------------

/// What a script drives: an ADR-028 escape (steps + expectations,
/// verdict-verified) or the measurement run (the bench payload loops a
/// null syscall and records per-call TSC cycles).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptKind {
    Escape,
    Bench,
    /// Multi-task: the script's setup spawns one child PER TASK SPEC, and
    /// the driver schedules them — park/wake through the blocking arms,
    /// round-robin over runnable tasks.
    Sched,
    /// Two tasks ping-ponging over one port through the native payload:
    /// the prober rdtsc-brackets each round trip into its samples page —
    /// the IPC round-trip and context-switch currency (the roadmap's 2x
    /// gate).
    Ipc,
}

/// A prepared guest run: script, expectations.
pub struct GuestScript {
    pub name: &'static str,
    pub kind: ScriptKind,
    pub steps: [SyscallBlock; MAX_STEPS],
    pub expects: [Expect; MAX_STEPS],
    pub count: usize,
}

impl GuestScript {
    /// An empty script template for in-place initialization (all-zero
    /// representation so static storage lands in `.bss`).
    const EMPTY: Self = Self {
        name: "",
        kind: ScriptKind::Escape,
        steps: [SyscallBlock::new(0); MAX_STEPS],
        expects: [Expect::Ok; MAX_STEPS],
        count: 0,
    };

    /// Populates `self` in place as an escape script without staging a ~3.5 KiB
    /// `GuestScript` return value on the caller's stack.
    fn set_escape(&mut self, name: &'static str, steps: &[SyscallBlock], expects: &[Expect]) {
        assert!(
            steps.len() == expects.len(),
            "steps and expectations must pair up"
        );
        self.set_parts(name, ScriptKind::Escape, steps, expects, steps.len());
    }

    /// Populates `self` in place as the measurement run.
    fn set_bench(&mut self, name: &'static str, null_syscall: SyscallBlock, iterations: usize) {
        self.set_parts(
            name,
            ScriptKind::Bench,
            core::slice::from_ref(&null_syscall),
            &[Expect::Ok],
            iterations,
        );
    }

    /// Populates `self` in place as a sched run.
    fn set_sched(&mut self, name: &'static str) {
        self.set_parts(name, ScriptKind::Sched, &[], &[], 0);
    }

    /// Populates `self` in place as the IPC ping-pong run.
    fn set_ipc(&mut self, name: &'static str) {
        self.set_parts(name, ScriptKind::Ipc, &[], &[], 0);
    }

    fn set_parts(
        &mut self,
        name: &'static str,
        kind: ScriptKind,
        steps: &[SyscallBlock],
        expects: &[Expect],
        count: usize,
    ) {
        assert!(steps.len() <= MAX_STEPS, "a script overflows the page");
        self.name = name;
        self.kind = kind;
        self.steps.fill(SyscallBlock::new(0));
        self.steps[..steps.len()].copy_from_slice(steps);
        self.expects.fill(Expect::Ok);
        self.expects[..expects.len()].copy_from_slice(expects);
        self.count = count;
    }
}

/// Guest virtual address of the bench samples page (one frame of u64
/// TSC-cycle deltas written by the bench payload, read kernel-side after
/// exit). Distinct from every other guest page.
pub const SAMPLES_VA: u64 = 0x0060_0000;
/// Samples one bench run collects (= the samples page capacity).
pub const SAMPLES_COUNT: usize = 512;

/// Populates `scripts` in place with the fourteen guest wave scripts (the
/// eleven negative boots, the syscall bench, the sched wake/IPC runs, and
/// `unmap` last). Writing in place avoids staging a ~50 KiB table copy on
/// the trampoline stack in unoptimized debug builds.
pub fn write_script_table(scripts: &mut [GuestScript; 14]) {
    use sol_abi::syscall as sc;
    use sol_abi::{
        ARGUMENT_INVALID_FIELD, AUTHORITY_MISSING_RIGHT, AUTHORITY_REVOKED, ObjType,
        RESOURCE_QUOTA_EXHAUSTED, Rights,
    };

    const fn wire(err: sol_abi::SolError) -> Expect {
        match err.try_pack_wire() {
            Some(w) => Expect::Wire(w),
            // A named refusal that cannot cross the wire must never be an
            // expectation: it would silently demand the impossible.
            None => panic!("expected refusal is not wire-packable"),
        }
    }

    let event_vocab = ObjType::EVENT.vocabulary().bits();
    let event_no_transfer = event_vocab & !Rights::TRANSFER.bits();
    let job_create_right = Rights::JOB_CREATE_JOB.bits();

    // 1. forge: a fabricated generation never resolves.
    scripts[0].set_escape(
        "forge",
        &[
            SyscallBlock::new(sc::event_signal::ID as u64).with_handle(0, raw_handle(0, 99)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(AUTHORITY_REVOKED), Expect::Ok],
    );

    // 2. unowned: a value from another table is refused (the setup mints
    //    the fixture's event and the child uses its raw value at (0,1)).
    scripts[1].set_escape(
        "unowned",
        &[
            SyscallBlock::new(sc::event_signal::ID as u64).with_handle(0, raw_handle(0, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(AUTHORITY_REVOKED), Expect::Ok],
    );

    // 3. stale: close, then reuse — the dead value never answers (the
    //    setup gives the child its own event at slot 0).
    scripts[2].set_escape(
        "stale",
        &[
            SyscallBlock::new(sc::handle_close::ID as u64).with_handle(0, raw_handle(0, 1)),
            SyscallBlock::new(sc::event_signal::ID as u64).with_handle(0, raw_handle(0, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[Expect::Ok, wire(AUTHORITY_REVOKED), Expect::Ok],
    );

    // 4. beyond: a slot past the table capacity is bounded by its check.
    scripts[3].set_escape(
        "beyond",
        &[
            SyscallBlock::new(sc::handle_close::ID as u64).with_handle(0, raw_handle(16, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(ARGUMENT_INVALID_FIELD), Expect::Ok],
    );

    // 5. rights, missing bits: a derivation wider than the source names
    //    the missing bits and never clamps (the setup gives the child an
    //    event at slot 0 — an EVENT vocabulary never carries a JOB right).
    scripts[4].set_escape(
        "rights_missing",
        &[
            SyscallBlock::new(sc::handle_duplicate::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_rights(event_vocab | job_create_right),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(AUTHORITY_MISSING_RIGHT), Expect::Ok],
    );

    // 6. type confusion: an operation on a handle of the wrong type fails
    //    even though the caller made the handle with full rights.
    scripts[5].set_escape(
        "type_confusion",
        &[
            SyscallBlock::new(sc::channel_create::ID as u64),
            SyscallBlock::new(sc::event_signal::ID as u64).with_produced(0, 0),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[Expect::Ok, wire(AUTHORITY_MISSING_RIGHT), Expect::Ok],
    );

    // 7. transfer: a handle narrowed below TRANSFER never leaves the
    //    table. The guest builds everything itself: an event (slot 0),
    //    a narrowed copy without TRANSFER (slot 1), a channel (slot 2)
    //    — then sending the narrowed copy is refused. Nothing is
    //    pre-arranged by the setup.
    scripts[6].set_escape(
        "transfer",
        &[
            SyscallBlock::new(sc::event_create::ID as u64),
            SyscallBlock::new(sc::handle_duplicate::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_rights(event_no_transfer),
            SyscallBlock::new(sc::channel_create::ID as u64),
            SyscallBlock::new(sc::channel_send::ID as u64)
                .with_handle(0, raw_handle(2, 1))
                .with_handle(1, raw_handle(1, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[
            Expect::Ok,
            Expect::Ok,
            Expect::Ok,
            wire(AUTHORITY_MISSING_RIGHT),
            Expect::Ok,
        ],
    );

    // 8. quota: the setup pre-fills the child's table to the bound; one
    //    more creation is refused at the bound.
    scripts[7].set_escape(
        "quota",
        &[
            SyscallBlock::new(sc::event_create::ID as u64),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(RESOURCE_QUOTA_EXHAUSTED), Expect::Ok],
    );

    // 9. state: a thread already started refuses a second start (the
    //    setup starts the child's own thread as its creator and seeds the
    //    child a handle to it at slot 0).
    scripts[8].set_escape(
        "state",
        &[
            SyscallBlock::new(sc::thread_start::ID as u64).with_handle(0, raw_handle(0, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(ARGUMENT_INVALID_FIELD), Expect::Ok],
    );

    // 10. control: every operation with held authority succeeds.
    scripts[9].set_escape(
        "control",
        &[
            SyscallBlock::new(sc::event_create::ID as u64),
            SyscallBlock::new(sc::event_signal::ID as u64)
                .with_produced(0, 0)
                .with_word(0, 1),
            SyscallBlock::new(sc::event_clear::ID as u64)
                .with_produced(0, 0)
                .with_word(0, 1),
            SyscallBlock::new(sc::handle_duplicate::ID as u64)
                .with_produced(0, 0)
                .with_rights(event_vocab),
            SyscallBlock::new(sc::channel_create::ID as u64),
            SyscallBlock::new(sc::futex_create::ID as u64),
            SyscallBlock::new(sc::port_create::ID as u64),
            SyscallBlock::new(sc::port_queue::ID as u64)
                .with_produced(0, 0)
                .with_word(0, 1)
                .with_word(1, 2),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[Expect::Ok; 9],
    );

    // 11. syscall bench (the measurement run, not an escape): the payload
    //     loops the cheapest complete boundary crossing — a forged-handle
    //     close refused with AUTHORITY_REVOKED — `SAMPLES_COUNT` times,
    //     bracketing each with serialized rdtsc reads, and records the
    //     per-call cycle deltas into the samples page. The kernel computes
    //     the distribution and prints it; nothing is gated on the values.
    //     It runs BEFORE unmap: the bench spawns a child, and unmap's
    //     setup consumes the root-job handle — nothing may spawn after it.
    scripts[10].set_bench(
        "syscall bench",
        SyscallBlock::new(sc::handle_close::ID as u64).with_handle(0, raw_handle(0, 999)),
        SAMPLES_COUNT,
    );

    // 11. sched port wake: TWO children scheduled by the driver — a
    //     waiter that parks on an empty port (twice) and a waker that
    //     queues the packets (its answer words name the woken threads).
    //     The end-to-end evidence is kernel-side: the waiter's delivered
    //     keys, recorded at dispatch, must match the waker's queue order.
    scripts[11].set_sched("sched port wake");

    // 12. sched ipc pingpong: TWO tasks over ONE port, both in the native
    //     payload — the prober brackets each round trip (send + park +
    //     wake + resume) and the echoer answers. Runs before unmap (it
    //     spawns; unmap's setup consumes the root-job handle).
    scripts[12].set_ipc("sched ipc pingpong");

    // 13. unmap (the flagship, F A20) stays LAST: its setup consumes the
    //     root-job handle (the revoke kills it), so nothing may spawn
    //     after it. A derived chain, revoked at the root, refuses at
    //     every depth — the guest proves the deaths through the surface
    //     after the setup's revoke.
    scripts[13].set_escape(
        "unmap",
        &[
            SyscallBlock::new(sc::handle_duplicate::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_rights(job_create_right),
            SyscallBlock::new(sc::job_create::ID as u64).with_handle(0, raw_handle(2, 1)),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[wire(AUTHORITY_REVOKED), wire(AUTHORITY_REVOKED), Expect::Ok],
    );
}

/// The eleven negative boots, in run order — then the measurement run.
/// Handle values here are the ones the kernel-side setup guarantees: a
/// fresh child table's first entry lands in slot 0 at generation 1, the
/// initial process's bootstrap handles are slots 0..4 at generation 1,
/// and `1<<63|k` names produced slot `k` of the previous step.
///
/// `unmap` runs last on purpose: its setup consumes the root-job handle
/// (the revoke kills it), so nothing may spawn after it. The bench runs
/// just before it — it spawns a child of its own.
///
/// Uses the generated row ids — never literals.
#[cfg_attr(target_os = "none", allow(dead_code))]
#[must_use]
pub fn script_table() -> [GuestScript; 14] {
    let mut scripts = [GuestScript::EMPTY; 14];
    write_script_table(&mut scripts);
    scripts
}

/// One schedulable task of a [`ScriptKind::Sched`] run: its own program
/// (steps for the generic interpreter) and its own expectations.
pub struct TaskSpec {
    pub steps: [SyscallBlock; MAX_STEPS],
    pub expects: [Expect; MAX_STEPS],
    pub count: usize,
}

impl TaskSpec {
    fn new(steps: &[SyscallBlock], expects: &[Expect]) -> Self {
        assert!(steps.len() == expects.len(), "steps/expects must pair");
        assert!(steps.len() <= MAX_STEPS, "task overflows the page");
        let count = steps.len();
        let mut steps_p = [SyscallBlock::new(0); MAX_STEPS];
        steps_p[..count].copy_from_slice(steps);
        let mut expects_p = [Expect::Ok; MAX_STEPS];
        expects_p[..count].copy_from_slice(expects);
        Self {
            steps: steps_p,
            expects: expects_p,
            count,
        }
    }
}

/// The sched run's task programs. The driver spawns one child per task
/// (in array order), seeds each with a full-right PORT handle (its own
/// slot 0, generation 1), and schedules them round-robin; the wake lists
/// in the blocking arms' answer words drive the transitions.
///
/// Uses the generated row ids — never literals.
#[must_use]
pub fn sched_tasks() -> [TaskSpec; 2] {
    use sol_abi::syscall as sc;

    // The waiter: parks on the port twice (the port starts empty — both
    // waits park until the waker queues), then exits. Each resumed task
    // re-calls port_wait and pops its packet in FIFO order.
    let wait = SyscallBlock::new(sc::port_wait::ID as u64)
        .with_handle(0, raw_handle(0, 1))
        .with_word(0, 0);
    let waiter = TaskSpec::new(
        &[
            wait,
            SyscallBlock::new(sc::port_wait::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_word(0, 1),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[Expect::Ok, Expect::Ok, Expect::Ok],
    );

    // The waker: queues two packets (the answer words name the woken
    // threads for the scheduler glue), then exits.
    let waker = TaskSpec::new(
        &[
            SyscallBlock::new(sc::port_queue::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_word(0, 100)
                .with_word(1, 1),
            SyscallBlock::new(sc::port_queue::ID as u64)
                .with_handle(0, raw_handle(0, 1))
                .with_word(0, 101)
                .with_word(1, 2),
            SyscallBlock::new(sc::process_exit::ID as u64),
        ],
        &[Expect::Ok, Expect::Ok, Expect::Ok],
    );

    [waiter, waker]
}

// ---------------------------------------------------------------------------
// Boot-only half: statics, kernel-side setup, the router, the driver.
// ---------------------------------------------------------------------------

/// The kernel stack size for one guest task (the router runs on it).
const KERNEL_STACK_SIZE: usize = 16 * 1024;
/// Guest stacks, one per task slot: escapes run one at a time; the sched
/// run keeps two live. The pool holds every script's stack so no
/// allocation happens while a guest is running.
const MAX_TASKS: usize = 12;

/// One aligned kernel stack.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct KernelStack([u8; KERNEL_STACK_SIZE]);

/// Sixteen KiB per script. SyncCell-wrapped like every other guest
/// static — a plain zeroed array gets const-promoted into a read-only
/// section (nothing stores through the symbol directly: the stub writes
/// GS-relative raw pointers), and the first syscall would fault on its
/// own kernel stack.
#[cfg(target_os = "none")]
static KERNEL_STACKS: SyncCell<[KernelStack; MAX_TASKS]> =
    SyncCell::new([KernelStack([0; KERNEL_STACK_SIZE]); MAX_TASKS]);

/// Per-AP dispatch slice carved from the bottom of [`TRAMPOLINE_STACK`].
/// Measured worst-case debug syscall dispatch (`answer_syscall_impl` +
/// `Kernel::dispatch` ~23 KiB + `Kernel::revoke` ~24 KiB) is ~48 KiB; 64 KiB
/// gives slack per AP while keeping `minimal` debug well under the 2 MiB R-EFF-5 cap.
#[cfg(target_os = "none")]
const AP_DISPATCH_SLICE: usize = 64 * 1024;
/// BSP headroom above the AP slices. With in-place boot initialization
/// (`Kernel::boot_in_place` ~4.6 KiB, `FramePool::seed_arena` ~0.6 KiB,
/// `write_script_table` ~21 KiB), worst-case debug descent (`run_next` →
/// `setup_script` → `Kernel::dispatch` → `Kernel::revoke` → `Kernel::drain`)
/// stays under ~70 KiB; 128 KiB gives ~1.8× margin.
#[cfg(target_os = "none")]
const BSP_TRAMPOLINE_SIZE: usize = 128 * 1024;
/// Total trampoline stack backing storage: 7 AP slices (448 KiB) + BSP
/// (128 KiB) = 576 KiB.
#[cfg(target_os = "none")]
const TRAMPOLINE_STACK_SIZE: usize =
    (sol_arch::gdt::MAX_AP_BANKS - 1) * AP_DISPATCH_SLICE + BSP_TRAMPOLINE_SIZE;

/// The trampoline stack the guest wave boots and dispatches syscalls on.
///
/// 16-byte alignment is load-bearing: System V requires an aligned RSP
/// at call entry. A FILE-LEVEL static, like every other guest static —
/// a function-local one was placed in a read-only section and the first
/// boot-frame write reset the machine.
#[cfg(target_os = "none")]
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct TrampolineStack([u8; TRAMPOLINE_STACK_SIZE]);
#[cfg(target_os = "none")]
// `.guest_trampoline` is placed last in the RW segment (see the linker
// script): as plain .bss the linker placed this static early and every
// later static sat inside the stack's downward span.
#[unsafe(link_section = ".guest_trampoline")]
static TRAMPOLINE_STACK: SyncCell<TrampolineStack> =
    SyncCell::new(TrampolineStack([0; TRAMPOLINE_STACK_SIZE]));

#[cfg(target_os = "none")]
use sol_arch::address_space::{AddressSpace, MapPerms, SpaceError};
#[cfg(target_os = "none")]
use sol_arch::frames::FramePool;
#[cfg(target_os = "none")]
use sol_arch::limine::SyncCell;
#[cfg(target_os = "none")]
use sol_arch::syscall_entry::PER_CPU;
#[cfg(target_os = "none")]
use sol_arch::syscall_entry::{TrapFrame, USER_CS, USER_RFLAGS, USER_SS, enter_user, set_tss_rsp0};

#[cfg(target_os = "none")]
static HHDM_OFFSET: SyncCell<u64> = SyncCell::new(0);
#[cfg(target_os = "none")]
static FRAME_POOL: SyncCell<FramePool> = SyncCell::new(FramePool::empty());
#[cfg(target_os = "none")]
static POOL_ARMED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[cfg(target_os = "none")]
static GUEST_KERNEL: SyncCell<sol_core::kernel::Kernel> =
    SyncCell::new(sol_core::kernel::Kernel::empty());
#[cfg(target_os = "none")]
static KERNEL_ARMED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Driver state for the run: which script, the fixed initial caller, the
/// current script's core-side handles, and whether any verdict failed.
#[cfg(target_os = "none")]
struct Driver {
    scripts: [GuestScript; 14],
    next: usize,
    failed: bool,
    /// The initial process's caller — the parent of every guest.
    parent: sol_core::kernel::Caller,
    /// The current script's child handles in the PARENT's table (dropped
    /// after each verdict to keep the initial table bounded — all three,
    /// VMAR included: a leaked handle per script exhausts the parent's
    /// table by script five).
    child_proc_handle: Option<sol_core::handle::Handle>,
    child_vmar_handle: Option<sol_core::handle::Handle>,
    child_thread_handle: Option<sol_core::handle::Handle>,
    /// The guest's own caller (for setups that act as the child).
    child: Option<sol_core::kernel::Caller>,
    /// The unowned-script's fixture: killed and dropped after the script's
    /// verdict — a fixture left alive would hold its event forever and
    /// exhaust the 16-slot EVENT pool before the wave finishes.
    fixture_handles: Option<[sol_core::handle::Handle; 3]>,
    fixture: Option<sol_core::koid::KoId>,
    /// The kernel's own CR3, read before the first guest activates its
    /// space; every teardown switches back here first, so a freed address
    /// space is never the active one.
    kernel_cr3: u64,
    /// Physical frame of the current program page (the guest-written
    /// copy is diagnostic only — see the authoritative trace below).
    prog_frame: u64,
    /// The bench run's samples page frame (zero for escape scripts).
    samples_frame: u64,
    /// The AUTHORITATIVE per-step returns, recorded kernel-side at
    /// dispatch. The guest also writes a copy into its program page, but
    /// the page is guest-writable: trusting it would let a payload forge
    /// a green verdict (ADR-028's "an escape that SUCCEEDS turns the
    /// boot red" dies with that trust).
    trace: [u64; MAX_STEPS],
    /// The address space torn down after the verdict.
    space: Option<AddressSpace>,
    /// The sched script's tasks (None while an escape script runs).
    tasks: [Option<GuestTask>; 2],
    /// The task the router is currently answering for (usize::MAX = none:
    /// an escape script's single-task path).
    current: usize,
    /// The sched script's port, minted by the parent and seeded (as
    /// derived copies) to both tasks. Closed at the verdict — the
    /// parent's table must stay bounded, one leaked handle per boot
    /// is still a leak.
    sched_port: Option<sol_core::handle::Handle>,
    /// The IPC run's round-trip samples, copied out of the prober's
    /// samples page at its exit — the frame is freed with the space, and
    /// a later allocation would reuse it before the verdict reads it.
    ipc_samples: [u64; SAMPLES_COUNT],
    /// The current run is the IPC ping-pong (its verdict differs).
    ipc_run: bool,
    /// Per-task AP pin (the IPC run pins its echoer to slot 1 when an AP
    /// is up). `None` = the task runs wherever the BSP pick puts it.
    ap_pin: [Option<usize>; 2],
    /// The IPC run's SECOND port (the prober's wait side). `sched_port`
    /// carries the echoer's; both close at the verdict.
    ipc_port_b: Option<sol_core::handle::Handle>,
    /// The real scheduler's ordering authority for the sched run (M1.4):
    /// wake = insert, park/exit = dequeue, pick = EEVDF's least-urgent
    /// task under the driver's logical clock. Capacity covers every bank.
    queue: sol_sched::RunQueue<{ MAX_TASKS }>,
    /// The driver's logical clock (invariant I6: time as a parameter —
    /// no ambient reads). One tick per driver event; `(seed, commit)`
    /// reproduces the whole run, burst ramps included.
    sched_ticks: core::sync::atomic::AtomicU64,
}

#[cfg(target_os = "none")]
impl Driver {
    /// All-zero template for static `.bss` storage; `guest_main` populates the
    /// live fields in place before flipping `DRIVER_ARMED`.
    const fn empty() -> Self {
        Self {
            scripts: [GuestScript::EMPTY; 14],
            next: 0,
            failed: false,
            parent: sol_core::kernel::Caller {
                process: sol_core::koid::KoId::from_packed(0),
                thread: sol_core::koid::KoId::from_packed(0),
            },
            child_proc_handle: None,
            child_vmar_handle: None,
            child_thread_handle: None,
            child: None,
            fixture_handles: None,
            fixture: None,
            kernel_cr3: 0,
            prog_frame: 0,
            samples_frame: 0,
            trace: [0; MAX_STEPS],
            space: None,
            tasks: [None, None],
            current: 0,
            sched_port: None,
            ipc_samples: [0; SAMPLES_COUNT],
            ipc_run: false,
            ap_pin: [None; 2],
            ipc_port_b: None,
            queue: sol_sched::RunQueue::new(),
            sched_ticks: core::sync::atomic::AtomicU64::new(0),
        }
    }
}

#[cfg(target_os = "none")]
static DRIVER: SyncCell<Driver> = SyncCell::new(Driver::empty());
#[cfg(target_os = "none")]
static DRIVER_ARMED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// One schedulable guest: a sol-core process (with its one thread), a
/// private address space, a kernel stack, and the saved trap frame its
/// resume uses.
#[cfg(target_os = "none")]
struct GuestTask {
    caller: sol_core::kernel::Caller,
    space: Option<AddressSpace>,
    prog_frame: u64,
    kstack_top: u64,
    saved: TrapFrame,
    /// The authoritative per-step returns of this task's own program.
    trace: [u64; MAX_STEPS],
    /// The keys `port_wait` DELIVERED to this task, in order — the
    /// end-to-end FIFO evidence the verdict consumes.
    delivered: [u64; 8],
    delivered_len: usize,
    state: TaskState,
    parent_handles: [Option<sol_core::handle::Handle>; 3],
    /// The task's EEVDF record. `Some` while PARKED (the run queue does not
    /// own it); `None` while queued (the queue owns it) — `SchedTask` is
    /// non-Clone, one live owner, so the queue and the task record can never
    /// both hold a scheduling claim on the same task.
    sched: Option<sol_sched::SchedTask>,
    /// The IPC prober's samples page frame (zero = none). The exit path
    /// copies the page out before the teardown frees it.
    samples_frame: u64,
}

/// Lifecycle of one schedulable guest.
#[cfg(target_os = "none")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskState {
    /// Never entered, or woken after a park: `enter_user` may run it.
    Ready,
    /// Picked or posted and currently resident in ring 3 on some CPU.
    /// Not queued and not re-posted: the pick loop's pinned-task post
    /// would otherwise overwrite the mailbox behind a running task, and
    /// the AP would consume the stale entry after the task's exit —
    /// `enter_user` on the saved exit frame (rip past the payload's last
    /// syscall, rax = the answer), which faults in ring 3.
    Running,
    /// Parked in a blocking arm: not scheduled until a wake list names it.
    Parked,
    /// `process_exit` completed: tombstoned in the core, handles closed.
    Exited,
}

/// Top of the trampoline stack, set at launch. Every task boundary
/// (process_exit) switches back here: the router, the verdict, the next
/// script's setup and the next `enter_user` all run on the trampoline,
/// and the per-guest kernel stack starts fresh — the old pattern chained
/// router → finish → setup on the 16 KiB guest stack across scripts
/// until it smashed the statics below it.
#[cfg(target_os = "none")]
static TRAMPOLINE_TOP: SyncCell<u64> = SyncCell::new(0);

/// Runs `entry` on the trampoline stack. Never returns.
///
/// # Safety
///
/// The caller's stack frame is abandoned (the entry never returns to
/// it); single CPU, interrupts masked; `TRAMPOLINE_TOP` armed.
#[cfg(target_os = "none")]
unsafe fn run_on_trampoline(entry: extern "sysv64" fn() -> !) -> ! {
    let top = unsafe { *TRAMPOLINE_TOP.as_ptr() };
    // SAFETY: switch and call; see the contract above.
    unsafe {
        core::arch::asm!(
            "mov rsp, {stack}",
            "call {entry}",
            stack = in(reg) top,
            entry = in(reg) entry,
            options(noreturn)
        );
    }
}

/// Runs `f` on the trampoline stack and returns to the caller's stack.
///
/// Unlike [`run_on_trampoline`] — which abandons the caller's frame for a
/// never-returning entry — this parks the boot RSP on the trampoline stack
/// itself and pops it back, so launch continues where it left off. The
/// reason it exists: stack temporaries of a big constructor must never
/// build on the bootloader's stack (its smallness already smashed live
/// frames once, and at 512 MiB an arena-sized temporary overflows into a
/// live page-table frame).
///
/// # Safety
///
/// `TRAMPOLINE_TOP` armed; boot context with interrupts masked (IF clear);
/// `f` must return with RSP at its entry value (plain ABI code does), and no
/// live reference into the trampoline stack may cross the call.
#[cfg(target_os = "none")]
unsafe fn call_on_trampoline(f: extern "sysv64" fn()) {
    let top = unsafe { *TRAMPOLINE_TOP.as_ptr() };
    // SAFETY: `top` is 16-byte aligned (`TrampolineStack` is align(16) and
    // page-sized). `top` and `f` ride PINNED caller-saved registers (rcx/rdx)
    // so `mov rax, rsp` cannot clobber either input. Parking the boot RSP on
    // the trampoline stack after `sub rsp, 8` keeps RSP 16-byte aligned at
    // `call rdx` (System V ABI) and touches no callee-saved register; `pop rax`
    // then restores the exact boot RSP without unmasking interrupts.
    unsafe {
        core::arch::asm!(
            "mov rax, rsp",     // save boot RSP (rax is caller-saved)
            "cli",              // keep the stack switch interrupt-free
            "mov rsp, rcx",     // switch to the 16-byte-aligned trampoline top
            "sub rsp, 8",       // pad so push keeps 16-byte alignment for call
            "push rax",         // park boot RSP on the trampoline stack
            "call rdx",         // f, returning with RSP at the parked slot
            "pop rax",          // recover boot RSP
            "mov rsp, rax",     // back to the boot stack (IF stays clear)
            in("rcx") top,
            in("rdx") f,
            clobber_abi("sysv64"),
        );
    }
}

/// Seeds the buddy-backed frame window on the trampoline stack (run by
/// [`call_on_trampoline`]): sol-mem's `MemArena` takes over the wave's
/// frame path from the top region's top, above every excluded frame. A
/// skipped seed is not an error — the pool remains the sole allocator.
#[cfg(target_os = "none")]
extern "sysv64" fn seed_buddy_window() {
    let window_frames = unsafe { pool_ref() }.seed_arena();
    if window_frames > 0 {
        com1_print_hex("guest: buddy window seeded, ", window_frames, " frames");
    } else {
        com1_print("guest: buddy window skipped");
    }
}

/// The two-CPU dispatch lock: the router's `Kernel::dispatch` and the
/// scheduler bookkeeping touch shared core state (port queues, the trace
/// scratch, the run queue) that was built single-CPU. One coarse lock
/// serializes kernel-side dispatch across CPUs; the tasks still overlap
/// in ring 3. Reversal: per-object locks land with real guests (M1.5+).
static DISPATCH_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "none")]
fn dispatch_lock() {
    while DISPATCH_LOCK.swap(true, core::sync::atomic::Ordering::Acquire) {
        core::hint::spin_loop();
    }
}

#[cfg(target_os = "none")]
fn dispatch_unlock() {
    DISPATCH_LOCK.store(false, core::sync::atomic::Ordering::Release);
}

/// The AP idle loop (installed via `install_ap_idle_entry`): take posted
/// work, resume that task on this CPU, and halt until the next wake IPI
/// or timer tick. Park and exit come back through the router, which
/// returns here on the idle stack — never through the BSP's trampoline
/// (a single shared stack).
#[cfg(target_os = "none")]
extern "sysv64" fn ap_host_loop(slot: usize) -> ! {
    loop {
        if let Some(task) = sol_arch::smp::ap_take_work(slot) {
            resume_task_on_ap(task, slot);
        }
        // SAFETY: the sti/hlt pair sleeps with interrupts enabled — the
        // wake IPI or the LAPIC timer exits it — and cli restores the
        // kernel's IF=0 convention. IF matters here: a park-return jumps
        // in from the router with IF=0 (SFMASK cleared it at syscall
        // entry), and without the sti every later wake IPI would pend
        // forever.
        unsafe {
            core::arch::asm!("sti", "hlt", "cli", options(nomem, nostack));
        }
    }
}

/// Resumes task `task` on AP `slot`: the AP-side mirror of the BSP pick
/// body — its own per-CPU stack switch, its own TSS RSP0, its own CR3,
/// its own current-task slot. Never returns (ring 3 takes over; the
/// task's park/exit re-enter the router, which returns to the loop).
#[cfg(target_os = "none")]
fn resume_task_on_ap(task: usize, slot: usize) -> ! {
    let (prog_frame, saved, kstack_top, exited) = {
        let driver = unsafe { driver_ref() };
        let t = driver.tasks[task].as_ref().expect("posted task exists");
        (
            t.prog_frame,
            t.saved,
            t.kstack_top,
            t.state == TaskState::Exited,
        )
    };
    // A stale mailbox entry may name a task that already exited (a post
    // races the run it names). Resuming the saved exit frame would fault
    // in ring 3; park again instead — the exit tombstone stays
    // authoritative.
    if exited {
        park_return_on_ap(slot);
    }
    // The AP's own per-CPU stack switch: the syscall stub lands here.
    // SAFETY: the bank is this AP's exclusively-owned per-CPU area.
    unsafe {
        (*sol_arch::smp::AP_PER_CPU[slot].as_mut_ptr()).kernel_stack_top = kstack_top;
    }
    // SAFETY: the AP's own TSS bank; IF is clear in the kernel.
    unsafe {
        sol_arch::gdt::set_ap_tss_rsp0(slot, kstack_top);
    }
    // The block I/O reads/writes the ACTIVE space's program frame through
    // HHDM — per-CPU, or two CPUs dispatching concurrently would write
    // each other's program pages.
    sol_arch::smp::set_prog_frame(prog_frame);
    sol_arch::smp::set_current_task(task);
    // The task is resident here now: the pick loop's post loop must not
    // re-post it behind a running exit (see the Running variant's doc).
    {
        let driver = unsafe { driver_ref() };
        if let Some(Some(t)) = driver.tasks.get_mut(task) {
            t.state = TaskState::Running;
        }
    }
    let space = unsafe { driver_ref() }.tasks[task]
        .as_ref()
        .expect("posted task exists")
        .space
        .as_ref()
        .expect("task space");
    // SAFETY: the task's tables were built at setup; the previous CR3 is
    // the kernel root (restored at park-return).
    unsafe {
        space.activate();
        enter_user(&saved);
    }
}

/// The AP park/exit return: abandon the router's frame (the parked task
/// resumes fresh from its saved frame; an exited task never resumes) and
/// restart the AP loop on its own idle stack. A plain jump without the
/// RSP reset would march the loop's frame deeper down the task's kernel
/// stack every park until it overflowed.
#[cfg(target_os = "none")]
fn park_return_on_ap(slot: usize) -> ! {
    let idle_top = sol_arch::smp::ap_idle_stack_top(slot);
    // SAFETY: the switch starts the loop at its entry on a fresh stack;
    // nothing on the abandoned frame is referenced again.
    unsafe {
        core::arch::asm!(
            "mov rsp, {top}",
            "mov rdi, {slot}",
            "jmp {loop_fn}",
            top = in(reg) idle_top,
            slot = in(reg) slot,
            loop_fn = in(reg) ap_host_loop as *const () as usize,
            options(noreturn)
        );
    }
}

/// Answers one syscall on the trampoline stack and returns.
///
/// The 16 KiB guest kernel stacks cannot host `Kernel::dispatch`'s debug
/// frame — the first scripts answered on the guest stack and its depth
/// smashed the frame pool below. Every switch starts from the top: the
/// chains a switch suspends there (the previous answer, the finish path
/// before `enter_user`) are dead by construction — `enter_user` never
/// returns, and a finished task never resumes.
///
/// # Safety
///
/// `TRAMPOLINE_TOP` armed; single CPU, interrupts masked.
#[cfg(target_os = "none")]
unsafe fn dispatch_on_trampoline(
    frame: *mut TrapFrame,
    answer: extern "sysv64" fn(*mut TrapFrame),
) {
    // PER-SLOT dispatch stacks: two CPUs sharing ONE dispatch stack would
    // overwrite each other's frames mid-dispatch — every guest syscall comes
    // through here, on whichever CPU ran the task. AP slot N (1..MAX_AP_BANKS)
    // dispatches from its `AP_DISPATCH_SLICE` (64 KiB) carved from the BOTTOM
    // (top = base + N * slice); the BSP keeps `BSP_TRAMPOLINE_SIZE` (128 KiB)
    // above the AP slices up to `TRAMPOLINE_TOP`.
    let slot = sol_arch::smp::this_cpu_slot();
    let top = if slot == 0 {
        unsafe { *TRAMPOLINE_TOP.as_ptr() }
    } else {
        let base = core::ptr::addr_of!(TRAMPOLINE_STACK) as u64;
        base + (slot as u64) * (AP_DISPATCH_SLICE as u64)
    };
    // The arm at launch is the only writer; a zero here means it never
    // landed, and the switch below would push at RSP - 8 = -8. Refuse
    // loudly instead of triple-faulting.
    if top == 0 {
        com1_print("guest FAIL: the trampoline top was never armed");
        crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
    }
    // SAFETY: the round trip restores RSP; `clobber_abi("C")` covers the
    // SAFETY: the round trip parks RSP in R12 (callee-saved across the
    // SysV call, so the callee preserves it); `clobber_abi("C")` covers
    // the call's caller-saved clobbers; the callee reads only
    // kernel-owned memory.
    unsafe {
        core::arch::asm!(
            "mov r12, rsp",
            "mov rsp, {top}",
            "call {answer}",
            "mov rsp, r12",
            top = in(reg) top,
            answer = in(reg) answer,
            in("rdi") frame,
            out("r12") _,
            clobber_abi("C"),
        );
    }
}

/// The syscall answer, trampoline side: build SysArgs, dispatch, write
/// the results back into the guest's block.
#[cfg(target_os = "none")]
extern "sysv64" fn answer_syscall(frame: *mut TrapFrame) {
    // SAFETY: the caller is the entry stub's dispatch switch; the frame
    // it built is alive and exclusively ours on the boot CPU.
    unsafe {
        answer_syscall_impl(&mut *frame);
    }
}

/// Serial line out. Recreates the UART each call: the router runs on
/// kernel stacks the boot logger does not own, and COM1 init is
/// idempotent.
#[cfg(target_os = "none")]
fn com1_print(line: &str) {
    use core::fmt::Write as _;
    use sol_arch::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};
    // SAFETY: ring 0, single CPU, interrupts masked — exclusive COM1 use.
    if let Some(io) = unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }
        && let Some(mut serial) = Uart16550::new(COM1_PORT, io)
    {
        let _ = writeln!(serial, "{line}");
    }
}

/// Renders `value` as decimal into `buf`, returning the used slice.
#[cfg(target_os = "none")]
fn decimal(mut value: u64, buf: &mut [u8; 20]) -> &[u8] {
    if value == 0 {
        buf[0] = b'0';
        return &buf[..1];
    }
    let mut end = buf.len();
    while value > 0 {
        end -= 1;
        buf[end] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    &buf[end..]
}

/// `a ++ hex(n) ++ b` on one serial line (diagnostic).
#[cfg(target_os = "none")]
fn com1_print_hex(a: &str, n: u64, b: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digits = [0u8; 16];
    let mut at = 16usize;
    let mut v = n;
    if v == 0 {
        at -= 1;
        digits[at] = b'0';
    }
    while v > 0 {
        at -= 1;
        digits[at] = HEX[(v & 0xf) as usize];
        v >>= 4;
    }
    let mut out = [0u8; 160];
    let mut pos = 0usize;
    for part in [a.as_bytes(), &digits[at..], b.as_bytes()] {
        out[pos..pos + part.len()].copy_from_slice(part);
        pos += part.len();
    }
    let line = core::str::from_utf8(&out[..pos]).unwrap_or("guest: log line lost");
    com1_print(line);
}

/// `a ++ decimal(n) ++ b` on one serial line.
#[cfg(target_os = "none")]
fn com1_print_num(a: &str, n: u64, b: &str) {
    let mut digits = [0u8; 20];
    let number = decimal(n, &mut digits);
    let mut out = [0u8; 160];
    let mut at = 0usize;
    for part in [a.as_bytes(), number, b.as_bytes()] {
        out[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
    let line = core::str::from_utf8(&out[..at]).unwrap_or("guest: log line lost");
    com1_print(line);
}

/// Mutable aliases into the guest wave's `SyncCell` statics. The
/// per-CPU lint reads `&'static mut` as a bare `static mut`, so the
/// shared-mutability marker lives on the alias lines (the exclusivity
/// invariant is boot-CPU-only access, documented on each accessor).
type KernelMut = &'static mut sol_core::kernel::Kernel; // ALLOW-STATIC-MUT: &mut into a SyncCell static; boot-CPU exclusivity is the invariant
#[cfg(target_os = "none")]
type PoolMut = &'static mut FramePool; // ALLOW-STATIC-MUT: &mut into a SyncCell static; boot-CPU exclusivity is the invariant
#[cfg(target_os = "none")]
type DriverMut = &'static mut Driver; // ALLOW-STATIC-MUT: &mut into a SyncCell static; boot-CPU exclusivity is the invariant
#[cfg(target_os = "none")]
type TasksMut = &'static mut [Option<GuestTask>]; // ALLOW-STATIC-MUT: &mut into a SyncCell static; boot-CPU exclusivity is the invariant

/// Kernel and pool accessors for the router and driver.
///
/// # Safety
///
/// The statics are initialized before the first guest enters and accessed
/// only from the boot CPU with interrupts masked.
#[cfg(target_os = "none")]
unsafe fn kernel_ref() -> KernelMut {
    assert!(
        KERNEL_ARMED.load(core::sync::atomic::Ordering::Acquire),
        "kernel booted"
    );
    // SAFETY: initialized in `guest_main`, never moved after.
    unsafe { &mut *GUEST_KERNEL.as_mut_ptr() }
}

/// # Safety
///
/// As [`kernel_ref`].
#[cfg(target_os = "none")]
unsafe fn pool_ref() -> PoolMut {
    assert!(
        POOL_ARMED.load(core::sync::atomic::Ordering::Acquire),
        "frame pool armed"
    );
    // SAFETY: initialized in `launch`, never moved after.
    unsafe { &mut *FRAME_POOL.as_mut_ptr() }
}

/// Driver access.
///
/// # Safety
///
/// Initialized in `guest_main`; accessed only on the boot CPU.
#[cfg(target_os = "none")]
unsafe fn driver_ref() -> DriverMut {
    if !DRIVER_ARMED.load(core::sync::atomic::Ordering::Acquire) {
        let slot: u64;
        // SAFETY: GS:16 holds this CPU's bank slot in KernelPerCpu.
        unsafe {
            core::arch::asm!("mov {v}, gs:16", v = out(reg) slot, options(readonly, nostack, preserves_flags));
        }
        panic!("driver armed (cpu slot {})", slot);
    }
    // SAFETY: initialized in `guest_main`.
    unsafe { &mut *DRIVER.as_mut_ptr() }
}

// The guest payload's entry symbol and end (see the global assembly at
// the bottom of this file).
#[cfg(target_os = "none")]
unsafe extern "C" {
    static sol_guest_payload: u8;
    static sol_guest_payload_end: u8;
    static sol_guest_bench_payload: u8;
    static sol_guest_bench_payload_end: u8;
    static sol_guest_pingpong_payload: u8;
    static sol_guest_pingpong_payload_end: u8;
    // Linker script span symbols (see linker-x86_64.ld): the virtual
    // bounds of the loaded image, used with Limine's load base to keep
    // the frame pool off the kernel's own physical frames.
    static __image_start: u8;
    static __image_end: u8;
}

/// Seeds one handle from the parent's table into the guest child's table
/// (rights may be narrowed on the way across) — the only way authority
/// crosses a table boundary.
#[cfg(target_os = "none")]
fn seed_child(
    kernel: &mut sol_core::kernel::Kernel,
    source: sol_core::handle::Handle,
    child: sol_core::kernel::Caller,
    rights: u64,
) -> Result<(), &'static str> {
    let parent = {
        let driver = unsafe { driver_ref() };
        driver.parent
    };
    let mut args = sol_core::dispatch::SysArgs::new()
        .with_handle(0, source)
        .with_rights_request(rights);
    kernel
        .dispatch(parent, sol_abi::syscall::handle_duplicate::ID, &mut args)
        .map_err(|_| "the parent's derivation refused")?;
    let copy = args
        .produced()
        .first()
        .copied()
        .flatten()
        .ok_or("the derivation produced nothing")?;
    let flying = kernel
        .transfer_out(parent.process, copy)
        .map_err(|_| "the copy would not transfer")?;
    kernel
        .transfer_in(child.process, flying)
        .map_err(|_| "the child could not receive")?;
    Ok(())
}

/// Spawns the guest child (a process with one thread) from the parent,
/// returning its caller and the two parent-side handles.
#[cfg(target_os = "none")]
fn spawn_guest(
    kernel: &mut sol_core::kernel::Kernel,
) -> Result<
    (
        sol_core::kernel::Caller,
        sol_core::handle::Handle,
        sol_core::handle::Handle,
        sol_core::handle::Handle,
    ),
    &'static str,
> {
    let parent = {
        let driver = unsafe { driver_ref() };
        driver.parent
    };
    let root_job = sol_core::handle::Handle::from_raw(0, 1);
    let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, root_job);
    if kernel
        .dispatch(parent, sol_abi::syscall::process_create::ID, &mut args)
        .is_err()
    {
        return Err("process_create refused");
    }
    let child_proc = args
        .produced()
        .first()
        .copied()
        .flatten()
        .ok_or("no process handle")?;
    let child_vmar = args
        .produced()
        .get(1)
        .copied()
        .flatten()
        .ok_or("no vmar handle")?;
    let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, child_proc);
    if kernel
        .dispatch(parent, sol_abi::syscall::thread_create::ID, &mut args)
        .is_err()
    {
        return Err("thread_create refused");
    }
    let child_thread = args
        .produced()
        .first()
        .copied()
        .flatten()
        .ok_or("no thread handle")?;

    let child_process = kernel
        .resolve_handle(parent.process, child_proc)
        .map_err(|_| "the child process handle does not resolve")?
        .2
        .ok_or("the child process is unnamed")?;
    let child_thread_id = kernel
        .resolve_handle(parent.process, child_thread)
        .map_err(|_| "the child thread handle does not resolve")?
        .2
        .ok_or("the child thread is unnamed")?;
    let _ = child_vmar;

    Ok((
        sol_core::kernel::Caller {
            process: child_process,
            thread: child_thread_id,
        },
        child_proc,
        child_vmar,
        child_thread,
    ))
}

/// Kernel-side setup of script `idx`: spawns the guest child and
/// pre-arranges its table through the public surface. Returns the script
/// name on success.
///
/// Every failure fails the boot: an escape that cannot be staged is not a
/// green verdict.
#[cfg(target_os = "none")]
fn setup_script(idx: usize) -> Result<&'static str, &'static str> {
    use sol_abi::syscall as sc;
    use sol_abi::{ObjType, Rights};

    let kernel = unsafe { kernel_ref() };
    let (name, kind, script) = {
        let driver = unsafe { driver_ref() };
        let script = &driver.scripts[idx];
        (script.name, script.kind, script.count)
    };
    let _ = script;

    // The sched run builds its own tasks (one child + space per task
    // spec) — the generic single-child spawn below does not apply.
    if kind == ScriptKind::Sched {
        return sched_setup(kernel, idx);
    }
    if kind == ScriptKind::Ipc {
        return ipc_setup(kernel, idx);
    }

    let (child_caller, child_proc, child_vmar, child_thread) = spawn_guest(kernel)?;
    {
        let driver = unsafe { driver_ref() };
        driver.child = Some(child_caller);
        driver.child_proc_handle = Some(child_proc);
        driver.child_vmar_handle = Some(child_vmar);
        driver.child_thread_handle = Some(child_thread);
    }

    match name {
        // forge / beyond / type_confusion / control: nothing pre-arranged;
        // the child acts on nothing (type_confusion's channel is created
        // by the guest itself — the confusion is the point). The bench
        // spawns only: its syscalls are forged-handle refusals, so the
        // caller's table content is irrelevant.
        "forge" | "beyond" | "type_confusion" | "control" | "syscall bench" => {}

        // unowned: a fixture process (also spawned through the surface)
        // holds an event; the child uses the fixture's raw value.
        "unowned" => {
            let parent = unsafe { driver_ref().parent };
            let (fixture, f_proc, f_vmar, f_thread) =
                spawn_guest(kernel).map_err(|_| "the fixture spawn refused")?;
            let mut args = sol_core::dispatch::SysArgs::new();
            kernel
                .dispatch(fixture, sc::event_create::ID, &mut args)
                .map_err(|_| "the fixture's event refused")?;
            {
                let driver = unsafe { driver_ref() };
                driver.fixture_handles = Some([f_proc, f_vmar, f_thread]);
                driver.fixture = Some(fixture.process);
            }
            // The fixture's event is at its slot 0, generation 1 — the
            // value the child will forge is exactly raw_handle(0, 1), and
            // the child's OWN table is empty, so the refusal is an
            // unowned-table refusal.
            let _ = parent;
        }

        // stale / rights_missing: the child owns an event at slot 0.
        "stale" | "rights_missing" => {
            let child = unsafe {
                driver_ref()
                    .child
                    .expect("the guest child caller was just set")
            };
            let mut args = sol_core::dispatch::SysArgs::new();
            kernel
                .dispatch(child, sc::event_create::ID, &mut args)
                .map_err(|_| "the child's event refused")?;
        }

        // transfer: nothing pre-arranged — the guest builds its own
        // event, narrows a copy without TRANSFER, and tries to send it.
        "transfer" => {}

        // quota: the child's table is pre-filled to the bound with its own
        // events (sixteen mints; the next creation refuses at the bound).
        "quota" => {
            let child = unsafe {
                driver_ref()
                    .child
                    .expect("the guest child caller was just set")
            };
            for i in 0..16 {
                let mut args = sol_core::dispatch::SysArgs::new();
                if let Err(err) = kernel.dispatch(child, sc::event_create::ID, &mut args) {
                    let _ = (i, err);
                    return Err("the pre-fill refused early");
                }
            }
        }

        // state: the parent starts the child's thread (the guest's
        // subsequent start refuses), and the child holds a handle to that
        // very thread at slot 0.
        "state" => {
            let parent = unsafe { driver_ref().parent };
            let child = unsafe {
                driver_ref()
                    .child
                    .expect("the guest child caller was just set")
            };
            let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, child_thread);
            kernel
                .dispatch(parent, sc::thread_start::ID, &mut args)
                .map_err(|_| "the parent's start refused")?;
            let thread_rights = ObjType::THREAD.vocabulary().bits();
            seed_child(kernel, child_thread, child, thread_rights)?;
        }

        // unmap: the derived chain is built in the child's table, then the
        // root is revoked before the guest ever runs.
        "unmap" => {
            let parent = unsafe { driver_ref().parent };
            let child = unsafe {
                driver_ref()
                    .child
                    .expect("the guest child caller was just set")
            };
            let root_job = sol_core::handle::Handle::from_raw(0, 1);
            let narrowed = ObjType::JOB.vocabulary().bits()
                & (Rights::DUPLICATE.bits()
                    | Rights::TRANSFER.bits()
                    | Rights::JOB_CREATE_JOB.bits());
            seed_child(kernel, root_job, child, narrowed)?;

            // The child derives the chain: slot 1 and slot 2, both at
            // generation 1 (a fresh table).
            let h0 = sol_core::handle::Handle::from_raw(0, 1);
            let mut args = sol_core::dispatch::SysArgs::new()
                .with_handle(0, h0)
                .with_rights_request(narrowed);
            kernel
                .dispatch(child, sc::handle_duplicate::ID, &mut args)
                .map_err(|_| "the first derivation refused")?;
            let c1 = args
                .produced()
                .first()
                .copied()
                .flatten()
                .ok_or("no chain copy")?;
            let mut args = sol_core::dispatch::SysArgs::new()
                .with_handle(0, c1)
                .with_rights_request(Rights::JOB_CREATE_JOB.bits());
            kernel
                .dispatch(child, sc::handle_duplicate::ID, &mut args)
                .map_err(|_| "the second derivation refused")?;
            let _c2 = args
                .produced()
                .first()
                .copied()
                .flatten()
                .ok_or("no chain grandchild")?;

            // Revoke the root: the whole chain dies with it (the guest
            // proves the deaths through the surface).
            kernel
                .revoke(parent.process, root_job)
                .map_err(|_| "the revoke refused")?;
        }

        _other => return Err("the setup table has no arm for this script"),
    }
    Ok(name)
}

/// The syscall router: the stub calls this on every guest syscall.
///
/// The block pointer RDI names is validated against the program page's
/// step region, and the block is read through the HHDM alias of the
/// program frame — never through the guest pointer (SMAP keeps the
/// direct path illegal; the alias is kernel-owned memory by construction).
///
/// # Safety contract (as `extern "sysv64"`)
///
/// Called only by the entry stub with a valid frame pointer; the guest
/// statics are armed; single CPU, interrupts masked.
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
pub extern "sysv64" fn sol_syscall_router(frame: &mut TrapFrame) {
    // Thin on purpose: the 16 KiB guest kernel stack hosts only the stub's
    // frame saves and this validation. `Kernel::dispatch` runs on the
    // trampoline (see `dispatch_on_trampoline`).
    let block_va = frame.rdi;
    let base = 0x0050_0000 + (HEADER_QWORDS * 8) as u64;
    let region_end = base + (MAX_STEPS * BLOCK_SIZE) as u64;
    let block_size = BLOCK_SIZE as u64;
    // The pointer must name a step boundary inside the program page — or
    // exactly the built-in runaway exit block (the payload's clean
    // termination for a script that runs past its steps).
    let exit_block_va = 0x0050_0000 + EXIT_BLOCK_OFFSET as u64;
    let at_exit_block = block_va == exit_block_va;
    let step_aligned =
        block_va >= base && block_va < region_end && (block_va - base) % block_size == 0;
    if (!step_aligned && !at_exit_block) || (at_exit_block && block_va % 8 != 0) {
        com1_print_hex("guest FAIL: syscall block pointer ", block_va, "");
        fail_and_advance();
    }

    // SAFETY: the router was called by the entry stub with the frame it
    // built; the trampoline answers and returns without unwinding.
    unsafe {
        dispatch_on_trampoline(frame, answer_syscall);
    }
}

/// The trampoline-side body of [`sol_syscall_router`]: block decode,
/// dispatch, write-back, and the end-of-task switch.
#[cfg(target_os = "none")]
fn answer_syscall_impl(frame: &mut TrapFrame) {
    let id = frame.rax as u32;
    let block_va = frame.rdi;
    // The pointer names either a step boundary inside the program page or
    // the built-in runaway exit block — decode the offset from the
    // pointer itself (the exit block shares the page but not the
    // 208-byte step grid).
    let exit_block_va = 0x0050_0000 + EXIT_BLOCK_OFFSET as u64;
    let is_exit_block = block_va == exit_block_va;
    let block_offset = if is_exit_block {
        EXIT_BLOCK_OFFSET
    } else {
        let base = 0x0050_0000 + (HEADER_QWORDS * 8) as u64;
        HEADER_QWORDS * 8 + (((block_va - base) / (BLOCK_SIZE as u64)) as usize) * BLOCK_SIZE
    };
    // The runaway exit block is not a script step: nothing is recorded.
    let step_index = if is_exit_block {
        usize::MAX
    } else {
        ((block_va - (0x0050_0000 + (HEADER_QWORDS * 8) as u64)) / (BLOCK_SIZE as u64)) as usize
    };

    // The CALLER and the program frame are PER-CPU: two CPUs dispatching
    // concurrently must each read their own task's identity and their own
    // program frame through the HHDM alias (a shared scratch would make
    // one CPU write the other's program page). The sched path derives
    // both from the per-CPU task index; the escape path keeps the driver
    // scratch (it never leaves the BSP).
    let (caller, prog_frame) = match sol_arch::smp::current_task() {
        Some(task) => {
            let driver = unsafe { driver_ref() };
            let t = driver.tasks[task].as_ref().expect("current task exists");
            (t.caller, t.prog_frame)
        }
        None => {
            let driver = unsafe { driver_ref() };
            (driver.child.expect("a guest is running"), driver.prog_frame)
        }
    };
    let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
    let page = hhdm + prog_frame;
    let block_addr = page + block_offset as u64;

    // The in-section: id, handles, words, rights, payload_len, payload.
    //
    // SAFETY: `block_addr` names validated bounds of the program frame the
    // driver owns; the read is a plain kernel-memory load.
    let block = unsafe { core::ptr::read_unaligned(block_addr as *const SyscallBlock) };
    if (block.id as u32) != id {
        com1_print_num("guest FAIL: RAX ", u64::from(id), "");
        com1_print_hex("  block id ", block.id, "");
        com1_print_hex("  block va ", block_va, "");
        com1_print("guest FAIL: RAX and the block disagree on the syscall id");
        fail_and_advance();
    }

    let mut args = sol_core::dispatch::SysArgs::new();
    for (k, &raw) in block.handles.iter().enumerate() {
        if raw != 0 {
            // Produced-slot markers are resolved by the payload before the
            // syscall; a marker here means the interpreter is broken.
            if raw & (1 << 63) != 0 {
                com1_print("guest FAIL: unresolved produced-slot marker");
                fail_and_advance();
            }
            args = args.with_handle(
                k,
                sol_core::handle::Handle::from_raw(raw as u32, (raw >> 32) as u32),
            );
        }
    }
    for (k, &word) in block.words.iter().enumerate() {
        args = args.with_word(k, word);
    }
    args = args.with_rights_request(block.rights_request);
    if block.payload_len != 0 {
        // Bulk payloads cross by copy in a later slice; this boundary
        // refuses them rather than silently truncating.
        let err = sol_abi::ARGUMENT_INVALID_FIELD.with_detail(u64::from(block.payload_len) as u32);
        let encoded = encode_ret(Err(err));
        frame.rax = encoded;
        write_back(block_addr, encoded, &[0; 4]);
        return;
    }

    dispatch_lock();
    let result = {
        let kernel = unsafe { kernel_ref() };
        kernel.dispatch(caller, id, &mut args)
    };
    let encoded = encode_ret(result);
    let produced_raw: [u64; 4] = core::array::from_fn(|k| {
        args.produced()
            .get(k)
            .copied()
            .flatten()
            .map(|h| ((u64::from(h.generation())) << 32) | u64::from(h.index()))
            .unwrap_or(0)
    });
    frame.rax = encoded;
    write_back(block_addr, encoded, &produced_raw);
    // Record the authoritative return for this step.
    {
        let driver = unsafe { driver_ref() };
        if step_index < MAX_STEPS {
            driver.trace[step_index] = encoded;
        }
    }

    // ---- sched-script dispatch points ----
    // The sched script's tasks are switched by the scheduler on the
    // trampoline; the three outcomes are park (blocking arm refused to
    // complete), exit (process_exit), and wake (a wake list named parked
    // threads). The escape/bench path below is unchanged.
    // The sched run answers on whichever CPU runs the task: the current
    // task index is PER-CPU (installed at every pick/resume). Kernel-mode
    // GS reads are safe here — the syscall entry stub swapped GS.
    let sched_task = sol_arch::smp::current_task();
    if let Some(task) = sched_task {
        let on_ap = sol_arch::smp::this_cpu_slot() != 0;
        // The answer words are the KERNEL's only after a successful
        // dispatch: a refusal leaves `args` holding the guest's own block
        // words, so every scheduler decision below (wake, delivered, park,
        // exit) is gated on success — a refused call never steers
        // scheduling, however the guest authors its block.
        let answered = result.is_ok();
        // Wake lists: port_queue (words[3] = count, [0..3] = ids) and
        // futex_wake (same shape) name the threads to mark Ready.
        if answered
            && (id == sol_abi::syscall::port_queue::ID || id == sol_abi::syscall::futex_wake::ID)
        {
            let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
            let count = args.word(3) as usize;
            let driver = unsafe { driver_ref() };
            for slot in 0..count.min(3) {
                let woken_id = args.word(slot);
                for (task_idx, opt) in driver_tasks_mut().iter_mut().enumerate() {
                    if let Some(t) = opt {
                        if t.caller.thread.packed() == woken_id && t.state == TaskState::Parked {
                            t.state = TaskState::Ready;
                            // A PINNED task never queues: its owning AP
                            // runs it — post the work and direct the IPI
                            // at that slot (the parked AP's hlt exits).
                            if let Some(pin) = driver.ap_pin[task_idx] {
                                sol_arch::smp::ap_post_work(pin, task_idx);
                                // SAFETY: the pin names a live, started AP.
                                unsafe {
                                    let _ = sol_arch::smp::wake_ap_slot(hhdm, pin);
                                }
                                continue;
                            }
                            // The woken task rejoins the run queue; its
                            // accrued vruntime rides the record.
                            if let Some(record) = t.sched.take() {
                                let driver = unsafe { driver_ref() };
                                // BORE wake: ramp + position, then the
                                // plain refusal rules.
                                let now = driver
                                    .sched_ticks
                                    .fetch_add(1, core::sync::atomic::Ordering::Acquire)
                                    + 1;
                                if driver.queue.insert_wake(record, now).is_err() {
                                    t.state = TaskState::Exited;
                                    driver.failed = true;
                                }
                                // The WAKER runs on this CPU: when that is
                                // an AP and the wakee is a BSP task, the
                                // BSP is parked in the pick loop's hlt —
                                // the kernel's LAPIC timer never fires
                                // under IF=0, so only this directed IPI
                                // can wake its wait.
                                if on_ap {
                                    // SAFETY: slot 0 is the live BSP.
                                    unsafe {
                                        let _ = sol_arch::smp::wake_ap_slot(hhdm, 0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Return normally: the waker sysretqs back and keeps running.
            dispatch_unlock();
            return;
        }
        // Delivered evidence: a completed port_wait records the key it
        // popped — the FIFO order IS the verdict data.
        if answered && id == sol_abi::syscall::port_wait::ID && args.word(2) == 0 {
            let key = args.word(0);
            for opt in driver_tasks_mut() {
                if let Some(t) = opt {
                    if t.caller.thread.packed() == caller.thread.packed() {
                        if t.delivered_len < t.delivered.len() {
                            t.delivered[t.delivered_len] = key;
                            t.delivered_len += 1;
                        }
                    }
                }
            }
        }
        // Park: a blocking arm that did not complete (`word(2)` is the
        // arms' parked flag on their success paths — the driver-authored
        // blocks never carry a pre-set word(2), so a refused call gated
        // out above can never park spuriously). The saved frame REWINDS
        // onto the syscall instruction — the kernel's parked thread
        // re-calls port_wait on resume (its documented semantic), which is
        // what delivers the packet once one is queued. The rewind cannot
        // wrap or escape the guest half: the only executable user page is
        // the kernel-copied code page at 0x0040_0000, so user_rip >=
        // 0x0040_0002 whenever it can be rewound.
        let parked = answered
            && (id == sol_abi::syscall::port_wait::ID || id == sol_abi::syscall::futex_wait::ID)
            && args.word(2) == 1;
        if parked {
            {
                let driver = unsafe { driver_ref() };
                let mut saved = *frame;
                saved.user_rip -= 2; // the 2-byte `syscall` instruction
                // The rewind re-executes `syscall`, whose number register is
                // RAX — but dispatch already replaced RAX with the answer
                // (0 for a bare park). Restore the id so the re-call names
                // the same syscall; the block still carries its handles.
                saved.rax = u64::from(id);
                if let Some(Some(t)) = driver.tasks.get_mut(task) {
                    t.saved = saved;
                    t.trace = driver.trace;
                    t.state = TaskState::Parked;
                    // The task's EEVDF record already rides on it (the pick
                    // moved it off the queue); a parked task is not queued.
                    // Stamp the block tick: the wake measures the sleep
                    // length against it for the BORE burst ramp.
                    let now = driver
                        .sched_ticks
                        .fetch_add(1, core::sync::atomic::Ordering::Acquire)
                        + 1;
                    if let Some(record) = t.sched.take() {
                        t.sched = Some(record.mark_blocked_at(now));
                    }
                }
            }
            if on_ap {
                // The AP has no pick loop: back to its idle stack; the
                // posted wake IPI drives it. NEVER the BSP's trampoline —
                // one shared stack, two CPUs.
                dispatch_unlock();
                park_return_on_ap(sol_arch::smp::this_cpu_slot());
            }
            dispatch_unlock();
            // SAFETY: trampoline top armed at launch; the park chain
            // abandons this stack exactly like the exit path.
            unsafe {
                run_on_trampoline(sched_pick_trampoline);
            }
        }
        // Exit: this task's life is over — but only if the kernel granted
        // it; a refused exit leaves the task running.
        if answered && id == sol_abi::syscall::process_exit::ID {
            {
                let driver = unsafe { driver_ref() };
                if let Some(Some(t)) = driver.tasks.get_mut(task) {
                    t.saved = *frame;
                    t.trace = driver.trace;
                    t.state = TaskState::Exited;
                    // The record is not re-queued: an exited task never
                    // runs again (it drops with the task record).
                }
            }
            if on_ap {
                // The AP cannot run the finish path (the trampoline and
                // the serial verdict are the BSP's): back to the idle
                // loop. The BSP's pick loop tears AP-exited tasks down
                // before the verdict.
                dispatch_unlock();
                park_return_on_ap(sol_arch::smp::this_cpu_slot());
            }
            dispatch_unlock();
            // SAFETY: trampoline top armed at launch.
            unsafe {
                run_on_trampoline(sched_finish_task_trampoline);
            }
        }
        // Otherwise: return normally — the stub sysretqs back.
        dispatch_unlock();
        return;
    }

    dispatch_unlock();
    if id == sol_abi::syscall::process_exit::ID {
        // The guest ended its life. Everything from the verdict through
        // the next entry runs on the trampoline; the guest kernel stack
        // this router sat on is abandoned and re-armed fresh by the next
        // script's setup.
        //
        // SAFETY: trampoline top armed at launch.
        unsafe {
            run_on_trampoline(finish_script);
        }
    }
    // Otherwise: return normally — the stub sysretqs back to the guest.
}

/// Writes the return and produced handles back into the guest's block.
#[cfg(target_os = "none")]
fn write_back(block_addr: u64, ret: u64, produced: &[u64; 4]) {
    // SAFETY: `block_addr` names validated bounds of the program frame the
    // driver owns; the fields sit inside the block the payload points at.
    unsafe {
        core::ptr::write_unaligned((block_addr + BLOCK_IN_BYTES as u64) as *mut u64, ret);
        for (k, &raw) in produced.iter().enumerate() {
            core::ptr::write_unaligned(
                (block_addr + (BLOCK_PRODUCED_OFFSET + k * 8) as u64) as *mut u64,
                raw,
            );
        }
    }
}

/// Verifies the finished script's trace, prints its verdict, tears the
/// task down, and advances — ON THE TRAMPOLINE (see the router).
#[cfg(target_os = "none")]
extern "sysv64" fn finish_script() -> ! {
    let idx = {
        let driver = unsafe { driver_ref() };
        driver.next
    };
    let (name, kind, count, expects) = {
        let driver = unsafe { driver_ref() };
        let script = &driver.scripts[idx];
        (script.name, script.kind, script.count, script.expects)
    };
    // Back to the kernel's own translation before anything the guest
    // owned is freed: tearing down the ACTIVE address space would be a
    // use-after-free on every following instruction fetch.
    let kernel_cr3 = unsafe { driver_ref() }.kernel_cr3;
    if AddressSpace::current_cr3() != kernel_cr3 {
        // Back to the kernel's own translation FIRST — activating the
        // guest's space here (as a first draft did) would leave the CPU
        // translating through tables the teardown is about to free, and
        // the next setup would fault reading through the half-zeroed
        // root. No references into the guest's user pages are held
        // across this point.
        //
        // SAFETY: `kernel_cr3` is the running kernel's original root,
        // captured before the first guest ever activated.
        unsafe {
            AddressSpace::activate_cr3(kernel_cr3);
        }
        let space = unsafe { driver_ref() }.space.take();
        if let Some(space) = space {
            let pool = unsafe { pool_ref() };
            if let Err(_err) = space.teardown(pool) {
                com1_print("guest FAIL: address-space teardown leaked");
                let driver = unsafe { driver_ref() };
                driver.failed = true;
            }
        }
    }
    if kind == ScriptKind::Bench {
        // The measurement run: read the payload's cycle samples through
        // the HHDM alias of the samples frame, compute the distribution,
        // print it. Nothing is gated on the values — the boot harness
        // (bench_syscall.py) consumes them, and only on KVM runs.
        let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
        let samples_frame = unsafe { driver_ref() }.samples_frame;
        let mut samples = [0u64; SAMPLES_COUNT];
        for (i, sample) in samples.iter_mut().enumerate() {
            // SAFETY: the samples array is within the bench frame.
            *sample = unsafe {
                core::ptr::read_unaligned((hhdm + samples_frame + (i * 8) as u64) as *const u64)
            };
        }
        let stats = sample_stats(&samples);
        com1_print_num("syscall bench (cycles): n=", u64::from(stats.n), "");
        com1_print_num("  min=", stats.min, "");
        com1_print_num("  p50=", stats.p50, "");
        com1_print_num("  p90=", stats.p90, "");
        com1_print_num("  p99=", stats.p99, "");
        com1_print_num("  max=", stats.max, "");
        com1_print_num("  mean=", stats.mean, "");
        // No ns conversion here: qemu64/KVM exposes no TSC-frequency leaf
        // (0x15 absent, 0x40000010 zero). bench_syscall.py derives the
        // host TSC frequency from its own Linux run (cycles ÷ ns) and
        // converts this table; cycles are the comparison currency.
    } else {
        // The authoritative trace is the kernel-side record; the guest's
        // copy in its program page is diagnostic only.
        let results = unsafe { driver_ref() }.trace;

        let verdict = verify_trace(&results[..MAX_STEPS], &expects[..count]);
        match verdict {
            Ok(()) => print_verdict(idx, name),
            Err((step, reason)) => {
                com1_print_num("guest FAIL: script ", idx as u64, " step verdict");
                com1_print_num("  step ", step as u64, "");
                com1_print(reason);
                for (i, &got) in results.iter().enumerate() {
                    if got != 0 {
                        com1_print_num("  results[", i as u64, "] =");
                        com1_print_hex("    ", got, "");
                        let wire = got as i64 as i32;
                        if wire < 0 {
                            let packed = (-wire) as u32;
                            com1_print_num("    domain ", u64::from(packed >> 16), "");
                            com1_print_num("    code ", u64::from(packed & 0xffff), "");
                        }
                    }
                }
                let driver = unsafe { driver_ref() };
                driver.failed = true;
            }
        }
    }

    // Tear down: the core's child is tombstoned by its own process_exit;
    // the parent-side handles are closed so the initial table stays
    // bounded across scripts. (The address space was already deactivated
    // and freed above, before the trace was read.)
    let (proc_handle, vmar_handle, thread_handle) = {
        let driver = unsafe { driver_ref() };
        (
            driver.child_proc_handle.take(),
            driver.child_vmar_handle.take(),
            driver.child_thread_handle.take(),
        )
    };
    // The unowned script's fixture dies with its purpose: kill it and
    // drop the parent's handles, so its EVENT object leaves the 16-slot
    // pool and its table slots return to the parent.
    let (fixture_handles, fixture) = {
        let driver = unsafe { driver_ref() };
        (driver.fixture_handles.take(), driver.fixture.take())
    };
    let parent = unsafe { driver_ref().parent };
    let kernel = unsafe { kernel_ref() };
    if let Some(fixture) = fixture {
        let _ = kernel.kill_process(fixture);
    }
    let (f0, f1, f2) = match fixture_handles {
        Some([a, b, c]) => (Some(a), Some(b), Some(c)),
        _ => (None, None, None),
    };
    let named = [
        ("proc", proc_handle),
        ("vmar", vmar_handle),
        ("thread", thread_handle),
        ("fproc", f0),
        ("fvmar", f1),
        ("fthread", f2),
    ];
    for (name, handle) in named {
        let Some(handle) = handle else {
            continue;
        };
        // A close that fails here means the parent table drifted — a
        // verdict-relevant bug, not noise. drop_handle is pub(crate),
        // so the close goes through the surface like everything else.
        let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, handle);
        if kernel
            .dispatch(parent, sol_abi::syscall::handle_close::ID, &mut args)
            .is_err()
        {
            com1_print("guest FAIL: the parent's child handle would not close");
            com1_print(name);
            let driver = unsafe { driver_ref() };
            driver.failed = true;
        }
    }

    let driver = unsafe { driver_ref() };
    driver.next += 1;
    // SAFETY: the chain continues into the next guest.
    unsafe { run_next() }
}

/// Prints the verdict line on one serial line, no allocator:
/// `escape <idx> <name>: refused ok` (the boot harness asserts these).
#[cfg(target_os = "none")]
fn print_verdict(idx: usize, name: &str) {
    let mut digits = [0u8; 20];
    let number = decimal(idx as u64, &mut digits);
    let mut out = [0u8; 160];
    let mut at = 0usize;
    let push = |part: &[u8], out: &mut [u8; 160], at: &mut usize| {
        out[*at..*at + part.len()].copy_from_slice(part);
        *at += part.len();
    };
    for part in [
        b"escape ".as_slice(),
        number,
        b" ".as_slice(),
        name.as_bytes(),
        b": refused ok".as_slice(),
    ] {
        push(part, &mut out, &mut at);
    }
    let line = core::str::from_utf8(&out[..at]).unwrap_or("guest: log line lost");
    com1_print(line);
}

/// Marks the current script failed, tears nothing down (the boot is over
/// anyway), and exits red. For router-level failures before a verdict.
#[cfg(target_os = "none")]
fn fail_and_advance() -> ! {
    let driver = unsafe { driver_ref() };
    driver.failed = true;
    com1_print("M1 boots FAIL");
    crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
}

// ---------------------------------------------------------------------------
// The sched run: multi-task build + the round-robin scheduler.
// ---------------------------------------------------------------------------

/// Mutates the sched tasks (boot CPU only).
#[cfg(target_os = "none")]
fn driver_tasks_mut() -> TasksMut {
    let driver = unsafe { driver_ref() };
    driver.tasks.as_mut_slice()
}

/// Builds the sched run: two children (one per task spec), a port created
/// by the parent and seeded to each child, and a private address space per
/// task (interpreter code page, program page from the spec, stack). The
/// entry frames are built here; `sched_pick` brings each to life.
#[cfg(target_os = "none")]
fn sched_setup(
    kernel: &mut sol_core::kernel::Kernel,
    idx: usize,
) -> Result<&'static str, &'static str> {
    let result = sched_setup_inner(kernel, idx);
    if result.is_err() {
        // A partial build must not strand the frames of tasks it already
        // published: task 1's spawn can fail after task 0 is fully built.
        // Kernel CR3 is active throughout setup, so the stored spaces are
        // never the active translation and can be torn down here.
        for opt in driver_tasks_mut() {
            if let Some(t) = opt {
                if let Some(space) = t.space.take() {
                    // SAFETY: pool initialized in launch (boot CPU only).
                    let _ = space.teardown(unsafe { pool_ref() });
                }
            }
        }
    }
    result
}

fn sched_setup_inner(
    kernel: &mut sol_core::kernel::Kernel,
    idx: usize,
) -> Result<&'static str, &'static str> {
    use sol_abi::ObjType;
    use sol_abi::syscall as sc;

    let specs = sched_tasks();
    let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
    let cr3 = AddressSpace::current_cr3();

    // One port, created by the parent (id 18 = port_create).
    let mut args = sol_core::dispatch::SysArgs::new();
    kernel
        .dispatch(
            unsafe { driver_ref() }.parent,
            sc::port_create::ID,
            &mut args,
        )
        .map_err(|_| "the parent's port refused")?;
    let port = args
        .produced()
        .first()
        .copied()
        .flatten()
        .ok_or("no port handle")?;
    // Parked on the driver so the verdict can close it: the parent's
    // table stays bounded (see the child-handle discipline above).
    unsafe { driver_ref() }.sched_port = Some(port);

    for (i, spec) in specs.iter().enumerate() {
        // The child: one process + one thread per task.
        let (caller, proc_h, vmar_h, thread_h) =
            spawn_guest(kernel).map_err(|_| "the sched spawn refused")?;

        // Seed a full-right PORT copy into the child (fresh table: its
        // own slot 0, generation 1) — transfer_out splice-removes what it
        // carries, so the copy never walks back.
        let mut args = sol_core::dispatch::SysArgs::new()
            .with_handle(0, port)
            .with_rights_request(ObjType::PORT.vocabulary().bits());
        kernel
            .dispatch(
                unsafe { driver_ref() }.parent,
                sc::handle_duplicate::ID,
                &mut args,
            )
            .map_err(|_| "the port copy refused")?;
        let copy = args
            .produced()
            .first()
            .copied()
            .flatten()
            .ok_or("no port copy")?;
        let flying = kernel
            .transfer_out(unsafe { driver_ref() }.parent.process, copy)
            .map_err(|_| "the port copy would not transfer")?;
        kernel
            .transfer_in(caller.process, flying)
            .map_err(|_| "the child could not receive")?;

        // Address space: interpreter code page, program page from the
        // spec, stack page.
        // SAFETY: pool statics initialized in launch.
        let pool = unsafe { pool_ref() };
        let mut space = AddressSpace::new(hhdm, cr3, pool).map_err(|e| space_err_text(e))?;
        let mut frames = [0u64; 3];
        for frame in frames.iter_mut() {
            // SAFETY: pool initialized in launch.
            *frame = unsafe { pool_ref() }
                .alloc()
                .map_err(|_| "a task frame refused")?;
        }
        let [code_frame, prog_frame, stack_frame] = frames;

        // SAFETY: payload bytes in kernel text; the code frame is a fresh
        // pool frame through HHDM; both slices exclusive.
        unsafe {
            // The sched tasks run the interpreter payload only (no bench
            // samples page, no measurement loop).
            let start = core::ptr::addr_of!(sol_guest_payload) as usize;
            let end = core::ptr::addr_of!(sol_guest_payload_end) as usize;
            let bytes = core::slice::from_raw_parts(start as *const u8, end - start);
            let dst = space.frame_slice_mut(code_frame);
            assert!(bytes.len() <= dst.len(), "payload overflows its page");
            dst[..bytes.len()].copy_from_slice(bytes);
        }

        // Program page: header + the spec's steps.
        //
        // SAFETY: the program frame is a fresh pool frame through HHDM.
        unsafe {
            let page = space.frame_slice_mut(prog_frame);
            page.fill(0);
            page[0..8].copy_from_slice(&PROGRAM_MAGIC.to_ne_bytes());
            page[8..16].copy_from_slice(&(spec.count as u64).to_ne_bytes());
            for (j, block) in spec.steps.iter().take(spec.count).enumerate() {
                let base = HEADER_QWORDS * 8 + j * BLOCK_SIZE;
                let bytes = core::slice::from_raw_parts(
                    core::ptr::addr_of!(*block) as *const u8,
                    BLOCK_SIZE,
                );
                page[base..base + BLOCK_SIZE].copy_from_slice(bytes);
            }
        }

        // Map: code RX, program + stack RW/NX.
        let maps = [
            (0x0040_0000u64, code_frame, MapPerms::UserExec),
            (0x0050_0000, prog_frame, MapPerms::UserRw),
            (0x007f_f000, stack_frame, MapPerms::UserRw),
        ];
        for (vaddr, frame, perms) in maps {
            space
                // SAFETY: pool initialized in launch.
                .map_user(unsafe { pool_ref() }, vaddr, frame, perms)
                .map_err(|e| space_err_text(e))?;
        }

        // Kernel stack: rotating pool slots (scripts 0..10 used stacks
        // 0..10; this script's two tasks take the next free pair).
        let kstack_top = (core::ptr::addr_of!(KERNEL_STACKS) as usize
            + ((idx * 2 + i) % MAX_TASKS) * KERNEL_STACK_SIZE
            + KERNEL_STACK_SIZE) as u64;

        let saved = TrapFrame {
            rax: 0,
            rdi: 0x0050_0000,
            rsi: 0,
            rdx: 0,
            r10: 0,
            r8: 0,
            r9: 0,
            rbx: 0,
            rbp: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            user_rip: 0x0040_0000,
            user_cs: u64::from(USER_CS),
            user_rflags: USER_RFLAGS,
            user_rsp: 0x0080_0000 - 8,
            user_ss: u64::from(USER_SS),
        };

        let driver = unsafe { driver_ref() };
        // The task enters the real scheduler's run queue (M1.4): EEVDF
        // orders the picks from here on; equal weights and equal vruntimes
        // break ties by id, so bank order still decides the first pick.
        let sched_task = sol_sched::SchedTask::default_class(
            sol_sched::TaskId(i as u64),
            1, // one logical tick per run — the driver's quantum
        );
        let queued = driver.queue.insert(sched_task);
        if queued.is_err() {
            return Err("the sched run queue refused a task");
        }
        driver.tasks[i] = Some(GuestTask {
            caller,
            space: Some(space),
            prog_frame,
            kstack_top,
            saved,
            trace: [0; MAX_STEPS],
            delivered: [0; 8],
            delivered_len: 0,
            state: TaskState::Ready,
            parent_handles: [Some(proc_h), Some(vmar_h), Some(thread_h)],
            sched: None, // queued: the run queue owns the record
            samples_frame: 0,
        });
    }
    Ok(unsafe { driver_ref() }.scripts[idx].name)
}

/// Builds the IPC ping-pong run: two tasks over one port, both in the
/// native ping-pong payload. Task 0 is the prober (rdtsc-bracketed round
/// trips into its samples page); task 1 is the echoer. The port is
/// minted by the parent and seeded to each task as its slot-0 handle;
/// the program's blocks carry that handle (`raw_handle(0, 1)`).
#[cfg(target_os = "none")]
fn ipc_setup(
    kernel: &mut sol_core::kernel::Kernel,
    idx: usize,
) -> Result<&'static str, &'static str> {
    use sol_abi::ObjType;
    use sol_abi::syscall as sc;

    let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
    let cr3 = AddressSpace::current_cr3();

    // TWO ports, created by the parent: port_a is the echoer's wait
    // side (the prober sends to it), port_b the prober's. ONE port
    // cannot work — its queue would hand the prober its OWN key back
    // (the wait never parks, the prober self-pings and exits, and the
    // echoer parks forever). Both close at the verdict.
    let mut mint = |driver_port: u64| -> Result<sol_core::handle::Handle, &'static str> {
        let mut args = sol_core::dispatch::SysArgs::new();
        kernel
            .dispatch(
                unsafe { driver_ref() }.parent,
                sc::port_create::ID,
                &mut args,
            )
            .map_err(|_| "the parent's port refused")?;
        let port = args
            .produced()
            .first()
            .copied()
            .flatten()
            .ok_or("no port handle")?;
        let driver = unsafe { driver_ref() };
        if driver_port == 0 {
            driver.sched_port = Some(port);
        } else {
            driver.ipc_port_b = Some(port);
        }
        Ok(port)
    };
    let port_a = mint(0)?;
    let port_b = mint(1)?;

    for i in 0..2usize {
        let (caller, proc_h, vmar_h, thread_h) =
            spawn_guest(kernel).map_err(|_| "the ipc spawn refused")?;

        // Seed BOTH ports into the child (the sched run's seeding
        // discipline, twice): the copies land as the child's slots 0 and
        // 1 — slot 0 = port_a (the echoer's wait side), slot 1 = port_b
        // (the prober's).
        for port in [port_a, port_b] {
            let mut args = sol_core::dispatch::SysArgs::new()
                .with_handle(0, port)
                .with_rights_request(ObjType::PORT.vocabulary().bits());
            kernel
                .dispatch(
                    unsafe { driver_ref() }.parent,
                    sc::handle_duplicate::ID,
                    &mut args,
                )
                .map_err(|_| "the port copy refused")?;
            let copy = args
                .produced()
                .first()
                .copied()
                .flatten()
                .ok_or("no port copy")?;
            let flying = kernel
                .transfer_out(unsafe { driver_ref() }.parent.process, copy)
                .map_err(|_| "the port copy would not transfer")?;
            kernel
                .transfer_in(caller.process, flying)
                .map_err(|_| "the child could not receive")?;
        }

        // Address space: payload code page, program page, stack — and,
        // for the prober, the samples page.
        // SAFETY: pool statics initialized in launch.
        let pool = unsafe { pool_ref() };
        let mut space = AddressSpace::new(hhdm, cr3, pool).map_err(|e| space_err_text(e))?;
        let frame_count = if i == 0 { 4 } else { 3 };
        let mut frames = [0u64; 4];
        for frame in frames[..frame_count].iter_mut() {
            // SAFETY: pool initialized in launch.
            *frame = unsafe { pool_ref() }
                .alloc()
                .map_err(|_| "an ipc task frame refused")?;
        }
        let [code_frame, prog_frame, stack_frame, samples_frame] = frames;

        // The code page carries the native ping-pong payload.
        // SAFETY: payload bytes in kernel text; the code frame is a fresh
        // pool frame through HHDM; both slices exclusive.
        unsafe {
            let start = core::ptr::addr_of!(sol_guest_pingpong_payload) as usize;
            let end = core::ptr::addr_of!(sol_guest_pingpong_payload_end) as usize;
            let bytes = core::slice::from_raw_parts(start as *const u8, end - start);
            let dst = space.frame_slice_mut(code_frame);
            assert!(bytes.len() <= dst.len(), "payload overflows its page");
            dst[..bytes.len()].copy_from_slice(bytes);
        }

        // Program page: header (magic, count, role) + the send/wait
        // blocks, both carrying the seeded port as the child's slot-0
        // handle; the exit slot at EXIT_BLOCK_OFFSET stays zeroed — the
        // payload writes the exit id into it when it finishes.
        // SAFETY: the program frame is a fresh pool frame through HHDM.
        unsafe {
            let page = space.frame_slice_mut(prog_frame);
            page.fill(0);
            page[0..8].copy_from_slice(&PROGRAM_MAGIC.to_ne_bytes());
            page[8..16].copy_from_slice(&(SAMPLES_COUNT as u64 | ((i as u64) << 32)).to_ne_bytes());
            // Crossed pairs: the prober sends on port_a (the echoer
            // waits there) and waits on port_b; the echoer mirrors it.
            // One shared port would let a task pop its own key back.
            let (send_target, wait_on) = if i == 0 {
                (raw_handle(0, 1), raw_handle(1, 1))
            } else {
                (raw_handle(1, 1), raw_handle(0, 1))
            };
            let send = SyscallBlock::new(sc::port_queue::ID as u64).with_handle(0, send_target);
            let wait = SyscallBlock::new(sc::port_wait::ID as u64).with_handle(0, wait_on);
            for (at, block) in [(PP_SEND_OFFSET, &send), (PP_WAIT_OFFSET, &wait)] {
                let bytes = core::slice::from_raw_parts(
                    core::ptr::addr_of!(*block) as *const u8,
                    BLOCK_SIZE,
                );
                page[at..at + BLOCK_SIZE].copy_from_slice(bytes);
            }
        }

        // Map: code RX; program + stack (+ samples) RW/NX.
        let maps = [
            (0x0040_0000u64, code_frame, MapPerms::UserExec),
            (0x0050_0000, prog_frame, MapPerms::UserRw),
            (0x007f_f000, stack_frame, MapPerms::UserRw),
        ];
        for (vaddr, frame, perms) in maps {
            space
                // SAFETY: pool initialized in launch.
                .map_user(unsafe { pool_ref() }, vaddr, frame, perms)
                .map_err(|e| space_err_text(e))?;
        }
        let mut samples_va = 0u64;
        if i == 0 {
            space
                // SAFETY: pool initialized in launch.
                .map_user(
                    unsafe { pool_ref() },
                    SAMPLES_VA,
                    samples_frame,
                    MapPerms::UserRw,
                )
                .map_err(|e| space_err_text(e))?;
            samples_va = SAMPLES_VA;
        }

        // Kernel stack: rotating pool slots (the same discipline as the
        // sched run's two tasks).
        let kstack_top = (core::ptr::addr_of!(KERNEL_STACKS) as usize
            + ((idx * 2 + i) % MAX_TASKS) * KERNEL_STACK_SIZE
            + KERNEL_STACK_SIZE) as u64;

        let saved = TrapFrame {
            rax: 0,
            rdi: 0x0050_0000,
            rsi: samples_va,
            rdx: 0,
            r10: 0,
            r8: 0,
            r9: 0,
            rbx: 0,
            rbp: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            user_rip: 0x0040_0000,
            user_cs: u64::from(USER_CS),
            user_rflags: USER_RFLAGS,
            user_rsp: 0x0080_0000 - 8,
            user_ss: u64::from(USER_SS),
        };

        let driver = unsafe { driver_ref() };
        // THE PIN: the echoer (task 1) runs on AP slot 1 when one came up;
        // a 1-CPU boot degrades to the BSP-only path (both tasks queued).
        // The pinned task never queues — its owning AP runs it, and its
        // EEVDF record just rides the task record.
        let pinned = i == 1 && sol_arch::smp::aps_up() >= 1;
        if pinned {
            driver.ap_pin[i] = Some(1);
        } else {
            let sched_task = sol_sched::SchedTask::default_class(
                sol_sched::TaskId(i as u64),
                1, // one logical tick per run — the driver's quantum
            );
            if driver.queue.insert(sched_task).is_err() {
                return Err("the ipc run queue refused a task");
            }
        }
        driver.tasks[i] = Some(GuestTask {
            caller,
            space: Some(space),
            prog_frame,
            kstack_top,
            saved,
            trace: [0; MAX_STEPS],
            delivered: [0; 8],
            delivered_len: 0,
            state: TaskState::Ready,
            parent_handles: [Some(proc_h), Some(vmar_h), Some(thread_h)],
            sched: None, // queued: the run queue owns the record
            samples_frame: if i == 0 { samples_frame } else { 0 },
        });
    }
    unsafe { driver_ref() }.ipc_run = true;
    Ok(unsafe { driver_ref() }.scripts[idx].name)
}

/// The scheduler: restore the kernel translation, pick the oldest Ready
/// task, switch the machine to it (per-CPU stack, TSS RSP0, CR3, driver
/// state), and `enter_user` its saved frame. Never returns.
///
/// # Safety
///
/// Tasks built and driver armed; called on the trampoline stack (every
/// hop here comes through `run_on_trampoline`); single CPU, IF clear.
#[cfg(target_os = "none")]
extern "sysv64" fn sched_pick_trampoline() -> ! {
    // SAFETY: the kernel root was captured before any guest activated.
    unsafe {
        AddressSpace::activate_cr3(driver_ref().kernel_cr3);
    }
    // Bounded waits: each pass hlts once (the LAPIC timer or a wake IPI
    // exits it) — thousands of exits cover the wave's round trips; a
    // wedged AP surfaces as this bound, not as a silent hang.
    let mut waits: u64 = 0;
    loop {
        // The real scheduler picks (M1.4): the least-urgent queued task LEAVES
        // the queue and runs — the queue holds exactly the runnable tasks, so
        // a running or parked task is never re-picked. EEVDF orders by accrued
        // vruntime; equal weights and equal vruntimes break ties by task id,
        // so the first pick is bank 0.
        let picked: Option<usize> = {
            let driver = unsafe { driver_ref() };
            driver
                .sched_ticks
                .fetch_add(1, core::sync::atomic::Ordering::Acquire);
            driver.queue.pop_least_urgent().map(|record| {
                let slot = record.id().0 as usize;
                if let Some(Some(t)) = driver.tasks.get_mut(slot) {
                    // The record rides on the task while it runs or parks; a
                    // wake re-queues it, an exit drops it.
                    t.sched = Some(record);
                    t.state = TaskState::Running;
                }
                slot
            })
        };

        if let Some(i) = picked {
            let (caller, prog_frame, saved) = {
                let driver = unsafe { driver_ref() };
                let t = driver.tasks[i].as_ref().expect("picked exists");
                (t.caller, t.prog_frame, t.saved)
            };
            let (space_ref, kstack_top) = {
                let driver = unsafe { driver_ref() };
                let t = driver.tasks[i].as_ref().expect("picked exists");
                (t.space.as_ref().expect("task space"), t.kstack_top)
            };
            // SAFETY: exclusive boot write between tasks.
            unsafe {
                (*PER_CPU.as_mut_ptr()).kernel_stack_top = kstack_top;
                set_tss_rsp0(kstack_top);
            }
            // The router answers with the PER-CPU identity (caller, program
            // frame, current task) — a single shared scratch breaks the moment
            // an AP dispatches concurrently.
            sol_arch::smp::set_prog_frame(prog_frame);
            sol_arch::smp::set_current_task(i);
            {
                let driver = unsafe { driver_ref() };
                driver.child = Some(caller);
                driver.prog_frame = prog_frame;
                driver.current = i;
                driver.trace = driver.tasks[i].as_ref().expect("picked").trace;
                driver.samples_frame = 0;
            }
            // SAFETY: the task's tables were built at setup; no references
            // into another space's user pages are held across this switch.
            unsafe {
                space_ref.activate();
                enter_user(&saved);
            }
        }

        // Nothing queued for the BSP: drive the pinned tasks (post + IPI),
        // tear down AP-exited tasks, and wait — bounded — for wakes. The old
        // immediate-deadlock FAIL held only while every task ran on the BSP;
        // with an AP hosting a task, a parked BSP task's wake comes FROM the
        // AP, and the timer tick re-loops this wait until it arrives.
        let mut any_parked = false;
        let mut all_exited = true;
        let mut any_postable = false;
        // A task resident in ring 3 on an AP is neither parked nor
        // postable, but its park or exit is still inbound: it counts as
        // progress, or the bound below would declare the run wedged while
        // an AP-hosted task is simply mid-flight.
        let mut any_running = false;
        {
            let driver = unsafe { driver_ref() };
            // AP-exited tasks are torn down HERE (the AP cannot run the
            // finish path — the trampoline and the verdict are the BSP's).
            for i in 0..driver.tasks.len() {
                let needs_finish = driver.tasks[i]
                    .as_ref()
                    .map(|t| t.state == TaskState::Exited && t.space.is_some())
                    .unwrap_or(false);
                if needs_finish {
                    finish_exited_task(i);
                }
            }
            let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
            for (i, opt) in driver.tasks.iter().enumerate() {
                if let Some(t) = opt {
                    if t.state != TaskState::Exited {
                        all_exited = false;
                    }
                    if t.state == TaskState::Parked {
                        any_parked = true;
                    }
                    if t.state == TaskState::Running {
                        any_running = true;
                    }
                    if t.state == TaskState::Ready {
                        if let Some(pin) = driver.ap_pin[i] {
                            sol_arch::smp::ap_post_work(pin, i);
                            // SAFETY: the pin names a live, started AP.
                            unsafe {
                                let _ = sol_arch::smp::wake_ap_slot(hhdm, pin);
                            }
                            any_postable = true;
                        }
                    }
                }
            }
        }
        if all_exited {
            // The verdict differs by the run: the IPC ping-pong reads the
            // prober's round-trip samples; the port-wake run checks the FIFO.
            if unsafe { driver_ref() }.ipc_run {
                ipc_finish_script();
            }
            sched_finish_script();
        }
        if !any_parked && !any_postable && !any_running {
            // Nothing parked, nothing postable, nothing queued, and
            // nothing mid-flight on an AP: the run can never progress
            // again.
            com1_print("guest FAIL: scheduler stuck (no ready task, none parked)");
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
        waits += 1;
        if waits > 50_000 {
            com1_print(
                "guest FAIL: scheduler wait bound exhausted (parked/pinned work never progressed)",
            );
            for (i, opt) in unsafe { driver_ref() }.tasks.iter().enumerate() {
                if let Some(t) = opt {
                    com1_print_hex("  task ", i as u64, " state ");
                    com1_print_hex("", t.state as u64, " delivered ");
                    com1_print_hex("", t.delivered_len as u64, "");
                }
            }
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
        // SAFETY: the sti/hlt pair sleeps with interrupts enabled — the
        // pending LAPIC timer or a wake IPI exits the hlt — and cli
        // restores the kernel's IF=0 convention before anything else
        // runs. sti's one-instruction shadow makes the pair race-free (an
        // interrupt arriving between them is taken once the hlt begins).
        unsafe {
            core::arch::asm!("sti", "hlt", "cli", options(nomem, nostack));
        }
    } // the bounded-wait loop
}

/// Finishes the task that just exited (current): kernel translation back,
/// its space torn down, its parent-side handles closed. Then the verdict
/// once every task has exited, else the next pick. Never returns.
#[cfg(target_os = "none")]
/// Finishes one exited task: kernel translation back, its samples page
/// copied out, its space torn down, its parent-side handles closed.
/// Called from the BSP's trampoline (a BSP exit) and from the pick loop
/// (an AP exit — the AP cannot run the finish path).
#[cfg(target_os = "none")]
fn finish_exited_task(task: usize) {
    // SAFETY: back to the kernel's own translation before freeing the
    // exiting task's space (never tear down the active root).
    unsafe {
        AddressSpace::activate_cr3(driver_ref().kernel_cr3);
    }
    // The IPC prober's samples page: copied out BEFORE the teardown frees
    // the frame — a later allocation would reuse and overwrite it before
    // the verdict reads it.
    {
        let driver = unsafe { driver_ref() };
        let frame = driver.tasks[task].as_ref().map(|t| t.samples_frame);
        if let Some(frame) = frame
            && frame != 0
        {
            let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
            for (i, slot) in driver.ipc_samples.iter_mut().enumerate() {
                // SAFETY: the samples array sits within the frame the
                // prober mapped RW for exactly this purpose.
                *slot = unsafe {
                    core::ptr::read_unaligned((hhdm + frame + (i * 8) as u64) as *const u64)
                };
            }
        }
    }
    {
        let space = unsafe { driver_ref() }.tasks[task]
            .as_mut()
            .and_then(|t| t.space.take());
        if let Some(space) = space {
            let pool = unsafe { pool_ref() };
            if space.teardown(pool).is_err() {
                com1_print("guest FAIL: sched task teardown leaked");
                let driver = unsafe { driver_ref() };
                driver.failed = true;
            }
        }
    }
    // Close the parent-side handles of this task (proc, vmar, thread) —
    // TAKEN, not copied: the close loop must run exactly once per task,
    // and a stale copy would double-close on any future re-entry.
    let parent = unsafe { driver_ref() }.parent;
    let kernel = unsafe { kernel_ref() };
    let handles = unsafe { driver_ref() }.tasks[task]
        .as_mut()
        .map(|t| core::mem::replace(&mut t.parent_handles, [None; 3]));
    if let Some(handles) = handles {
        for handle in handles.into_iter().flatten() {
            let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, handle);
            if kernel
                .dispatch(parent, sol_abi::syscall::handle_close::ID, &mut args)
                .is_err()
            {
                com1_print("guest FAIL: a sched task handle would not close");
                let driver = unsafe { driver_ref() };
                driver.failed = true;
            }
        }
    }
    // SAFETY (the contract on sched_pick_trampoline): the chain continues
    // on the trampoline.
    sched_pick_trampoline();
}

#[cfg(target_os = "none")]
extern "sysv64" fn sched_finish_task_trampoline() -> ! {
    let task = unsafe { driver_ref() }.current;
    finish_exited_task(task);
    // SAFETY (the contract on sched_pick_trampoline): the chain continues
    // on the trampoline.
    sched_pick_trampoline();
}

/// The sched verdict: every task's trace clean, and the waiter's
/// delivered-key sequence matching the waker's queue order — the FIFO
/// evidence recorded at dispatch. Then the next script. Never returns.
#[cfg(target_os = "none")]
extern "sysv64" fn sched_finish_script() -> ! {
    let mut ok = true;
    {
        let driver = unsafe { driver_ref() };
        for (i, opt) in driver.tasks.iter().enumerate() {
            let Some(t) = opt else {
                continue;
            };
            let spec = &sched_tasks()[i];
            if let Err((step, _reason)) =
                verify_trace(&t.trace[..MAX_STEPS], &spec.expects[..spec.count])
            {
                com1_print_num("guest FAIL: sched task ", i as u64, " step");
                com1_print_num("  step ", step as u64, "");
                ok = false;
            }
        }
    }
    // The waiter (task 0) must have delivered the waker's keys in order:
    // the end-to-end FIFO evidence through park, wake, and re-call. The
    // expected length and keys pin sched_tasks()'s fixture (two packets,
    // 100 then 101); the two sites move together.
    {
        let driver = unsafe { driver_ref() };
        let waiter = driver.tasks[0].as_ref().expect("the waiter task");
        if waiter.delivered_len != 2 || waiter.delivered[0] != 100 || waiter.delivered[1] != 101 {
            com1_print("guest FAIL: the delivered keys are not the waker's FIFO");
            com1_print_num("  delivered ", waiter.delivered_len as u64, "");
            ok = false;
        }
    }

    if ok {
        com1_print("sched port wake: ok (delivered [100, 101] FIFO)");
    } else {
        com1_print("sched port wake: FAIL");
        let driver = unsafe { driver_ref() };
        driver.failed = true;
    }

    let driver = unsafe { driver_ref() };
    // Leave sched mode: the scripts after this one dispatch through the
    // plain escape path, and a stale `current` would route their exit
    // through the sched teardown (closing already-closed handles).
    driver.current = usize::MAX;
    sol_arch::smp::clear_current_task();
    // The run's port: closed in the parent's table — the seeding handed
    // the tasks derived copies, so nothing references the original.
    if let Some(port) = driver.sched_port.take() {
        let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, port);
        if unsafe { kernel_ref() }
            .dispatch(driver.parent, sol_abi::syscall::handle_close::ID, &mut args)
            .is_err()
        {
            com1_print("guest FAIL: the sched run's port would not close");
            driver.failed = true;
        }
    }
    driver.next += 1;
    // SAFETY: the wave continues into the next script.
    unsafe { run_next() }
}

/// The IPC run's verdict: the prober's every wait delivered (each sample
/// is a real park/wake round trip, not a refused call spinning), then
/// the round-trip distribution for the boot harness. Never returns.
#[cfg(target_os = "none")]
extern "sysv64" fn ipc_finish_script() -> ! {
    let mut ok = true;
    {
        let driver = unsafe { driver_ref() };
        // The delivered arrays cap at 8 slots; every recorded key must be
        // the reply sequence (0, 1, 2, ...) — a refused call would spin
        // without delivering, and a crossed port would deliver a task's
        // own keys back.
        for (i, task) in driver.tasks.iter().enumerate() {
            let t = task.as_ref().expect("the ipc task");
            if t.delivered_len != 8 {
                com1_print("guest FAIL: an ipc task's waits did not deliver");
                com1_print_num("  task ", i as u64, " delivered ");
                com1_print_hex("", t.delivered_len as u64, "");
                ok = false;
            }
            for (j, &key) in t.delivered[..t.delivered_len].iter().enumerate() {
                if key != j as u64 {
                    com1_print_num("guest FAIL: reply key wrong (task ", i as u64, ")");
                    com1_print_num("  at ", j as u64, "");
                    ok = false;
                    break;
                }
            }
        }
    }
    if ok {
        let stats = {
            let driver = unsafe { driver_ref() };
            sample_stats(&driver.ipc_samples)
        };
        com1_print_num("sched ipc round trip (cycles): n=", u64::from(stats.n), "");
        com1_print_num("  min=", stats.min, "");
        com1_print_num("  p50=", stats.p50, "");
        com1_print_num("  p90=", stats.p90, "");
        com1_print_num("  p99=", stats.p99, "");
        com1_print_num("  max=", stats.max, "");
        com1_print_num("  mean=", stats.mean, "");
        // One round trip = the prober's send, its park, the echoer's
        // wait+reply, and the prober's resume: two park/wake switches.
        com1_print("sched ipc pingpong: ok (a round trip is two park/wake switches)");
    } else {
        com1_print("sched ipc pingpong: FAIL");
        let driver = unsafe { driver_ref() };
        driver.failed = true;
    }

    let driver = unsafe { driver_ref() };
    driver.ipc_run = false;
    driver.current = usize::MAX;
    sol_arch::smp::clear_current_task();
    // The run's port: closed in the parent's table (the seeding handed
    // the tasks derived copies).
    for port in [driver.sched_port.take(), driver.ipc_port_b.take()]
        .into_iter()
        .flatten()
    {
        let mut args = sol_core::dispatch::SysArgs::new().with_handle(0, port);
        if unsafe { kernel_ref() }
            .dispatch(driver.parent, sol_abi::syscall::handle_close::ID, &mut args)
            .is_err()
        {
            com1_print("guest FAIL: the ipc run's port would not close");
            driver.failed = true;
        }
    }
    driver.next += 1;
    // SAFETY: the wave continues into the next script.
    unsafe { run_next() }
}

// ---------------------------------------------------------------------------
// The payload assembly.
// ---------------------------------------------------------------------------

// The generic payload: a straight-line interpreter over the program page.
//
// Entry contract: RDI = program-page virtual address. Callee-saved
// registers (RBX, RBP, R12–R15) survive every syscall — the kernel stub
// preserves them — so the loop state lives in registers only.
#[cfg(target_os = "none")]
core::arch::global_asm!(
    ".section .guest.payload,\"ax\"",
    ".globl sol_guest_payload",
    "sol_guest_payload:",
    "mov rbp, rdi",                             // program page base
    "mov rbx, [rbp + 8]",                       // step count
    "xor r12, r12",                             // i
    "1:",
    "cmp r12, rbx",
    "jae 4f",
    // r13 = step base = rbp + 16 + i * 208
    "mov rax, r12",
    "imul rax, rax, {block_size}",
    "lea r13, [rbp + {steps_off}]",
    "add r13, rax",
    // Resolve produced-slot markers in handles[0..4].
    "xor r14, r14",
    "2:",
    "mov rax, [r13 + 8 + r14*8]",
    "test rax, rax",
    "jns 3f",
    "and rax, 3",
    "mov rax, [rbp + {prod_off} + rax*8]",
    "mov [r13 + 8 + r14*8], rax",
    "3:",
    "inc r14",
    "cmp r14, 4",
    "jb 2b",
    // The syscall itself: RDI = block, RAX = id.
    "mov rdi, r13",
    "mov rax, [rdi]",
    "syscall",
    // Record the raw return, then stash the produced handles. A slot the
    // kernel left zero keeps the previous value: handles produced two
    // steps ago stay referenceable (a handle raw value is never zero —
    // the generation high word guarantees it).
    "mov [rbp + {results_off} + r12*8], rax",
    "mov rax, [r13 + {produced_off}]",
    "test rax, rax",
    "jz 5f",
    "mov [rbp + {prod_off}], rax",
    "5:",
    "mov rax, [r13 + {produced_off} + 8]",
    "test rax, rax",
    "jz 6f",
    "mov [rbp + {prod_off} + 8], rax",
    "6:",
    "mov rax, [r13 + {produced_off} + 16]",
    "test rax, rax",
    "jz 7f",
    "mov [rbp + {prod_off} + 16], rax",
    "7:",
    "mov rax, [r13 + {produced_off} + 24]",
    "test rax, rax",
    "jz 8f",
    "mov [rbp + {prod_off} + 24], rax",
    "8:",
    "inc r12",
    "jmp 1b",
    "4:",
    // The script ran past its steps: exit through the built-in block so a
    // runaway script still terminates instead of executing garbage.
    "lea rdi, [rbp + {exit_off}]",
    "mov rax, {exit_id}",
    "mov [rdi], rax",
    "syscall",
    ".globl sol_guest_payload_end",
    "sol_guest_payload_end:",
    block_size = const BLOCK_SIZE,
    steps_off = const HEADER_QWORDS * 8,
    results_off = const RESULTS_OFFSET,
    prod_off = const PRODUCED_SCRATCH_OFFSET,
    produced_off = const BLOCK_PRODUCED_OFFSET,
    exit_off = const EXIT_BLOCK_OFFSET,
    exit_id = const sol_abi::syscall::process_exit::ID as u64,
);

// The measurement payload: `SAMPLES_COUNT` iterations of the null
// syscall at step-0's block, each bracketed by serialized `rdtsc` reads
// (`lfence` orders the counter read against prior instructions), the
// cycle deltas written to the samples page. Then the built-in exit.
//
// Entry contract: RDI = program-page address, RSI = samples-page
// address (set by the entry frame), RBX/RBP/R12-R15 callee-saved across
// every syscall. Pure register + immediate arithmetic: position
// independent, no absolute addresses.
#[cfg(target_os = "none")]
core::arch::global_asm!(
    ".section .guest.bench_payload,\"ax\"",
    ".globl sol_guest_bench_payload",
    "sol_guest_bench_payload:",
    "mov rbp, rdi",
    "mov rbx, [rbp + 8]", // iteration count from the header
    "lea r13, [rbp + {bsteps_off}]", // the null-syscall block
    "mov r12, rsi", // samples base
    "1:",
    "lfence",
    "rdtsc",
    "mov r10, rdx",
    "shl r10, 32",
    "or r10, rax", // start = rdtsc
    "mov rdi, r13",
    "mov rax, [rdi]",
    "syscall",
    "lfence",
    "rdtsc",
    "mov r11, rdx",
    "shl r11, 32",
    "or r11, rax", // end = rdtsc
    "sub r11, r10",
    "mov [r12], r11",
    "add r12, 8",
    "dec rbx",
    "jnz 1b",
    // Done sampling: exit through the built-in block.
    "lea rdi, [rbp + {bexit_off}]",
    "mov rax, {bexit_id}",
    "mov [rdi], rax",
    "syscall",
    ".globl sol_guest_bench_payload_end",
    "sol_guest_bench_payload_end:",
    ".text",
    bsteps_off = const HEADER_QWORDS * 8,
    bexit_off = const EXIT_BLOCK_OFFSET,
    bexit_id = const sol_abi::syscall::process_exit::ID as u64,
);

// The ping-pong payload: the prober (role 0) loops
// `rdtsc; port_queue(key); port_wait` — the wait parks it in the
// scheduler and the echoer's reply wakes it — and writes the cycle
// delta per round trip to the samples page. The echoer (role 1) loops
// `port_wait; port_queue` and exits after its last reply. Both exit
// through the built-in block. One round trip crosses the park/wake
// machinery twice: two context switches.
//
// Entry contract: RDI = program-page address, RSI = samples-page
// address (zero for the echoer). Program layout: header [magic,
// `count | (role << 32)`] at +0, the send block at step 0 of the
// router's grid (+16) and the wait block at step 1 (+224) — both
// pre-built by the kernel with the seeded port — and the exit slot at
// [`EXIT_BLOCK_OFFSET`].
#[cfg(target_os = "none")]
core::arch::global_asm!(
    ".section .guest.pingpong_payload,\"ax\"",
    ".globl sol_guest_pingpong_payload",
    "sol_guest_pingpong_payload:",
    "mov rbp, rdi",
    "mov rax, [rbp + 8]", // header: count in the low half, role in the high
    "mov rbx, rax",
    "and ebx, eax",    // the iteration count (the write zeroes rbx's top)
    "shr rax, 32",     // role: 0 = prober, 1 = echoer
    "mov r12, rsi",        // samples base (0 for the echoer)
    "mov r15, 0",          // the key counter
    "lea r13, [rbp + {pp_send_off}]", // the port_queue block
    "lea r14, [rbp + {pp_wait_off}]", // the port_wait block
    "test rax, rax",
    "jnz 2f",
    // Prober: bracket the full round trip (send + park + wake + resume).
    "1:",
    "lfence",
    "rdtsc",
    "mov r10, rdx",
    "shl r10, 32",
    "or r10, rax", // start
    "mov qword ptr [r13 + {pp_key_off}], r15", // the key travels in words[0]
    "mov rdi, r13",
    "mov rax, [rdi]",
    "syscall", // queue the key; the echoer's wait consumes it
    "mov rdi, r14",
    "mov rax, [rdi]",
    "syscall", // wait — parks here, resumes with the echoer's reply
    "lfence",
    "rdtsc",
    "mov r11, rdx",
    "shl r11, 32",
    "or r11, rax", // end
    "sub r11, r10",
    "mov [r12], r11",
    "add r12, 8",
    "inc r15",
    "dec rbx",
    "jnz 1b",
    "jmp 3f",
    // Echoer: wait for the prober's key, answer, repeat; after the last
    // answer it exits without waiting again (nothing would wake it).
    "2:",
    "mov rdi, r14",
    "mov rax, [rdi]",
    "syscall", // wait — parks on the first iteration
    "mov qword ptr [r13 + {pp_key_off}], r15", // the reply key
    "mov rdi, r13",
    "mov rax, [rdi]",
    "syscall", // the reply wakes the prober
    "inc r15",
    "dec rbx",
    "jnz 2b",
    "3:",
    // Done: exit through the built-in block.
    "lea rdi, [rbp + {pp_exit_off}]",
    "mov rax, {pp_exit_id}",
    "mov [rdi], rax",
    "syscall",
    ".globl sol_guest_pingpong_payload_end",
    "sol_guest_pingpong_payload_end:",
    ".text",
    pp_send_off = const PP_SEND_OFFSET,
    pp_wait_off = const PP_WAIT_OFFSET,
    pp_key_off = const 40, // words[0] in the block (id, handles[4], words[4])
    pp_exit_off = const EXIT_BLOCK_OFFSET,
    pp_exit_id = const sol_abi::syscall::process_exit::ID as u64,
);

// ---------------------------------------------------------------------------
// Host tests of the pure shapes.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;

    #[test]
    fn program_page_layout_fits_and_offsets_line_up() {
        assert_eq!(RESULTS_OFFSET, 16 + MAX_STEPS * BLOCK_SIZE);
        assert_eq!(PRODUCED_SCRATCH_OFFSET, RESULTS_OFFSET + 128);
        assert_eq!(EXIT_BLOCK_OFFSET, PRODUCED_SCRATCH_OFFSET + 32);
        assert!(EXIT_BLOCK_OFFSET + BLOCK_SIZE <= 4096);
        // Steps sit at 8-aligned addresses: base 16 plus i * 208.
        for i in 0..MAX_STEPS {
            assert_eq!((HEADER_QWORDS * 8 + i * BLOCK_SIZE) % 8, 0);
        }
    }

    #[test]
    fn sample_stats_percentiles_follow_nearest_rank() {
        // 0x100..=0x109 in shuffled order; sorted percentile picks.
        let samples = [
            0x105u64, 0x101, 0x108, 0x102, 0x100, 0x106, 0x103, 0x109, 0x104, 0x107,
        ];
        let stats = sample_stats(&samples);
        assert_eq!(stats.n, 10);
        assert_eq!(stats.min, 0x100);
        assert_eq!(stats.max, 0x109);
        // p50: ceil(5) = 5th sample sorted -> 0x104; p90: ceil(9) -> 0x108;
        // p99: ceil(9.9) = 10 -> 0x109.
        assert_eq!(stats.p50, 0x104);
        assert_eq!(stats.p90, 0x108);
        assert_eq!(stats.p99, 0x109);
    }

    #[test]
    fn bench_script_loops_the_forged_close_into_the_samples_page() {
        let table = script_table();
        let bench = &table[10];
        assert_eq!(bench.name, "syscall bench");
        assert_eq!(bench.kind, ScriptKind::Bench);
        assert_eq!(bench.count, SAMPLES_COUNT);
        assert_eq!(SAMPLES_COUNT, 512);
        assert_eq!(SAMPLES_VA, 0x0060_0000, "disjoint from code/prog/stack");
        // The looped syscall: handle_close on a forged value — the
        // cheapest complete boundary crossing.
        assert_eq!(bench.steps[0].id, sol_abi::syscall::handle_close::ID as u64);
        assert_eq!(bench.steps[0].handles[0], raw_handle(0, 999));
    }

    #[test]
    fn block_size_covers_all_fields_with_no_padding_surprises() {
        assert_eq!(
            core::mem::size_of::<SyscallBlock>(),
            BLOCK_SIZE,
            "8*1 + 8*4 + 8*4 + 8 + 8 + 64 + 8 + 8*4 + 8 + 8 = 208"
        );
        assert_eq!(BLOCK_IN_BYTES, 152);
        assert_eq!(BLOCK_PRODUCED_OFFSET, 160);
    }

    #[test]
    fn wire_encoding_sign_extends_and_names_internal_leaks() {
        use sol_abi::{AUTHORITY_REVOKED, SolError};
        let err = AUTHORITY_REVOKED;
        let packed = err.try_pack_wire().expect("wire domain");
        assert_eq!(encode_ret(Err(err)), packed as u64);
        assert!(
            encode_ret(Err(err)) & (1 << 63) != 0,
            "negative on the wire"
        );
        // An INTERNAL-domain error cannot cross the wire: the encoding
        // must name it, never silently pass it as ok.
        let internal = SolError::new(sol_abi::INTERNAL, 1, 0);
        assert_eq!(encode_ret(Err(internal)), RET_INTERNAL);
        assert_eq!(encode_ret(Ok(())), 0);
    }

    #[test]
    fn verify_trace_demands_exact_refusals_and_flags_runaways() {
        let mut results = [0u64; MAX_STEPS];
        let wire = sol_abi::AUTHORITY_REVOKED.try_pack_wire().expect("wire");
        let expects = [Expect::Ok, Expect::Wire(wire), Expect::Ok];
        assert!(
            verify_trace(&results, &expects[..2]).is_err(),
            "step 1 was not yet refused"
        );
        results[1] = wire as u64;
        assert!(verify_trace(&results, &expects[..2]).is_ok());
        // A result past the script is a runaway.
        results[7] = wire as u64;
        assert_eq!(
            verify_trace(&results, &expects[..2]),
            Err((7, "runaway step"))
        );
    }

    #[test]
    fn markers_resolve_to_the_previous_step_productions() {
        let mut step = SyscallBlock::new(1).with_produced(0, 0);
        let produced = [0xAB_CDEF, 0, 0, 0];
        resolve_markers(&mut step, &produced);
        assert_eq!(step.handles[0], 0xAB_CDEF);
        // Plain values pass through untouched.
        let mut plain = SyscallBlock::new(1).with_handle(0, raw_handle(3, 7));
        resolve_markers(&mut plain, &produced);
        assert_eq!(plain.handles[0], raw_handle(3, 7));
    }

    #[test]
    fn raw_handles_encode_generation_high_index_low() {
        assert_eq!(raw_handle(5, 9), (9u64 << 32) | 5);
        assert_eq!(raw_handle(u32::MAX, 1), (1u64 << 32) | 0xFFFF_FFFF);
    }

    #[test]
    fn script_table_has_twelve_scripts_eleven_escapes_and_the_bench() {
        let table = script_table();
        let names: std::vec::Vec<&str> = table.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            std::vec![
                "forge",
                "unowned",
                "stale",
                "beyond",
                "rights_missing",
                "type_confusion",
                "transfer",
                "quota",
                "state",
                "control",
                "syscall bench",
                "sched port wake",
                "sched ipc pingpong",
                "unmap",
            ]
        );
        for script in &table {
            if script.kind == ScriptKind::Bench {
                // The measurement run: `count` is the iteration count the
                // payload reads from the header; step 0 is the null
                // syscall it loops on; no verdict to verify.
                assert_eq!(script.count, SAMPLES_COUNT);
                assert_eq!(
                    script.steps[0].id,
                    sol_abi::syscall::handle_close::ID as u64,
                    "the bench loops a forged-handle close"
                );
                continue;
            }
            if script.kind == ScriptKind::Sched {
                // The sched run carries no steps of its own: its task
                // specs (sched_tasks) hold the per-task programs, and the
                // driver spawns one child per spec.
                assert_eq!(script.count, 0);
                continue;
            }
            assert!(
                script.count >= 2,
                "{} needs at least one syscall + exit",
                script.name
            );
            assert!(script.count <= MAX_STEPS);
            // Every script ends in process_exit (the payload relies on it
            // for the built-in exit; the verdict relies on the Ok).
            let last = script.steps[script.count - 1];
            assert_eq!(
                last.id,
                sol_abi::syscall::process_exit::ID as u64,
                "{} ends in process_exit",
                script.name
            );
            assert_eq!(
                script.expects[script.count - 1],
                Expect::Ok,
                "{} exits cleanly",
                script.name
            );
            // The suite stays negative: every script's LAST meaningful
            // step (before its own exit) is a refusal, and at least one
            // step per script is a refusal. Scripts like `transfer` and
            // `control` perform legitimate setup steps in-guest — the
            // guest earns its own authority — so middles may be Ok; what
            // may never happen is a script without a refusal.
            if script.name != "control" {
                assert!(
                    script.expects[..script.count - 1]
                        .iter()
                        .any(|expect| !matches!(expect, Expect::Ok)),
                    "{} carries a refusal",
                    script.name
                );
            }
        }
        // Every escape's refusal steps carry a wire expectation that
        // round-trips through the real packing.
        for script in &table {
            if script.kind == ScriptKind::Bench {
                continue;
            }
            for (i, expect) in script.expects[..script.count].iter().enumerate() {
                if let Expect::Wire(wire) = expect {
                    assert!(
                        *wire < 0,
                        "{} step {i} is a negative wire code",
                        script.name
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The driver loop (guest-only; appended last, order is irrelevant).
// ---------------------------------------------------------------------------

/// Failure text for a [`SpaceError`].
#[cfg(target_os = "none")]
const fn space_err_text(err: SpaceError) -> &'static str {
    match err {
        SpaceError::Frames(_) => "frame pool",
        SpaceError::MisalignedVaddr => "misaligned vaddr",
        SpaceError::NotUserHalf => "not user half",
        SpaceError::MisalignedFrame => "misaligned frame",
        SpaceError::OwnedOverflow => "owned overflow",
    }
}

/// Launches the guest wave from the boot path. Never returns.
///
/// # Safety
///
/// Ring 0 boot context, single CPU, interrupts masked, GDT/IDT/LAPIC
/// per-CPU already armed by the M1 arch bring-up; called exactly once.
#[cfg(target_os = "none")]
pub unsafe fn launch() -> ! {
    let Some(hhdm) = sol_arch::limine::LIMINE_HHDM_REQUEST.offset() else {
        com1_print("guest FAIL: HHDM missing");
        crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
    };
    let snapshot = match sol_arch::limine::usable_memmap(&sol_arch::limine::LIMINE_MEMMAP_REQUEST) {
        Ok(snapshot) => snapshot,
        Err(err) => {
            let reason = match err {
                sol_arch::limine::MemmapError::NoResponse => "no response",
                sol_arch::limine::MemmapError::TooManyEntries => "too many entries",
                sol_arch::limine::MemmapError::NullEntries => "null entries",
            };
            com1_print("guest FAIL: memory map missing");
            com1_print(reason);
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
    };
    // The translation's own frames: Limine builds the kernel's page
    // tables out of plain usable RAM and never reserves them, so the
    // pool must be told — otherwise its first allocations land inside
    // the hierarchy the running kernel is translated through. Reuse one
    // scratch list across all three walks so `launch` stays small on
    // Limine's boot stack even in debug builds.
    let mut scratch_frames = sol_arch::address_space::TableFrameList::new();
    // SAFETY: the current CR3 is the kernel's original root, read before
    // anything mutates the hierarchy.
    let kernel_cr3_now = AddressSpace::current_cr3();
    // Exactly the pool's cap: a longer list would be silently truncated
    // by the copy (the exact failure the loud checks below exist to
    // prevent).
    let mut excluded = [0u64; sol_arch::frames::MAX_EXCLUDED];
    let mut excluded_len = 0usize;
    // The kernel image's REAL mapped data frames: the translation's own
    // leaves across the image VA range. The physical span of the loaded
    // FILE is not the physical span of the TRANSLATION — segments map
    // non-contiguously (observed: the qemu-exit layout's `.bss` lands
    // about one MiB below the file base), so a linear link-to-file
    // computation under-excludes and the pool hands kernel `.bss` to a
    // guest as page tables. SILENT TRUNCATION IS A BOUNDARY FAILURE: a
    // dropped entry lets the pool hand kernel frames (or the trampoline)
    // to a guest, so saturation fails the boot instead of shrinking the
    // list.
    // SAFETY: the kernel root is captured before any guest exists.
    unsafe {
        sol_arch::address_space::collect_range_leaf_frames(
            hhdm,
            kernel_cr3_now,
            core::ptr::addr_of!(__image_start) as u64,
            core::ptr::addr_of!(__image_end) as u64,
            &mut scratch_frames,
        );
    }
    if scratch_frames.truncated {
        // Saturated: the expansion pushes the image's own 4 KiB frames, so
        // hitting the cap means the image outgrew MAX_TABLE_FRAMES — fail
        // loudly rather than let the pool under-exclude.
        com1_print("guest FAIL: kernel image frames exceeded the exclusion cap");
        crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
    }
    for &frame in &scratch_frames.frames[..scratch_frames.len] {
        if excluded_len >= excluded.len() {
            com1_print("guest FAIL: kernel image frames exceeded the exclusion list");
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
        excluded[excluded_len] = frame;
        excluded_len += 1;
    }
    scratch_frames.len = 0;
    scratch_frames.truncated = false;
    // SAFETY: the kernel root is live and read-only here.
    unsafe {
        sol_arch::address_space::collect_table_frames(hhdm, kernel_cr3_now, &mut scratch_frames);
    }
    if scratch_frames.truncated {
        com1_print("guest FAIL: page-table frames exceeded the exclusion cap");
        crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
    }
    for &frame in &scratch_frames.frames[..scratch_frames.len] {
        if excluded_len >= excluded.len() {
            com1_print("guest FAIL: table frames exceeded the exclusion list");
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
        excluded[excluded_len] = frame;
        excluded_len += 1;
    }
    excluded[..excluded_len].sort_unstable();

    // The wedge-class self-check: every frame a kernel static lives on
    // must be on the exclusion list the pool is about to be built from.
    // A miss means the leaf collector under-covered the image span, and
    // the pool would hand that frame to a guest mid-wave — whose
    // zero-fill kills a live translation silently (the exact post-SMP
    // wedge these loud checks convert into a deterministic boot FAIL).
    let guarded: [(&str, u64, usize); 14] = [
        (
            "frame pool",
            core::ptr::addr_of!(FRAME_POOL) as u64,
            core::mem::size_of_val(&FRAME_POOL),
        ),
        (
            "trampoline stack",
            core::ptr::addr_of!(TRAMPOLINE_STACK) as u64,
            core::mem::size_of_val(&TRAMPOLINE_STACK),
        ),
        (
            "kernel stacks",
            core::ptr::addr_of!(KERNEL_STACKS) as u64,
            core::mem::size_of_val(&KERNEL_STACKS),
        ),
        (
            "guest kernel",
            core::ptr::addr_of!(GUEST_KERNEL) as u64,
            core::mem::size_of_val(&GUEST_KERNEL),
        ),
        (
            "driver",
            core::ptr::addr_of!(DRIVER) as u64,
            core::mem::size_of_val(&DRIVER),
        ),
        (
            "hhdm offset",
            core::ptr::addr_of!(HHDM_OFFSET) as u64,
            core::mem::size_of_val(&HHDM_OFFSET),
        ),
        (
            "trampoline top",
            core::ptr::addr_of!(TRAMPOLINE_TOP) as u64,
            core::mem::size_of_val(&TRAMPOLINE_TOP),
        ),
        (
            "idt",
            core::ptr::addr_of!(sol_arch::idt::INTERRUPT_DESCRIPTOR_TABLE) as u64,
            core::mem::size_of_val(&sol_arch::idt::INTERRUPT_DESCRIPTOR_TABLE),
        ),
        (
            "gdt",
            core::ptr::addr_of!(sol_arch::gdt::GLOBAL_DESCRIPTOR_TABLE) as u64,
            core::mem::size_of_val(&sol_arch::gdt::GLOBAL_DESCRIPTOR_TABLE),
        ),
        (
            "tss",
            core::ptr::addr_of!(sol_arch::gdt::TASK_STATE_SEGMENT) as u64,
            core::mem::size_of_val(&sol_arch::gdt::TASK_STATE_SEGMENT),
        ),
        (
            "df stack",
            core::ptr::addr_of!(sol_arch::gdt::DOUBLE_FAULT_STACK) as u64,
            core::mem::size_of_val(&sol_arch::gdt::DOUBLE_FAULT_STACK),
        ),
        (
            "bsp per-cpu",
            core::ptr::addr_of!(sol_arch::syscall_entry::PER_CPU) as u64,
            core::mem::size_of_val(&sol_arch::syscall_entry::PER_CPU),
        ),
        (
            "ap idle stacks",
            core::ptr::addr_of!(sol_arch::smp::AP_IDLE_STACKS) as u64,
            core::mem::size_of_val(&sol_arch::smp::AP_IDLE_STACKS),
        ),
        (
            "ap per-cpu banks",
            core::ptr::addr_of!(sol_arch::smp::AP_PER_CPU) as u64,
            core::mem::size_of_val(&sol_arch::smp::AP_PER_CPU),
        ),
    ];
    for (name, base, size) in guarded {
        let end = base + size as u64;
        // The guard walks the TRANSLATION, not the VA: the exclusion list
        // holds physical frames, and the image's physical placement is not
        // a linear function of its link addresses. Each static's span must
        // yield exactly one leaf frame per page it touches — a short count
        // means the walk missed a page (an unmapped page or a huge-leaf
        // edge), and the pool could hand that page's frame out.
        scratch_frames.len = 0;
        scratch_frames.truncated = false;
        // SAFETY: boot context; the kernel root is live and read-only here.
        unsafe {
            sol_arch::address_space::collect_range_leaf_frames(
                hhdm,
                kernel_cr3_now,
                base,
                end,
                &mut scratch_frames,
            );
        }
        let expected = ((end - 1) >> 12) - (base >> 12) + 1;
        if scratch_frames.truncated || (scratch_frames.len as u64) != expected {
            com1_print_hex(
                "guest FAIL: kernel static guard walk missed pages: ",
                scratch_frames.len as u64,
                " of ",
            );
            com1_print_hex("", expected, " for ");
            com1_print(name);
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
        for &frame in &scratch_frames.frames[..scratch_frames.len] {
            if excluded[..excluded_len].binary_search(&frame).is_err() {
                com1_print_hex(
                    "guest FAIL: kernel static frame not excluded: ",
                    frame,
                    " (",
                );
                com1_print(name);
                crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
            }
        }
    }

    // The AP idle loop must be installed BEFORE the APs are released: an
    // AP that passes the hold loop reads the hook once and jumps.
    //
    // SAFETY: exclusive boot write before any AP is live.
    unsafe {
        sol_arch::smp::install_ap_idle_entry(ap_host_loop);
    }
    // SAFETY: exclusive boot write before any guest exists; initialize in
    // place so Limine's boot stack never stages a ~40 KiB FramePool copy.
    unsafe {
        *HHDM_OFFSET.as_mut_ptr() = hhdm;
        (*FRAME_POOL.as_mut_ptr())
            .init_from_snapshot_excluding(&snapshot, &excluded[..excluded_len]);
    }
    POOL_ARMED.store(true, core::sync::atomic::Ordering::Release);

    // Arm the task-boundary switch target (run_on_trampoline and
    // call_on_trampoline read it) BEFORE anything runs on the trampoline:
    // without this the first switch would jump to RSP = 0.
    let top = (core::ptr::addr_of!(TRAMPOLINE_STACK) as usize + TRAMPOLINE_STACK_SIZE) as u64;
    // SAFETY: exclusive boot write before any guest exists.
    unsafe {
        *TRAMPOLINE_TOP.as_mut_ptr() = top;
    }

    // Slice B: the buddy-backed window (sol-mem's MemArena) takes over the
    // wave's frame path, carved from the top region above every excluded
    // frame. A skipped seed is not an error — the pool remains the sole
    // allocator and correctness never depends on this succeeding.
    //
    // The seed builds the arena in a stack temporary of its own size
    // (~24 KiB of buddy bitmaps), and the boot stack is the bootloader's —
    // too small to host Kernel::dispatch's debug frame once already, and
    // an overflow smashes whatever the bootloader parked below it (at 512
    // MiB that is a live page-table frame: kernel translations died and
    // the boot faulted in the SMP timeout printer). The trampoline is
    // 1 MiB of ours: build there, then return to this stack.
    unsafe { call_on_trampoline(seed_buddy_window) };

    // Release the APs and collect their evidence (timer ticks + the
    // directed IPI each one served, now that holding is over). Boot-time
    // writes are done: nothing the APs' interrupt handlers touch can race
    // this anymore. The line is the whole wave's evidence, in bank-slot
    // order, deterministic for the boot gates.
    //
    // SAFETY: boot context; bsp_bring_up completed above.
    let smp_report = match unsafe { sol_arch::smp::release_and_collect() } {
        Ok(report) => report,
        Err(reason) => {
            com1_print("guest FAIL: smp evidence failed: ");
            com1_print(reason);
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
        }
    };

    // ONE line: the T3 gate's marker matches inside it, and the APs print
    // nothing, so the line is the whole wave's evidence.
    let mut n1 = [0u8; 20];
    let mut n2 = [0u8; 20];
    let mut n3 = [0u8; 20];
    let mut n4 = [0u8; 20];
    let mut n5 = [0u8; 20];
    let mut out = [0u8; 160];
    let mut at = 0usize;
    for part in [
        "arch: smp ok (".as_bytes(),
        decimal(u64::from(smp_report.cpu_count), &mut n1),
        " cpus, ".as_bytes(),
        decimal(u64::from(smp_report.aps_started), &mut n2),
        " aps up, bsp lapic ".as_bytes(),
        decimal(smp_report.bsp_lapic_id as u64, &mut n3),
        ", min ticks ".as_bytes(),
        decimal(smp_report.min_ticks, &mut n4),
        ", min ipis ".as_bytes(),
        decimal(smp_report.min_ipis, &mut n5),
        ")".as_bytes(),
    ] {
        out[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
    com1_print(core::str::from_utf8(&out[..at]).unwrap_or("guest: log line lost"));

    let entry: extern "sysv64" fn() -> ! = guest_main;
    // SAFETY: switch to the trampoline stack and call the driver; the
    // boot stack's frame is abandoned because `guest_main` never returns
    // (the wave ends at the QEMU exit port). Interrupts stay masked, no
    // other CPU exists, and nothing above the switch touches the old
    // stack again.
    unsafe {
        core::arch::asm!(
            "mov rsp, {stack}",
            "call {entry}",
            stack = in(reg) top,
            entry = in(reg) entry,
            options(noreturn)
        );
    }
}

/// The driver: boots the kernel, runs every script, prints the verdicts.
#[cfg(target_os = "none")]
extern "sysv64" fn guest_main() -> ! {
    // Trampoline-stack context; exclusive boot access. Both `GUEST_KERNEL`
    // and `DRIVER` are initialized in place in `.bss` so debug codegen never
    // materializes ~115 KiB `Kernel` or ~56 KiB `Driver` temporaries on the
    // trampoline stack.
    //
    // SAFETY: exclusive boot write before any guest exists.
    let initial = unsafe { &mut *GUEST_KERNEL.as_mut_ptr() }
        .boot_in_place(sol_core::process::ProcessLimits {
            max_handles: sol_core::process::PROCESS_HANDLES as u32,
            max_objects: 128,
        })
        .expect("a bootable kernel");
    KERNEL_ARMED.store(true, core::sync::atomic::Ordering::Release);
    // SAFETY: exclusive write; read through `driver_ref` afterwards only.
    unsafe {
        let driver = &mut *DRIVER.as_mut_ptr();
        write_script_table(&mut driver.scripts);
        driver.parent = initial;
        driver.kernel_cr3 = AddressSpace::current_cr3();
        driver.current = usize::MAX;
    }
    DRIVER_ARMED.store(true, core::sync::atomic::Ordering::Release);
    com1_print("guest: eleven negative boots begin");
    // SAFETY: driver armed; `run_next` enters the first guest and the
    // wave never comes back here.
    unsafe { run_next() }
}

/// Advances to script `driver.next` (or the final verdict), prepares it,
/// and enters it. Never returns.
///
/// # Safety
///
/// Driver armed, GS bases set, syscall interface enabled, no guest
/// running. The per-script hops re-read the driver from its static; the
/// chain ends at the QEMU exit port.
#[cfg(target_os = "none")]
unsafe fn run_next() -> ! {
    let idx = {
        let driver = unsafe { driver_ref() };
        if driver.next >= driver.scripts.len() {
            if driver.failed {
                com1_print("M1 boots FAIL");
                crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_FAILURE);
            }
            com1_print("M1 boots ok");
            crate::guest_exit(sol_arch::QEMU_DEBUG_EXIT_SUCCESS);
        }
        driver.next
    };

    // Kernel-side setup. Every failure here fails the boot: an escape
    // that cannot even be staged is not a green verdict.
    match setup_script(idx) {
        Ok(_name) => {}
        Err(reason) => {
            com1_print_num("guest FAIL: setup of script ", idx as u64, " failed");
            com1_print(reason);
            let driver = unsafe { driver_ref() };
            driver.failed = true;
            driver.next += 1;
            unsafe { run_next() };
        }
    }

    // The sched and IPC runs built their tasks and spaces: the scheduler
    // takes over from here (it never returns through this frame). The
    // safety contract is on sched_pick_trampoline itself.
    let kind = unsafe { driver_ref() }.scripts[idx].kind;
    if kind == ScriptKind::Sched || kind == ScriptKind::Ipc {
        sched_pick_trampoline();
    }

    let pool = unsafe { pool_ref() };
    let hhdm = unsafe { *HHDM_OFFSET.as_ptr() };
    let cr3 = unsafe { driver_ref() }.kernel_cr3;
    let bench = unsafe { driver_ref() }.scripts[idx].kind == ScriptKind::Bench;

    // Address space: code page (the payload, copied out of kernel text),
    // program page (header, steps, zeroed results), stack page (+ the
    // samples page for the bench).
    let mut space = match AddressSpace::new(hhdm, cr3, pool) {
        Ok(space) => space,
        Err(err) => {
            com1_print_num("guest FAIL: space for script ", idx as u64, ":");
            com1_print(space_err_text(err));
            let driver = unsafe { driver_ref() };
            driver.failed = true;
            driver.next += 1;
            unsafe { run_next() };
        }
    };
    let mut frames = [0u64; 3];
    for frame in frames.iter_mut() {
        match pool.alloc() {
            Ok(f) => *frame = f,
            Err(err) => {
                com1_print_num("guest FAIL: frame for script ", idx as u64, ":");
                com1_print(match err {
                    sol_arch::frames::FramePoolError::Exhausted => "pool exhausted",
                    sol_arch::frames::FramePoolError::FreeListFull => "free list full",
                    sol_arch::frames::FramePoolError::Misaligned => "misaligned",
                    // Free-side refusals: unreachable at alloc, matched
                    // only to keep the enum's diagnostics total.
                    sol_arch::frames::FramePoolError::KernelOwned => {
                        "free refused a kernel-owned frame"
                    }
                    sol_arch::frames::FramePoolError::DoubleFree => "free refused a double free",
                    sol_arch::frames::FramePoolError::ArenaRefused => "arena refused the free",
                });
                let driver = unsafe { driver_ref() };
                driver.failed = true;
                driver.next += 1;
                unsafe { run_next() };
            }
        }
    }
    let [code_frame, prog_frame, stack_frame] = frames;

    // The bench run's samples page: one extra RW/NX frame the payload
    // fills with per-call cycle deltas.
    let mut samples_frame = 0u64;
    if bench {
        match pool.alloc() {
            Ok(frame) => samples_frame = frame,
            Err(err) => {
                com1_print_num("guest FAIL: samples frame for script ", idx as u64, ":");
                com1_print(match err {
                    sol_arch::frames::FramePoolError::Exhausted => "pool exhausted",
                    sol_arch::frames::FramePoolError::FreeListFull => "free list full",
                    sol_arch::frames::FramePoolError::Misaligned => "misaligned",
                    // Free-side refusals: unreachable at alloc, matched
                    // only to keep the enum's diagnostics total.
                    sol_arch::frames::FramePoolError::KernelOwned => {
                        "free refused a kernel-owned frame"
                    }
                    sol_arch::frames::FramePoolError::DoubleFree => "free refused a double free",
                    sol_arch::frames::FramePoolError::ArenaRefused => "arena refused the free",
                });
                let driver = unsafe { driver_ref() };
                driver.failed = true;
                driver.next += 1;
                unsafe { run_next() };
            }
        }
    }

    // Copy the payload bytes into the code frame: the interpreter for
    // the escapes, the measurement loop for the bench script.
    //
    // SAFETY: the payload bytes live in kernel text (read-only under the
    // current CR3) and the code frame is a fresh pool frame accessed
    // through HHDM; both slices are exclusive.
    let (payload_start, payload_end) = if bench {
        (
            core::ptr::addr_of!(sol_guest_bench_payload) as usize,
            core::ptr::addr_of!(sol_guest_bench_payload_end) as usize,
        )
    } else {
        (
            core::ptr::addr_of!(sol_guest_payload) as usize,
            core::ptr::addr_of!(sol_guest_payload_end) as usize,
        )
    };
    unsafe {
        let bytes =
            core::slice::from_raw_parts(payload_start as *const u8, payload_end - payload_start);
        let dst = space.frame_slice_mut(code_frame);
        assert!(bytes.len() <= dst.len(), "guest payload overflows its page");
        dst[..bytes.len()].copy_from_slice(bytes);
    }

    // Build the program page: header, steps, zeroed results.
    //
    // SAFETY: the program frame is a fresh pool frame through HHDM.
    unsafe {
        let page = space.frame_slice_mut(prog_frame);
        page.fill(0);
        page[0..8].copy_from_slice(&PROGRAM_MAGIC.to_ne_bytes());
        let count = driver_ref().scripts[idx].count;
        page[8..16].copy_from_slice(&(count as u64).to_ne_bytes());
        let steps = driver_ref().scripts[idx].steps;
        for (i, block) in steps.iter().enumerate().take(count) {
            let base = HEADER_QWORDS * 8 + i * BLOCK_SIZE;
            let bytes =
                core::slice::from_raw_parts(core::ptr::addr_of!(*block) as *const u8, BLOCK_SIZE);
            page[base..base + BLOCK_SIZE].copy_from_slice(bytes);
        }
    }

    // Map: code RX, program + stack RW/NX (+ the samples page for the
    // bench run).
    let mut maps = [
        (0x0040_0000u64, code_frame, MapPerms::UserExec),
        (0x0050_0000, prog_frame, MapPerms::UserRw),
        (0x007f_f000, stack_frame, MapPerms::UserRw),
    ];
    if bench {
        maps[2] = (0x007f_f000, stack_frame, MapPerms::UserRw);
    }
    let maps: &[(u64, u64, MapPerms)] = if bench {
        &[
            (0x0040_0000, code_frame, MapPerms::UserExec),
            (0x0050_0000, prog_frame, MapPerms::UserRw),
            (0x007f_f000, stack_frame, MapPerms::UserRw),
            (SAMPLES_VA, samples_frame, MapPerms::UserRw),
        ]
    } else {
        &maps[..3]
    };
    for &(vaddr, frame, perms) in maps {
        if let Err(err) = space.map_user(pool, vaddr, frame, perms) {
            com1_print_num("guest FAIL: map for script ", idx as u64, ":");
            com1_print(space_err_text(err));
            let driver = unsafe { driver_ref() };
            driver.failed = true;
            driver.next += 1;
            unsafe { run_next() };
        }
    }

    {
        let driver = unsafe { driver_ref() };
        driver.trace = [0; MAX_STEPS];
        driver.space = Some(space);
        driver.prog_frame = prog_frame;
        driver.samples_frame = samples_frame;
    }

    // Kernel stack: this script's pool slot; the stub switches to its top
    // on every syscall and ring-3 faults land on it via RSP0.
    let kstack_top = (core::ptr::addr_of!(KERNEL_STACKS) as usize
        + (idx % MAX_TASKS) * KERNEL_STACK_SIZE
        + KERNEL_STACK_SIZE) as u64;
    // SAFETY: exclusive boot write; the guest is not running yet.
    unsafe {
        (*PER_CPU.as_mut_ptr()).kernel_stack_top = kstack_top;
        set_tss_rsp0(kstack_top);
    }
    // The escape path answers through the SAME per-CPU identity slots the
    // sched path uses (the router cannot tell them apart); a stale task
    // slot here would route an escape syscall into sched mode.
    sol_arch::smp::set_prog_frame(prog_frame);
    sol_arch::smp::clear_current_task();

    // Enter: activate the space, then build the entry frame. RDI carries
    // the program-page address (the payload's entry contract).
    //
    // SAFETY: mappings built, GS bases and TSS RSP0 armed, the syscall
    // interface enabled at boot; `enter_user` never returns and the only
    // way back is the stub.
    unsafe {
        let space_ref = driver_ref().space.as_ref().expect("space just set");
        space_ref.activate();
        let frame = TrapFrame {
            rax: 0,
            rdi: 0x0050_0000,
            rsi: if bench { SAMPLES_VA } else { 0 },
            rdx: 0,
            r10: 0,
            r8: 0,
            r9: 0,
            rbx: 0,
            rbp: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            user_rip: 0x0040_0000,
            user_cs: u64::from(USER_CS),
            user_rflags: USER_RFLAGS,
            user_rsp: 0x0080_0000 - 8, // leave the last qword alone
            user_ss: u64::from(USER_SS),
        };
        enter_user(&frame);
    }
}
