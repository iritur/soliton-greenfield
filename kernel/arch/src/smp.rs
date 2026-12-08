// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Symmetric multiprocessing bring-up over Limine's MP feature (M1.2).
//!
//! Limine bootstraps the secondary processors before handoff (the MP
//! request's mere presence is the opt-in) and parks each AP until the
//! kernel publishes `goto_address` with a release store. The AP arrives in
//! the bootstrap processor's state — long mode, the kernel's page tables,
//! Limine's stack, interrupts off, `&MpInfo` in RDI — so there is no real
//! mode trampoline and no hand-rolled INIT/SIPI sequence to get wrong.
//!
//! Ownership rules that keep the bring-up deterministic:
//!
//! - APs are identified by slot, never by arrival order. The BSP assigns
//!   each AP a bank slot, writes it into the protocol's `extra_argument`
//!   (a free-for-use field) *before* publishing the entry, and all
//!   per-AP state lives in fixed slot-indexed banks (gdt, idle stacks,
//!   per-CPU areas). The slot also rides in the AP's GS bank
//!   (`KernelPerCpu::reserved[0]`), which is how the interrupt
//!   dispatcher attributes ticks and IPIs to the right counters.
//! - APs print nothing on the success path. Every serial line comes from
//!   the BSP after the evidence is in, so the boot log order is
//!   `(seed, commit)` stable — the sole exception is `ap_fail`, an AP that
//!   cannot even arm (the BSP is still spinning then, so no concurrent
//!   serial traffic exists).
//! - Every wait is bounded: an AP that never reports, a timer that never
//!   ticks, or an IPI that never lands fails the boot loudly instead of
//!   hanging it. The bounds are spin-iteration counts (seconds under KVM,
//!   longer under TCG), not time claims.
//!
//! Status: M1.2 first slice (`docs/plan/21-roadmap.md`) — AP start, per-AP
//! tables/GS banks, per-AP LAPIC timer ticks, and a directed-IPI round
//! trip as the eight-core exit evidence.

#[cfg(target_os = "none")]
use crate::apic::MmioWindow;
#[cfg(target_os = "none")]
use crate::apic::{
    self, LAPIC_IPI_VECTOR, LAPIC_MMIO_BYTES, LAPIC_MMIO_PHYS_BASE, LAPIC_TIMER_VECTOR, Lapic,
    TIMER_PERIOD_COUNT, VolatileLapicMmio,
};
use crate::gdt;
#[cfg(target_os = "none")]
use crate::idt;
#[cfg(target_os = "none")]
use crate::limine::LIMINE_MP_REQUEST;
#[cfg(target_os = "none")]
use crate::limine::LIMINE_MP_RESPONSE_X86_64_X2APIC;
#[cfg(any(target_os = "none", test))]
use crate::limine::MpInfo;
#[cfg(target_os = "none")]
use crate::limine::SyncCell;
#[cfg(target_os = "none")]
use crate::percpu;
#[cfg(target_os = "none")]
use crate::percpu::{GsBaseOps as _, NativeGsBase};
#[cfg(any(target_os = "none", test))]
use crate::syscall_entry::KernelPerCpu;
#[cfg(target_os = "none")]
use core::ptr;
#[cfg(target_os = "none")]
use core::sync::atomic::AtomicU8;
#[cfg(target_os = "none")]
use core::sync::atomic::AtomicU32;
#[cfg(target_os = "none")]
use core::sync::atomic::{AtomicU64, Ordering};

/// The per-AP idle stack (16 KiB, 16-byte aligned). Interrupts on an AP
/// arrive on its current RSP, and the AP switches here first thing, so the
/// stack must outlive the kernel.
#[repr(C, align(16))]
pub struct ApIdleStack {
    pub bytes: [u8; 16 * 1024],
}

/// Per-AP idle stacks, indexed by bank slot.
#[cfg(target_os = "none")]
pub static AP_IDLE_STACKS: [SyncCell<ApIdleStack>; gdt::MAX_AP_BANKS] = [const {
    SyncCell::new(ApIdleStack {
        bytes: [0; 16 * 1024],
    })
}; gdt::MAX_AP_BANKS];

/// Per-AP per-CPU areas (the syscall-entry layout: the first two fields are
/// GS-pinned by the stub). `reserved[0]` names this bank's slot — the
/// interrupt dispatcher reads it GS-relative to attribute ticks and IPIs;
/// the offsets are pinned by a host test.
#[cfg(target_os = "none")]
pub static AP_PER_CPU: [SyncCell<KernelPerCpu>; gdt::MAX_AP_BANKS] =
    [const { SyncCell::new(KernelPerCpu::empty()) }; gdt::MAX_AP_BANKS];

/// Bank-slot readiness: 0 = not started, else `lapic_id + 1` (a LAPIC id is
/// never all-ones, so the zero value cannot be a live id). Stored with
/// release semantics by the AP, polled acq_rel by the BSP.
#[cfg(target_os = "none")]
static READY: [AtomicU32; gdt::MAX_AP_BANKS] = [const { AtomicU32::new(0) }; gdt::MAX_AP_BANKS];

/// Bank-slot timer-tick counts, bumped by the LAPIC-timer interrupt on the
/// owning AP. The BSP polls these in its bounded waits.
#[cfg(target_os = "none")]
static TICKS: [AtomicU64; gdt::MAX_AP_BANKS] = [const { AtomicU64::new(0) }; gdt::MAX_AP_BANKS];

/// Bank-slot directed-IPI counts, bumped by the IPI interrupt on the
/// owning AP.
#[cfg(target_os = "none")]
static IPI_COUNT: [AtomicU64; gdt::MAX_AP_BANKS] = [const { AtomicU64::new(0) }; gdt::MAX_AP_BANKS];

/// The LAPIC id each bank slot serves: 0 = unassigned, else the id. Written
/// by the BSP before publishing the AP's entry, read by both sides.
#[cfg(target_os = "none")]
static SLOT_LAPIC_ID: [AtomicU32; gdt::MAX_AP_BANKS] =
    [const { AtomicU32::new(0) }; gdt::MAX_AP_BANKS];

/// The HHDM offset, published by the BSP before the first AP wakes. The AP
/// reads this instead of the Limine request: one kernel-owned handoff
/// point, acquire/release-ordered with the entry publication.
#[cfg(target_os = "none")]
static SMP_HHDM: AtomicU64 = AtomicU64::new(0);

/// The bring-up report, stored by [`bsp_bring_up`] and consumed by
/// [`release_and_collect`] at launch.
#[cfg(target_os = "none")]
static STORED_REPORT: SyncCell<Option<SmpReport>> = SyncCell::new(None);

/// The go signal: 0 = hold (the AP spins with IF clear, taking no
/// interrupts), 1 = go (enable interrupts and park). The BSP publishes it
/// once boot-time initialization is done — an AP taking timer ticks while
/// the BSP is mid-initialization races the init writes, and the race was
/// observed as a not-present fault inside the BSP's pool-init copy.
#[cfg(target_os = "none")]
static SMP_GO: AtomicU64 = AtomicU64::new(0);

/// Bounded-wait budget in spin iterations. Generous on any plausible host:
/// an AP that misses it is a real failure, not a slow boot. The bound is a
/// spin count, not a time claim (seconds under KVM, longer under TCG).
#[cfg(target_os = "none")]
const SPIN_BUDGET: u64 = 1 << 30;

/// The per-AP boot stages, written by the AP into its own stage byte as it
/// passes each point, and read by the BSP's bounded waits. The evidence
/// reaches the serial port before the failure rather than after it — the
/// only ordering that survives the failure it describes. One byte, one
/// writer (the AP), one reader (the BSP): a plain store, a stage read late
/// costs a reader nothing.
///
/// The realization is F's (the sibling kernel's `ap.rs` parameter-block
/// stage byte), narrowed: Limine hands this kernel's APs long mode on the
/// kernel page tables directly, so F's trampoline stages 1–8 (real mode
/// through the on-ramp) do not exist here and stage numbering starts at
/// the arrival point.
/// The stage vocabulary is not target-gated: the IPI handler (shared with
/// the host test build through the dispatcher) records SERVED against it.
mod stage {
    /// The slot is armed; kernel code on this AP is running.
    pub const ARRIVED: u8 = 1;
    /// Its GDT/TSS/IST1 banks and its selectors are its own.
    pub const TABLES: u8 = 2;
    /// Its GS bank and parked user base are installed.
    pub const GS_BANK: u8 = 3;
    /// Its local APIC is adopted and the timer armed.
    pub const LAPIC: u8 = 4;
    /// Its IDTR names the shared table; interrupts still disabled.
    pub const IDT: u8 = 5;
    /// Readiness published; holding for the go signal, IF clear.
    pub const HOLDING: u8 = 6;
    /// Released: interrupts on, ticking, parked.
    pub const LIVE: u8 = 7;
    /// Served at least one directed IPI (recorded by the IPI handler on
    /// this AP). Splits "the IPI never arrived" from "it arrived and the
    /// BSP cannot see the counter".
    pub const SERVED: u8 = 8;

    // The numbering is the report's grammar — monotone, one step apart,
    // ending at SERVED — pinned where the values are declared. (The pin
    // also keeps every stage live on the host build, where only the IPI
    // counter's SERVED record runs.)
    const _: () = {
        assert!(ARRIVED == 1);
        assert!(TABLES == ARRIVED + 1);
        assert!(GS_BANK == TABLES + 1);
        assert!(LAPIC == GS_BANK + 1);
        assert!(IDT == LAPIC + 1);
        assert!(HOLDING == IDT + 1);
        assert!(LIVE == HOLDING + 1);
        assert!(SERVED == LIVE + 1);
    };

    /// What each stage is called, for the BSP's failure line. Only the
    /// kernel target's timeouts call it in production; the host build
    /// keeps it for the vocabulary test that pins the wording.
    #[must_use]
    #[cfg_attr(not(target_os = "none"), allow(dead_code))]
    pub const fn name(stage: u8) -> &'static str {
        match stage {
            ARRIVED => "in kernel code, slot taken",
            TABLES => "its own descriptor tables",
            GS_BANK => "its GS bank installed",
            LAPIC => "local apic adopted, timer armed",
            IDT => "idtr armed",
            HOLDING => "readiness published, holding for go",
            LIVE => "released and ticking",
            SERVED => "served its directed IPI",
            // Zero is what the slot says before the AP writes anything: a
            // different finding from dying part-way — it never executed.
            0 => "nothing; it never executed",
            _ => "not a stage this build names",
        }
    }
}

/// Per-AP stage bytes, one writer per slot (the AP itself), read by the
/// BSP's waits. A plain byte store is atomic here; ordering against it is
/// not needed — a stage read late is a stage reported late. Target-gated
/// (only the kernel target writes stages); the vocabulary itself stays
/// host-visible for the wording test.
#[cfg(target_os = "none")]
static STAGE: [AtomicU8; gdt::MAX_AP_BANKS] = [const { AtomicU8::new(0) }; gdt::MAX_AP_BANKS];

/// The AP records its stage. Called from the AP on its own slot.
#[cfg(target_os = "none")]
fn record_stage(slot: usize, stage: u8) {
    STAGE[slot].store(stage, Ordering::Relaxed);
}

/// The stage an AP reached, for the BSP's failure line.
#[cfg(target_os = "none")]
fn stage_of(slot: usize) -> u8 {
    STAGE[slot].load(Ordering::Relaxed)
}

/// What the SMP bring-up proved, in bank-slot order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmpReport {
    /// CPUs Limine named, including the bootstrap processor.
    pub cpu_count: u32,
    /// The bootstrap processor's LAPIC id.
    pub bsp_lapic_id: u32,
    /// How many APs reported ready, timer alive, and IPI-served.
    pub aps_started: u32,
    /// AP LAPIC ids by bank slot (0 = no AP in that slot).
    pub ap_lapic_ids: [u32; gdt::MAX_AP_BANKS],
    /// The quietest AP's timer-tick count (all are ≥ this).
    pub min_ticks: u64,
    /// The quietest AP's served-IPI count (all are ≥ this).
    pub min_ipis: u64,
}

/// This CPU's bank slot, from its GS-relative per-CPU area. The BSP's area
/// reads slot 0.
///
/// VALID ONLY WHILE COUNTED VECTORS (timer/IPI) CANNOT FIRE FROM RING 3:
/// Counts one LAPIC-timer tick on the interrupting CPU's slot.
///
/// Attribution is GS-FREE (the LAPIC's own ID register): once an AP
/// hosts a ring-3 guest, interrupt entry does not swap GS and a gs:16
/// read would name the USER base — attributing every tick to slot 0.
#[cfg(target_os = "none")]
pub fn count_tick() {
    let slot = slot_from_lapic(SMP_HHDM.load(Ordering::Acquire));
    if slot < gdt::MAX_AP_BANKS {
        TICKS[slot].fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts one served directed IPI on the interrupting CPU's slot
/// (GS-free attribution — see [`count_tick`]).
#[cfg(target_os = "none")]
pub fn count_ipi() {
    let slot = slot_from_lapic(SMP_HHDM.load(Ordering::Acquire));
    if slot < gdt::MAX_AP_BANKS {
        IPI_COUNT[slot].fetch_add(1, Ordering::Relaxed);
        // The AP's own claim, for the evidence timeout: a slot that says
        // SERVED served the IPI and the BSP cannot see the counter; a slot
        // below LIVE means the IPI never arrived here at all.
        STAGE[slot].store(stage::SERVED, Ordering::Relaxed);
    }
}

// The host test build runs no ISRs: nothing to count.
#[cfg(not(target_os = "none"))]
pub fn count_tick() {}
#[cfg(not(target_os = "none"))]
pub fn count_ipi() {}

/// Per-slot work mailbox: the task index + 1 a parked AP should run
/// (0 = nothing). The BSP's wake path posts and IPIs; the AP's loop
/// takes. Release on post, acquire on take — the task's saved frame and
/// space are fully built before the mailbox flips.
#[cfg(target_os = "none")]
static AP_WORK: [AtomicU64; gdt::MAX_AP_BANKS] = [const { AtomicU64::new(0) }; gdt::MAX_AP_BANKS];

/// How many APs came up, recorded by [`release_and_collect`]. Read by
/// the wave's setup long after the evidence line — the driver static it
/// would otherwise live in is armed only inside `guest_main`, which runs
/// AFTER this release.
#[cfg(target_os = "none")]
static APS_UP: AtomicU64 = AtomicU64::new(0);

/// The recorded AP count (0 on a 1-CPU boot).
#[cfg(target_os = "none")]
#[must_use]
pub fn aps_up() -> usize {
    APS_UP.load(Ordering::Acquire) as usize
}

/// The bin-owned AP idle loop. `arch` cannot call bin code directly, so
/// the wave installs the hook before the APs go live; an uninstalled
/// hook leaves the APs parked exactly as the SMP slice left them.
#[cfg(target_os = "none")]
static AP_IDLE_ENTRY: AtomicU64 = AtomicU64::new(0);

/// Installs the AP idle loop (bin-owned). Called once at launch, before
/// the APs are released.
///
/// # Safety
///
/// Must run before the GO release: an AP that passes the hold loop reads
/// the hook once and jumps.
#[cfg(target_os = "none")]
pub unsafe fn install_ap_idle_entry(hook: extern "sysv64" fn(usize) -> !) {
    // The store itself is atomic; the SAFETY contract is the EXCLUSIVE
    // pre-GO timing (no AP may read a half-installed hook — release store
    // paired with the reader's acquire).
    AP_IDLE_ENTRY.store(hook as usize as u64, Ordering::Release);
}

/// Posts `task` (index) to `slot`'s mailbox: the parked AP runs it next.
#[cfg(target_os = "none")]
pub fn ap_post_work(slot: usize, task: usize) {
    AP_WORK[slot].store(task as u64 + 1, Ordering::Release);
}

/// Takes this AP's posted work, if any (release/ acquire against the
/// poster's fully-built resume state).
#[cfg(target_os = "none")]
pub fn ap_take_work(slot: usize) -> Option<usize> {
    let v = AP_WORK[slot].swap(0, Ordering::Acquire);
    usize::try_from(v).ok().and_then(|v| v.checked_sub(1))
}

/// This CPU's bank slot (gs:16, reserved[0]). KERNEL-MODE ONLY: the
/// syscall entry stub has already swapped to the kernel GS base when this
/// runs. Interrupt entry does NOT swap GS — an interrupt handler reading
/// this names the user base once a guest runs (see the GS-free
/// attribution in [`count_tick`]).
#[must_use]
pub fn this_cpu_slot() -> usize {
    let v: u64;
    // SAFETY: gs-relative read of this CPU's own per-CPU area, valid under
    // the kernel-GS condition documented above. The slot byte is installed
    // once at AP bring-up, so `readonly` (not `nomem`) is the honest
    // contract: the asm reads memory it does not write.
    unsafe {
        core::arch::asm!(
            "mov {v}, gs:16",
            v = out(reg) v,
            options(readonly, nostack, preserves_flags)
        );
    }
    v as usize
}

/// The task this CPU's router answers for (gs:40 = reserved[3], the
/// per-CPU current). KERNEL-MODE ONLY (see [`this_cpu_slot`]); 0 = none.
/// The BSP's pick and the AP's resume both install it before entering
/// ring 3, which makes the router's task lookup per-CPU — a single
/// global `current` breaks the moment two CPUs answer different tasks.
#[must_use]
pub fn current_task() -> Option<usize> {
    let v: u64;
    // SAFETY: gs-relative read at byte 40 (16 + 3*8 = reserved[3]),
    // installed before ring-3 entry, kernel GS active. The stored value
    // is task+1, so 0 = none and task 0 reads back as Some(0).
    unsafe {
        core::arch::asm!(
            "mov {v}, gs:40",
            v = out(reg) v,
            options(readonly, nostack, preserves_flags)
        );
    }
    usize::try_from(v).ok().and_then(|v| v.checked_sub(1))
}

/// The program frame this CPU's router reads and writes the guest block
/// through (gs:32 = reserved[4]). KERNEL-MODE ONLY (see
/// [`this_cpu_slot`]). Per-CPU because two CPUs dispatching concurrently
/// would otherwise write each other's program pages through the shared
/// HHDM alias.
#[must_use]
pub fn prog_frame() -> u64 {
    let v: u64;
    // SAFETY: gs-relative read at byte 32 (16 + 4*8 = reserved[4]),
    // installed before ring-3 entry, kernel GS active.
    unsafe {
        core::arch::asm!(
            "mov {v}, gs:32",
            v = out(reg) v,
            options(readonly, nostack, preserves_flags)
        );
    }
    v
}

/// Installs this CPU's program frame for the router's block I/O.
#[cfg(target_os = "none")]
pub fn set_prog_frame(frame: u64) {
    // SAFETY: gs-relative write of this CPU's own per-CPU area, kernel
    // GS active, no other writer on this CPU.
    unsafe {
        core::arch::asm!(
            "mov gs:32, {v}",
            v = in(reg) frame,
            options(nostack)
        );
    }
}

/// The caller identity this CPU's router dispatches for (gs:48 =
/// reserved[5], the packed process handle; 0 = none). KERNEL-MODE ONLY
/// (see [`this_cpu_slot`]). Per-CPU for the same reason as the program
/// frame: two CPUs dispatching concurrently must each answer their own
/// task.
#[must_use]
pub fn caller_handle() -> u64 {
    let v: u64;
    // SAFETY: gs-relative read at byte 48 (16 + 5*8 = reserved[5]),
    // installed before ring-3 entry, kernel GS active.
    unsafe {
        core::arch::asm!(
            "mov {v}, gs:48",
            v = out(reg) v,
            options(readonly, nostack, preserves_flags)
        );
    }
    v
}

/// Installs this CPU's packed caller handle (0 = none).
#[cfg(target_os = "none")]
pub fn set_caller_handle(packed: u64) {
    // SAFETY: gs-relative write of this CPU's own per-CPU area, kernel
    // GS active, no other writer on this CPU.
    unsafe {
        core::arch::asm!(
            "mov gs:48, {v}",
            v = in(reg) packed,
            options(nostack)
        );
    }
}

/// Installs the per-CPU current-task index (0 = none) for THIS cpu.
#[cfg(target_os = "none")]
pub fn set_current_task(task: usize) {
    let v = (task as u64).saturating_add(1);
    // SAFETY: gs-relative write of this CPU's own per-CPU area, kernel
    // GS active, no other writer on this CPU.
    unsafe {
        core::arch::asm!(
            "mov gs:40, {v}",
            v = in(reg) v,
            options(nostack)
        );
    }
}

/// Clears this CPU's current-task slot (the escape scripts answer with
/// no task: a stale slot would route an escape syscall into sched mode).
#[cfg(target_os = "none")]
pub fn clear_current_task() {
    // SAFETY: gs-relative write of this CPU's own per-CPU area.
    unsafe {
        core::arch::asm!("mov qword ptr gs:40, 0", options(nostack));
    }
}

/// Directs the counted IPI vector at `slot`'s LAPIC — the parked AP's
/// `hlt` exits and its loop takes the posted work.
///
/// # Safety
///
/// `slot` must name a started, holding-or-live AP.
#[cfg(target_os = "none")]
pub unsafe fn wake_ap_slot(hhdm: u64, slot: usize) -> Result<(), &'static str> {
    // SAFETY: caller contract; the window wraps this CPU's own LAPIC
    // bank, whose ICR addresses the target's LAPIC id.
    unsafe {
        with_current_cpu_lapic(hhdm, |lapic| {
            lapic.send_ipi(
                SLOT_LAPIC_ID[slot].load(Ordering::Relaxed),
                LAPIC_IPI_VECTOR,
            )
        })
    }
}

/// The slot whose banked LAPIC answers at THIS cpu — read from the
/// LAPIC's own ID register, never GS (see [`count_tick`]). The register
/// file is banked per CPU, so the same window address names the
/// interrupting CPU's own ID everywhere. No match attributes to the BSP
/// slot (the pre-SMP behavior).
#[cfg(target_os = "none")]
fn slot_from_lapic(hhdm: u64) -> usize {
    let Some(self_id) = lapic_self_id(hhdm) else {
        return 0;
    };
    let mut ids = [0u32; gdt::MAX_AP_BANKS];
    for (slot, id) in ids.iter_mut().enumerate() {
        *id = SLOT_LAPIC_ID[slot].load(Ordering::Relaxed);
    }
    match_slot_ids(&ids, self_id)
}

/// The pure half of [`slot_from_lapic`]: the first slot whose recorded
/// LAPIC id matches, else the BSP slot. The host lib target shows it
/// unused (its production caller is target-gated) — the vocabulary test
/// pins it there.
#[must_use]
#[cfg_attr(not(target_os = "none"), allow(dead_code))]
fn match_slot_ids(ids: &[u32], self_id: u32) -> usize {
    for (slot, &id) in ids.iter().enumerate() {
        if id == self_id {
            return slot;
        }
    }
    0
}

/// Reads THIS cpu's own LAPIC id through the shared MMIO window (each
/// CPU's LAPIC answers at the same address). The host test build has no
/// MMIO: `None` attributes to the BSP slot, same as a window failure.
#[cfg(target_os = "none")]
fn lapic_self_id(hhdm: u64) -> Option<u32> {
    let Some(virt) = LAPIC_MMIO_PHYS_BASE.checked_add(hhdm) else {
        return None;
    };
    // SAFETY: the window wraps the LAPIC MMIO page the BSP mapped; this
    // CPU reads its own banked register file.
    let Some(window) = (unsafe { MmioWindow::new((virt as usize) as *mut u8, LAPIC_MMIO_BYTES) })
    else {
        return None;
    };
    use crate::apic::LapicMmio as _;
    let mut mmio = VolatileLapicMmio::new(window);
    Some(mmio.read32(crate::apic::REG_ID) >> 24)
}

#[cfg(not(target_os = "none"))]
#[allow(dead_code)] // the production caller is target-gated; the stub keeps slot_from_lapic compilable on both targets
fn lapic_self_id(_hhdm: u64) -> Option<u32> {
    None
}

/// Volatile field reader for Limine-owned memory.
///
/// # Safety
///
/// `field` must point into a Limine-populated structure that stays alive
/// for the kernel's lifetime, and be aligned for `T`.
#[cfg(target_os = "none")]
unsafe fn read_limine<T: Copy>(field: *const T) -> T {
    // SAFETY: caller contract; aligned volatile read of bootloader memory.
    unsafe { ptr::read_volatile(field) }
}

/// Returns the MP response contents, or the boot-refusal reason.
#[cfg(target_os = "none")]
fn mp_response() -> Result<(u32, u32, u64, *const *const MpInfo), &'static str> {
    let Some(resp) = LIMINE_MP_REQUEST.response() else {
        return Err("no MP response (the request was not answered)");
    };
    // SAFETY: Limine-populated response, alive for the kernel lifetime.
    unsafe {
        let flags = read_limine(&raw const (*resp).flags);
        if flags & LIMINE_MP_RESPONSE_X86_64_X2APIC != 0 {
            return Err("x2APIC enabled (the kernel speaks xAPIC MMIO only)");
        }
        let bsp = read_limine(&raw const (*resp).bsp_lapic_id);
        let count = read_limine(&raw const (*resp).cpu_count);
        let cpus = read_limine(&raw const (*resp).cpus);
        Ok((flags, bsp, count, cpus))
    }
}

/// Starts every parked AP, waits (bounded) for each to report, and runs the
/// timer + directed-IPI evidence on all of them. Safe on a single-CPU host:
/// Limine answers with the BSP alone and no AP work runs.
///
/// # Safety
///
/// BSP boot context, IF clear, after `apic::bring_up` (the LAPIC window is
/// mapped) and after the IDT is armed. Runs exactly once.
#[cfg(target_os = "none")]
pub unsafe fn bsp_bring_up(hhdm: u64) -> Result<SmpReport, &'static str> {
    let (_, bsp_lapic_id, cpu_count, cpus) = mp_response()?;
    if cpu_count == 0 {
        return Err("MP response named zero CPUs");
    }
    if cpu_count as usize > gdt::MAX_AP_BANKS {
        return Err("MP response names more CPUs than the kernel banks");
    }

    // Publish the HHDM offset before any AP can wake: the AP reads this
    // (acquire) rather than the Limine request.
    SMP_HHDM.store(hhdm, Ordering::Release);

    // Assign bank slots and publish each AP's entry. The slot index rides
    // `extra_argument` (protocol: free for use), written before the
    // release-store to `goto_address` that wakes the parked AP.
    let mut started: u32 = 0;
    let mut slot: usize = 1;
    for i in 0..cpu_count as usize {
        // SAFETY: `cpus` is Limine's array of `cpu_count` live pointers.
        let info = unsafe { read_limine(cpus.add(i)) };
        if info.is_null() {
            return Err("MP response contained a null CPU slot");
        }
        // SAFETY: Limine-populated MpInfo, alive for the kernel lifetime.
        let lapic_id = unsafe { read_limine(&raw const (*info).lapic_id) };
        if lapic_id == bsp_lapic_id {
            continue;
        }
        if slot >= gdt::MAX_AP_BANKS {
            return Err("more APs than the kernel's bank slots");
        }
        SLOT_LAPIC_ID[slot].store(lapic_id, Ordering::Relaxed);
        // SAFETY: protocol-declared free-for-use field; the AP observes it
        // through the same release/acquire handshake as the entry below.
        unsafe {
            ptr::write_volatile(&raw const (*info).extra_argument as *mut u64, slot as u64);
        }
        let entry_addr = ap_entry as *const () as usize as u64;
        // SAFETY: `info` is a non-null Limine-populated `MpInfo` alive for the
        // kernel's lifetime; taking the address of `goto_address` does not read it.
        let published = unsafe { &raw const (*info).goto_address };
        // SAFETY: the protocol's wake handshake — an atomic release store
        // to `goto_address`; the parked AP reads it with acquire semantics
        // in bootloader code and jumps. The field is 8-byte aligned and
        // alive for the kernel's lifetime.
        unsafe {
            (*published.cast_mut().cast::<AtomicU64>()).store(entry_addr, Ordering::Release);
        }
        started += 1;
        slot += 1;
    }

    // Bounded wait for every AP's readiness flag. A timeout names the
    // stage the AP reached — the whole point of the stage byte: the
    // evidence exists even when the AP is gone and could not print.
    for s in 1..slot {
        let mut spins: u64 = 0;
        while READY[s].load(Ordering::Acquire) == 0 {
            spins += 1;
            if spins > SPIN_BUDGET {
                let reached = stage_of(s);
                return Err(never_reported(s, reached));
            }
            core::hint::spin_loop();
        }
    }

    // Per AP: send the directed IPI now. The AP holds with IF clear until
    // the go signal, so the IPI parks in its IRR and is served the moment
    // the AP goes live — the evidence lands post-launch, see
    // [`collect_evidence`].
    for s in 1..slot {
        // SAFETY: BSP context; the LAPIC window is mapped and the ICR is
        // this CPU's own register file.
        unsafe {
            with_current_cpu_lapic(hhdm, |lapic| {
                lapic.send_ipi(SLOT_LAPIC_ID[s].load(Ordering::Relaxed), LAPIC_IPI_VECTOR)
            })?;
        }
    }

    let mut ap_lapic_ids = [0u32; gdt::MAX_AP_BANKS];
    for (s, id) in ap_lapic_ids.iter_mut().enumerate() {
        *id = SLOT_LAPIC_ID[s].load(Ordering::Relaxed);
    }
    APS_UP.store(u64::from(started), Ordering::Release);
    let report = SmpReport {
        cpu_count: cpu_count as u32,
        bsp_lapic_id,
        aps_started: started,
        ap_lapic_ids,
        min_ticks: 0,
        min_ipis: 0,
    };
    // SAFETY: exclusive boot write; launch consumes it once.
    unsafe {
        *STORED_REPORT.as_mut_ptr() = Some(report);
    }
    Ok(report)
}

/// Releases the APs (they enable interrupts and serve their pending IPI and
/// timer), waits — bounded — for every AP's timer tick and directed-IPI
/// evidence, and returns the full gate report.
///
/// # Safety
///
/// BSP boot context; [`bsp_bring_up`] completed and the caller has finished
/// every boot-time write the APs' interrupt handlers could race with.
#[cfg(target_os = "none")]
pub unsafe fn release_and_collect() -> Result<SmpReport, &'static str> {
    let report = {
        // SAFETY: exclusive boot read of the stored bring-up report.
        let stored = unsafe { ptr::read_volatile(STORED_REPORT.as_ptr()) };
        stored.ok_or("the SMP bring-up report was never stored")?
    };
    // Snapshot the baselines BEFORE the go release: the go signal is what
    // makes the APs serve their pending IPIs, so a baseline read after it
    // races the serve and can observe the post-bump value — against which
    // the poll then waits forever. This race was the 2-vCPU wave death.
    let mut pre_ipi = [0u64; gdt::MAX_AP_BANKS];
    for s in 1..=(report.aps_started as usize) {
        pre_ipi[s] = IPI_COUNT[s].load(Ordering::Acquire);
    }
    SMP_GO.store(1, Ordering::Release);
    let mut min_ipis: u64 = 0;
    let mut min_ticks: u64 = 0;
    let mut first = true;
    for s in 1..=(report.aps_started as usize) {
        let mut spins: u64 = 0;
        while IPI_COUNT[s].load(Ordering::Acquire) == pre_ipi[s] {
            spins += 1;
            if spins > SPIN_BUDGET {
                let reached = stage_of(s);
                return Err(never_served(s, reached));
            }
            core::hint::spin_loop();
        }
        let mut tspins: u64 = 0;
        while TICKS[s].load(Ordering::Acquire) == 0 {
            tspins += 1;
            if tspins > SPIN_BUDGET {
                let reached = stage_of(s);
                return Err(never_ticked(s, reached));
            }
            core::hint::spin_loop();
        }
        let ipis = IPI_COUNT[s].load(Ordering::Acquire) - pre_ipi[s];
        let ticks = TICKS[s].load(Ordering::Acquire);
        if first || ipis < min_ipis {
            min_ipis = ipis;
        }
        if first || ticks < min_ticks {
            min_ticks = ticks;
        }
        first = false;
    }
    Ok(SmpReport {
        min_ticks,
        min_ipis,
        ..report
    })
}

/// Prints the stage an AP reached, then returns the failure sentence for
/// the wait that gave up on it. F's rule: the give-up path prints the last
/// stage either way, because a core that is gone is exactly the one that
/// cannot print. The print runs on the BSP (the AP prints nothing), so the
/// boot log stays a fixture.
#[cfg(target_os = "none")]
fn stage_timeout(slot: usize, reached: u8, what: &'static str) -> &'static str {
    use crate::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};
    use core::fmt::Write as _;
    // The AP's bank carries the diagnosis: reserved[1] = the directed IPI
    // seen pending in this LAPIC's IRR while holding; reserved[2] = the
    // LAPIC id the AP's own registers reported (versus what Limine's MP
    // table claimed and what the IPI addressed).
    let bank = (&raw const AP_PER_CPU[slot]) as *mut KernelPerCpu;
    // SAFETY: read of an AP's bank whose AP is halted or parked; the BSP
    // is the only writer of nothing here.
    let (irr_pending, self_lapic_id, claimed) = unsafe {
        (
            (*bank).reserved[1],
            (*bank).reserved[2],
            SLOT_LAPIC_ID[slot].load(Ordering::Relaxed),
        )
    };
    if let Some(io) = unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }
        && let Some(mut serial) = Uart16550::new(COM1_PORT, io)
    {
        let _ = writeln!(
            serial,
            "smp: ap slot {slot} gave up at stage {reached}, {}; irr pending {}, self id {}, claimed id {}",
            stage::name(reached),
            irr_pending,
            self_lapic_id,
            claimed
        );
    }
    what
}

#[cfg(target_os = "none")]
fn never_reported(slot: usize, reached: u8) -> &'static str {
    stage_timeout(slot, reached, "an AP never reported ready")
}

#[cfg(target_os = "none")]
fn never_served(slot: usize, reached: u8) -> &'static str {
    stage_timeout(slot, reached, "an AP never served its directed IPI")
}

#[cfg(target_os = "none")]
fn never_ticked(slot: usize, reached: u8) -> &'static str {
    stage_timeout(slot, reached, "an AP's LAPIC timer never ticked")
}

/// Runs `f` with this CPU's LAPIC driver (the shared MMIO window banked
/// per CPU).
///
/// # Safety
///
/// The LAPIC window must already be mapped (`apic::bring_up` on the BSP;
/// the mapping rides the shared kernel page tables).
#[cfg(target_os = "none")]
unsafe fn with_current_cpu_lapic<R>(
    hhdm: u64,
    f: impl FnOnce(&mut Lapic<&mut VolatileLapicMmio>) -> Result<R, &'static str>,
) -> Result<R, &'static str> {
    let virt = LAPIC_MMIO_PHYS_BASE
        .checked_add(hhdm)
        .ok_or("HHDM + LAPIC base overflow")?;
    let base = (virt as usize) as *mut u8;
    // SAFETY: the window covers the LAPIC MMIO page mapped for the whole
    // kernel by `bring_up`; this CPU touches its own banked registers.
    let window = unsafe { MmioWindow::new(base, LAPIC_MMIO_BYTES) }
        .ok_or("LAPIC MMIO window validation failed")?;
    let mut mmio = VolatileLapicMmio::new(window);
    let mut lapic = Lapic::new(&mut mmio);
    f(&mut lapic)
}

/// Top of bank `slot`'s idle stack. The AP park-return resets RSP here:
/// a parked task's router frame is abandoned with the task (it resumes
/// fresh from its saved frame), and without the reset every park would
/// march the loop's stack deeper through the task's kernel stack until
/// it overflows.
#[cfg(target_os = "none")]
#[must_use]
pub fn ap_idle_stack_top(slot: usize) -> u64 {
    (core::ptr::addr_of!(AP_IDLE_STACKS) as usize
        + slot * core::mem::size_of::<ApIdleStack>()
        + core::mem::size_of::<ApIdleStack>()) as u64
}

/// The parked AP's entry. Limine jumps here in the BSP's state (long mode,
/// kernel page tables, its own stack, IF clear) with the CPU's `MpInfo` in
/// RDI. Never returns.
///
/// # Safety
///
/// Called by Limine only, on an AP, with `extra_argument` naming this AP's
/// assigned bank slot and no other CPU touching the slot's banks.
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
/// The naked AP entry: switches off the bootloader stack BEFORE any
/// compiler-generated code runs. A normal Rust prologue spills arguments
/// onto the incoming (bootloader-owned) stack; after the switch those
/// slots live in zeroed .bss and every spilled local reads back garbage —
/// the AP handed `cpu_enable` an hhdm of 0 exactly this way. Here the
/// slot, the stack top and the protocol info travel in callee-saved and
/// argument registers across the switch.
#[unsafe(naked)]
extern "sysv64" fn ap_entry(_info: &'static MpInfo) -> ! {
    core::arch::naked_asm!(
        "mov r12, rdi",                    // the protocol's MpInfo
        "mov r14, qword ptr [r12 + 24]",   // slot = extra_argument
        // Refuse a protocol violation (a slot beyond the banks) instead of
        // computing a stack outside the array: halt with IF clear, like
        // ap_fail, but before any bank is touched.
        "cmp r14, {banks}",
        "jae 2f",
        "mov r15, r14",
        "shl r15, 14",                     // slot * 16 KiB
        "lea rbx, [rip + {stacks}]",
        "lea r15, [rbx + r15 + 16384]",    // top of this slot's idle stack
        "mov rsp, r15",
        "xor ebp, ebp",
        "mov rdi, r14",                    // arg 1: slot
        "mov rsi, r15",                    // arg 2: stack top
        "mov rdx, r12",                    // arg 3: MpInfo
        "call {ap_main}",
        "ud2",
        "2:",
        "cli",
        "3:",
        "hlt",
        "jmp 3b",
        banks = const gdt::MAX_AP_BANKS,
        stacks = sym AP_IDLE_STACKS,
        ap_main = sym ap_main,
    );
}

/// The AP's real bring-up, running on its own idle stack.
///
/// # Safety
///
/// Called from [`ap_entry`] only, on the AP's switched stack, IF clear,
/// with `slot` naming this AP's banks and `info` the protocol slot the
/// BSP armed.
#[cfg(target_os = "none")]
extern "sysv64" fn ap_main(slot: usize, top: u64, info: &'static MpInfo) -> ! {
    let _ = info;
    // The HHDM offset the BSP published before waking this AP.
    let hhdm = SMP_HHDM.load(Ordering::Acquire);

    /// Whether this AP's LAPIC IRR currently latches `vector` — read
    /// through the shared LAPIC window (banked per CPU).
    fn irr_has(hhdm: u64, vector: u8) -> bool {
        let Some(virt) = LAPIC_MMIO_PHYS_BASE.checked_add(hhdm) else {
            return false;
        };
        // SAFETY: the window wraps the LAPIC MMIO page the BSP mapped;
        // this AP reads its own banked register file.
        let Some(window) =
            (unsafe { MmioWindow::new((virt as usize) as *mut u8, LAPIC_MMIO_BYTES) })
        else {
            return false;
        };
        use crate::apic::LapicMmio as _;
        let mut mmio = VolatileLapicMmio::new(window);
        let reg =
            crate::apic::REG_IRR_BASE + (u16::from(vector) / 32) * crate::apic::LAPIC_REG_STRIDE;
        let bit = 1u32 << (u16::from(vector) % 32);
        mmio.read32(reg) & bit != 0
    }

    record_stage(slot, stage::ARRIVED);

    // Per-CPU identity: own GDT/TSS, own GS bank, user GS parked at 0.
    //
    // SAFETY: ring 0, this AP's own banks, IF clear.
    unsafe {
        gdt::arm_ap_tables(slot, top);
        gdt::lgdt_base(
            &raw const gdt::AP_GLOBAL_DESCRIPTOR_TABLE[slot] as *const gdt::KernelGdt as u64,
        );
        gdt::reload_cs_and_load_data_selectors();
        gdt::load_task_register();
    }
    record_stage(slot, stage::TABLES);
    // SAFETY: the bank is this AP's exclusively-owned, mapped, 16-byte
    // aligned per-CPU area for the kernel's lifetime; IF is clear so no
    // interrupt can observe the half-set state.
    unsafe {
        (&raw const AP_PER_CPU[slot] as *mut KernelPerCpu).write(KernelPerCpu {
            kernel_stack_top: top,
            user_rsp_scratch: 0,
            reserved: {
                let mut r = [0u64; 6];
                r[0] = slot as u64; // the dispatcher's slot attribution
                r
            },
        });
        let mut gs = NativeGsBase;
        gs.write_gs_base(&raw const AP_PER_CPU[slot] as u64);
        percpu::write_kernel_gs_base(0);
    }
    record_stage(slot, stage::GS_BANK);

    // This CPU's own syscall interface: STAR/LSTAR/FMASK/EFER.SCE are
    // PER-CPU MSRs and the BSP's enable covered only itself — without
    // this, the first `syscall` from a guest running here is an invalid
    // opcode (SCE clear). SMEP/SMAP ride the same CR4 write, gated by
    // THIS CPU's own CPUID (a heterogenous board can disagree with the
    // BSP). KERNEL_GS_BASE is already parked at 0 above.
    {
        let mut cpu = crate::cpuid::NativeCpuId;
        let features = crate::cpuid::detect_features(&mut cpu);
        // SAFETY: ring 0, IF clear, this CPU's own MSRs.
        unsafe {
            crate::syscall_entry::enable_syscall_interface(
                features.has_smep(),
                features.has_smap(),
            );
        }
    }

    // This CPU's LAPIC: enable, then arm the periodic timer whose ticks are
    // the bring-up evidence.
    let Ok(self_id) = apic::cpu_enable(hhdm) else {
        ap_fail(slot, "AP LAPIC enable failed");
    };
    // The AP's own LAPIC id, for the BSP's evidence timeout: the bank
    // records what this physical LAPIC reports, versus what Limine's
    // MP table claimed and what the directed IPI addressed.
    let bank0 = (&raw const AP_PER_CPU[slot]) as *mut KernelPerCpu;
    // SAFETY: this AP's own bank.
    unsafe {
        (*bank0).reserved[2] = u64::from(self_id);
    }
    // SAFETY: ring 0; the LAPIC window is mapped and exclusive to this CPU.
    let Ok(_) = (unsafe {
        with_current_cpu_lapic(hhdm, |lapic| {
            lapic.arm_timer_periodic(LAPIC_TIMER_VECTOR, TIMER_PERIOD_COUNT);
            Ok(())
        })
    }) else {
        ap_fail(slot, "AP LAPIC timer arm failed");
    };
    record_stage(slot, stage::LAPIC);

    // The kernel's IDT is shared; only this CPU's IDTR needs arming.
    // SAFETY: ring 0; the shared IDT static stays mapped for the kernel lifetime.
    unsafe {
        idt::load_idt_register();
    }
    record_stage(slot, stage::IDT);

    // Publish readiness with IF still CLEAR: the BSP's bounded waits
    // see the AP alive while it holds. Interrupts enable only at the
    // go signal — a tick landing during the BSP's boot-time writes
    // races them, and the race was observed as a not-present fault in
    // the BSP's pool-init copy.
    READY[slot].store(
        SLOT_LAPIC_ID[slot].load(Ordering::Relaxed) + 1,
        Ordering::Release,
    );
    record_stage(slot, stage::HOLDING);

    // Hold: interrupts stay disabled until the BSP releases the APs.
    // While holding, sample this LAPIC's IRR for the directed vector:
    // a pending-but-unserved IPI is a delivery-side finding, and the
    // bank records it for the BSP's timeout line.
    loop {
        if SMP_GO.load(Ordering::Acquire) == 1 {
            break;
        }
        let pending = irr_has(hhdm, LAPIC_IPI_VECTOR);
        let bank = (&raw const AP_PER_CPU[slot]) as *mut KernelPerCpu;
        // SAFETY: this AP's own bank.
        unsafe {
            (*bank).reserved[1] = pending as u64;
        }
        core::hint::spin_loop();
    }
    // SAFETY: ring 0; IDT and per-CPU LAPIC/GDT/TSS are armed above.
    unsafe {
        core::arch::asm!("sti", options(nomem, nostack));
    }
    record_stage(slot, stage::LIVE);

    // The bin's idle loop takes over if installed (APs hosting
    // guests): it posts work via the mailbox and resumes tasks on
    // this CPU. Uninstalled, the AP parks as the SMP slice left it.
    let addr = AP_IDLE_ENTRY.load(Ordering::Acquire);
    if addr != 0 {
        // SAFETY: the installer wrote a valid bin-owned fn address.
        let hook: extern "sysv64" fn(usize) -> ! = unsafe { core::mem::transmute(addr) };
        hook(slot);
    }
    // Park: the timer and the directed IPI are serviced by the IDT on
    // this stack; no AP work exists for this build.
    loop {
        // SAFETY: ring 0 idle halt with interrupts enabled.
        unsafe {
            core::arch::asm!("hlt", options(nomem, nostack));
        }
    }
}

/// An AP that cannot even arm reports its slot on COM1 and halts (it may
/// not exit QEMU: only the BSP owns the boot verdict).
#[cfg(target_os = "none")]
fn ap_fail(slot: usize, reason: &'static str) -> ! {
    use crate::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};
    use core::fmt::Write as _;
    // SAFETY: COM1 is exclusive to the boot console; best-effort line.
    if let Some(io) = unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }
        && let Some(mut serial) = Uart16550::new(COM1_PORT, io)
    {
        let _ = writeln!(serial, "smp: ap slot {slot} failed: {reason}");
    }
    loop {
        // SAFETY: ring 0 halt with interrupts still clear.
        unsafe {
            core::arch::asm!("cli", "hlt", options(nomem, nostack));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dispatcher's GS-relative slot offset and the bank layout agree:
    /// `KernelPerCpu::reserved[0]` sits at byte 16.
    #[test]
    fn slot_lives_at_reserved_zero() {
        assert_eq!(core::mem::offset_of!(KernelPerCpu, reserved), 16);
        assert_eq!(core::mem::size_of::<KernelPerCpu>(), 64);
    }

    /// The naked entry's baked-in constants: MpInfo::extra_argument at byte
    /// 24 (`mov r14, qword ptr [r12 + 24]`) and the 16 KiB stride/top
    /// arithmetic (`shl r15, 14`, `+ 16384`). A field insertion or a stack
    /// size change must not silently miscompute the AP's identity.
    #[test]
    fn naked_entry_constants_match_layouts() {
        assert_eq!(core::mem::offset_of!(MpInfo, extra_argument), 24);
        assert_eq!(core::mem::offset_of!(MpInfo, goto_address), 16);
        assert_eq!(core::mem::size_of::<ApIdleStack>(), 1 << 14);
        assert_eq!(core::mem::align_of::<ApIdleStack>(), 16);
        assert_eq!(gdt::MAX_AP_BANKS, 8);
    }

    /// The stage vocabulary is total and worded exactly as the BSP's
    /// timeout lines print it — the T3 boot gate matches on these lines,
    /// so a wording change must be deliberate. (This test also keeps the
    /// host build's dead-code lint quiet: the vocabulary is shared with
    /// the IPI counter, but only the kernel target calls `name`.)
    /// The GS-free attribution matcher: first recorded id wins, a miss
    /// attributes to the BSP slot, and an unstarted slot's zero does not
    /// shadow a real match elsewhere.
    #[test]
    fn lapic_id_attribution_matches_first_and_falls_back_to_bsp() {
        use super::match_slot_ids;
        let ids = [0u32, 2, 5, 0, 0, 0, 0, 0];
        assert_eq!(match_slot_ids(&ids, 2), 1);
        assert_eq!(match_slot_ids(&ids, 5), 2);
        assert_eq!(match_slot_ids(&ids, 0), 0, "the BSP's id matches slot 0");
        assert_eq!(match_slot_ids(&ids, 9), 0, "no match attributes to slot 0");
        let unset = [0u32; 8];
        assert_eq!(match_slot_ids(&unset, 3), 0);
    }

    #[test]
    fn stage_vocabulary_is_total_and_worded_for_the_gate() {
        use super::stage;
        assert_eq!(stage::name(0), "nothing; it never executed");
        assert_eq!(stage::name(stage::ARRIVED), "in kernel code, slot taken");
        assert_eq!(stage::name(stage::TABLES), "its own descriptor tables");
        assert_eq!(stage::name(stage::GS_BANK), "its GS bank installed");
        assert_eq!(stage::name(stage::LAPIC), "local apic adopted, timer armed");
        assert_eq!(stage::name(stage::IDT), "idtr armed");
        assert_eq!(
            stage::name(stage::HOLDING),
            "readiness published, holding for go"
        );
        assert_eq!(stage::name(stage::LIVE), "released and ticking");
        assert_eq!(stage::name(stage::SERVED), "served its directed IPI");
        assert_eq!(stage::name(9), "not a stage this build names");
    }
}
