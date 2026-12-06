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
use core::sync::atomic::AtomicU32;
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
static TICKS: [AtomicU64; gdt::MAX_AP_BANKS] = [const { AtomicU64::new(0) }; gdt::MAX_AP_BANKS];

/// Bank-slot directed-IPI counts, bumped by the IPI interrupt on the
/// owning AP.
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
/// interrupt entry does not `swapgs`, so a tick arriving while a guest
/// runs would read the guest's GS base — with the parked user base of 0
/// that faults (linear 16 unmapped), with a crafted base it misattributes
/// at most a bounded counter (the `slot < MAX_AP_BANKS` checks below).
/// Before APs host guests, the counted-vector attribution must move
/// GS-free (per-vector stubs carrying the slot, or a conditional-swapgs
/// entry) — see the house rule in `apic.rs`.
fn this_cpu_slot() -> usize {
    let v: u64;
    // SAFETY: gs-relative read of this CPU's own per-CPU area, valid under
    // the condition documented above (ring-0-only counted vectors; IF is
    // set in ring 3 and interrupt entry does not swapgs). The slot byte is
    // installed once, before interrupts are enabled, so `readonly` (not
    // `nomem`) is the honest contract: the asm reads memory it does not
    // write.
    unsafe {
        core::arch::asm!("mov {v}, gs:16", v = out(reg) v, options(readonly, nostack, preserves_flags));
    }
    v as usize
}

/// Counts one LAPIC-timer tick on the interrupting CPU's slot.
pub fn count_tick() {
    let slot = this_cpu_slot();
    if slot < gdt::MAX_AP_BANKS {
        TICKS[slot].fetch_add(1, Ordering::Relaxed);
    }
}

/// Counts one served directed IPI on the interrupting CPU's slot.
pub fn count_ipi() {
    let slot = this_cpu_slot();
    if slot < gdt::MAX_AP_BANKS {
        IPI_COUNT[slot].fetch_add(1, Ordering::Relaxed);
    }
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
        let entry_addr = ap_entry as usize as u64;
        let published = &raw const (*info).goto_address;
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

    // Bounded wait for every AP's readiness flag.
    for s in 1..slot {
        let mut spins: u64 = 0;
        while READY[s].load(Ordering::Acquire) == 0 {
            spins += 1;
            if spins > SPIN_BUDGET {
                return Err("an AP never reported ready");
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
    let mut report = {
        // SAFETY: exclusive boot read of the stored bring-up report.
        let stored = unsafe { ptr::read_volatile(STORED_REPORT.as_ptr()) };
        stored.ok_or("the SMP bring-up report was never stored")?
    };
    SMP_GO.store(1, Ordering::Release);
    let mut min_ipis: u64 = 0;
    let mut min_ticks: u64 = 0;
    let mut first = true;
    for s in 1..=(report.aps_started as usize) {
        let pre = IPI_COUNT[s].load(Ordering::Acquire);
        let mut spins: u64 = 0;
        while IPI_COUNT[s].load(Ordering::Acquire) == pre {
            spins += 1;
            if spins > SPIN_BUDGET {
                return Err("an AP never served its directed IPI");
            }
            core::hint::spin_loop();
        }
        let mut tspins: u64 = 0;
        while TICKS[s].load(Ordering::Acquire) == 0 {
            tspins += 1;
            if tspins > SPIN_BUDGET {
                return Err("an AP's LAPIC timer never ticked");
            }
            core::hint::spin_loop();
        }
        let ipis = IPI_COUNT[s].load(Ordering::Acquire) - pre;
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

/// Top of bank `slot`'s idle stack.
#[cfg(target_os = "none")]
fn ap_idle_stack_top(slot: usize) -> u64 {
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

    // Per-CPU identity: own GDT/TSS, own GS bank, user GS parked at 0.
    //
    // SAFETY: ring 0, this AP's own banks, IF clear.
    unsafe {
        gdt::arm_ap_tables(slot);
        gdt::lgdt_base(
            &raw const gdt::AP_GLOBAL_DESCRIPTOR_TABLE[slot] as *const gdt::KernelGdt as u64,
        );
        gdt::reload_cs_and_load_data_selectors();
        gdt::load_task_register();
    }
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

    // This CPU's LAPIC: enable, then arm the periodic timer whose ticks are
    // the bring-up evidence.
    //
    // SAFETY: ring 0; the window was mapped on the BSP through the shared
    // page tables this AP runs on.
    unsafe {
        let Ok(_) = apic::cpu_enable(hhdm) else {
            ap_fail(slot, "AP LAPIC enable failed");
        };
        let Ok(_) = with_current_cpu_lapic(hhdm, |lapic| {
            lapic.arm_timer_periodic(LAPIC_TIMER_VECTOR, TIMER_PERIOD_COUNT);
            Ok(())
        }) else {
            ap_fail(slot, "AP LAPIC timer arm failed");
        };

        // The kernel's IDT is shared; only this CPU's IDTR needs arming.
        idt::load_idt_register();

        // Publish readiness with IF still CLEAR: the BSP's bounded waits
        // see the AP alive while it holds. Interrupts enable only at the
        // go signal — a tick landing during the BSP's boot-time writes
        // races them, and the race was observed as a not-present fault in
        // the BSP's pool-init copy.
        READY[slot].store(
            SLOT_LAPIC_ID[slot].load(Ordering::Relaxed) + 1,
            Ordering::Release,
        );

        // Hold: interrupts stay disabled until the BSP releases the APs.
        loop {
            if SMP_GO.load(Ordering::Acquire) == 1 {
                break;
            }
            core::hint::spin_loop();
        }
        core::arch::asm!("sti", options(nomem, nostack));

        // Park: the timer and the directed IPI are serviced by the IDT on
        // this stack; the kernel has no AP work for this slice yet.
        loop {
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
}
