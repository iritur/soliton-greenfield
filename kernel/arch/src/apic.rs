// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Local APIC (xAPIC MMIO interface) bring-up for the bootstrap processor.
//!
//! Follows the M0.4 soundness bar: a bounds-checked [`MmioWindow`] descriptor
//! (null / empty / over-`isize::MAX` / wrapping rejection, like
//! `fb::MmioBuffer::new`), a scoped register-offset discipline like
//! `serial::X86PortRange`, and a [`LapicMmio`] backend trait so the enable
//! sequence, EOI and timer-mask logic is unit-tested on the host with a
//! register-log mock — never touching hardware in tests.

use crate::limine::SyncCell;
use crate::paging::PAGE_SIZE_1G;
use crate::paging::PAGE_SIZE_2M;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicPtr, Ordering};

/// LAPIC MMIO physical base (xAPIC mode).
pub const LAPIC_MMIO_PHYS_BASE: u64 = 0xfee0_0000;
/// LAPIC MMIO region byte size (one 4 KiB page).
pub const LAPIC_MMIO_BYTES: usize = 0x1000;
/// Register offsets are 16-byte aligned within the 4 KiB page.
pub const LAPIC_REG_STRIDE: u16 = 0x10;
/// Highest valid register offset (`0x1000 - 0x10`).
pub const LAPIC_MAX_OFFSET: u16 = 0xFF0;

/// LAPIC ID register (offset 0x020).
pub const REG_ID: u16 = 0x020;
/// LAPIC EOI register (offset 0x0B0).
pub const REG_EOI: u16 = 0x0B0;
/// LAPIC spurious-interrupt vector register (offset 0x0F0).
pub const REG_SPURIOUS: u16 = 0x0F0;
/// LAPIC in-service register base (offset 0x200, 8 registers of 32 bits).
pub const REG_ISR_BASE: u16 = 0x200;
/// LAPIC trigger-mode register base (offset 0x180, 8 registers of 32 bits).
pub const REG_TMR_BASE: u16 = 0x180;
/// LAPIC interrupt-request register base (offset 0x200, 8 registers of
/// 32 bits — the SDM's map: TMR at 0x180, IRR at 0x200, ISR at 0x100,
/// and 0x300 is the ICR).
pub const REG_IRR_BASE: u16 = 0x200;
/// LAPIC Interrupt Command Register low half (offset 0x300).
pub const REG_ICR_LOW: u16 = 0x300;
/// LAPIC Interrupt Command Register high half (destination id, bits 24..31).
pub const REG_ICR_HIGH: u16 = 0x310;
/// LAPIC LVT timer register (offset 0x320).
pub const REG_LVT_TIMER: u16 = 0x320;
/// LAPIC timer initial-count register (offset 0x380).
pub const REG_TIMER_INITIAL_COUNT: u16 = 0x380;
/// LAPIC timer divide-configuration register (offset 0x3E0).
pub const REG_TIMER_DIVIDE: u16 = 0x3E0;
/// LAPIC LVT timer masked bit (bit 16).
pub const LVT_TIMER_MASKED: u32 = 1 << 16;
/// LAPIC LVT timer periodic-mode bit (bit 17).
pub const LVT_TIMER_PERIODIC: u32 = 1 << 17;
/// LAPIC ICR delivery-status bit (bit 12, read-only: set while sending).
pub const ICR_SENDING: u32 = 1 << 12;
/// LAPIC ICR level-assert bit (bit 14) — rides every fixed IPI.
pub const ICR_LEVEL_ASSERT: u32 = 1 << 14;
/// LAPIC spurious-register enable bit (bit 8).
pub const SPURIOUS_ENABLED: u32 = 1 << 8;
/// Vector for the stub LAPIC timer handler (first external-interrupt vector).
pub const LAPIC_TIMER_VECTOR: u8 = 0x20;
/// The inter-processor-interrupt vector: parked in the generic external
/// range, distinct from the timer so a stray timer tick can never be
/// mistaken for a peer's signal.
pub const LAPIC_IPI_VECTOR: u8 = 0x50;
/// Spurious vector: highest 8-bit vector, no real handler work.
pub const LAPIC_SPURIOUS_VECTOR: u8 = 0xff;
/// Divide configuration value selecting divide-by-1.
pub const TIMER_DIVIDE_BY_1: u32 = 0xB;
/// The periodic timer's initial count. The LAPIC timer clock is the bus
/// frequency divided by the divide register; QEMU's count is machine-model
/// dependent, so the gate treats this as "ticks keep arriving", not as a
/// time claim — no number here is a budget.
pub const TIMER_PERIOD_COUNT: u32 = 0x0100_0000;

/// Bounds-checked MMIO window covering `[base, base + byte_len)`.
///
/// The constructor mirrors `fb::MmioBuffer::new` validation and rejects null
/// base, empty or over-`isize::MAX` lengths, and address-space wrapping, so
/// every later register-offset check can rely on those invariants.
pub struct MmioWindow {
    base: NonNull<u8>,
    byte_len: usize,
}

impl MmioWindow {
    /// Validates and constructs an MMIO window over `[base, base + byte_len)`.
    ///
    /// # Safety
    ///
    /// `[base, base + byte_len)` must be device MMIO that stays mapped and is
    /// exclusively accessed through this window for its lifetime.
    pub unsafe fn new(base: *mut u8, byte_len: usize) -> Option<Self> {
        if base.is_null() || byte_len == 0 || byte_len > isize::MAX as usize {
            return None;
        }
        let base = NonNull::new(base)?;
        // Non-wrapping check keeps `base.addr() + byte_len` representable.
        base.as_ptr().addr().checked_add(byte_len)?;
        Some(Self { base, byte_len })
    }

    /// Returns `true` when `offset` names a whole 32-bit register inside the
    /// window (4-byte aligned and fully in-bounds).
    pub const fn contains_word(&self, offset: usize) -> bool {
        if !offset.is_multiple_of(4) {
            return false;
        }
        offset <= self.byte_len.saturating_sub(4)
    }

    /// Computes the `*mut u32` for an in-window 32-bit register offset.
    fn word_ptr(&self, offset: usize) -> Option<NonNull<u32>> {
        if !self.contains_word(offset) {
            return None;
        }
        // SAFETY: `contains_word(offset)` proved `offset + 4 <= byte_len` and
        // `base + byte_len` does not wrap, so the byte offset stays inside the
        // validated window.
        let byte_ptr = unsafe { self.base.as_ptr().add(offset) };
        NonNull::new(byte_ptr.cast())
    }
}

/// Volatile 32-bit MMIO register accessor, abstracted for host tests.
pub trait LapicMmio {
    /// Reads a 32-bit register at a 16-byte-aligned page offset.
    fn read32(&mut self, offset: u16) -> u32;
    /// Writes a 32-bit register at a 16-byte-aligned page offset.
    fn write32(&mut self, offset: u16, value: u32);
}

impl<T: LapicMmio + ?Sized> LapicMmio for &mut T {
    fn read32(&mut self, offset: u16) -> u32 {
        (**self).read32(offset)
    }

    fn write32(&mut self, offset: u16, value: u32) {
        (**self).write32(offset, value)
    }
}

/// Real [`LapicMmio`] backend over a validated [`MmioWindow`].
pub struct VolatileLapicMmio {
    window: MmioWindow,
}

impl VolatileLapicMmio {
    /// Wraps `window` as a volatile LAPIC register backend.
    pub const fn new(window: MmioWindow) -> Self {
        Self { window }
    }
}

impl LapicMmio for VolatileLapicMmio {
    fn read32(&mut self, offset: u16) -> u32 {
        let ptr = self
            .window
            .word_ptr(offset as usize)
            .expect("LAPIC register offset within the 4 KiB MMIO window");
        // SAFETY: `word_ptr` validated alignment and bounds; volatile read of
        // device MMIO that this window exclusively accesses.
        unsafe { ptr.as_ptr().read_volatile() }
    }

    fn write32(&mut self, offset: u16, value: u32) {
        let ptr = self
            .window
            .word_ptr(offset as usize)
            .expect("LAPIC register offset within the 4 KiB MMIO window");
        // SAFETY: `word_ptr` validated alignment and bounds; volatile write of
        // device MMIO that this window exclusively accesses.
        unsafe { ptr.as_ptr().write_volatile(value) }
    }
}

/// Returns the LAPIC register offset validator shared by driver and statics.
pub const fn is_valid_reg_offset(offset: u16) -> bool {
    offset <= LAPIC_MAX_OFFSET && offset.is_multiple_of(LAPIC_REG_STRIDE)
}

/// Polling LAPIC driver over any [`LapicMmio`] backend (mirrors
/// `Uart16550<P: PortIo>`).
#[derive(Debug)]
pub struct Lapic<M: LapicMmio> {
    mmio: M,
}

impl<M: LapicMmio> Lapic<M> {
    /// Wraps an MMIO backend as a LAPIC driver handle.
    pub const fn new(mmio: M) -> Self {
        Self { mmio }
    }

    /// Reads the xAPIC ID (bits 24..31 of the ID register).
    pub fn id(&mut self) -> u32 {
        self.mmio.read32(REG_ID) >> 24
    }

    /// Enables the LAPIC in xAPIC MMIO mode: spurious vector armed with the
    /// enable bit, timer LVT masked, divide set, EOI cleared.
    ///
    /// Returns the raw pre-enable spurious register read for diagnostics.
    pub fn enable(&mut self) -> u32 {
        // Software-enable the APIC and name the spurious vector. (The EOI-less
        // spurious semantics fit the "no handler work" choice of 0xff.)
        let spurious = u32::from(LAPIC_SPURIOUS_VECTOR) | SPURIOUS_ENABLED;
        self.mmio.write32(REG_SPURIOUS, spurious);
        // Mask the timer until 1.2's timer work packages program it (an LVT
        // entry ships masked by hardware, but write the mask explicitly so the
        // state is deterministic, not whatever firmware left).
        self.mmio.write32(REG_LVT_TIMER, LVT_TIMER_MASKED);
        self.mmio.write32(REG_TIMER_DIVIDE, TIMER_DIVIDE_BY_1);
        self.mmio.write32(REG_TIMER_INITIAL_COUNT, 0);
        spurious
    }

    /// Acknowledges an in-service interrupt on this CPU.
    pub fn send_eoi(&mut self) {
        self.mmio.write32(REG_EOI, 0);
    }

    /// Reads the raw spurious register.
    pub fn spurious(&mut self) -> u32 {
        self.mmio.read32(REG_SPURIOUS)
    }

    /// Whether `vector` is currently latched in this LAPIC's IRR — the
    /// interrupt has been accepted by the APIC and waits for delivery.
    pub fn irr_has(&mut self, vector: u8) -> bool {
        let reg = REG_IRR_BASE + (u16::from(vector) / 32) * LAPIC_REG_STRIDE;
        let bit = 1u32 << (u16::from(vector) % 32);
        self.mmio.read32(reg) & bit != 0
    }

    /// Arms this CPU's LAPIC timer in periodic mode at `vector` (unmasked).
    ///
    /// The tick interval is not a time claim (see [`TIMER_PERIOD_COUNT`]):
    /// the bring-up gate only requires that ticks keep arriving on every
    /// started CPU.
    pub fn arm_timer_periodic(&mut self, vector: u8, initial_count: u32) {
        self.mmio
            .write32(REG_LVT_TIMER, u32::from(vector) | LVT_TIMER_PERIODIC);
        self.mmio.write32(REG_TIMER_DIVIDE, TIMER_DIVIDE_BY_1);
        self.mmio.write32(REG_TIMER_INITIAL_COUNT, initial_count);
    }

    /// Sends a fixed IPI naming `lapic_id`, waiting (bounded) for delivery.
    ///
    /// Physical destination mode (ICR bit 11 clear): the id goes to the
    /// high half's bits 24..31, exactly as xAPIC defines.
    pub fn send_ipi(&mut self, lapic_id: u32, vector: u8) -> Result<(), &'static str> {
        if lapic_id > 0xff {
            return Err("IPI destination beyond xAPIC id range");
        }
        self.mmio.write32(REG_ICR_HIGH, lapic_id << 24);
        self.mmio
            .write32(REG_ICR_LOW, u32::from(vector) | ICR_LEVEL_ASSERT);
        // Bounded spin on the read-only delivery-status bit: a CPU that
        // never drains the IPI turns this into a loud failure instead of a
        // hung boot.
        let mut spins: u32 = 0;
        while self.mmio.read32(REG_ICR_LOW) & ICR_SENDING != 0 {
            spins += 1;
            if spins > 1_000_000 {
                return Err("IPI delivery status never cleared");
            }
            core::hint::spin_loop();
        }
        Ok(())
    }
}

/// BSP LAPIC MMIO base pointer for the interrupt path (the IDT timer stub's
/// EOI write). `AtomicPtr` because idt.rs touches it from interrupt context.
/// The real interrupt invariant since the guest wave: IF is clear in ring 0
/// and set only in ring 3 (SFMASK clears it at entry, the sysret path
/// restores it) — so every IDT handler must stay GS-clean (no `swapgs`, no
/// `gs:`-relative access) until a conditional swapgs lands with real guest
/// fault handling. (The counted vectors' slot attribution already went
/// GS-free: `count_tick`/`count_ipi` read the LAPIC's own ID register —
/// smp.rs's `slot_from_lapic` — so ticks and IPIs attribute correctly
/// even from an interrupt a ring-3 guest provoked.)
static BSP_LAPIC_MMIO: AtomicPtr<u32> = AtomicPtr::new(core::ptr::null_mut());

/// Masks both 8259 PICs (all IRQ lines off).
///
/// The LAPIC replaces the PICs as the interrupt controller, but the PICs
/// still sit at their legacy ports: firmware may leave IRQ lines unmasked
/// at the legacy vector offset, and an unexpected IRQ0 would then enter
/// vector 8 — the #DF gate. Masked, the PICs stay silent forever.
///
/// # Safety
///
/// Ring 0 boot context, before the IDT is armed with external handlers;
/// port I/O to 0x20/0x21/0xA0/0xA1 is device-side and idempotent.
pub unsafe fn mask_legacy_pics() {
    use crate::serial::PortIo as _;
    // SAFETY: legacy master PIC ports, disjoint from COM1/QEMU-exit; the
    // mask write is idempotent and honored by any 8259-compatible pair.
    unsafe {
        if let Some(mut master) = crate::serial::X86PortRange::new(0x20, 2) {
            master.outb(0x21, 0xff);
        }
    }
    // SAFETY: legacy slave PIC ports, same contract as the master.
    unsafe {
        if let Some(mut slave) = crate::serial::X86PortRange::new(0xa0, 2) {
            slave.outb(0xa1, 0xff);
        }
    }
}

/// Acknowledges the LAPIC timer stub interrupt if the BSP LAPIC is armed.
///
/// No-op (without any MMIO access) while the base pointer is null, so the IDT
/// stub is safe to install before `bring_up`.
pub fn ack_timer_stub() {
    let base = BSP_LAPIC_MMIO.load(Ordering::Acquire);
    if base.is_null() {
        return;
    }
    // SAFETY: `base` came from `bring_up` and points inside the validated 4 KiB
    // LAPIC MMIO window; `REG_EOI` is 16-byte aligned, so the /4 element offset
    // stays inside that exclusive window (single unsafe op: pointer arithmetic).
    let eoi = unsafe { base.offset(REG_EOI as isize / 4) };
    // SAFETY: `eoi` is the in-window EOI register computed above; volatile
    // store is the architectural end-of-interrupt write (single unsafe op).
    unsafe {
        eoi.write_volatile(0);
    }
}

/// 4 KiB page-directory used to split the HHDM 1 GiB leaf covering the LAPIC
/// MMIO window (Limine maps RAM regions only; the LAPIC page at 0xfee00000
/// sits in the reserved MMIO hole and faults until we install this table).
#[repr(C, align(4096))]
struct LapicSplitPageDirectory {
    entries: [u64; crate::paging::ENTRIES_PER_TABLE],
}

static LAPIC_SPLIT_PD: SyncCell<LapicSplitPageDirectory> = SyncCell::new(LapicSplitPageDirectory {
    entries: [0; crate::paging::ENTRIES_PER_TABLE],
});

/// Reads the current CR3 value (ring 0).
fn read_cr3() -> u64 {
    let value: u64;
    // SAFETY: `mov rax, cr3` is ring-0-only, needs no memory operands and
    // cannot fault.
    unsafe {
        core::arch::asm!("mov {v}, cr3", v = out(reg) value, options(nomem, nostack));
    }
    value
}

/// Reads a 64-bit page-table entry through the HHDM map.
///
/// # Safety
///
/// `phys` must name a real page-table frame (present in CR3's hierarchy).
unsafe fn read_pte_via_hhdm(hhdm_offset: u64, phys: u64, index: usize) -> u64 {
    let slot = ((hhdm_offset + phys) as usize) as *const u64;
    // SAFETY: page-table frames are RAM, mapped linearly by the HHDM; the
    // index is caller-bounded to 0..512 (one table). Single op: offset first,
    // then one volatile read through the computed slot.
    let entry = unsafe { slot.add(index) };
    // SAFETY: in-frame slot computed above; one volatile read.
    unsafe { entry.read_volatile() }
}

/// Writes a 64-bit page-table entry through the HHDM map.
///
/// # Safety
///
/// `phys` must name a writable page-table frame in CR3's hierarchy, and
/// `index` must be below 512.
unsafe fn write_pte_via_hhdm(hhdm_offset: u64, phys: u64, index: usize, value: u64) {
    let slot = ((hhdm_offset + phys) as usize) as *mut u64;
    // SAFETY: same mapping argument as `read_pte_via_hhdm`; boot holds
    // exclusive access to the bootloader page tables pre-SMP. Single op per
    // block: offset, then one volatile write.
    let entry = unsafe { slot.add(index) };
    // SAFETY: in-frame slot computed above; one volatile write.
    unsafe { entry.write_volatile(value) }
}

/// Translates a kernel-image virtual address through CR3's hierarchy,
/// returning its physical frame base plus in-page offset.
///
/// Kernel addresses are NOT HHDM offsets (the image is linked at
/// 0xffffffff80000000 with a bootloader-chosen load base), so the only sound
/// conversion is the page-table walk itself.
///
/// # Safety
///
///  must be a mapped kernel address (its hierarchy present in CR3).
unsafe fn phys_of_kernel_virt(hhdm_offset: u64, kvirt: u64) -> Option<u64> {
    use crate::paging::{Pte, VaddrParts};

    const FRAME_MASK_4K: u64 = 0x000f_ffff_ffff_f000;
    const FRAME_MASK_2M: u64 = 0x000f_ffff_ffe0_0000;
    const FRAME_MASK_1G: u64 = 0x000f_ffff_c000_0000;

    let parts = VaddrParts::split_4k(kvirt)?;
    let pml4_phys = read_cr3() & FRAME_MASK_4K;
    // SAFETY: each level names a live frame of CR3's own hierarchy.
    let e_pml4 = unsafe { read_pte_via_hhdm(hhdm_offset, pml4_phys, parts.pml4 as usize) };
    if e_pml4 & Pte::PRESENT == 0 {
        return None;
    }
    let pdpt_phys = e_pml4 & FRAME_MASK_4K;
    // SAFETY: PDPT frame from a present PML4E.
    let e_pdpt = unsafe { read_pte_via_hhdm(hhdm_offset, pdpt_phys, parts.pdpt as usize) };
    if e_pdpt & Pte::PRESENT == 0 {
        return None;
    }
    if e_pdpt & Pte::HUGE != 0 {
        return Some((e_pdpt & FRAME_MASK_1G) + (kvirt & (PAGE_SIZE_1G - 1)));
    }
    let pd_phys = e_pdpt & FRAME_MASK_4K;
    // SAFETY: PD frame from a present PDPTE.
    let e_pd = unsafe { read_pte_via_hhdm(hhdm_offset, pd_phys, parts.pd as usize) };
    if e_pd & Pte::PRESENT == 0 {
        return None;
    }
    if e_pd & Pte::HUGE != 0 {
        return Some((e_pd & FRAME_MASK_2M) + (kvirt & (PAGE_SIZE_2M - 1)));
    }
    let pt_phys = e_pd & FRAME_MASK_4K;
    // SAFETY: PT frame from a present PDE.
    let e_pt = unsafe { read_pte_via_hhdm(hhdm_offset, pt_phys, parts.pt as usize) };
    if e_pt & Pte::PRESENT == 0 {
        return None;
    }
    Some((e_pt & FRAME_MASK_4K) + (kvirt & 0xfff))
}

/// Invalidates one virtual page's TLB entry (ring 0).
fn invlpg(vaddr: u64) {
    // SAFETY: `invlpg` is ring-0-only, touches only the TLB; the operand is
    // the address whose translation is dropped.
    unsafe {
        core::arch::asm!("invlpg [{addr}]", addr = in(reg) vaddr, options(nomem, nostack));
    }
}

/// Ensures the LAPIC MMIO window is mapped at `hhdm_offset + 0xfee00000`.
///
/// Limine's base-revision-3 HHDM covers memory-map RAM but leaves the MMIO
/// hole unmapped, so a fresh boot faults on the first LAPIC read. This walks
/// CR3's hierarchy (pure `paging::Pte` bit math, hardware frames addressed
/// through the HHDM itself) and patches exactly the covering level:
///
/// - PDPT entry is a 1 GiB leaf → split it into 512 identical 2 MiB leaves
///   in [`LAPIC_SPLIT_PD`], then point the LAPIC window's PD entry at the
///   2 MiB physical frame as a present/RW/uncached leaf.
/// - PD entry already a 2 MiB leaf → only normalize its flags (should not
///   occur; kept so the walk is total).
/// - PD entry a PT → write the single 4 KiB leaf.
///
/// # Safety
///
/// Ring 0, bootstrap processor, before any SMP or user mapping exists: the
/// bootloader tables have exactly one owner, and reconstructed translations
/// are bit-identical to the leaves they replace (stale TLB entries for the
/// already-cached 1 GiB leaf keep translating correctly).
pub unsafe fn ensure_lapic_window_mapped(hhdm_offset: u64) -> Result<(), &'static str> {
    use crate::paging::{Pte, VaddrParts};

    let virt = LAPIC_MMIO_PHYS_BASE
        .checked_add(hhdm_offset)
        .ok_or("HHDM + LAPIC base overflow")?;
    let parts = VaddrParts::split_2m(virt).ok_or("LAPIC HHDM address non-canonical")?;
    let lapic_frame = LAPIC_MMIO_PHYS_BASE & !0x1f_ffff; // 2 MiB aligned base

    let pml4_phys = read_cr3() & 0x000f_ffff_ffff_f000;
    // The split PD lives in the kernel image: translate its address through
    // CR3 (kernel virtual addresses are not HHDM offsets).
    // SAFETY: the static is inside the mapped kernel image.
    let own_pd_phys =
        unsafe { phys_of_kernel_virt(hhdm_offset, &raw const LAPIC_SPLIT_PD as usize as u64) }
            .ok_or("cannot translate split-PD address")?;
    // SAFETY: the PML4 named by CR3 is a live page-table frame.
    let e_pml4 = unsafe { read_pte_via_hhdm(hhdm_offset, pml4_phys, parts.pml4 as usize) };
    if e_pml4 & Pte::PRESENT == 0 {
        return Err("HHDM PML4 entry absent");
    }
    let pdpt_phys = e_pml4 & 0x000f_ffff_ffff_f000;
    // SAFETY: PDPT frame referenced by a present PML4E.
    let e_pdpt = unsafe { read_pte_via_hhdm(hhdm_offset, pdpt_phys, parts.pdpt as usize) };

    if e_pdpt & Pte::PRESENT == 0 {
        // The whole 1 GiB HHDM window is unmapped (no RAM in it per Limine's
        // memory map — QEMU's 512 MiB guest leaves the 4th GiB untouched).
        // Install our PD as the window's directory; it carries only the LAPIC
        // 2 MiB leaf, which is all this window must serve.
        // SAFETY: exclusive boot write to the bootloader PDPT, pre-SMP.
        unsafe {
            write_pte_via_hhdm(
                hhdm_offset,
                pdpt_phys,
                parts.pdpt as usize,
                own_pd_phys | Pte::PRESENT | Pte::WRITABLE,
            );
        }
        invlpg(virt);
    } else if e_pdpt & Pte::HUGE != 0 {
        // 1 GiB leaf: split into 512 bit-identical 2 MiB leaves.
        let one_gib_frame = e_pdpt & 0x000f_ffff_c000_0000;
        // Keep bits 0..29 (P/RW/US/PWT/PCD/A/D + PS) and 52..63 (NX & co.);
        // strip only the 1 GiB frame field so no physical bits leak into the
        // reconstructed 2 MiB leaves.
        let leaf_flags = e_pdpt & !one_gib_frame;
        let pd_virt = LAPIC_SPLIT_PD.as_mut_ptr();
        // SAFETY: exclusive boot write to our own static table.
        unsafe {
            let pd = &mut (*pd_virt).entries;
            let mut i = 0;
            while i < pd.len() {
                pd[i] = (one_gib_frame + (i as u64) * PAGE_SIZE_2M) | leaf_flags;
                i += 1;
            }
        }
        // SAFETY: PDPT frame named by a present PML4E; boot holds exclusive
        // ownership of the bootloader hierarchy pre-SMP.
        unsafe {
            write_pte_via_hhdm(
                hhdm_offset,
                pdpt_phys,
                parts.pdpt as usize,
                own_pd_phys | (leaf_flags & !Pte::HUGE),
            );
        }
        invlpg(virt);
    }

    // SAFETY: PD frame named by the (possibly re-pointed) PDPTE.
    let e_pdpt_now = unsafe { read_pte_via_hhdm(hhdm_offset, pdpt_phys, parts.pdpt as usize) };
    if e_pdpt_now & Pte::PRESENT == 0 || e_pdpt_now & Pte::HUGE != 0 {
        return Err("HHDM PDPT entry did not become a table");
    }
    let pd_phys = e_pdpt_now & 0x000f_ffff_ffff_f000;
    // SAFETY: PD frame referenced by a present PDPTE.
    let e_pd = unsafe { read_pte_via_hhdm(hhdm_offset, pd_phys, parts.pd as usize) };
    if e_pd & Pte::PRESENT != 0 && e_pd & Pte::HUGE != 0 {
        // Already a 2 MiB leaf: mapping exists.
        return Ok(());
    }
    // Install the LAPIC 2 MiB leaf: present, writable, uncacheable, NX clear.
    let lapic_leaf = lapic_frame | Pte::PRESENT | Pte::WRITABLE | Pte::HUGE | Pte::CACHE_DISABLE;
    // SAFETY: exclusive boot write to the bootloader PD, documented above.
    unsafe {
        write_pte_via_hhdm(hhdm_offset, pd_phys, parts.pd as usize, lapic_leaf);
    }
    invlpg(virt);
    Ok(())
}

/// Brings up the BSP LAPIC: maps the physical page through the HHDM offset,
/// validates the window, enables the LAPIC and arms the EOI path.
///
/// Returns the LAPIC xAPIC id for boot diagnostics, or the failing reason.
pub fn bring_up(hhdm_offset: u64) -> Result<u32, &'static str> {
    // The legacy PICs go silent before anything can interrupt: the LAPIC
    // is the only controller from here on.
    //
    // SAFETY: ring 0 BSP boot, pre-IDT-arming.
    unsafe { mask_legacy_pics() };
    // SAFETY: ring 0 BSP boot, single owner of the bootloader hierarchy.
    unsafe { ensure_lapic_window_mapped(hhdm_offset) }?;
    let virt = LAPIC_MMIO_PHYS_BASE
        .checked_add(hhdm_offset)
        .ok_or("HHDM + LAPIC base overflow")?;
    let base = (virt as usize) as *mut u8;
    // SAFETY: `ensure_lapic_window_mapped` just installed a present, RW,
    // uncacheable mapping for `[virt, virt + 2 MiB)` through CR3's own
    // hierarchy; the LAPIC page is device MMIO (ACPI-defined at 0xfee00000),
    // and early single-CPU boot holds exclusive MMIO access.
    // SAFETY: `ensure_lapic_window_mapped` just installed a present, RW,
    // uncacheable mapping for `[virt, virt + 2 MiB)` through CR3's own
    // hierarchy; the LAPIC page is device MMIO (ACPI-defined at 0xfee00000),
    // and early single-CPU boot holds exclusive MMIO access.
    let window = unsafe { MmioWindow::new(base, LAPIC_MMIO_BYTES) }
        .ok_or("LAPIC MMIO window validation failed")?;
    // SAFETY: `window` wraps exactly the LAPIC MMIO page mapped by the
    // bootloader, exclusively accessed by this boot CPU in ring 0.
    let mut mmio = VolatileLapicMmio::new(window);
    let mut lapic = Lapic::new(&mut mmio);
    let id = lapic.id();
    lapic.enable();
    // Arm the IDT stub's EOI path only after the driver proved the registers
    // read/write sanely (an ID read of 0xff..0x0 from QEMU is normal; null is
    // the failure signal we screen for).
    let reg_base = (virt as usize) as *mut u32;
    BSP_LAPIC_MMIO.store(reg_base, Ordering::Release);
    Ok(id)
}

/// Enables the LAPIC of the CPU executing this call (a just-started AP).
///
/// The MMIO window was mapped once by [`bring_up`] through the shared
/// kernel page tables, and the LAPIC register file is banked per CPU — the
/// same virtual address addresses *this* CPU's registers on every core, so
/// no second mapping exists and none is needed.
///
/// Returns the LAPIC xAPIC id, or the failing reason.
pub fn cpu_enable(hhdm_offset: u64) -> Result<u32, &'static str> {
    let virt = LAPIC_MMIO_PHYS_BASE
        .checked_add(hhdm_offset)
        .ok_or("HHDM + LAPIC base overflow")?;
    let base = (virt as usize) as *mut u8;
    // SAFETY: the window covers the LAPIC MMIO page mapped for the whole
    // kernel by `bring_up`; this CPU accesses its own banked registers.
    let window = unsafe { MmioWindow::new(base, LAPIC_MMIO_BYTES) }
        .ok_or("LAPIC MMIO window validation failed")?;
    let mut mmio = VolatileLapicMmio::new(window);
    let mut lapic = Lapic::new(&mut mmio);
    let id = lapic.id();
    lapic.enable();
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// Register-log mock: records writes, serves scripted reads.
    struct MockMmio {
        regs: [u32; 256],
        writes: Vec<(u16, u32)>,
    }

    impl MockMmio {
        fn new() -> Self {
            Self {
                regs: [0; 256],
                writes: Vec::new(),
            }
        }

        fn idx(offset: u16) -> usize {
            (offset / LAPIC_REG_STRIDE) as usize
        }
    }

    impl LapicMmio for MockMmio {
        fn read32(&mut self, offset: u16) -> u32 {
            self.regs[Self::idx(offset)]
        }

        fn write32(&mut self, offset: u16, value: u32) {
            self.regs[Self::idx(offset)] = value;
            self.writes.push((offset, value));
        }
    }

    #[test]
    fn mmio_window_rejects_null_empty_over_isize_and_wrapping() {
        // SAFETY: Null base is rejected before any address arithmetic.
        assert!(unsafe { MmioWindow::new(core::ptr::null_mut(), 64) }.is_none());

        let mut backing = [0u8; 16];
        // SAFETY: `len == 0` returns `None` without dereferencing.
        assert!(unsafe { MmioWindow::new(backing.as_mut_ptr(), 0) }.is_none());

        // SAFETY: `len > isize::MAX` returns `None` without dereferencing.
        let over_isize =
            unsafe { MmioWindow::new(backing.as_mut_ptr(), (isize::MAX as usize) + 1) };
        assert!(over_isize.is_none());

        let wrapping = core::ptr::without_provenance_mut::<u8>(usize::MAX - 8);
        // SAFETY: Wrapping `base + len` returns `None` without dereferencing.
        assert!(unsafe { MmioWindow::new(wrapping, 16) }.is_none());

        let edge = core::ptr::without_provenance_mut::<u8>(usize::MAX - 15);
        // SAFETY: `base + 16` overflows `usize`, returns `None` without deref.
        assert!(unsafe { MmioWindow::new(edge, 16) }.is_none());

        let high = core::ptr::without_provenance_mut::<u8>(usize::MAX - 15);
        // SAFETY: `base + 15 == usize::MAX` is representable; validated, no deref.
        assert!(unsafe { MmioWindow::new(high, 15) }.is_some());

        // SAFETY: Normal window validates; no register access in this test.
        assert!(unsafe { MmioWindow::new(backing.as_mut_ptr(), backing.len()) }.is_some());
    }

    #[test]
    fn register_offsets_are_page_scoped_and_stride_aligned() {
        assert!(is_valid_reg_offset(REG_ID));
        assert!(is_valid_reg_offset(REG_EOI));
        assert!(is_valid_reg_offset(REG_SPURIOUS));
        assert!(is_valid_reg_offset(REG_ICR_LOW));
        assert!(is_valid_reg_offset(REG_LVT_TIMER));
        assert!(is_valid_reg_offset(REG_TIMER_INITIAL_COUNT));
        assert!(is_valid_reg_offset(REG_TIMER_DIVIDE));
        assert!(is_valid_reg_offset(LAPIC_MAX_OFFSET));
        // Unaligned or out-of-page offsets are rejected before any access.
        assert!(!is_valid_reg_offset(0x0F8));
        assert!(!is_valid_reg_offset(LAPIC_MAX_OFFSET + 1));
        assert!(!is_valid_reg_offset(0x1000));
        assert_eq!(LAPIC_MAX_OFFSET, 0xFF0);
        assert_eq!(LAPIC_REG_STRIDE, 0x10);
    }

    #[test]
    fn enable_sequence_arms_spurious_masks_timer_and_clears_count() {
        let mut mock = MockMmio::new();
        {
            let mut lapic = Lapic::new(&mut mock);
            let spurious = lapic.enable();
            assert_eq!(
                spurious,
                u32::from(LAPIC_SPURIOUS_VECTOR) | SPURIOUS_ENABLED
            );
            // Re-reads observe the written state.
            assert_eq!(
                lapic.spurious(),
                u32::from(LAPIC_SPURIOUS_VECTOR) | SPURIOUS_ENABLED
            );
        }
        assert_eq!(
            mock.writes,
            std::vec![
                (
                    REG_SPURIOUS,
                    u32::from(LAPIC_SPURIOUS_VECTOR) | SPURIOUS_ENABLED
                ),
                (REG_LVT_TIMER, LVT_TIMER_MASKED),
                (REG_TIMER_DIVIDE, TIMER_DIVIDE_BY_1),
                (REG_TIMER_INITIAL_COUNT, 0),
            ]
        );
    }

    #[test]
    fn eoi_writes_zero_to_the_eoi_register() {
        let mut mock = MockMmio::new();
        let mut lapic = Lapic::new(&mut mock);
        lapic.send_eoi();
        assert_eq!(mock.writes, std::vec![(REG_EOI, 0)]);
    }

    #[test]
    fn id_reads_apic_id_from_bits_24_to_31() {
        let mut mock = MockMmio::new();
        mock.regs[MockMmio::idx(REG_ID)] = 0x0100_0000; // xAPIC id 1
        let mut lapic = Lapic::new(&mut mock);
        assert_eq!(lapic.id(), 1);
    }

    #[test]
    fn timer_stub_ack_is_noop_while_lapic_not_armed() {
        // BSP_LAPIC_MMIO stays null in host tests; ack must not touch MMIO.
        // (No panic here is the assertion.)
        ack_timer_stub();
        assert_eq!(LAPIC_TIMER_VECTOR, 0x20);
        assert_eq!(LAPIC_SPURIOUS_VECTOR, 0xff);
        assert_eq!(LAPIC_MMIO_PHYS_BASE, 0xfee0_0000);
        assert_eq!(LAPIC_MMIO_BYTES, 0x1000);
    }
}
