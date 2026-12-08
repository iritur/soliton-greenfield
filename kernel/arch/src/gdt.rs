// SPDX-License-Identifier: Apache-2.0 OR MIT
//! x86-64 Global Descriptor Table, TSS and the IST double-fault stack.
//!
//! Long mode still needs a GDT for segment/privilege bookkeeping (CS/SS/DS
//! selectors, the TSS for RSP0 and IST stacks). All tables are const-constructed
//! statics — the per-CPU lint forbids `static mut`, and nothing here mutates
//! after `lgdt`/`ltr` (the CPU's busy-bit write to the TSS descriptor happens
//! outside the Rust abstract machine; we never read the GDT back as Rust data).
//!
//! Hardware loads run through small unsafe asm helpers so the descriptor
//! layouts stay host-testable.

use crate::limine::SyncCell;

/// Kernel code segment selector (GDT entry 1).
pub const KERNEL_CODE_SELECTOR: u16 = 0x08;
/// Kernel data segment selector (GDT entry 2).
pub const KERNEL_DATA_SELECTOR: u16 = 0x10;
/// TSS descriptor selector (GDT entry 3; the 16-byte system descriptor also
/// occupies entry 4 as its upper half).
pub const KERNEL_TSS_SELECTOR: u16 = 0x18;
/// User code segment selector *base* (GDT entry 5) — `sysret` loads CS with
/// this | RPL 3. The register contract of `syscall`/`sysret` derives SS as
/// kernel_code + 8 and user SS as this + 8, so the order kernel code, kernel
/// data, …, user code, user data is load-bearing, not conventional.
pub const USER_CODE_SELECTOR_BASE: u16 = 0x28;
/// User data segment selector (GDT entry 6); `sysret` loads SS with
/// `USER_CODE_SELECTOR_BASE + 8` | RPL 3.
pub const USER_DATA_SELECTOR: u16 = 0x30;
/// The user code selector as ring 3 sees it (base | RPL 3).
pub const USER_CODE_SELECTOR: u16 = USER_CODE_SELECTOR_BASE | 0x3;
/// The user data selector as ring 3 sees it (base + 8 | RPL 3).
pub const USER_SS_SELECTOR: u16 = (USER_CODE_SELECTOR_BASE + 8) | 0x3;

/// 16 KiB IST1 stack for the double-fault (#DF) handler.
pub const DOUBLE_FAULT_IST_SIZE: usize = 16 * 1024;

/// Single 8-byte GDT segment entry.
///
/// In long mode the code/data entries' base/limit fields are ignored — what
/// matters is the type/access byte and the L bit (64-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct SegmentDescriptor(u64);

impl SegmentDescriptor {
    /// The mandatory first null descriptor.
    pub const NULL: Self = Self(0);

    /// 64-bit kernel code segment: present, ring 0, code, exec/read, L=1.
    pub const KERNEL_CODE: Self = Self(0x00_AF_9A_00_00_00_FF_FF);
    /// Kernel data segment: present, ring 0, data, read/write, big.
    pub const KERNEL_DATA: Self = Self(0x00_CF_92_00_00_00_FF_FF);
    /// 64-bit user code segment: present, ring 3, S=1, code, exec/read,
    /// L=1 — the kernel code encoding with DPL=3, access byte 0xFA
    /// (0x80 present | 0x60 DPL=3 | 0x10 S | 0x0A code+read). The S bit
    /// is load-bearing: SYSRET installs fixed descriptor-cache values and
    /// never reads this table, but the first IRET back into ring 3
    /// validates the selector here — a system-type descriptor (an earlier
    /// 0xEA lacked 0x10) is rejected as "not a code segment" with
    /// #GP(selector), the KVM-only fatal of the AP-guest slice.
    pub const USER_CODE: Self = Self(0x00_AF_FA_00_00_00_FF_FF);
    /// User data segment: present, ring 3, data, read/write, big
    /// (access byte 0xF2: DPL=3, writable, D/B set for the flat model).
    pub const USER_DATA: Self = Self(0x00_CF_F2_00_00_00_FF_FF);

    /// Builds a 64-bit TSS descriptor from a base address and byte length.
    ///
    /// Type 0x9 (available 64-bit TSS), present, G=0 (byte-granular limit).
    /// The upper 32 base bits live in the *second* 8-byte slot — see
    /// [`SystemDescriptorUpper`].
    pub const fn tss64(base: u64, len: u64) -> Self {
        Self(
            // limit 0..15
            (len & 0xffff)
                // base 0..23
                | ((base & 0xff_ffff) << 16)
                // type 0b1001 (available 64-bit TSS) + P=1, DPL=0
                | (0x89_u64 << 40)
                // limit 16..19 | G=0 | AVL=0 | L=0 | D=0
                | (((len >> 16) & 0xf) << 48)
                // base 24..31 (byte 7) — dropped in the first draft, which
                // zeroed the descriptor's third base byte in-guest.
                | (((base >> 24) & 0xff) << 56),
        )
    }

    /// Returns the raw bits.
    pub const fn bits(&self) -> u64 {
        self.0
    }

    /// Present bit (byte 5 bit 7).
    pub const fn is_present(&self) -> bool {
        self.0 & (1 << 47) != 0
    }

    /// Type field (byte 5 bits 0..3).
    pub const fn type_field(&self) -> u8 {
        ((self.0 >> 40) & 0xf) as u8
    }

    /// Descriptor privilege level (byte 5 bits 5..6).
    pub const fn dpl(&self) -> u8 {
        ((self.0 >> 45) & 0x3) as u8
    }
}

/// The upper 8 bytes of a 16-byte system descriptor (TSS).
///
/// Holds base bits 32..63 in its low 32 bits (the x86-64 memory model only
/// decodes bits 32..51 of those, but the field is architecturally 32 wide —
/// truncating to 24 bits drops the sign-extension of kernel-half addresses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct SystemDescriptorUpper(u64);

impl SystemDescriptorUpper {
    /// Builds the upper half for a system descriptor at `base`.
    pub const fn new(base: u64) -> Self {
        Self((base >> 32) & 0xffff_ffff)
    }

    /// Returns the raw bits.
    pub const fn bits(&self) -> u64 {
        self.0
    }
}

/// 64-bit Task State Segment (104 bytes of hardware-defined content).
///
/// The AMD64 layout places 8-byte fields at 4-mod-8 offsets (RSP0 at 4, IST1
/// at 36), so the struct is `packed` — field accesses copy out; references to
/// fields are a compile error, which is exactly the discipline an unaligned
/// hardware table wants. `iopb_offset == size_of::<Self>()` (104) points past
/// the real fields, and a zero bitmap denies I/O for the residual window: no
/// I/O permission bitmap is granted. IST slots index 0..=6 map to IST1..IST7;
/// the #DF handler uses IST1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, packed)]
pub struct TaskStateSegment64 {
    /// Reserved, must be zero.
    pub reserved: u32,
    /// Stack pointers used on ring-3 → ring-0 transitions (unused pre-SMP/user).
    pub rsp: [u64; 3],
    /// Reserved, must be zero.
    pub reserved2: u64,
    /// Interrupt stack table slots IST1..IST7.
    pub ist: [u64; 7],
    /// Reserved, must be zero.
    pub reserved3: u64,
    /// Reserved, must be zero.
    pub reserved4: u16,
    /// I/O bitmap base offset; beyond the real fields means "none".
    pub iopb_offset: u16,
}

/// 16-byte-aligned placement wrapper so the TSS static satisfies the CPU's
/// alignment expectation (`repr(packed, align(16))` is not expressible on
/// stable Rust, so the alignment lives in this wrapper).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct AlignedTaskStateSegment(pub TaskStateSegment64);

impl TaskStateSegment64 {
    /// An all-zero TSS with the "no I/O bitmap" offset set past the fields.
    pub const fn zeroed() -> Self {
        Self {
            reserved: 0,
            rsp: [0; 3],
            reserved2: 0,
            ist: [0; 7],
            reserved3: 0,
            reserved4: 0,
            iopb_offset: core::mem::size_of::<Self>() as u16,
        }
    }

    /// Returns IST slot `idx` (0-based).
    pub const fn ist_slot(&self, idx: usize) -> u64 {
        // Copy out first: packed-struct field places cannot be indexed in place.
        let ist = self.ist;
        ist[idx]
    }
}

/// The boot GDT layout: null | kernel code | kernel data | TSS (2 slots)
/// | user code | user data. The syscall register contract pins the user
/// slots' *positions* (see `syscall_entry::STAR_VALUE`), not just their
/// encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct KernelGdt {
    /// Entry 0 — must be null.
    pub null: SegmentDescriptor,
    /// Entry 1 — 64-bit kernel code (`KERNEL_CODE_SELECTOR`).
    pub kernel_code: SegmentDescriptor,
    /// Entry 2 — kernel data (`KERNEL_DATA_SELECTOR`).
    pub kernel_data: SegmentDescriptor,
    /// Entry 3 — TSS lower half (`KERNEL_TSS_SELECTOR`).
    pub tss_lower: SegmentDescriptor,
    /// Entry 4 — TSS upper half (no selector; part of entry 3's 16 bytes).
    pub tss_upper: SystemDescriptorUpper,
    /// Entry 5 — user code base (`USER_CODE_SELECTOR_BASE`).
    pub user_code: SegmentDescriptor,
    /// Entry 6 — user data (`USER_DATA_SELECTOR`).
    pub user_data: SegmentDescriptor,
    /// Entry 7 — a SECOND copy of the user code descriptor, named by
    /// selector 0x38|3 = 0x3B. The fast-return backends disagree on where
    /// SYSRET takes the user CS from: Intel's 64-bit SYSRET computes
    /// CS = IA32_STAR[63:48] + 16 (0x28 + 0x10 = 0x38, this slot) while
    /// the AMD/TCG convention takes IA32_STAR[63:48] itself (0x28, entry
    /// 5). SYSRET installs fixed descriptor caches without reading the
    /// table, so ring 3 runs either way — the first IRET back validates
    /// the selector against this table, so BOTH slots must name a valid
    /// user code descriptor. Reversal: one entry suffices again if the
    /// kernel ever pins STAR to a single backend's convention.
    pub user_code_alt: SegmentDescriptor,
    /// Entry 8 — a second copy of the user data descriptor (the pair for
    /// entry 7, keeping any CS/SS base+8 computation inside the limit).
    pub user_data_alt: SegmentDescriptor,
}

impl KernelGdt {
    /// Builds the kernel GDT around a TSS located at `tss_base` with byte
    /// length `tss_len` (`size_of::<TaskStateSegment64>() - 1` in practice).
    pub const fn new(tss_base: u64, tss_len: u16) -> Self {
        Self {
            null: SegmentDescriptor::NULL,
            kernel_code: SegmentDescriptor::KERNEL_CODE,
            kernel_data: SegmentDescriptor::KERNEL_DATA,
            tss_lower: SegmentDescriptor::tss64(tss_base, tss_len as u64),
            tss_upper: SystemDescriptorUpper::new(tss_base),
            user_code: SegmentDescriptor::USER_CODE,
            user_data: SegmentDescriptor::USER_DATA,
            user_code_alt: SegmentDescriptor::USER_CODE,
            user_data_alt: SegmentDescriptor::USER_DATA,
        }
    }

    /// Returns the 16-byte-aligned base address for `lgdt`.
    pub const fn as_ptr(&self) -> *const Self {
        self
    }

    /// Returns the total byte size fed to the GDT pointer's limit field.
    pub const fn byte_len(&self) -> u16 {
        (core::mem::size_of::<Self>() - 1) as u16
    }
}

/// `lgdt` operand: 16-bit limit + 64-bit base (10 bytes, packed).
#[derive(Debug, Clone, Copy)]
#[repr(C, packed)]
pub struct DescriptorTablePointer {
    /// Highest valid byte offset in the table (size - 1).
    pub limit: u16,
    /// Linear address of the table.
    pub base: u64,
}

/// The boot CPU's double-fault IST1 stack (16 KiB, 16-byte aligned).
#[repr(C, align(16))]
pub struct DoubleFaultStack {
    /// Guard-free backing bytes (boot stack; no overflow detection yet).
    pub bytes: [u8; DOUBLE_FAULT_IST_SIZE],
}

/// The BSP's IST1 stack backing storage. SyncCell-wrapped like the TSS:
/// the CPU — not any Rust code — pushes the #DF frame onto this memory,
/// so LLVM's constant promotion must never see it as a read-only global
/// (a plain zeroed static lands in `.rodata`, and the first real double
/// fault would fault again, turning #DF into a triple fault).
pub static DOUBLE_FAULT_STACK: SyncCell<DoubleFaultStack> = SyncCell::new(DoubleFaultStack {
    bytes: [0; DOUBLE_FAULT_IST_SIZE],
});

/// The BSP TSS. `SyncCell`-wrapped (limine.rs pattern) because link-time
/// addresses cannot be cast to integers in const eval — `load_kernel_gdt`
/// fills IST1 before the table is loaded, single-threaded with IF clear.
pub static TASK_STATE_SEGMENT: SyncCell<AlignedTaskStateSegment> =
    SyncCell::new(AlignedTaskStateSegment(TaskStateSegment64::zeroed()));

/// The BSP GDT. SyncCell-wrapped for the same reason: the TSS descriptor needs
/// the TSS's link-time base, which only exists at runtime.
pub static GLOBAL_DESCRIPTOR_TABLE: SyncCell<KernelGdt> =
    SyncCell::new(KernelGdt::new(0, TSS_LIMIT));

/// Byte-granular TSS limit covering the aligned placement (size - 1); this
/// also covers all 104 content bytes of the packed TSS.
const TSS_LIMIT: u16 = (core::mem::size_of::<AlignedTaskStateSegment>() - 1) as u16;

/// Per-AP table banks. Every AP gets its own GDT (naming its own TSS), its
/// own TSS with its own IST1 stack, and its own double-fault stack — the
/// CPU loads GDTR/TR per CPU, and a shared TSS would make every AP's
/// interrupt land on one CPU's stack. Slot 0 belongs to the BSP (which uses
/// its own statics above); slots 1.. start APs. Indexed by the smp module's
/// bank slot, never by arrival order.
///
/// The bank count is the SMP slice's gate (8 = the eight-core exit
/// criterion), not percpu::MAX_CPUS: 64 double-fault stacks would add a
/// MiB of .bss and break the minimal size budget.
pub const MAX_AP_BANKS: usize = 8;

macro_rules! ap_bank {
    ($name:ident, $ty:ty, $val:expr, $doc:literal) => {
        #[doc = $doc]
        pub static $name: [$crate::limine::SyncCell<$ty>; MAX_AP_BANKS] =
            [const { $crate::limine::SyncCell::new($val) }; MAX_AP_BANKS];
    };
}

ap_bank!(
    AP_TASK_STATE_SEGMENT,
    AlignedTaskStateSegment,
    AlignedTaskStateSegment(TaskStateSegment64::zeroed()),
    "Per-AP TSS placements."
);
ap_bank!(
    AP_GLOBAL_DESCRIPTOR_TABLE,
    KernelGdt,
    KernelGdt::new(0, TSS_LIMIT),
    "Per-AP GDTs (rebuilt around each AP's TSS at arm time)."
);
ap_bank!(
    AP_DOUBLE_FAULT_STACK,
    DoubleFaultStack,
    DoubleFaultStack {
        bytes: [0; DOUBLE_FAULT_IST_SIZE],
    },
    "Per-AP double-fault (IST1) stacks."
);

/// Arms slot `slot`'s TSS and GDT: the TSS's IST1 names slot's own
/// double-fault stack, and the GDT names slot's own TSS.
///
/// # Safety
///
/// Called from that AP's bring-up on its own behalf (no other CPU reads the
/// bank until the slot's readiness flag publishes it), IF clear, ring 0.
pub unsafe fn arm_ap_tables(slot: usize, rsp0: u64) {
    let stack_top = (core::ptr::addr_of!(AP_DOUBLE_FAULT_STACK) as usize
        + slot * core::mem::size_of::<DoubleFaultStack>()
        + DOUBLE_FAULT_IST_SIZE) as u64;
    let tss = TaskStateSegment64 {
        // RSP0 names this AP's idle stack: the first ring-3 -> ring-0
        // transition on this CPU (a syscall or an interrupt while a guest
        // runs) pushes its frame there. A zeroed RSP0 pushes at RSP = 0
        // and triple-faults — the exact precondition the security review
        // flagged for APs hosting guests.
        rsp: [rsp0, 0, 0],
        ist: [stack_top, 0, 0, 0, 0, 0, 0],
        ..TaskStateSegment64::zeroed()
    };
    // SAFETY: this AP's own bank, exclusive until readiness publishes.
    unsafe {
        core::ptr::write(
            AP_TASK_STATE_SEGMENT[slot].as_mut_ptr(),
            AlignedTaskStateSegment(tss),
        );
    }
    let tss_base =
        (&raw const AP_TASK_STATE_SEGMENT[slot] as *const AlignedTaskStateSegment) as u64;
    // SAFETY: same exclusive bank access.
    unsafe {
        core::ptr::write(
            AP_GLOBAL_DESCRIPTOR_TABLE[slot].as_mut_ptr(),
            KernelGdt::new(tss_base, TSS_LIMIT),
        );
    }
}

/// Sets bank `slot`'s TSS RSP0 to `top` — the task kernel stack the AP's
/// next ring-3 -> ring-0 interrupt frame lands on.
///
/// # Safety
///
/// Ring 0; the AP bank is exclusively owned by its CPU between its
/// bring-up and this write, and no interrupt may fire mid-rewrite (IF is
/// clear in the kernel).
pub unsafe fn set_ap_tss_rsp0(slot: usize, top: u64) {
    // SAFETY: the AP's own TSS bank, written raw like `arm_ap_tables`.
    let tss = AP_TASK_STATE_SEGMENT[slot].as_mut_ptr();
    // SAFETY: RSP0 is the first qword of the wrapped TSS (rsp[0] at byte
    // offset 4 of the struct — unaligned for a u64, hence write_unaligned).
    // Deref of the AP's own TSS static (bank exclusivity above).
    let field = unsafe { core::ptr::addr_of_mut!((*tss).0.rsp[0]) };
    // SAFETY: byte offset within the 112-byte aligned placement wrapper.
    unsafe {
        core::ptr::write_unaligned(field, top);
    }
}

/// Fills the BSP TSS and GDT statics through their raw slots.
///
/// # Safety
///
/// Bootstrap-processor boot only: exactly one thread exists, interrupts are
/// clear, and no other code reads these statics until `lgdt` consumes the GDT.
pub unsafe fn arm_bsp_tables() {
    let stack_top =
        (core::ptr::addr_of!(DOUBLE_FAULT_STACK) as usize + DOUBLE_FAULT_IST_SIZE) as u64;
    let tss = TaskStateSegment64 {
        ist: [stack_top, 0, 0, 0, 0, 0, 0],
        ..TaskStateSegment64::zeroed()
    };
    // SAFETY: exclusive single-threaded boot access established above.
    unsafe {
        core::ptr::write(
            TASK_STATE_SEGMENT.as_mut_ptr(),
            AlignedTaskStateSegment(tss),
        );
    }
    // The wrapper is repr(C) with the TSS as its only field, so its address is
    // the TSS address.
    let tss_base = &raw const TASK_STATE_SEGMENT as u64;
    // SAFETY: same exclusive boot access; the GDT is re-read by `lgdt` below
    // only after this write completes.
    unsafe {
        core::ptr::write(
            GLOBAL_DESCRIPTOR_TABLE.as_mut_ptr(),
            KernelGdt::new(tss_base, TSS_LIMIT),
        );
    }
}

/// Points the GDTR at [`GLOBAL_DESCRIPTOR_TABLE`].
///
/// # Safety
///
/// Ring 0 only; see [`load_kernel_gdt`].
pub unsafe fn lgdt_kernel() {
    // SAFETY: the BSP table static is armed by `arm_bsp_tables`.
    unsafe {
        lgdt_base(&raw const GLOBAL_DESCRIPTOR_TABLE as u64);
    }
}

/// Points this CPU's GDTR at an already-armed GDT base (the AP path: the
/// bank was built by [`arm_ap_tables`] on the AP's own behalf).
///
/// # Safety
///
/// Ring 0 only; the base must name a fully armed [`KernelGdt`].
pub unsafe fn lgdt_base(base: u64) {
    let gdt_ptr = DescriptorTablePointer {
        limit: KernelGdt::new(0, TSS_LIMIT).byte_len(),
        base,
    };
    // SAFETY: `lgdt` reads the 10-byte pointer through `rdi`; `gdt_ptr` is an
    // aligned local that outlives the asm block. `lgdt` itself is the single
    // privileged operation here.
    unsafe {
        core::arch::asm!("lgdt [{gdt}]", gdt = in(reg) &gdt_ptr, options(nostack));
    }
}

/// Loads the kernel GDT, reloads CS via far return, loads the data selectors
/// and arms the TSS.
///
/// # Safety
///
/// - Ring 0 only: `lgdt`/`ltr` are privileged.
/// - `GLOBAL_DESCRIPTOR_TABLE` and `TASK_STATE_SEGMENT` must stay mapped for
///   the kernel's lifetime (they are address-taken statics), and no interrupt
///   may fire between `lgdt` and the CS reload (IF is clear at boot).
/// - Must run once per CPU; see the step functions for the split ordering.
pub unsafe fn load_kernel_gdt() {
    // SAFETY: boot-time single-threaded initialization of the table statics.
    unsafe {
        arm_bsp_tables();
    }
    // SAFETY: GDT statics armed just above.
    unsafe {
        lgdt_kernel();
    }
    // SAFETY: see reload_cs_and_load_data_selectors — GDT already loaded,
    // ring 0, IF clear.
    unsafe {
        reload_cs_and_load_data_selectors();
    }
    // SAFETY: see load_task_register — KERNEL_TSS_SELECTOR names the TSS
    // descriptor of the now-active GDT.
    unsafe {
        load_task_register();
    }
}

/// Far-returns through the new CS and then loads DS/ES/SS.
///
/// Everything lives in one asm block with a local label (`2:`/`2f`, renamed
/// per-invocation by the `asm!` machinery) as the far-return target, so the
/// sequence is immune to inlining and instruction reordering: an earlier
/// revision popped the SysV return address out of `[rsp]`, which silently
/// breaks once the optimizer inlines this helper and the slot no longer holds
/// a return address.
///
/// # Safety
///
/// Ring 0 only; the GDT must already be loaded (see [`lgdt_kernel`]).
pub unsafe fn reload_cs_and_load_data_selectors() {
    // SAFETY: Single asm block: `lgdt` is already done by the caller; the two
    // pushes build the far-return frame (selector in the low 16 bits of the
    // 8-byte slot, as retfq expects), `retfq` lands on label 2 with the new
    // CS, and DS/ES/SS are reloaded from the new GDT's kernel data entry.
    // `nomem` would be unsound here (lgdt reads memory), so none is given.
    unsafe {
        core::arch::asm!(
            "push {code}",
            "lea {tmp}, [rip + 2f]",
            "push {tmp}",
            "retfq",
            "2:",
            "mov ds, {data:x}",
            "mov es, {data:x}",
            "mov ss, {data:x}",
            code = in(reg) u64::from(KERNEL_CODE_SELECTOR),
            tmp = out(reg) _,
            data = in(reg) KERNEL_DATA_SELECTOR,
        );
    }
}

/// Arms the TSS (`ltr`).
///
/// # Safety
///
/// Ring 0 only; [`KERNEL_TSS_SELECTOR`] must name the available-TSS descriptor
/// of the already-loaded GDT (see [`lgdt_kernel`]).
pub unsafe fn load_task_register() {
    // SAFETY: `ltr` selects the TSS descriptor installed by `lgdt` above; the
    // CPU sets its busy bit in GDT memory that no Rust reference observes.
    unsafe {
        core::arch::asm!("ltr {sel:x}", sel = in(reg) KERNEL_TSS_SELECTOR, options(nostack, preserves_flags, nomem));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn selectors_match_gdt_slot_layout() {
        assert_eq!(KERNEL_CODE_SELECTOR, 0x08, "entry 1 (index 1 << 3)");
        assert_eq!(KERNEL_DATA_SELECTOR, 0x10, "entry 2");
        assert_eq!(
            KERNEL_TSS_SELECTOR, 0x18,
            "entry 3; entry 4 is its upper half"
        );
        assert_eq!(USER_CODE_SELECTOR_BASE, 0x28, "entry 5");
        assert_eq!(USER_DATA_SELECTOR, 0x30, "entry 6");
        // The sysret register contract: CS = base | RPL 3, SS = base + 8
        // | RPL 3 — which is why the user slots sit back to back.
        assert_eq!(USER_CODE_SELECTOR, 0x2b);
        assert_eq!(USER_SS_SELECTOR, 0x33);
    }

    #[test]
    fn kernel_code_and_data_access_bytes_match_long_mode() {
        // Code: P=1 DPL=0 S=1 type=0xA (exec/read), G=1, L=1.
        let code = SegmentDescriptor::KERNEL_CODE;
        assert!(code.is_present());
        assert_eq!(code.dpl(), 0);
        assert_eq!(code.type_field(), 0xA);
        assert_eq!(code.bits() >> 40 & 0xff, 0x9A, "access byte");
        assert_eq!(code.bits() >> 48 & 0xff, 0xAF, "G=1 L=1 + limit[16..20]");
        // Data: P=1 DPL=0 S=1 type=0x2 (read/write), G=1, D/B=1.
        let data = SegmentDescriptor::KERNEL_DATA;
        assert!(data.is_present());
        assert_eq!(data.dpl(), 0);
        assert_eq!(data.type_field(), 0x2);
        assert_eq!(data.bits() >> 40 & 0xff, 0x92, "access byte");
        assert_eq!(data.bits() >> 48 & 0xff, 0xCF, "G=1 D/B=1 + limit[16..20]");
    }

    #[test]
    fn user_code_and_data_are_dpl3_counterparts_of_the_kernel_segments() {
        // User code: the kernel code encoding with DPL=3 (access 0xFA:
        // P | DPL3 | S | code+read — the S bit keeps IRET's descriptor
        // validation happy; 0xEA read back as a system descriptor).
        let code = SegmentDescriptor::USER_CODE;
        assert!(code.is_present());
        assert_eq!(code.dpl(), 3);
        assert_eq!(code.type_field(), 0xA);
        assert_eq!(code.bits() >> 40 & 0xff, 0xFA, "access byte");
        assert_eq!(code.bits() >> 48 & 0xff, 0xAF, "G=1 L=1, same as kernel");
        // User data: kernel data with DPL=3 (access 0xF2).
        let data = SegmentDescriptor::USER_DATA;
        assert!(data.is_present());
        assert_eq!(data.dpl(), 3);
        assert_eq!(data.type_field(), 0x2);
        assert_eq!(data.bits() >> 40 & 0xff, 0xF2, "access byte");
        assert_eq!(data.bits() >> 48 & 0xff, 0xCF, "G=1 D/B=1, same as kernel");
    }

    #[test]
    fn tss_descriptor_encodes_base_limit_and_type() {
        let base = 0x0000_1234_5678_9abc_u64;
        let len = 95_u64;
        let lower = SegmentDescriptor::tss64(base, len);
        assert!(lower.is_present());
        assert_eq!(lower.dpl(), 0);
        assert_eq!(lower.type_field(), 0x9, "available 64-bit TSS");
        // limit 0..15
        assert_eq!(lower.bits() & 0xffff, len & 0xffff);
        // base 0..23
        assert_eq!((lower.bits() >> 16) & 0xff_ffff, base & 0xff_ffff);
        // limit 16..19
        assert_eq!((lower.bits() >> 48) & 0xf, (len >> 16) & 0xf);
        // base 24..31 (byte 7) — regression guard: the first draft dropped it.
        assert_eq!((lower.bits() >> 56) & 0xff, (base >> 24) & 0xff);
        // G=0 for a byte-granular limit: bits 54..56 clear apart from type/AVL.
        assert_eq!((lower.bits() >> 52) & 0xf, 0);

        let upper = SystemDescriptorUpper::new(base);
        assert_eq!(upper.bits(), (base >> 32) & 0xffff_ffff);
    }

    #[test]
    fn tss_layout_matches_amd64_spec() {
        // Hardware-defined content is 104 bytes with 4-mod-8 field offsets;
        // the aligned wrapper pads placement to 112.
        assert_eq!(align_of::<TaskStateSegment64>(), 1, "packed content");
        assert_eq!(size_of::<TaskStateSegment64>(), 104);
        assert_eq!(offset_of!(TaskStateSegment64, reserved), 0);
        assert_eq!(offset_of!(TaskStateSegment64, rsp), 4, "RSP0 at offset 4");
        assert_eq!(offset_of!(TaskStateSegment64, reserved2), 28);
        assert_eq!(offset_of!(TaskStateSegment64, ist), 36, "IST1 at offset 36");
        assert_eq!(offset_of!(TaskStateSegment64, reserved3), 92);
        assert_eq!(offset_of!(TaskStateSegment64, reserved4), 100);
        assert_eq!(offset_of!(TaskStateSegment64, iopb_offset), 102);
        assert_eq!(align_of::<AlignedTaskStateSegment>(), 16);
        assert_eq!(size_of::<AlignedTaskStateSegment>(), 112);
        assert_eq!(
            offset_of!(AlignedTaskStateSegment, 0),
            0,
            "wrapper keeps the TSS at its base"
        );
        let tss = TaskStateSegment64::zeroed();
        assert_eq!(
            tss.iopb_offset as usize, 104,
            "iopb beyond the real fields means no I/O bitmap"
        );
        assert_eq!(tss.ist_slot(0), 0);
    }

    #[test]
    fn gdt_layout_holds_nine_entries_with_tss_spanning_two() {
        // 8x8 descriptor bytes + 8 TSS upper half = 72, padded to the
        // 16-byte alignment. Entries 7/8 are the alternate user copies:
        // Intel's 64-bit SYSRET takes the user CS from STAR[63:48]+16,
        // naming entry 7 (0x3B) where AMD/TCG names entry 5 (0x2B).
        assert_eq!(size_of::<KernelGdt>(), 80);
        assert_eq!(align_of::<KernelGdt>(), 16);
        let tss_addr = 0x1234_5600_u64;
        let gdt = KernelGdt::new(tss_addr, 95);
        assert_eq!(gdt.null.bits(), 0);
        assert_eq!(gdt.kernel_code, SegmentDescriptor::KERNEL_CODE);
        assert_eq!(gdt.kernel_data, SegmentDescriptor::KERNEL_DATA);
        assert_eq!(gdt.tss_lower.type_field(), 0x9);
        assert_eq!(gdt.tss_upper.bits(), (tss_addr >> 32) & 0x00ff_ffff);
        assert_eq!(gdt.user_code, SegmentDescriptor::USER_CODE);
        assert_eq!(gdt.user_data, SegmentDescriptor::USER_DATA);
        assert_eq!(gdt.user_code_alt, SegmentDescriptor::USER_CODE);
        assert_eq!(gdt.user_data_alt, SegmentDescriptor::USER_DATA);
    }

    #[test]
    fn ist1_arming_points_at_top_of_double_fault_stack() {
        // arm_bsp_tables writes the statics only at boot; the same value it
        // stores is reproduced here against the static stack's address.
        let stack_base = &raw const DOUBLE_FAULT_STACK as usize as u64;
        let top = stack_base + DOUBLE_FAULT_IST_SIZE as u64;
        let tss = TaskStateSegment64 {
            ist: [top, 0, 0, 0, 0, 0, 0],
            ..TaskStateSegment64::zeroed()
        };
        assert_eq!(tss.ist_slot(0), top);
        assert_eq!(top % 16, 0, "IST stack top 16-byte aligned");
        assert!(tss.ist_slot(1) == 0 && tss.ist_slot(6) == 0);
        assert_eq!(DOUBLE_FAULT_IST_SIZE, 16 * 1024);
    }

    #[test]
    fn static_gdt_placeholder_and_runtime_rebuild_agree() {
        // The static starts as the zero-base placeholder; load_kernel_gdt
        // rebuilds it with the real TSS base. Verify the shapes locally — no
        // reference into the (boot-mutated) statics is taken.
        let placeholder = KernelGdt::new(0, TSS_LIMIT);
        assert_eq!(
            (placeholder.tss_lower.bits() >> 16) & 0xff_ffff,
            0,
            "zero-base placeholder"
        );
        assert_eq!(placeholder.null.bits(), 0);
        assert_eq!(placeholder.kernel_code, SegmentDescriptor::KERNEL_CODE);
        assert_eq!(placeholder.kernel_data, SegmentDescriptor::KERNEL_DATA);

        let tss_addr = &raw const TASK_STATE_SEGMENT as usize as u64;
        let rebuilt = KernelGdt::new(tss_addr, TSS_LIMIT);
        assert_eq!(rebuilt.tss_lower.type_field(), 0x9);
        assert_eq!(
            (rebuilt.tss_lower.bits() >> 16) & 0xff_ffff,
            tss_addr & 0xff_ffff
        );
        assert_eq!(rebuilt.tss_upper.bits(), (tss_addr >> 32) & 0x00ff_ffff);
        assert_eq!(
            rebuilt.byte_len() as usize,
            size_of::<KernelGdt>() - 1,
            "limit is size-1 per lgdt contract"
        );
        assert_eq!(TSS_LIMIT, 111, "aligned-placement size minus one");
    }

    #[test]
    fn descriptor_table_pointer_is_10_byte_lgdt_operand() {
        let p = DescriptorTablePointer {
            limit: 39,
            base: 0xffff_ffff_8000_0000,
        };
        assert_eq!(size_of::<DescriptorTablePointer>(), 10);
        // Packed repr: fields are unaligned; read via copies.
        let limit = p.limit;
        let base = p.base;
        assert_eq!(limit, 39);
        assert_eq!(base, 0xffff_ffff_8000_0000);
    }
}
