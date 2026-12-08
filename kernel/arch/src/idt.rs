// SPDX-License-Identifier: Apache-2.0 OR MIT
//! x86-64 Interrupt Descriptor Table and exception entry points.
//!
//! Handlers use the stable `extern "x86-interrupt"` ABI (iretq, error-code
//! and stack handling are compiler-owned), so every vector 0..=31 has a real
//! entry point plus a stub LAPIC timer vector at `0x20` and generic stubs for
//! external vectors up to `0xff`. All hardware-loaded state is host-tested at
//! the bit level; the privileged `lidt` lives in [`load_idt`].

use crate::apic::{LAPIC_SPURIOUS_VECTOR, LAPIC_TIMER_VECTOR, ack_timer_stub};
use crate::gdt::KERNEL_CODE_SELECTOR;
use crate::limine::SyncCell;
use crate::serial::PortIo as _;
use crate::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};
use crate::{QEMU_DEBUG_EXIT_FAILURE, QEMU_DEBUG_EXIT_PORT};
use core::fmt::Write as _;

/// Total IDT vectors on x86-64.
pub const IDT_VECTORS: usize = 256;
/// Highest exception vector (inclusive) with a CPU-defined entry point.
pub const EXCEPTION_VECTORS: usize = 32;
/// Interrupt/trap gate type field (0xE).
pub const GATE_TYPE_INTERRUPT: u8 = 0xE;
/// Present bit in the type/attribute byte.
pub const GATE_ATTR_PRESENT: u8 = 1 << 7;
/// DPL field shift within the type/attribute byte.
pub const GATE_ATTR_DPL_SHIFT: u8 = 5;
/// DPL0 attribute byte: present interrupt gate, supervisor-only.
pub const ATTR_DPL0_INTERRUPT_GATE: u8 = GATE_ATTR_PRESENT | GATE_TYPE_INTERRUPT;

/// The iretq frame the CPU pushes on interrupt entry (40 bytes, 8-byte
/// fields; cs/ss hold the full 64-bit stack slots).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ExceptionStackFrame {
    /// RIP of the interrupted instruction.
    pub instruction_pointer: u64,
    /// CS of the interrupted context (16-bit value in a stack slot).
    pub code_segment: u64,
    /// RFLAGS at entry.
    pub cpu_flags: u64,
    /// RSP of the interrupted context.
    pub stack_pointer: u64,
    /// SS of the interrupted context.
    pub stack_segment: u64,
}

/// One 16-byte IDT gate descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct IdtEntry {
    low: u64,
    high: u64,
}

impl IdtEntry {
    /// Encodes an interrupt-gate entry targeting `handler_addr`.
    pub const fn interrupt_gate(handler_addr: u64, selector: u16, ist: u8, type_attr: u8) -> Self {
        Self {
            low: (handler_addr & 0xffff)
                | ((selector as u64) << 16)
                | ((ist as u64 & 0x7) << 32)
                | ((type_attr as u64) << 40)
                | (((handler_addr >> 16) & 0xffff) << 48),
            high: (handler_addr >> 32) & 0xffff_ffff,
        }
    }

    /// The must-stay-absent entry (present bit clear) — stray vectors with a
    /// cleared entry raise #GP, which is what absent means architecturally.
    pub const ABSENT: Self = Self { low: 0, high: 0 };

    /// Returns `true` when the gate's present bit is set.
    pub const fn is_present(&self) -> bool {
        self.low & (1 << 47) != 0
    }

    /// Returns the gate's 16-bit selector field.
    pub const fn selector(&self) -> u16 {
        (self.low >> 16) as u16
    }

    /// Returns the gate's 3-bit IST index (0 = no stack switch).
    pub const fn ist(&self) -> u8 {
        ((self.low >> 32) & 0x7) as u8
    }

    /// Returns the 8-bit type/attribute byte (type | DPL | present).
    pub const fn type_attr(&self) -> u8 {
        (self.low >> 40) as u8
    }

    /// Reassembles the 64-bit handler address from the three offset fields.
    pub const fn handler_addr(&self) -> u64 {
        (self.low & 0xffff)
            | (((self.low >> 48) & 0xffff) << 16)
            | ((self.high & 0xffff_ffff) << 32)
    }
}

/// The 256-entry IDT, 16-byte aligned for `lidt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct Idt {
    entries: [IdtEntry; IDT_VECTORS],
}

impl Idt {
    /// An all-absent table.
    pub const fn empty() -> Self {
        const ABSENCE: IdtEntry = IdtEntry::ABSENT;
        Self {
            entries: [ABSENCE; IDT_VECTORS],
        }
    }

    /// Encodes `handler_addr` into the gate for `vector`.
    pub fn set(&mut self, vector: u8, handler_addr: u64, ist: u8) {
        self.entries[vector as usize] = IdtEntry::interrupt_gate(
            handler_addr,
            KERNEL_CODE_SELECTOR,
            ist,
            ATTR_DPL0_INTERRUPT_GATE,
        );
    }

    /// Returns the entry for `vector`.
    pub const fn entry(&self, vector: u8) -> &IdtEntry {
        &self.entries[vector as usize]
    }

    /// Returns the total byte size minus one — the `lidt` limit field.
    pub const fn limit(&self) -> u16 {
        (core::mem::size_of::<Self>() - 1) as u16
    }
}

/// `lidt` operand (packed 10-byte descriptor pointer).
#[repr(C, packed)]
pub struct IdtPointer {
    /// Highest valid byte offset (size - 1).
    pub limit: u16,
    /// Linear address of the [`Idt`].
    pub base: u64,
}

/// `true` when the CPU pushes an error code for `vector` (0..=31).
///
/// Architectural set: {8 #DF, 10 #TS, 11 #NP, 12 #SS, 13 #GP, 14 #PF,
/// 17 #AC, 20 #VE, 21 #CP, 29 #VC, 30 #SX}.
pub const fn has_error_code(vector: u8) -> bool {
    matches!(vector, 8 | 10 | 11 | 12 | 13 | 14 | 17 | 20 | 21 | 29 | 30)
}

/// Naked entry-point ABI shared by every stub (the error-code distinction
/// lives in [`has_error_code`] and is resolved by `isr_dispatcher`).
pub type RawIsrEntry = extern "sysv64" fn();

/// Full register/interrupt frame laid out by `isr_common` on the stack.
///
/// Memory order is ascending addresses: the stub pushed the error-code slot
/// and vector first (highest), then `isr_common` pushed the 15 GPRs from rax
/// down. The five iretq fields follow, pushed by the CPU at entry.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct IsrFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    /// Interrupt vector that triggered this entry.
    pub vector: u64,
    /// CPU-pushed error code, or the stub's zero placeholder.
    pub error_code: u64,
    /// iretq frame (see [`ExceptionStackFrame`] for the field contract).
    pub instruction_pointer: u64,
    pub code_segment: u64,
    pub cpu_flags: u64,
    pub stack_pointer: u64,
    pub stack_segment: u64,
}

/// The interrupted context's RSP, recorded by the dispatcher before the
/// fatal print so the print can dump the stack around the fault.
static FRAME_STACK_POINTER: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Shared fatal path for every exception entry point: report the vector on
/// COM1 and exit via QEMU's isa-debug-exit port (35) — or halt on hardware.
fn fatal_exception(
    vector: u8,
    error_code: Option<u64>,
    rip: u64,
    cs: u64,
    flags: u64,
    rsp: u64,
) -> ! {
    // #PF's CR2 still names the faulting address at handler entry; read it
    // first so the print can point at the exact access that died.
    let cr2: u64 = if vector == 14 {
        let value: u64;
        // SAFETY: `mov cr2, rax` is ring-0-only, needs no memory operands and
        // cannot fault; CR2 is stable until the next fault.
        unsafe {
            core::arch::asm!("mov {v}, cr2", v = out(reg) value, options(nomem, nostack));
        }
        value
    } else {
        0
    };
    // SAFETY: Ring-0 fatal path: the faulting context never resumes (we exit),
    // so claiming COM1 (0x3f8..=0x3fd) exclusively for diagnostics cannot
    // alias a live caller, exactly like the kernel panic handler.
    if let Some(io) = unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }
        && let Some(mut serial) = Uart16550::new(COM1_PORT, io)
    {
        let _ = if vector == 14 {
            writeln!(
                serial,
                "Soliton exception #{vector} err={:?} cr2={cr2:#x} rip={rip:#x} cs={cs:#x} flags={flags:#x} rsp={rsp:#x}",
                error_code
            )
        } else {
            match error_code {
                Some(code) => writeln!(
                    serial,
                    "Soliton exception #{vector} err={code:#x} rip={rip:#x} cs={cs:#x} flags={flags:#x} rsp={rsp:#x}"
                ),
                None => writeln!(
                    serial,
                    "Soliton exception #{vector} rip={rip:#x} cs={cs:#x} flags={flags:#x} rsp={rsp:#x}"
                ),
            }
        };
        // The IRET frame the faulting context would have restored (for a
        // faulting `iretq` this IS the rejected return state — the CS slot
        // names what the CPU refused). Read from the interrupted RSP.
        let sp = FRAME_STACK_POINTER.load(core::sync::atomic::Ordering::Relaxed);
        if sp != 0 {
            for k in 0..6u64 {
                // SAFETY: the interrupted stack is kernel-mapped memory at
                // the recorded RSP; a bounded dump of six qwords.
                let v = unsafe { core::ptr::read_unaligned((sp + k * 8) as *const u64) };
                let _ = writeln!(serial, "  istack[{k}] = {v:#x}");
            }
        }
    }
    // SAFETY: Exclusive ownership of QEMU's isa-debug-exit port 0xf4 on the
    // single bootstrap processor (disjoint from COM1), as in main.rs.
    if let Some(mut io) = unsafe { X86PortRange::new(QEMU_DEBUG_EXIT_PORT, 1) } {
        io.outb(QEMU_DEBUG_EXIT_PORT, QEMU_DEBUG_EXIT_FAILURE);
    }
    // SAFETY: Fatal path — interrupts off so the hlt loop sleeps forever.
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
    }
    loop {
        // SAFETY: Idle halt with interrupts disabled.
        unsafe {
            core::arch::asm!("hlt", options(nomem, nostack));
        }
    }
}

/// Rust-side body reached by `isr_common` after the GPR frame is built.
///
/// External vectors (>= 0x20) are acknowledged through the LAPIC and resumed;
/// CPU exceptions are fatal: report vector/error code on COM1 and exit.
extern "sysv64" fn isr_dispatcher(frame: *mut IsrFrame) {
    // SAFETY: `isr_common` passes the stack-built frame pointer in rdi; the
    // frame is valid for the whole interrupt (the interrupted stack stays
    // mapped while we run on it).
    let frame = unsafe { &mut *frame };
    let vector = frame.vector as u8;
    if vector >= 0x20 {
        // The two counted vectors attribute to THIS CPU GS-FREE: the
        // dispatcher reads the interrupting LAPIC's own ID register (the
        // register file is banked per CPU), because interrupt entry does
        // NOT `swapgs` — a tick arriving under a ring-3 guest would read
        // the guest's GS base and misattribute every event to slot 0.
        if vector == crate::apic::LAPIC_TIMER_VECTOR {
            crate::smp::count_tick();
        } else if vector == crate::apic::LAPIC_IPI_VECTOR {
            crate::smp::count_ipi();
        }
        ack_timer_stub();
        return;
    }
    let code = if has_error_code(vector) {
        Some(frame.error_code)
    } else {
        None
    };
    FRAME_STACK_POINTER.store(frame.stack_pointer, core::sync::atomic::Ordering::Relaxed);
    fatal_exception(
        vector,
        code,
        frame.instruction_pointer,
        frame.code_segment,
        frame.cpu_flags,
        frame.stack_pointer,
    )
}

/// Generates a naked entry stub for exceptions without a CPU error code: the
/// stub pushes the zero placeholder and the vector, then jumps to
/// `isr_common` (17 stack qwords total before the dispatcher call keeps rsp
/// 16-byte aligned at the `call`).
macro_rules! entry_no_err {
    ($name:ident, $vector:expr) => {
        #[unsafe(naked)]
        extern "sysv64" fn $name() {
            core::arch::naked_asm!(
                "push 0",
                "push {vec}",
                "jmp {common}",
                vec = const $vector,
                common = sym isr_common,
            );
        }
    };
}

/// Generates a naked entry stub for CPU-pushed error-code exceptions.
macro_rules! entry_with_err {
    ($name:ident, $vector:expr) => {
        #[unsafe(naked)]
        extern "sysv64" fn $name() {
            core::arch::naked_asm!(
                "push {vec}",
                "jmp {common}",
                vec = const $vector,
                common = sym isr_common,
            );
        }
    };
}

entry_no_err!(exc_de_0, 0);
entry_no_err!(exc_db_1, 1);
entry_no_err!(exc_nmi_2, 2);
entry_no_err!(exc_bp_3, 3);
entry_no_err!(exc_of_4, 4);
entry_no_err!(exc_br_5, 5);
entry_no_err!(exc_ud_6, 6);
entry_no_err!(exc_nm_7, 7);
entry_with_err!(exc_df_8, 8);
entry_no_err!(exc_res_9, 9);
entry_with_err!(exc_ts_10, 10);
entry_with_err!(exc_np_11, 11);
entry_with_err!(exc_ss_12, 12);
entry_with_err!(exc_gp_13, 13);
entry_with_err!(exc_pf_14, 14);
entry_no_err!(exc_res_15, 15);
entry_no_err!(exc_mf_16, 16);
entry_with_err!(exc_ac_17, 17);
entry_no_err!(exc_mc_18, 18);
entry_no_err!(exc_xm_19, 19);
entry_with_err!(exc_ve_20, 20);
entry_with_err!(exc_cp_21, 21);
entry_no_err!(exc_res_22, 22);
entry_no_err!(exc_res_23, 23);
entry_no_err!(exc_res_24, 24);
entry_no_err!(exc_res_25, 25);
entry_no_err!(exc_res_26, 26);
entry_no_err!(exc_res_27, 27);
entry_no_err!(exc_res_28, 28);
entry_with_err!(exc_vc_29, 29);
entry_with_err!(exc_sx_30, 30);
entry_no_err!(exc_res_31, 31);

// Stub LAPIC timer entry point (0x20): acknowledges via the LAPIC and
// resumes — macro-produced items cannot carry doc comments.
entry_no_err!(lapic_timer_stub, LAPIC_TIMER_VECTOR);

// IPI entry point (0x50): counts in this CPU's bank, acknowledges, resumes.
entry_no_err!(lapic_ipi_stub, crate::apic::LAPIC_IPI_VECTOR);

// Stub for any other external vector (stray IRQs, spurious): acknowledges
// via the LAPIC and resumes, so unconfigured hardware cannot triple-fault.
// Its baked-in vector is just a diagnostic tag; every gate 0x21..=0xff
// points here.
entry_no_err!(external_stub, 0x7f);

/// Shared trampoline: saves all GPRs, calls [`isr_dispatcher`], restores
/// them, drops the vector/error-code slots and `iretq`s back.
///
/// Stack arithmetic: interrupt entry leaves rsp ≡ 8 (mod 16); the stub's two
/// pushes and the fifteen GPR pushes here total 17 qwords, landing rsp on a
/// 16-byte boundary at the `call`, as the SysV ABI requires.
#[unsafe(naked)]
extern "sysv64" fn isr_common() {
    core::arch::naked_asm!(
        "push rax",
        "push rcx",
        "push rdx",
        "push rbx",
        "push rbp",
        "push rsi",
        "push rdi",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov rdi, rsp",
        "call {dispatcher}",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdi",
        "pop rsi",
        "pop rbp",
        "pop rbx",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "add rsp, 16",
        "iretq",
        dispatcher = sym isr_dispatcher,
    );
}

/// Maps an exception vector to its entry-point address.
fn exception_entry_addr(vector: u8) -> usize {
    match vector {
        0 => exc_de_0 as RawIsrEntry as usize,
        1 => exc_db_1 as RawIsrEntry as usize,
        2 => exc_nmi_2 as RawIsrEntry as usize,
        3 => exc_bp_3 as RawIsrEntry as usize,
        4 => exc_of_4 as RawIsrEntry as usize,
        5 => exc_br_5 as RawIsrEntry as usize,
        6 => exc_ud_6 as RawIsrEntry as usize,
        7 => exc_nm_7 as RawIsrEntry as usize,
        8 => exc_df_8 as RawIsrEntry as usize,
        9 => exc_res_9 as RawIsrEntry as usize,
        10 => exc_ts_10 as RawIsrEntry as usize,
        11 => exc_np_11 as RawIsrEntry as usize,
        12 => exc_ss_12 as RawIsrEntry as usize,
        13 => exc_gp_13 as RawIsrEntry as usize,
        14 => exc_pf_14 as RawIsrEntry as usize,
        15 => exc_res_15 as RawIsrEntry as usize,
        16 => exc_mf_16 as RawIsrEntry as usize,
        17 => exc_ac_17 as RawIsrEntry as usize,
        18 => exc_mc_18 as RawIsrEntry as usize,
        19 => exc_xm_19 as RawIsrEntry as usize,
        20 => exc_ve_20 as RawIsrEntry as usize,
        21 => exc_cp_21 as RawIsrEntry as usize,
        22 => exc_res_22 as RawIsrEntry as usize,
        23 => exc_res_23 as RawIsrEntry as usize,
        24 => exc_res_24 as RawIsrEntry as usize,
        25 => exc_res_25 as RawIsrEntry as usize,
        26 => exc_res_26 as RawIsrEntry as usize,
        27 => exc_res_27 as RawIsrEntry as usize,
        28 => exc_res_28 as RawIsrEntry as usize,
        29 => exc_vc_29 as RawIsrEntry as usize,
        30 => exc_sx_30 as RawIsrEntry as usize,
        _ => exc_res_31 as RawIsrEntry as usize,
    }
}

/// The BSP IDT. SyncCell-wrapped: `load_idt` builds the gate array at boot
/// because entry addresses are link-time relocations (not const-computable).
/// `pub(crate)` so the guest wave's exclusion self-check can guard its
/// frame against the boot pool.
pub static INTERRUPT_DESCRIPTOR_TABLE: SyncCell<Idt> = SyncCell::new(Idt::empty());

/// Builds the full gate table and loads it with `lidt`.
///
/// Vectors 0..=31 name their exception entry points (vector 8 #DF arms IST1);
/// `0x20` is the stub LAPIC timer gate; every remaining vector through `0xff`
/// gets the external stub so an unconfigured device can never triple-fault.
///
/// # Safety
///
/// Ring 0 only: `lidt` is privileged, and the table static must stay mapped
/// for the kernel's lifetime (it is an address-taken static).
pub unsafe fn load_idt() {
    let mut idt = Idt::empty();
    let mut vector: u8 = 0;
    while (vector as usize) < EXCEPTION_VECTORS {
        // #DF enters through IST1 so a stack-destroying fault still has a
        // known-good stack; every other exception uses the interrupted stack.
        let ist = if vector == 8 { 1 } else { 0 };
        idt.set(vector, exception_entry_addr(vector) as u64, ist);
        vector += 1;
    }
    idt.set(
        LAPIC_TIMER_VECTOR,
        lapic_timer_stub as RawIsrEntry as usize as u64,
        0,
    );
    idt.set(
        crate::apic::LAPIC_IPI_VECTOR,
        lapic_ipi_stub as RawIsrEntry as usize as u64,
        0,
    );
    idt.set(
        LAPIC_SPURIOUS_VECTOR,
        external_stub as RawIsrEntry as usize as u64,
        0,
    );
    let mut external: u8 = LAPIC_TIMER_VECTOR + 1;
    while external < LAPIC_SPURIOUS_VECTOR {
        // The IPI gate (set above) survives this sweep: skipping it here is
        // what keeps the counted IPI path from being reverted to the
        // uncounting stub.
        if external != crate::apic::LAPIC_IPI_VECTOR {
            idt.set(external, external_stub as RawIsrEntry as usize as u64, 0);
        }
        external += 1;
    }
    // SAFETY: single-threaded boot owns the table until `lidt` consumes it.
    unsafe {
        core::ptr::write(INTERRUPT_DESCRIPTOR_TABLE.as_mut_ptr(), idt);
    }
    // SAFETY: the table static is fully built above.
    unsafe {
        load_idt_register();
    }
}

/// Points this CPU's IDTR at the already-built
/// [`INTERRUPT_DESCRIPTOR_TABLE`] — the AP bring-up path (the table itself
/// is shared; only the per-CPU IDTR register needs arming).
///
/// # Safety
///
/// Ring 0 only: `lidt` is privileged, and the table static stays mapped for
/// the kernel's lifetime.
pub unsafe fn load_idt_register() {
    let idt_ptr = IdtPointer {
        limit: Idt::empty().limit(),
        base: &raw const INTERRUPT_DESCRIPTOR_TABLE as u64,
    };
    // SAFETY: `idt_ptr` is an aligned local pointing at the shared built
    // table; `lidt` is the single privileged operation here.
    unsafe {
        core::arch::asm!("lidt [{idt}]", idt = in(reg) &idt_ptr, options(nostack));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn exception_stack_frame_matches_iretq_layout() {
        assert_eq!(size_of::<ExceptionStackFrame>(), 40);
        assert_eq!(offset_of!(ExceptionStackFrame, instruction_pointer), 0);
        assert_eq!(offset_of!(ExceptionStackFrame, code_segment), 8);
        assert_eq!(offset_of!(ExceptionStackFrame, cpu_flags), 16);
        assert_eq!(offset_of!(ExceptionStackFrame, stack_pointer), 24);
        assert_eq!(offset_of!(ExceptionStackFrame, stack_segment), 32);
    }

    #[test]
    fn isr_frame_matches_isr_common_push_order() {
        // isr_common pushes rax first (highest) ..= r15 last (lowest), then
        // the stub's vector + error-code slots, then the CPU's iretq frame.
        assert_eq!(size_of::<IsrFrame>(), 176);
        assert_eq!(offset_of!(IsrFrame, r15), 0);
        assert_eq!(offset_of!(IsrFrame, rax), 112);
        assert_eq!(offset_of!(IsrFrame, vector), 120);
        assert_eq!(offset_of!(IsrFrame, error_code), 128);
        assert_eq!(offset_of!(IsrFrame, instruction_pointer), 136);
        assert_eq!(offset_of!(IsrFrame, code_segment), 144);
        assert_eq!(offset_of!(IsrFrame, cpu_flags), 152);
        assert_eq!(offset_of!(IsrFrame, stack_pointer), 160);
        assert_eq!(offset_of!(IsrFrame, stack_segment), 168);
    }

    #[test]
    fn idt_entries_are_16_bytes_and_gate_bits_roundtrip() {
        assert_eq!(
            size_of::<IdtEntry>(),
            16,
            "x86-64 gate descriptors are 16 bytes"
        );
        assert_eq!(align_of::<IdtEntry>(), 16);

        let addr = 0xffff_ffff_8001_2340_u64;
        let entry =
            IdtEntry::interrupt_gate(addr, KERNEL_CODE_SELECTOR, 1, ATTR_DPL0_INTERRUPT_GATE);
        assert_eq!(entry.handler_addr(), addr);
        assert_eq!(entry.selector(), KERNEL_CODE_SELECTOR);
        assert_eq!(entry.ist(), 1);
        assert_eq!(entry.type_attr(), ATTR_DPL0_INTERRUPT_GATE);
        assert!(entry.is_present());

        let plain = IdtEntry::interrupt_gate(0x1000, 0x08, 0, 0x8E);
        assert_eq!(plain.handler_addr(), 0x1000);
        assert_eq!(plain.ist(), 0);
        assert_eq!(plain.type_attr(), 0x8E, "present | interrupt gate | DPL0");
        assert!(plain.is_present());
    }

    #[test]
    fn ist_field_uses_only_three_bits() {
        // IST is architecturally 3 bits; encodes 0..=7 and masks wider input.
        for ist in 0_u8..=7 {
            let e = IdtEntry::interrupt_gate(0x2000, 0x08, ist, 0x8E);
            assert_eq!(e.ist(), ist);
        }
        let wide = IdtEntry::interrupt_gate(0x2000, 0x08, 0xff, 0x8E);
        assert_eq!(wide.ist(), 0x7, "ist bit field masks to 3 bits");
    }

    #[test]
    fn absent_entry_is_all_zero_and_not_present() {
        assert_eq!(IdtEntry::ABSENT.low, 0);
        assert_eq!(IdtEntry::ABSENT.high, 0);
        assert!(!IdtEntry::ABSENT.is_present());
        assert_eq!(Idt::empty().entry(42), &IdtEntry::ABSENT);
    }

    #[test]
    fn error_code_vector_set_matches_the_architecture() {
        let expected = [8u8, 10, 11, 12, 13, 14, 17, 20, 21, 29, 30];
        for vector in 0_u8..=31 {
            assert_eq!(
                has_error_code(vector),
                expected.contains(&vector),
                "vector {vector} error-code classification"
            );
        }
        // External vectors are not exceptions and carry no CPU error code.
        assert!(!has_error_code(LAPIC_TIMER_VECTOR));
    }

    #[test]
    fn gate_attribute_byte_encodes_present_dpl0_interrupt() {
        assert_eq!(ATTR_DPL0_INTERRUPT_GATE, 0x8E);
        assert_eq!(
            ATTR_DPL0_INTERRUPT_GATE & GATE_ATTR_PRESENT,
            GATE_ATTR_PRESENT
        );
        assert_eq!(
            (ATTR_DPL0_INTERRUPT_GATE >> GATE_ATTR_DPL_SHIFT) & 0x3,
            0,
            "supervisor-only: user int N would #GP instead of entering"
        );
        assert_eq!(ATTR_DPL0_INTERRUPT_GATE & 0xf, GATE_TYPE_INTERRUPT);
    }

    #[test]
    fn idt_table_geometry_matches_lidt_contract() {
        assert_eq!(size_of::<Idt>(), IDT_VECTORS * 16);
        assert_eq!(align_of::<Idt>(), 16);
        assert_eq!(Idt::empty().limit(), (IDT_VECTORS * 16 - 1) as u16);
        assert_eq!(IDT_VECTORS, 256);
        assert_eq!(EXCEPTION_VECTORS, 32);
    }

    #[test]
    fn set_encodes_entry_with_kernel_selector_and_vector_ist() {
        let mut idt = Idt::empty();
        idt.set(8, 0xdead_beef_u64, 1);
        let df = idt.entry(8);
        assert_eq!(df.selector(), KERNEL_CODE_SELECTOR);
        assert_eq!(df.ist(), 1, "#DF must enter through IST1");
        assert!(df.is_present());
        // A non-DF vector stays IST0.
        idt.set(13, 0xdead_beef_u64, 0);
        assert_eq!(idt.entry(13).ist(), 0);
        assert_eq!(idt.entry(13).handler_addr(), 0xdead_beef);
    }

    #[test]
    fn lapic_stub_vectors_are_disjoint_from_exceptions() {
        assert_eq!(LAPIC_TIMER_VECTOR, 0x20);
        assert_eq!(LAPIC_SPURIOUS_VECTOR, 0xff);
        assert!((LAPIC_TIMER_VECTOR as usize) >= EXCEPTION_VECTORS);
    }
}
