// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The `syscall`/`sysretq` ring-3 entry: MSRs, the trap frame, and the
//! hand-written stub.
//!
//! Arch owns the mechanism, never the policy: the stub saves a full trap
//! frame on the per-CPU kernel stack, hands it to the linked
//! `sol_syscall_router` (the kernel binary registers the router; the
//! architecture layer knows nothing about kernel objects), and sysretqs
//! back. Two invariants are load-bearing:
//!
//! - **GS flip on every transition.** `swapgs` at stub entry, `swapgs`
//!   again before every `sysretq` (stub exit *and* [`enter_user`]). A
//!   guest that ever runs with the kernel GS base is a total boundary
//!   failure; the paired flips are why the stub never falls through.
//! - **The kernel stack comes from per-CPU state, not the TSS.** `syscall`
//!   does not switch stacks in hardware (unlike interrupts, which use
//!   RSP0). The stub reads the current kernel-stack top from GS-relative
//!   per-CPU memory; RSP0 stays in sync via [`set_tss_rsp0`] so that
//!   ring-3 faults land on the same stack the stub expects.
//!
//! SMAP/SMEP are enabled with the interface, and the stub wraps the
//! router call so the router can use [`stac`]/[`clac`] around checked
//! user-memory copies.

use crate::gdt::{KERNEL_CODE_SELECTOR, USER_CODE_SELECTOR_BASE};

/// `IA32_EFER` — SCE (bit 0) enables `syscall`/`sysret`, NXE (bit 11)
/// makes the page-table NX bit meaningful.
pub const IA32_EFER: u32 = 0xC000_0080;
/// `IA32_EFER.SCE` — the syscall instruction enable.
pub const EFER_SCE: u64 = 1 << 0;
/// `IA32_EFER.NXE` — no-execute enable; leaf NX bits fault as reserved
/// without it, so user mappings with NX must not exist before this is set.
pub const EFER_NXE: u64 = 1 << 11;
/// `IA32_STAR` — kernel and user CS bases for `syscall`/`sysret`.
pub const IA32_STAR: u32 = 0xC000_0081;
/// `IA32_LSTAR` — the `syscall` entry RIP.
pub const IA32_LSTAR: u32 = 0xC000_0082;
/// `IA32_FMASK` — RFLAGS bits cleared on `syscall` entry.
pub const IA32_FMASK: u32 = 0xC000_0084;

/// The full `IA32_STAR` value for this GDT layout: bits 47..32 name the
/// kernel CS (`syscall` loads CS from there, SS from +8, which is our
/// kernel data slot), bits 63..48 the user CS base. The user side is
/// backend-split: Intel's 64-bit SYSRET computes CS = STAR[63:48] + 16
/// (→ selector 0x38, the `user_code_alt` slot) while the AMD/TCG
/// convention takes STAR[63:48] itself (→ 0x28, entry 5); both SS
/// computations agree on STAR[63:48] + 8 (the user data slot). Both
/// target slots therefore hold valid user code descriptors, and SYSRET's
/// fixed descriptor caches make ring 3 run identically until the first
/// IRET validates whichever selector was loaded.
pub const STAR_VALUE: u64 =
    ((KERNEL_CODE_SELECTOR as u64) << 32) | ((USER_CODE_SELECTOR_BASE as u64) << 48);

/// RFLAGS bits cleared on syscall entry: TF, IF, DF, NT, AC. The guest's
/// flags come back through R11 at exit; these five must never leak into
/// kernel execution.
pub const SFMASK_VALUE: u64 = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 14) | (1 << 18);

/// `CR4.SMEP` — the kernel cannot execute user pages.
pub const CR4_SMEP: u64 = 1 << 20;
/// `CR4.SMAP` — the kernel cannot touch user pages without `stac`.
pub const CR4_SMAP: u64 = 1 << 21;

/// The user code selector as ring 3 sees it (base | RPL 3).
pub const USER_CS: u16 = USER_CODE_SELECTOR_BASE | 0x3;
/// The user data selector `sysret` loads into SS (base + 8 | RPL 3).
pub const USER_SS: u16 = (USER_CODE_SELECTOR_BASE + 8) | 0x3;

/// The user RFLAGS guests start and resume with: IF set (interrupts on in
/// user mode), reserved bit 1 set.
pub const USER_RFLAGS: u64 = 0x202;
/// RFLAGS.IF alone. SFMASK clears IF at entry (the kernel must not run
/// interruptible on the guest stack), and the guest cannot clear it from
/// ring 3 — so every sysret restore forces it back on; `user_rflags |
/// USER_IF` is the true user flag state, not a lie about the guest.
pub const USER_IF: u64 = 1 << 9;

/// The trap frame the stub builds on the kernel stack.
///
/// Field order is the push order: GPRs from the stub's explicit pushes
/// (after the five-word CPU-shaped tail), then the CPU-shaped tail. The
/// tail layout equals the `iretq` frame so a fault path can reuse the
/// same struct; the syscall path only ever reads it.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct TrapFrame {
    // -- memory order, which is the stub's push order REVERSED: the stub
    //    pushes rdi..r15 then rax last, so RAX sits lowest. --
    pub rax: u64,
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub r9: u64,
    pub r8: u64,
    pub r10: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    // -- the CPU-shaped tail (also pushed by the stub) --
    /// RIP at entry (RAX held the syscall id on the way in).
    pub user_rip: u64,
    /// CS at entry (always [`USER_CS`] on the syscall path).
    pub user_cs: u64,
    /// RFLAGS at entry (R11; SFMASK-cleared).
    pub user_rflags: u64,
    /// User RSP (stashed through per-CPU scratch before the switch).
    pub user_rsp: u64,
    /// SS at entry (always [`USER_SS`] on the syscall path).
    pub user_ss: u64,
}

/// GS-relative offsets of the two per-CPU fields the stub touches, pinned
/// by [`KernelPerCpu`]'s layout below.
const PERCPU_KSTK_OFFSET: usize = 0;
const PERCPU_USRRSP_OFFSET: usize = 8;

/// The per-CPU area the kernel binary instantiates and points GS at.
///
/// Only the first two fields are load-bearing for the stub (their offsets
/// are pinned by the layout test); the rest is kernel bookkeeping slots
/// that later waves fill in.
#[derive(Debug)]
#[repr(C, align(16))]
pub struct KernelPerCpu {
    /// Top of this CPU's kernel stack — where the stub switches to.
    pub kernel_stack_top: u64,
    /// Scratch holding the user RSP across the stack switch.
    pub user_rsp_scratch: u64,
    /// Reserved for later waves (current task, preemption state, …).
    pub reserved: [u64; 6],
}

impl KernelPerCpu {
    /// An empty area; the kernel binary fills the stack top before arming.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            kernel_stack_top: 0,
            user_rsp_scratch: 0,
            reserved: [0; 6],
        }
    }
}

const _: () = assert!(PERCPU_KSTK_OFFSET == 0 && PERCPU_USRRSP_OFFSET == 8);

/// The boot CPU's per-CPU area (the guest wave's stub reads its first two
/// fields GS-relative on every syscall).
///
/// `SyncCell` keeps the static immutable in Rust while the boot path
/// fills the stack top; single-CPU with interrupts masked is the
/// exclusion discipline, exactly like the GDT/TSS statics.
pub static PER_CPU: crate::limine::SyncCell<KernelPerCpu> =
    crate::limine::SyncCell::new(KernelPerCpu::empty());

// The `syscall` entry stub.
//
// Written once, read carefully: swapgs, stash user RSP, switch to the
// per-CPU kernel stack, build the trap frame (five-word tail first, then
// the thirteen GPR pushes), call the router with the frame pointer, and
// mirror everything back. The router returns normally for every syscall
// it answers; a task that ended (`process_exit`) never returns — the
// router's end-of-task path enters the next guest itself via
// `enter_user`, so the stub's return path only ever serves a task that
// is still alive.
#[cfg(target_os = "none")]
core::arch::global_asm!(
    ".globl sol_syscall_entry",
    ".type sol_syscall_entry, @function",
    "sol_syscall_entry:",
    // Kernel GS base becomes GS (the user's GS base is parked in
    // IA32_KERNEL_GS_BASE). Nothing may fault between here and the stack
    // switch — a fault now would run on the guest stack with kernel GS.
    "swapgs",
    "mov qword ptr gs:{usr_rsp_slot}, rsp",
    "mov rsp, gs:{kstk_slot}",
    // The CPU-shaped tail: SS, RSP, RFLAGS, CS, RIP (the iretq order, so
    // a future iretq-based path can reuse the frame).
    "push {user_ss}",
    "push qword ptr gs:{usr_rsp_slot}",
    "push r11",
    "push {user_cs}",
    "push rcx",
    // GPRs. RAX last so the router's return value can overwrite the slot
    // in place.
    "push rdi",
    "push rsi",
    "push rdx",
    "push r10",
    "push r8",
    "push r9",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "push rax",
    // SysV first argument: the frame pointer.
    "mov rdi, rsp",
    // The router is the kernel binary's `sol_syscall_router`; it answers
    // the syscall (or ends the task from inside).
    "call sol_syscall_router",
    // Restore: pop the frame (RAX's slot now holds the router's result),
    // reload the sysret register contract, drop the tail, flip GS back,
    // and return to the same guest.
    "pop rax",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "pop r9",
    "pop r8",
    "pop r10",
    "pop rdx",
    "pop rsi",
    "pop rdi",
    // RSP now points at the tail: [rsp] = user RIP, [rsp + 16] = user
    // RFLAGS, [rsp + 24] = user RSP (qwords 2 and 3 from here; qword 4 is
    // user SS — reading it for the RSP handed the guest the SS constant
    // as its stack pointer). SYSRET restores RIP/RFLAGS from RCX/R11 but
    // never touches RSP — the guest's stack pointer must be reloaded from
    // the frame explicitly (a first draft left the kernel stack pointer
    // in RSP; register-only payloads hid it).
    "mov rcx, [rsp]",
    "mov r11, [rsp + {rflags_off} * 8]",
    // SFMASK cleared IF on the way in; ring 3 can never clear it itself,
    // so the resumed guest always runs interruptible (see USER_IF).
    "or r11, {user_if}",
    // RSP loads the guest's stack pointer from the tail slot LAST: the
    // read-then-write single instruction reads [rsp + 24] before
    // overwriting RSP with it.
    "mov rsp, [rsp + {usrsp_off} * 8]",
    "swapgs",
    "sysretq",
    ".size sol_syscall_entry, . - sol_syscall_entry",
    usr_rsp_slot = const PERCPU_USRRSP_OFFSET,
    kstk_slot = const PERCPU_KSTK_OFFSET,
    user_ss = const USER_SS,
    user_cs = const USER_CS,
    // Tail qword offsets from the post-pop RSP.
    rflags_off = const 2,
    usrsp_off = const 3,
    user_if = const USER_IF,
);

// The router the stub calls — linked from the kernel binary.
//
// Declared here so the stub's `call` resolves within this crate's symbol
// contract; the binary provides the body (an `#[unsafe(no_mangle)]`
// function). The router answers the syscall by writing the frame's `rax`
// slot and returns normally; ending a task (`process_exit`) never
// returns — the router enters the next guest itself via `enter_user`.
#[cfg(target_os = "none")]
// The stub's `call` lives in the global assembly above, which rustc does
// not see — the declaration is deliberately "unused" to the compiler.
#[allow(dead_code)]
unsafe extern "sysv64" {
    fn sol_syscall_router(frame: &mut TrapFrame);
}

/// Enters (or re-enters) a guest: loads the frame into registers and
/// sysretqs to ring 3. Never returns.
///
/// # Safety
///
/// The caller must have: set TSS RSP0 and the per-CPU kernel-stack top
/// for this guest, armed `swapgs` symmetry (see [`KernelPerCpu`]), and
/// arranged that the only way out of the guest is through
/// `sol_syscall_entry`. The frame's `user_rip`/`user_rsp` must point at
/// mapped guest memory.
#[cfg(target_os = "none")]
pub unsafe fn enter_user(frame: &TrapFrame) -> ! {
    // SAFETY: The frame is kernel memory (current CR3), fully built by the
    // caller. `swapgs` completes the transition contract — GS picks up the
    // guest's base from IA32_KERNEL_GS_BASE, which the stub's entry flip
    // parked there — and `sysretq` pops RIP from RCX and RFLAGS from R11,
    // loading CS/SS from IA32_STAR's user slots with RPL 3. Operand
    // binding places every value in its register before the block runs;
    // `options(noreturn)` tells LLVM control does not come back.
    unsafe {
        core::arch::asm!(
            // RBX, RBP and RSP cannot be operand-bound (LLVM reserves
            // them), so they are loaded with explicit movs off the RDI
            // base, which arrives holding the frame address.
            "mov rbx, [rdi + 48]",
            "mov rbp, [rdi + 40]",
            "mov rsp, [rdi + 128]",
            "mov rdi, [rdi + 96]",
            "swapgs",
            "sysretq",
            in("rax") frame.rax,
            in("rcx") frame.user_rip,
            in("rdx") frame.rdx,
            in("rsi") frame.rsi,
            // RDI doubles as the frame base; its guest value is loaded by
            // the mov above (reads before writing, single instruction).
            in("rdi") frame,
            in("r8") frame.r8,
            in("r9") frame.r9,
            in("r10") frame.r10,
            // SFMASK cleared IF on the way in and ring 3 can never clear
            // it itself; the restored guest always runs interruptible.
            in("r11") frame.user_rflags | USER_IF,
            in("r12") frame.r12,
            in("r13") frame.r13,
            in("r14") frame.r14,
            in("r15") frame.r15,
            options(noreturn)
        );
    }
}

/// Enable the syscall interface: EFER.SCE + NXE, STAR, LSTAR, SFMASK, and
/// CR4 SMEP/SMAP — the mitigation bits only where CPUID admits them, since
/// a CR4 write naming an unsupported control is #GP (the qemu64 TCG model
/// carries neither).
///
/// # Safety
///
/// Ring 0 boot context; must run exactly once per CPU before the first
/// guest enters, and after the GDT (user segments) exists.
///
/// # Safety
///
/// `smep`/`smap` must come from `CpuFeatures` of the running CPU.
#[cfg(target_os = "none")]
pub unsafe fn enable_syscall_interface(smep: bool, smap: bool) {
    // SAFETY: MSR writes are ring-0-only; each is a documented boot-time
    // configuration write with no memory operands.
    unsafe {
        let efer = rdmsr(IA32_EFER) | EFER_SCE | EFER_NXE;
        wrmsr(IA32_EFER, efer);
        wrmsr(IA32_STAR, STAR_VALUE);
        let entry: unsafe extern "C" fn() = sol_syscall_entry;
        wrmsr(IA32_LSTAR, entry as usize as u64);
        wrmsr(IA32_FMASK, SFMASK_VALUE);
        let mut cr4 = read_cr4();
        if smep {
            cr4 |= CR4_SMEP;
        }
        if smap {
            cr4 |= CR4_SMAP;
        }
        write_cr4(cr4);
    }
}

// The entry stub symbol (linked from this module's global assembly).
#[cfg(target_os = "none")]
unsafe extern "C" {
    fn sol_syscall_entry();
}

/// Reads an MSR.
#[must_use]
pub fn rdmsr(msr: u32) -> u64 {
    let lo: u32;
    let hi: u32;
    // SAFETY: `rdmsr` is ring-0-only and needs no memory operands.
    unsafe {
        core::arch::asm!(
            "rdmsr",
            in("ecx") msr,
            out("eax") lo,
            out("edx") hi,
            options(nostack),
        );
    }
    (u64::from(hi) << 32) | u64::from(lo)
}

/// Writes an MSR.
///
/// # Safety
///
/// Ring 0 only; the caller owns the register's meaning.
pub unsafe fn wrmsr(msr: u32, value: u64) {
    // SAFETY: `wrmsr` is ring-0-only and needs no memory operands.
    unsafe {
        core::arch::asm!(
            "wrmsr",
            in("ecx") msr,
            in("eax") value as u32,
            in("edx") (value >> 32) as u32,
            options(nostack),
        );
    }
}

/// Reads CR4.
#[must_use]
pub fn read_cr4() -> u64 {
    let v: u64;
    // SAFETY: plain control-register read, no memory operands.
    unsafe {
        core::arch::asm!("mov {v}, cr4", v = out(reg) v, options(nomem, nostack, preserves_flags));
    }
    v
}

/// Writes CR4.
///
/// # Safety
///
/// Ring 0 only; enabling SMEP/SMAP changes kernel/user access rules for
/// everything running.
pub unsafe fn write_cr4(v: u64) {
    // SAFETY: plain control-register write, no memory operands.
    unsafe {
        core::arch::asm!("mov cr4, {v}", v = in(reg) v, options(nomem, nostack));
    }
}

/// Allows kernel access to user pages until the paired [`clac`].
///
/// # Safety
///
/// Must be immediately followed by the checked copy it licenses and a
/// [`clac`]; an open AC window lets a guest page fault run as a kernel
/// write anywhere the guest mapped.
pub unsafe fn stac() {
    // SAFETY: `stac` sets EFLAGS.AC; no memory operands.
    unsafe {
        core::arch::asm!("stac", options(nomem, nostack, preserves_flags));
    }
}

/// Closes the [`stac`] window.
///
/// # Safety
///
/// Pairs with a preceding [`stac`]; every open window is a privilege leak.
pub unsafe fn clac() {
    // SAFETY: `clac` clears EFLAGS.AC; no memory operands.
    unsafe {
        core::arch::asm!("clac", options(nomem, nostack, preserves_flags));
    }
}

/// Updates TSS RSP0 to `top` so ring-3 faults land on the current task's
/// kernel stack.
///
/// # Safety
///
/// Ring 0; no interrupt may fire while the TSS static is being rewritten
/// (interrupts are masked during the guest wave's boot context), and no
/// ring-3 code may be running (it would fault onto the half-updated
/// stack pointer).
pub unsafe fn set_tss_rsp0(top: u64) {
    use crate::gdt::TASK_STATE_SEGMENT;
    // SAFETY: single-CPU boot context with interrupts masked; the TSS
    // static is boot-mutated state addressed raw.
    let tss = TASK_STATE_SEGMENT.as_mut_ptr();
    // The first RSP slot is the AMD64 RSP0 at byte offset 4 (pinned by
    // the gdt layout test) — unaligned for a u64, hence `write_unaligned`.
    // SAFETY: byte offset within the 112-byte aligned placement wrapper.
    let slot = unsafe { (tss as *mut u8).add(4) } as *mut u64;
    // SAFETY: the write replaces RSP0 while nothing can fault onto it.
    unsafe {
        core::ptr::write_unaligned(slot, top);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn star_and_fmask_match_the_gdt_layout() {
        assert_eq!(KERNEL_CODE_SELECTOR, 0x08);
        assert_eq!(USER_CODE_SELECTOR_BASE, 0x28);
        // syscall: CS = STAR[47:32] = 0x08, SS = +8 = 0x10 (kernel data).
        assert_eq!(STAR_VALUE >> 32 & 0xffff, 0x08);
        // sysret SS = (STAR[63:48]+8)|3 = 0x33 (user data at GDT index 6)
        // on every backend. The sysret CS is backend-split: Intel's
        // 64-bit SYSRET adds 16 (0x38|3 = 0x3b, the user_code_alt slot)
        // where AMD/TCG takes the base itself (0x28|3 = 0x2b, entry 5).
        assert_eq!(STAR_VALUE >> 48 & 0xffff, 0x28);
        assert_eq!(USER_CS, 0x2b);
        assert_eq!(USER_SS, 0x33);
        // TF | IF | DF | NT | AC cleared on entry.
        assert_eq!(SFMASK_VALUE, 0x0004_4700);
    }

    #[test]
    fn trap_frame_matches_the_stub_push_order() {
        // Thirteen GPR pushes + five tail words.
        assert_eq!(size_of::<TrapFrame>(), 18 * 8);
        // The memory order is the stub's push order reversed: rdi..r15
        // pushed, then rax last (lowest).
        assert_eq!(offset_of!(TrapFrame, rax), 0);
        assert_eq!(offset_of!(TrapFrame, r15), 8);
        assert_eq!(offset_of!(TrapFrame, r14), 16);
        assert_eq!(offset_of!(TrapFrame, r13), 24);
        assert_eq!(offset_of!(TrapFrame, r12), 32);
        assert_eq!(offset_of!(TrapFrame, rbp), 40);
        assert_eq!(offset_of!(TrapFrame, rbx), 48);
        assert_eq!(offset_of!(TrapFrame, r9), 56);
        assert_eq!(offset_of!(TrapFrame, r8), 64);
        assert_eq!(offset_of!(TrapFrame, r10), 72);
        assert_eq!(offset_of!(TrapFrame, rdx), 80);
        assert_eq!(offset_of!(TrapFrame, rsi), 88);
        assert_eq!(offset_of!(TrapFrame, rdi), 96);
        assert_eq!(offset_of!(TrapFrame, user_rip), 104);
        assert_eq!(offset_of!(TrapFrame, user_cs), 112);
        assert_eq!(offset_of!(TrapFrame, user_rflags), 120);
        assert_eq!(offset_of!(TrapFrame, user_rsp), 128);
        assert_eq!(offset_of!(TrapFrame, user_ss), 136);
        // The stub's qword-slot constants (from the post-pop RSP).
        assert_eq!(offset_of!(TrapFrame, user_rip) / 8, 13);
        assert_eq!(offset_of!(TrapFrame, user_rflags) / 8, 15);
    }

    #[test]
    fn percpu_area_keeps_the_stub_slots_first() {
        assert_eq!(offset_of!(KernelPerCpu, kernel_stack_top), 0);
        assert_eq!(offset_of!(KernelPerCpu, user_rsp_scratch), 8);
        assert_eq!(size_of::<KernelPerCpu>(), 64);
        assert_eq!(align_of::<KernelPerCpu>(), 16);
    }

    #[test]
    fn user_flags_resume_interruptible_and_nothing_else() {
        // The guest starts with IF on plus the reserved bit; SFMASK clears
        // TF/IF/DF/NT/AC for the kernel's execution, and the restore path
        // forces IF back (ring 3 cannot clear it itself), so the resumed
        // state is USER_RFLAGS exactly.
        assert_eq!(USER_RFLAGS, 0x202);
        assert_eq!(USER_RFLAGS & !USER_IF, 0x2, "reserved bit only beyond IF");
        // The masked flags the kernel keeps in the frame carry no IF, and
        // the restore OR is what returns it.
        assert_eq!(USER_RFLAGS & SFMASK_VALUE, USER_IF);
    }
}
