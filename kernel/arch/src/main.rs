// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Soliton x86-64 higher-half kernel binary entry point (`soliton-kernel`).
//!
//! Booted by Limine 12.11.1 (base revision 3, ADR-017) with a linear UEFI GOP
//! framebuffer and COM1 16550 serial console.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

#[cfg(not(target_os = "none"))]
fn main() {}

/// The QEMU exit path for the guest wave (the guest module runs outside
/// `kernel_entry`, which owns the port).
///
/// # Safety
///
/// Ring 0; re-initializes COM1-free exit I/O exactly like the boot path.
#[cfg(target_os = "none")]
pub(crate) fn guest_exit(code: u8) -> ! {
    kernel_entry::exit_or_halt(code)
}

// Un-gated: the wire shapes and the script table host-test on the Linux
// host; every guest-only item inside is cfg-gated.
mod guest;

#[cfg(target_os = "none")]
mod kernel_entry {
    use core::fmt::Write as _;
    use core::sync::atomic::{Ordering, fence};
    use sol_abi::reference;
    #[cfg(feature = "qemu-exit")]
    use sol_arch::QEMU_DEBUG_EXIT_PORT;
    use sol_arch::apic;
    use sol_arch::cpuid::{NativeCpuId, detect_features};
    use sol_arch::fb::{FramebufferConsole, FramebufferInfo, MmioBuffer};
    use sol_arch::gdt;
    use sol_arch::idt;
    use sol_arch::limine::{
        LIMINE_BASE_REVISION, LIMINE_FRAMEBUFFER_REQUEST, LIMINE_HHDM_REQUEST, markers_intact,
    };
    use sol_arch::percpu;
    use sol_arch::percpu::GsBaseOps as _;
    #[cfg(feature = "qemu-exit")]
    use sol_arch::serial::PortIo as _;
    use sol_arch::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};
    use sol_arch::smp;
    use sol_arch::syscall_entry;
    use sol_arch::syscall_entry::PER_CPU;
    use sol_arch::tsc;
    use sol_arch::tsc::{NativeTscSource, TscSource};
    use sol_arch::{QEMU_DEBUG_EXIT_FAILURE, write_boot_banner};

    /// Higher-half kernel entry point invoked directly by Limine 12.11.1
    /// (`ENTRY(_start)` in `kernel/arch/linker-x86_64.ld`, explicit `"sysv64"` ABI,
    /// ADR-006).
    #[unsafe(no_mangle)]
    pub extern "sysv64" fn _start() -> ! {
        // SAFETY: `_start` runs in ring 0 on the bootstrap processor with
        // exclusive ownership of COM1 (`0x3f8..=0x3fd`) during early single-CPU
        // boot; COM1 registers are safe byte-wide serial UART I/O ports.
        let Some(port_io) = (unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }) else {
            exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
        };
        let Some(mut serial) = Uart16550::new(COM1_PORT, port_io) else {
            exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
        };
        serial.init();

        if !markers_intact() || !LIMINE_BASE_REVISION.is_supported() {
            let _ = writeln!(
                serial,
                "Soliton boot error: Limine base revision 3 unsupported"
            );
            exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
        }

        // SAFETY: Limine populates `LIMINE_FRAMEBUFFER_REQUEST.response` before
        // jumping to `_start`, and the response structure stays alive and
        // immutable for the lifetime of the kernel.
        let fb_resp = unsafe { LIMINE_FRAMEBUFFER_REQUEST.response() };
        let fb_opt = fb_resp.and_then(|resp| {
            // SAFETY: Limine guarantees `framebuffers[0]` points to a valid,
            // aligned `Framebuffer` descriptor when `framebuffer_count > 0`.
            unsafe { resp.first_framebuffer() }
        });

        let gop_dims = fb_opt.map(|fb| (fb.width, fb.height, fb.bpp));

        // Render Soliton banner, profile/feature summary, GOP dimensions, and
        // `M0 ok` to the UEFI GOP framebuffer via volatile MMIO stores before
        // logging to COM1 so any harness watching serial for `M0 ok` sees a
        // completed framebuffer.
        if let Some(fb) = fb_opt
            && let Some(info) = FramebufferInfo::from_limine(fb)
            && let Some((addr, byte_len)) = fb.validated_buffer_bounds()
            && let Some(mmio) = {
                // SAFETY: `validated_buffer_bounds` enforces non-null `addr`,
                // `0 < byte_len <= isize::MAX`, and non-wrapping `addr + byte_len`;
                // Limine maps the GOP framebuffer linearly for `height * pitch`
                // writable MMIO bytes, and single-CPU early boot holds exclusive
                // writer access for the scope of `console`.
                unsafe { MmioBuffer::new(addr, byte_len) }
            }
        {
            let scale = if info.width >= 800 && info.height >= 600 {
                2
            } else {
                1
            };
            let mut console = FramebufferConsole::with_storage(mmio, info)
                .with_scale(scale)
                .with_margins(16, 16);
            console.clear();
            let _ = write_boot_banner(&mut console, gop_dims);
        }

        // Order all GOP MMIO writes (and flush write-combining buffers) strictly
        // ahead of COM1 `M0 ok` and QEMU `isa-debug-exit` port I/O.
        fence(Ordering::SeqCst);

        // Mirror the exact boot banner and `M0 ok` marker to COM1 serial.
        let _ = write_boot_banner(&mut serial, gop_dims);

        // M1.2 architecture bring-up: GDT/TSS+IST, IDT, LAPIC, per-CPU and
        // TSC probes. `M0 ok` printed above stays the first marker; `M1 arch
        // ok` follows only when every step validated.
        match bring_up_m1_arch(&mut serial) {
            Ok(lapic_id) => {
                let _ = writeln!(serial, "arch: lapic id {lapic_id}");
                let _ = writeln!(serial, "M1 arch ok");

                // M1.1 ABI smoke: the syscall reference table generated from
                // the one `sol_syscall!` declaration must be dense,
                // ownership-consistent, and requirement-complete before the
                // kernel is trusted to dispatch. `M0 ok` and `M1 arch ok`
                // above stay unconditional; `M1 abi ok` follows only when
                // every invariant held, and the T3 boot harness asserts it.
                match reference::reference_table_self_check() {
                    Ok(()) => {
                        let _ = writeln!(serial, "M1 abi ok");
                    }
                    Err(reason) => {
                        let _ = writeln!(serial, "M1 abi FAIL: {reason}");
                        exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
                    }
                }

                // M1.3 dispatcher-ledger smoke: the declared-but-
                // unimplemented surface is instrumented, in range, and
                // ordered — the negative suite's partition, checked where
                // nothing can be instantiated. `M0 ok`, `M1 arch ok` and
                // `M1 abi ok` above stay unconditional; `M1 core ok`
                // follows only when every invariant held, and the T3 boot
                // harness asserts it.
                match sol_core::ledger_self_check() {
                    Ok(()) => {
                        let _ = writeln!(serial, "M1 core ok");
                    }
                    Err(reason) => {
                        let _ = writeln!(serial, "M1 core FAIL: {reason}");
                        exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
                    }
                }

                // M1.3 exit: the eleven negative boots (ADR-028) run as
                // ring-3 processes through the real syscall entry. This
                // never returns — the wave ends at the QEMU exit port
                // with `M1 boots ok` or the failure reason on serial.
                //
                // SAFETY: boot context, single CPU, interrupts masked;
                // called exactly once.
                unsafe {
                    crate::guest::launch();
                }
            }
            Err(reason) => {
                let _ = writeln!(serial, "Soliton M1 arch failure: {reason}");
                exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
            }
        }
        // Both arms diverge: `launch` ends at the QEMU exit port, and
        // the arch failure path exits before it. There is no way here.
    }

    /// Performs the M1.2 architecture bring-up, returning the LAPIC id.
    ///
    /// Every step validates before the next one runs; the first failure is
    /// reported as the `Err` reason and boots the failure exit path.
    fn bring_up_m1_arch(serial: &mut Uart16550<X86PortRange>) -> Result<u32, &'static str> {
        // 1. CPU feature detection: LAPIC presence is the hard requirement.
        let mut cpu = NativeCpuId;
        let features = detect_features(&mut cpu);
        if !features.has_apic() {
            return Err("no on-chip local APIC");
        }
        if !features.is_long_mode() {
            return Err("long mode unsupported");
        }
        let _ = writeln!(serial, "arch: cpuid ok (apic, long mode)");

        // 2. IDT FIRST: any fault during the GDT/TSS swap below must land in
        // our own exception entry points (visible vector + exit 35 on serial)
        // instead of triple-faulting into a silent VM reset. `lidt` needs no
        // segment reload; the gates' kernel selectors resolve at interrupt
        // time, not at load time.
        // SAFETY: ring 0; the table static stays mapped (kernel image).
        unsafe {
            idt::load_idt();
        }
        let _ = writeln!(serial, "arch: idt ok");

        // 3. GDT/TSS: our own code/data selectors and the IST1 #DF stack.
        // SAFETY: ring 0 bootstrap context, IF clear, single CPU — the
        // documented preconditions of `load_kernel_gdt`.
        unsafe {
            gdt::arm_bsp_tables();
        }
        let _ = writeln!(serial, "arch: tables armed");
        // SAFETY: tables armed above; ring 0.
        unsafe {
            gdt::lgdt_kernel();
        }
        let _ = writeln!(serial, "arch: lgdt ok");
        // SAFETY: GDTR points at our table; ring 0, IF clear.
        unsafe {
            gdt::reload_cs_and_load_data_selectors();
        }
        let _ = writeln!(serial, "arch: cs+data ok");
        // SAFETY: TSS descriptor live in the loaded GDT.
        unsafe {
            gdt::load_task_register();
        }
        let _ = writeln!(serial, "arch: gdt+cs+tr ok");

        // 4. LAPIC: map 0xfee00000 through Limine's HHDM and enable.
        let Some(hhdm) = LIMINE_HHDM_REQUEST.offset() else {
            return Err("Limine HHDM response missing");
        };
        let lapic_id = apic::bring_up(hhdm)?;
        let _ = writeln!(serial, "arch: lapic ok (hhdm {hhdm:#x})");

        // 4b. SMP: start every parked AP (Limine's MP feature), wait for
        // each to report, and run the timer + directed-IPI evidence. The
        // APs print nothing — this line is the whole wave's evidence, in
        // bank-slot order, deterministic for the boot gates.
        //
        // SAFETY: boot context (single BSP, IF clear), LAPIC mapped above,
        // IDT armed; runs exactly once.
        let report = unsafe { smp::bsp_bring_up(hhdm)? };
        let _ = writeln!(
            serial,
            "arch: smp ok ({} cpus, {} aps up, bsp lapic {}, min ticks {}, min ipis {})",
            report.cpu_count,
            report.aps_started,
            report.bsp_lapic_id,
            report.min_ticks,
            report.min_ipis
        );

        // 5. Per-CPU: register the BSP area and verify the GS-base round trip.
        let mut gs = percpu::NativeGsBase;
        let mut registry = percpu::PerCpuRegistry::new();
        // The syscall-entry per-CPU area (its first two fields are read
        // GS-relative by the entry stub). It lives for the kernel's
        // lifetime and no second CPU exists yet.
        let area = unsafe { registry.register(0, core::ptr::NonNull::from(&PER_CPU), &mut gs) }
            .map_err(|_| "BSP per-CPU registration failed")?;
        if gs.read_gs_base() != area.base() {
            return Err("GS-base MSR round trip mismatch");
        }
        // Arm the swapgs pair. The register contract: while the kernel
        // runs, IA32_GS_BASE holds the kernel per-CPU base (installed by
        // register above) and IA32_KERNEL_GS_BASE parks the *user's*
        // base — 0 until a guest exists. `swapgs` exchanges the two, so
        // a first entry swaps the user base out and the kernel base in;
        // writing the kernel base into both (the natural mistake) makes
        // every exchange a no-op and hands the guest the kernel base.
        //
        // SAFETY: ring 0 boot, before the syscall interface is enabled.
        unsafe {
            percpu::write_kernel_gs_base(0);
        }
        let _ = writeln!(serial, "arch: percpu gs ok (swapgs armed)");

        // 6. TSC: prove the counter runs (a frozen TSC would break every
        // TSC-deadline plan); derive the frequency when CPUID enumerates it.
        let mut tsc = NativeTscSource;
        let t0 = tsc.now();
        let t1 = tsc.now();
        if t1 < t0 {
            return Err("TSC not monotonic");
        }
        let _ = tsc::tsc_freq_from_features(&features);

        // 7. Syscall interface: SCE + STAR/LSTAR/FMASK; SMEP/SMAP only
        // where this CPU admits them. NXE rides the same EFER write —
        // user mappings carry NX leaves, which are reserved-bit faults
        // without it.
        //
        // SAFETY: ring 0, GDT with user segments already loaded, GS bases
        // armed in step 5; runs exactly once, before any guest enters.
        unsafe {
            syscall_entry::enable_syscall_interface(features.has_smep(), features.has_smap());
        }
        let _ = writeln!(serial, "arch: syscall interface ok");

        Ok(lapic_id)
    }

    pub(super) fn exit_or_halt(code: u8) -> ! {
        #[cfg(feature = "qemu-exit")]
        {
            // SAFETY: Ring-0 early boot with exclusive ownership of QEMU's
            // single `isa-debug-exit` port `0xf4` (disjoint from COM1 `0x3f8..=0x3fd`).
            if let Some(mut io) = unsafe { X86PortRange::new(QEMU_DEBUG_EXIT_PORT, 1) } {
                io.outb(QEMU_DEBUG_EXIT_PORT, code);
            }
        }
        let _ = code;
        halt_forever()
    }

    fn halt_forever() -> ! {
        // SAFETY: Clearing interrupts in ring 0 ensures subsequent `hlt` sleeps
        // permanently on real hardware or VMware instead of resuming on an IRQ.
        unsafe {
            core::arch::asm!("cli", options(nomem, nostack));
        }
        loop {
            // SAFETY: Ring-0 idle halt instruction; interrupts are disabled.
            unsafe {
                core::arch::asm!("hlt", options(nomem, nostack));
            }
        }
    }
}

#[cfg(all(not(test), target_os = "none"))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    use core::fmt::Write as _;
    use sol_arch::QEMU_DEBUG_EXIT_FAILURE;
    use sol_arch::serial::{COM1_PORT, UART_PORT_LEN, Uart16550, X86PortRange};

    // SAFETY: Ring-0 fatal panic handler on the single bootstrap processor;
    // execution never resumes `_start`, so claiming COM1 (`0x3f8..=0x3fd`) for
    // best-effort diagnostics cannot alias a live caller.
    if let Some(io) = unsafe { X86PortRange::new(COM1_PORT, UART_PORT_LEN) }
        && let Some(mut serial) = Uart16550::new(COM1_PORT, io)
    {
        let _ = writeln!(serial, "Soliton kernel panic: {info}");
    }
    kernel_entry::exit_or_halt(QEMU_DEBUG_EXIT_FAILURE);
}
