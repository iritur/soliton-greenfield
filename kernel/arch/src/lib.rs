// SPDX-License-Identifier: Apache-2.0 OR MIT
//! x86-64 architecture layer.
//!
//! Owns: boot entry, Limine boot protocol structures, early COM1 serial and
//! GOP framebuffer boot logging, paging and the TLB strategy, interrupt entry,
//! APIC and MSI-X, SMP bring-up, per-CPU storage, timers (TSC-deadline, HPET),
//! and the IOMMU drivers (Intel VT-d, AMD-Vi).
//!
//! Must not: know about any kernel object, or make a policy decision.
//! Every hand-written entry point names `"sysv64"` or `"C"` explicitly (ADR-006).

#![no_std]

// The kernel core is a dependency for the boot-time ledger smoke (M1.3);
// the empty import keeps the manifest edge live on host builds, where the
// smoke's call site compiles away with the kernel entry module.
use sol_core as _;

#[cfg(test)]
extern crate std;

pub mod address_space;
pub mod apic;
pub mod cpuid;
pub mod fb;
pub mod font;
pub mod frames;
pub mod gdt;
pub mod idt;
pub mod limine;
pub mod paging;
pub mod percpu;
pub mod serial;
pub mod smp;
pub mod syscall_entry;
pub mod tsc;

use core::fmt;

/// Exact boot completion marker written to both COM1 serial and GOP framebuffer.
pub const COMPLETION_MARKER: &str = "M0 ok";

/// QEMU `isa-debug-exit` I/O port configured in `tools/scripts/vm.py`.
pub const QEMU_DEBUG_EXIT_PORT: u16 = 0xf4;

/// Guest value written to [`QEMU_DEBUG_EXIT_PORT`] on clean M0 boot.
/// QEMU computes exit code `(0x10 << 1) | 1 == 33`, matching `tools/scripts/vm.py`.
pub const QEMU_DEBUG_EXIT_SUCCESS: u8 = 0x10;

/// Guest value written to [`QEMU_DEBUG_EXIT_PORT`] on early boot failure or panic
/// (QEMU exit code `(0x11 << 1) | 1 == 35`).
pub const QEMU_DEBUG_EXIT_FAILURE: u8 = 0x11;

/// Compile-time list of enabled `sol-arch` Cargo features.
pub const ENABLED_FEATURES: &[&str] = &[
    #[cfg(feature = "amd_vi")]
    "amd_vi",
    #[cfg(feature = "debug-tracing")]
    "debug-tracing",
    #[cfg(feature = "fault-injection")]
    "fault-injection",
    #[cfg(feature = "frames-buddy-percpu")]
    "frames-buddy-percpu",
    #[cfg(feature = "intel_vtd")]
    "intel_vtd",
    #[cfg(feature = "iommu-optional")]
    "iommu-optional",
    #[cfg(feature = "iommu-required")]
    "iommu-required",
    #[cfg(feature = "kernel-bin")]
    "kernel-bin",
    #[cfg(feature = "pager")]
    "pager",
    #[cfg(feature = "qemu-exit")]
    "qemu-exit",
    #[cfg(feature = "rings")]
    "rings",
    #[cfg(feature = "sched-eevdf")]
    "sched-eevdf",
];

/// Classifies a set of Cargo feature names into the matching Soliton kernel
/// profile name (`debug`, `desktop`, `minimal`, or `default`).
pub fn classify_profile(features: &[&str]) -> &'static str {
    let has = |needle: &str| features.contains(&needle);
    if has("debug-tracing") || has("fault-injection") {
        "debug"
    } else if has("pager") || has("iommu-required") {
        "desktop"
    } else if has("sched-eevdf") || has("frames-buddy-percpu") || has("rings") {
        "minimal"
    } else {
        "default"
    }
}

/// Returns the active Soliton kernel profile name derived from compiled features.
pub fn active_profile_name() -> &'static str {
    classify_profile(ENABLED_FEATURES)
}

/// Formats the Soliton boot banner, explicit profile/feature summary, GOP
/// framebuffer dimensions, and exact `M0 ok` marker into `out`.
pub fn write_boot_banner_with<W: fmt::Write>(
    out: &mut W,
    profile: &str,
    features: &[&str],
    gop_dims: Option<(u64, u64, u16)>,
) -> fmt::Result {
    writeln!(out, "Soliton x86-64 kernel (M0.4)")?;
    write!(out, "profile: {profile} | features: ")?;
    if features.is_empty() {
        writeln!(out, "none")?;
    } else {
        for (idx, feat) in features.iter().enumerate() {
            if idx > 0 {
                write!(out, ", ")?;
            }
            write!(out, "{feat}")?;
        }
        writeln!(out)?;
    }
    match gop_dims {
        Some((w, h, bpp)) => writeln!(out, "gop: {w}x{h} @ {bpp}bpp")?,
        None => writeln!(out, "gop: unavailable")?,
    }
    writeln!(out, "{COMPLETION_MARKER}")
}

/// Formats the Soliton boot banner using the crate's compiled profile and
/// enabled feature set.
pub fn write_boot_banner<W: fmt::Write>(
    out: &mut W,
    gop_dims: Option<(u64, u64, u16)>,
) -> fmt::Result {
    write_boot_banner_with(out, active_profile_name(), ENABLED_FEATURES, gop_dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::string::String;

    #[test]
    fn boot_banner_emits_soliton_profile_features_gop_and_m0_ok() {
        let mut out = String::new();
        let feats = [
            "frames-buddy-percpu",
            "iommu-optional",
            "rings",
            "sched-eevdf",
        ];
        write_boot_banner_with(
            &mut out,
            classify_profile(&feats),
            &feats,
            Some((1024, 768, 32)),
        )
        .unwrap();

        assert!(out.contains("Soliton x86-64 kernel (M0.4)\n"));
        assert!(out.contains(
            "profile: minimal | features: frames-buddy-percpu, iommu-optional, rings, sched-eevdf\n"
        ));
        assert!(out.contains("gop: 1024x768 @ 32bpp\n"));
        assert!(out.ends_with("M0 ok\n"));
    }

    #[test]
    fn boot_banner_handles_missing_gop_and_empty_features() {
        let mut out = String::new();
        write_boot_banner_with(&mut out, classify_profile(&[]), &[], None).unwrap();

        assert!(out.contains("profile: default | features: none\n"));
        assert!(out.contains("gop: unavailable\n"));
        assert!(out.ends_with("M0 ok\n"));
    }

    #[test]
    fn profile_classifier_distinguishes_minimal_desktop_debug_and_default() {
        assert_eq!(
            classify_profile(&[
                "sched-eevdf",
                "frames-buddy-percpu",
                "iommu-optional",
                "rings"
            ]),
            "minimal"
        );
        assert_eq!(
            classify_profile(&[
                "sched-eevdf",
                "frames-buddy-percpu",
                "iommu-required",
                "pager",
                "rings",
                "intel_vtd",
                "amd_vi",
            ]),
            "desktop"
        );
        assert_eq!(
            classify_profile(&[
                "sched-eevdf",
                "frames-buddy-percpu",
                "iommu-required",
                "pager",
                "rings",
                "intel_vtd",
                "amd_vi",
                "debug-tracing",
                "fault-injection",
            ]),
            "debug"
        );
        assert_eq!(classify_profile(&[]), "default");
    }

    #[test]
    fn qemu_debug_exit_code_matches_vm_py_contract() {
        let success_exit = ((u32::from(QEMU_DEBUG_EXIT_SUCCESS)) << 1) | 1;
        let failure_exit = ((u32::from(QEMU_DEBUG_EXIT_FAILURE)) << 1) | 1;
        assert_eq!(QEMU_DEBUG_EXIT_PORT, 0xf4);
        assert_eq!(success_exit, 33);
        assert_ne!(failure_exit, 0);
        assert_ne!(failure_exit, 33);
    }

    #[test]
    fn write_boot_banner_uses_active_compiled_features() {
        let mut out = String::new();
        write_boot_banner(&mut out, Some((640, 480, 32))).unwrap();
        assert!(out.contains("Soliton"));
        assert!(out.contains(active_profile_name()));
        assert!(out.contains("gop: 640x480 @ 32bpp"));
        assert!(out.contains(COMPLETION_MARKER));
    }
}
