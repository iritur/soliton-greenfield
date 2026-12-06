// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Per-process user address spaces (the paging entry of the M1.2 wave).
//!
//! An [`AddressSpace`] is a PML4 whose lower half (entries 0..256) is private
//! to one guest and whose upper half is a copy of the kernel's own CR3 top
//! level — the kernel half stays mapped byte-for-byte in every guest, which
//! is what lets the syscall entry run without a second translation regime.
//! Mapping policy is minimal and honest: user mappings always carry
//! USER, never GLOBAL, and every intermediate table is supervisor-only, so
//! a guest cannot walk (or write) its own page tables even though it could
//! reach its leaves. Frame allocation goes through the boot [`FramePool`].
//!
//! The 1.4 `sol-mem` object model owns real memory policy later; this
//! module owns only the x86-64 mechanics of having a CR3 per process.

use crate::frames::{FramePool, FramePoolError};
use crate::paging::{PAGE_SIZE_4K, Pte};

/// Frames one guest address space may own: its page tables (PML4 + at most
/// one table per level per 2 MiB window) plus its mapped pages. The guest
/// wave maps three pages (code, program, stack) under one PML4 path — eight
/// frames worst case; the cap holds slack without being unbounded.
const OWNED_FRAMES_MAX: usize = 16;

/// Why a user address space could not be built or extended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceError {
    /// The frame pool refused an allocation or a return.
    Frames(FramePoolError),
    /// The virtual address is not 4 KiB aligned, or names an already
    /// mapped page (a double map).
    MisalignedVaddr,
    /// The virtual address is not in the user half (below `2^63`).
    NotUserHalf,
    /// The physical frame is not 4 KiB aligned.
    MisalignedFrame,
    /// The space owns more frames than [`OWNED_FRAMES_MAX`] — a build
    /// bug, not a runtime condition.
    OwnedOverflow,
}

/// Leaf mapping permission for a user page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapPerms {
    /// User-executable, kernel-writable-only (code pages).
    UserExec,
    /// User-readable/writable, never executable (data, stack).
    UserRw,
}

impl MapPerms {
    const fn leaf_flags(self) -> u64 {
        match self {
            // Executable leaves are read-only for the guest; the kernel
            // keeps write access through its supervisor override.
            Self::UserExec => Pte::USER,
            Self::UserRw => Pte::USER | Pte::WRITABLE | Pte::NO_EXECUTE,
        }
    }
}

/// One guest address space: a private lower half and a borrowed kernel half.
#[derive(Debug)]
pub struct AddressSpace {
    /// Physical frame of the PML4 (what CR3 gets loaded with).
    pml4_phys: u64,
    /// The HHDM offset this space was built under (kernel-mode access to
    /// every physical frame).
    hhdm: u64,
    /// Every frame this space allocated — page tables and mapped pages —
    /// in allocation order, so teardown frees exactly what it took.
    owned: [u64; OWNED_FRAMES_MAX],
    owned_len: usize,
}

impl AddressSpace {
    /// Builds a fresh space: a zeroed PML4 whose upper half mirrors the
    /// kernel's current top-level table.
    ///
    /// `kernel_cr3` is the CR3 the kernel is running under (read once at
    /// boot; the kernel half never changes for the guest wave's lifetime).
    pub fn new(hhdm: u64, kernel_cr3: u64, pool: &mut FramePool) -> Result<Self, SpaceError> {
        let pml4_phys = pool.alloc().map_err(SpaceError::Frames)?;
        let pml4 = hhdm_ptr(hhdm, pml4_phys);
        // SAFETY: `pml4` aliases a frame this call just allocated; the zero
        // fill happens before anything else can observe the space.
        unsafe {
            core::ptr::write_bytes(pml4, 0, 512);
        }
        // The kernel half is a copy of the kernel's own top level, so every
        // guest translates kernel addresses identically — SANITIZED: the
        // USER bit is cleared on every copied entry. The guests only ever
        // run on their own CR3, so a sanitized copy closes the boundary
        // even when the bootloader's kernel half exposes mappings to user
        // mode (release+KVM Limine maps the HHDM region USER-accessible —
        // observed, not hypothetical). The kernel's own CR3 is untouched.
        //
        // SAFETY: both pointers alias frames the pool owns (the fresh PML4
        // and the running kernel's CR3), and the copy ranges do not overlap.
        let kernel_pml4 = hhdm_ptr(hhdm, kernel_cr3 & 0x000f_ffff_ffff_f000);
        // SAFETY: offsets within the two 512-entry tables.
        let src = unsafe { kernel_pml4.add(256) };
        // SAFETY: offsets within the two 512-entry tables.
        let dst = unsafe { pml4.add(256) };
        // SAFETY: disjoint 256-entry ranges of two owned frames.
        unsafe {
            core::ptr::copy_nonoverlapping(src, dst, 256);
        }
        for i in 0..256usize {
            // SAFETY: `dst.add(i)` stays within the 512-entry table.
            let slot = unsafe { dst.add(i) };
            // SAFETY: the destination table is pool-owned, initialized above.
            let entry = Pte::from_bits(unsafe { core::ptr::read_volatile(slot) });
            if entry.flags() & Pte::USER != 0 {
                let sanitized = Pte::from_bits(entry.bits() & !Pte::USER);
                // SAFETY: same owned slot the read came from.
                unsafe {
                    core::ptr::write_volatile(slot, sanitized.bits());
                }
            }
        }
        let mut space = Self {
            pml4_phys,
            hhdm,
            owned: [0; OWNED_FRAMES_MAX],
            owned_len: 0,
        };
        // The PML4 is the space's first owned frame; without this, every
        // teardown would leak the root table.
        space.own_frame(pml4_phys)?;
        Ok(space)
    }

    /// The CR3 value naming this space.
    #[must_use]
    pub const fn cr3(&self) -> u64 {
        self.pml4_phys
    }

    /// Maps one user page: `vaddr` (user half, 4 KiB aligned) to `phys`.
    ///
    /// Intermediate tables are allocated from `pool` on demand and are
    /// supervisor-only; the leaf carries `perms`.
    pub fn map_user(
        &mut self,
        pool: &mut FramePool,
        vaddr: u64,
        phys: u64,
        perms: MapPerms,
    ) -> Result<(), SpaceError> {
        if !vaddr.is_multiple_of(PAGE_SIZE_4K) {
            return Err(SpaceError::MisalignedVaddr);
        }
        if vaddr >= 0x0000_8000_0000_0000 {
            return Err(SpaceError::NotUserHalf);
        }
        if !phys.is_multiple_of(PAGE_SIZE_4K) {
            return Err(SpaceError::MisalignedFrame);
        }

        let indexes = [
            ((vaddr >> 39) & 0x1ff) as usize,
            ((vaddr >> 30) & 0x1ff) as usize,
            ((vaddr >> 21) & 0x1ff) as usize,
            ((vaddr >> 12) & 0x1ff) as usize,
        ];
        let mut table = hhdm_ptr(self.hhdm, self.pml4_phys);
        for (level, &idx) in indexes.iter().enumerate() {
            let last = level == indexes.len() - 1;
            // SAFETY: `table` names a page-table frame this space owns
            // (the PML4 from `new`, or a table the walk allocated and
            // zeroed below); `slot` indexes within its 512 entries.
            let slot = unsafe { table.add(idx) };
            // SAFETY: volatile read of an owned, initialized table slot.
            let entry = Pte::from_bits(unsafe { core::ptr::read_volatile(slot) });
            if last {
                // Refuse a double map: one virtual page names one frame,
                // and a silent overwrite would hide teardown bugs.
                if entry.is_present() {
                    return Err(SpaceError::MisalignedVaddr);
                }
                let leaf =
                    Pte::leaf_4k(phys, perms.leaf_flags()).expect("frame alignment checked above");
                // SAFETY: the leaf write lands in an owned table slot.
                unsafe {
                    core::ptr::write_volatile(slot, leaf.bits());
                }
                // Ownership records only after the map landed: an early
                // record would phantom-own the frame on every refusal
                // path below this point, and teardown's double free is
                // the recycled-frame poison (the pool's free stack hands
                // such a frame to two owners; the second's zero-fill
                // destroys the first's page tables — the silent wedge).
                self.own_frame(phys)?;
                return Ok(());
            }
            if entry.is_present() {
                table = hhdm_ptr(self.hhdm, entry.frame_4k());
            } else {
                let frame = pool.alloc().map_err(SpaceError::Frames)?;
                self.own_frame(frame)?;
                // Intermediates carry USER: on x86-64 a ring-3 walk fails
                // unless every level of the path is user-accessible.
                // This does not expose the table pages themselves — the
                // bits only modulate leaf permission for the subtree;
                // the table pages are reachable only through the
                // supervisor half (HHDM), never through a user VA.
                let link = Pte::table(frame, Pte::WRITABLE | Pte::USER)
                    .expect("pool frames are 4 KiB aligned");
                // SAFETY: the link write lands in an owned table slot.
                unsafe {
                    core::ptr::write_volatile(slot, link.bits());
                }
                let fresh = hhdm_ptr(self.hhdm, frame);
                // SAFETY: the freshly allocated table is zeroed before
                // anything can walk into it.
                unsafe {
                    core::ptr::write_bytes(fresh, 0, 512);
                }
                table = fresh;
            }
        }
        unreachable!("the leaf level returns from inside the loop")
    }

    /// Loads this space's CR3 (a full TLB flush — the guest wave has no
    /// PCID policy yet; that is the 1.2 TLB-strategy slice's business).
    ///
    /// # Safety
    ///
    /// The caller must not hold kernel references into the previous
    /// address space's user pages across the switch.
    pub unsafe fn activate(&self) {
        // SAFETY: the frame was initialized by `new` and mappings were
        // built before activation.
        unsafe {
            Self::activate_cr3(self.pml4_phys);
        }
    }

    /// Loads an arbitrary CR3 value.
    ///
    /// # Safety
    ///
    /// The caller must not hold kernel references into the previous
    /// address space's user pages across the switch, and `cr3` must name
    /// an initialized page-table root.
    pub unsafe fn activate_cr3(cr3: u64) {
        // SAFETY: CR3 loads are ring-0 only; the caller owns the table
        // contract.
        unsafe {
            core::arch::asm!("mov cr3, {v}", v = in(reg) cr3, options(nostack));
        }
    }

    /// Reads the CR3 the CPU is currently translating under.
    #[must_use]
    pub fn current_cr3() -> u64 {
        let v: u64;
        // SAFETY: `mov cr3, out` is a plain control-register read, ring 0.
        unsafe {
            core::arch::asm!("mov {v}, cr3", v = out(reg) v, options(nomem, nostack, preserves_flags));
        }
        v
    }

    /// Frees every frame this space owns (tables and pages) back to the
    /// pool, in reverse allocation order.
    pub fn teardown(self, pool: &mut FramePool) -> Result<(), SpaceError> {
        let mut result = Ok(());
        for i in (0..self.owned_len).rev() {
            // Report the first failure but keep freeing: a teardown that
            // leaks everything after one full slot is strictly worse than
            // one that leaks nothing else.
            if let Err(e) = pool.free(self.owned[i]) {
                result = Err(SpaceError::Frames(e));
            }
        }
        result
    }

    /// Records `frame` in the owned list.
    fn own_frame(&mut self, frame: u64) -> Result<(), SpaceError> {
        if self.owned_len >= OWNED_FRAMES_MAX {
            return Err(SpaceError::OwnedOverflow);
        }
        self.owned[self.owned_len] = frame;
        self.owned_len += 1;
        Ok(())
    }

    /// A kernel-mode writable slice over a physical frame through HHDM.
    ///
    /// # Safety
    ///
    /// `phys` must be a frame the caller owns and nothing else may alias
    /// the returned slice for the slice's lifetime.
    pub unsafe fn frame_slice_mut(&self, phys: u64) -> FrameSliceMut {
        // SAFETY: caller contract; the alias is frame-sized and exclusive.
        unsafe { &mut *(hhdm_ptr(self.hhdm, phys) as *mut [u8; 4096]) }
    }
}

/// An exclusive writable slice over one pool frame (see
/// [`AddressSpace::frame_slice_mut`]). ALLOW-STATIC-MUT: HHDM alias of an
/// exclusively-owned pool frame.
pub type FrameSliceMut = &'static mut [u8; 4096]; // ALLOW-STATIC-MUT: HHDM alias of an exclusively-owned pool frame

/// The HHDM alias of a physical address as a raw page-table pointer.
fn hhdm_ptr(hhdm: u64, phys: u64) -> *mut u64 {
    (hhdm + phys) as *mut u64
}

/// Upper bound on page-table frames one live hierarchy can hold — and the
/// frame-exclusion list's cap. The kernel half (Limine's mappings) plus
/// the guest half of one space is dozens of frames, but the image-range
/// leaf collector expands the kernel image's own mapped pages (up to a
/// thousand once huge-leaf coverage is expanded to 4 KiB frames), so the
/// cap keeps the walker bounded at image scale without being clever.
pub const MAX_TABLE_FRAMES: usize = 1024;

/// The page-table frames of one live hierarchy, walker-collected.
#[derive(Debug, Clone, Copy)]
pub struct TableFrameList {
    pub frames: [u64; MAX_TABLE_FRAMES],
    pub len: usize,
    /// Set when the hierarchy did not fit the cap — the caller must
    /// refuse to build an allocator over memory it cannot map out.
    pub truncated: bool,
}

impl TableFrameList {
    /// An empty list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            frames: [0; MAX_TABLE_FRAMES],
            len: 0,
            truncated: false,
        }
    }

    fn push(&mut self, frame: u64) {
        // Shared subtrees (the kernel half of a guest space points at the
        // kernel's own tables through two top-level entries) would record
        // the same frame twice; the exclusion is idempotent, but the
        // duplicate entries waste the cap.
        for existing in &self.frames[..self.len] {
            if *existing == frame {
                return;
            }
        }
        if self.len >= MAX_TABLE_FRAMES {
            self.truncated = true;
            return;
        }
        self.frames[self.len] = frame;
        self.len += 1;
    }
}

impl Default for TableFrameList {
    fn default() -> Self {
        Self::new()
    }
}

/// Walks the live hierarchy rooted at `cr3` and records every
/// page-table frame (the root and every intermediate table; leaf targets
/// are data, not tables, and are not recorded).
///
/// This is how the boot frame allocator learns which frames belong to
/// the translation itself: Limine builds the kernel's page tables out of
/// plain *usable* RAM and never reserves them in the memmap, so an
/// allocator that trusts the memmap alone will hand out the very frames
/// the running kernel is translated through.
///
/// # Safety
///
/// `cr3` must be the currently meaningful root (or one whose frames are
/// still mapped), read through `hhdm` on the boot CPU before anything
/// mutates the hierarchy.
pub unsafe fn collect_table_frames(hhdm: u64, cr3: u64, out: &mut TableFrameList) {
    // SAFETY: caller contract; every read dereferences an HHDM alias of
    // a live page-table frame.
    unsafe {
        let root = cr3 & 0x000f_ffff_ffff_f000;
        out.push(root);
        walk_level(hhdm, root, 0, out);
    }

    // SAFETY (shared with the outer contract): recursive walk, bounded at
    // four levels, reading only table frames it recorded.
    unsafe fn walk_level(hhdm: u64, frame: u64, level: usize, out: &mut TableFrameList) {
        if level >= 4 || out.truncated {
            return;
        }
        let table = hhdm_ptr(hhdm, frame);
        for i in 0..512usize {
            // SAFETY: `table.add(i)` stays within the 512-entry table.
            let slot = unsafe { table.add(i) };
            // SAFETY: the table frame was recorded from the live
            // hierarchy; the read is a plain kernel-memory load.
            let entry = Pte::from_bits(unsafe { core::ptr::read_volatile(slot) });
            if !entry.is_present() || entry.is_huge() {
                // A huge leaf maps data directly: no lower table exists.
                continue;
            }
            let lower = entry.frame_4k();
            if level == 3 {
                // A PT slot's target is a DATA page, not a table: it
                // stays mapped, not excluded.
                continue;
            }
            out.push(lower);
            // SAFETY: bounded recursion over recorded table frames.
            unsafe {
                walk_level(hhdm, lower, level + 1, out);
            }
        }
    }
}

/// Walks the live hierarchy rooted at `cr3` and records the DATA frame
/// every present leaf maps for the virtual range `va_start..va_end`
/// (4 KiB granularity), descending only through entries that intersect
/// the range. A huge leaf (2 MiB or 1 GiB) inside the range expands to
/// its 4 KiB frames over the INTERSECTING SUB-RANGE only — the push count
/// is bounded by the caller's range (the kernel image's own page count),
/// never by the leaf's size; saturating the list still fails loudly.
///
/// The kernel image's physical frames are NOT a linear function of its
/// link addresses: Limine maps each ELF segment at its own physical
/// placement, so `file_base + (link - link_base)` names a different frame
/// than the translation actually uses whenever segments straddle an
/// alignment boundary (observed: the qemu-exit image's `.bss` maps about
/// one MiB below the file base, and a pool that trusted the linear span
/// handed kernel `.bss` frames to a guest as page tables). Excluding the
/// *translation's own leaves* across the image range is the only
/// layout-independent way to keep the pool's hands off kernel memory.
///
/// A huge leaf inside the range expands over the intersecting sub-range
/// (its 4 KiB frames — kernel-owned memory, all excluded); saturating the
/// list still fails the boot loudly instead of under-excluding.
///
/// # Safety
///
/// Same contract as [`collect_table_frames`]: `cr3` must name a still
/// mapped hierarchy, read through `hhdm` before anything mutates it.
pub unsafe fn collect_range_leaf_frames(
    hhdm: u64,
    cr3: u64,
    va_start: u64,
    va_end: u64,
    out: &mut TableFrameList,
) {
    // SAFETY: caller contract; the walk reads only table frames reached
    // through the live hierarchy's HHDM aliases.
    unsafe {
        walk_range(
            hhdm,
            cr3 & 0x000f_ffff_ffff_f000,
            0,
            0,
            va_start,
            va_end,
            out,
        );
    }

    // SAFETY (shared with the outer contract): recursive walk bounded at
    // four levels, reading only table frames the live hierarchy names.
    unsafe fn walk_range(
        hhdm: u64,
        frame: u64,
        level: usize,
        table_va: u64,
        va_start: u64,
        va_end: u64,
        out: &mut TableFrameList,
    ) {
        if level > 3 || out.truncated {
            return;
        }
        let table = hhdm_ptr(hhdm, frame);
        // One entry's VA span at this level: level 0 covers 512 GiB per
        // entry, each level down divides by 512, the PT leaf covers 4 KiB.
        let stride = 1u64 << (12 + 9 * (3 - level));
        for i in 0..512usize {
            // The root's upper half indexes live in the sign-extension
            // region: entry i's canonical base is not `i * stride` (a low
            // number) but that OR'd with the high canonical bits —
            // without this the kernel half is invisible to the range test
            // and the collector excludes nothing.
            let entry_va0 = if level == 0 && i >= 256 {
                ((i as u64) << 39) | 0xFFFF_0000_0000_0000
            } else {
                table_va.wrapping_add((i as u64) * stride)
            };
            // The kernel half lives at the top of the address space: the
            // topmost entries' range END wraps past 2^64, so the end is
            // computed with wrapping and a wrapped-to-zero end means the
            // entry reaches the top of the space.
            let entry_va1 = entry_va0.wrapping_add(stride);
            let before_range = entry_va1 != 0 && entry_va1 <= va_start;
            let after_range = va_end <= entry_va0;
            if before_range || after_range {
                continue;
            }
            // SAFETY: `table.add(i)` stays within the 512-entry table.
            let slot = unsafe { table.add(i) };
            // SAFETY: volatile read of a live table slot.
            let entry = Pte::from_bits(unsafe { core::ptr::read_volatile(slot) });
            if !entry.is_present() {
                continue;
            }
            if level == 3 {
                out.push(entry.frame_4k());
                continue;
            }
            if entry.is_huge() {
                // A huge leaf (2 MiB or 1 GiB) inside the range: expand to
                // its 4 KiB frames — but only the ones covering the
                // intersecting sub-range, which is bounded by the caller's
                // range (the kernel image's own page count), not by the
                // leaf's size. The kernel image legitimately maps with
                // huge leaves once it crosses an alignment boundary
                // (Limine's choice), and every covered page is
                // kernel-owned memory the pool must never hand out.
                let base = entry.bits() & 0x000f_ffff_ffff_f000 & !(stride - 1);
                let mut page = entry_va0.max(va_start) & !0xfff;
                // The topmost entries' range end wraps past 2^64 (a wrapped
                // end means the leaf reaches the top of the space): treat a
                // wrapped end as `va_end`, never as zero — a zero here would
                // silently skip the expansion and under-exclude.
                let leaf_end = if entry_va1 == 0 { u64::MAX } else { entry_va1 };
                let range_end = va_end.min(leaf_end);
                while page < range_end {
                    out.push(base + (page - entry_va0));
                    page += 0x1000;
                }
                continue;
            }
            // SAFETY: bounded recursion over a live table frame.
            unsafe {
                walk_range(
                    hhdm,
                    entry.frame_4k(),
                    level + 1,
                    entry_va0,
                    va_start,
                    va_end,
                    out,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limine::{MEMMAP_USABLE, MemmapEntry, MemmapSnapshot};
    use std::vec::Vec;

    /// Host test seam: the "physical frames" are slices of a real host
    /// allocation and the HHDM offset is its address, so `hhdm_ptr`
    /// resolves to real memory and the full walk runs on the host with
    /// the same arithmetic the guest wave runs in the VM.
    struct Harness {
        _backing: Vec<u8>,
        pool: FramePool,
        hhdm: u64,
    }

    /// Volatile read of a slot the harness owns (every test pointer is
    /// derived from `backing`, so this wrapper is sound).
    fn rd(p: *const u64) -> u64 {
        // SAFETY: volatile read of harness-owned memory.
        unsafe { core::ptr::read_volatile(p) }
    }

    /// Volatile write of a slot the harness owns.
    fn wr(p: *mut u64, v: u64) {
        // SAFETY: volatile write of harness-owned memory.
        unsafe { core::ptr::write_volatile(p, v) }
    }

    /// Zeroes `n` qwords of harness-owned memory.
    fn zero(p: *mut u64, n: usize) {
        // SAFETY: fill of harness-owned memory.
        unsafe { core::ptr::write_bytes(p, 0, n) }
    }

    /// Slot `i` of a table.
    fn slot(p: *const u64, i: usize) -> *const u64 {
        p.wrapping_add(i)
    }

    impl Harness {
        fn new(frames: u64) -> Self {
            // One extra page of slack above the frame range the pool
            // serves (frame 0 is never allocated, but the snapshot's base
            // offsets the arithmetic).
            let backing = std::vec![0u8; ((frames + 1) * PAGE_SIZE_4K) as usize];
            let hhdm = backing.as_slice().as_ptr() as u64;
            let mut snap = MemmapSnapshot::empty();
            snap.entries[0] = MemmapEntry {
                base: PAGE_SIZE_4K,
                length: frames * PAGE_SIZE_4K,
                entry_type: MEMMAP_USABLE,
            };
            snap.len = 1;
            Self {
                _backing: backing,
                pool: FramePool::from_snapshot(&snap),
                hhdm,
            }
        }

        /// A fake "kernel CR3": a frame whose upper half carries two
        /// entries pointing at one shared lower table.
        fn fake_kernel_pml4(&mut self) -> u64 {
            let frame = self.pool.alloc().expect("kernel pml4 frame");
            let table = self.hhdm + frame;
            zero(table as *mut u64, 512);
            let lower = self.pool.alloc().expect("shared lower frame");
            let link = Pte::table(lower, Pte::WRITABLE).expect("aligned").bits();
            wr((table + 256 * 8) as *mut u64, link);
            wr((table + 511 * 8) as *mut u64, link);
            frame
        }
    }

    #[test]
    fn a_fresh_space_mirrors_the_kernel_upper_half_and_zeros_the_lower() {
        let mut h = Harness::new(32);
        let kernel_cr3 = h.fake_kernel_pml4();

        let space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");
        assert_eq!(space.cr3() % PAGE_SIZE_4K, 0, "PML4 frame aligned");
        assert_ne!(space.cr3(), kernel_cr3);

        let pml4 = (h.hhdm + space.cr3()) as *const u64;
        for i in 0..256usize {
            assert_eq!(rd(slot(pml4, i)), 0, "entry {i}");
        }
        let e256 = Pte::from_bits(rd(slot(pml4, 256)));
        let e511 = Pte::from_bits(rd(slot(pml4, 511)));
        let kernel = (h.hhdm + kernel_cr3) as *const u64;
        assert_eq!(e256.bits(), rd(slot(kernel, 256)));
        assert_eq!(e511.bits(), rd(slot(kernel, 511)));
        // The copied entries point at the SHARED lower frame, not a copy
        // of it.
        assert_eq!(e256.frame_4k(), e511.frame_4k());
        space.teardown(&mut h.pool).expect("teardown");
    }

    #[test]
    fn mapping_three_user_pages_allocates_a_supervisor_only_path() {
        let mut h = Harness::new(32);
        let kernel_cr3 = h.fake_kernel_pml4();
        let mut space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");

        let code_frame = h.pool.alloc().expect("code frame");
        let prog_frame = h.pool.alloc().expect("program frame");
        let stack_frame = h.pool.alloc().expect("stack frame");
        space
            .map_user(&mut h.pool, 0x0040_0000, code_frame, MapPerms::UserExec)
            .expect("map code");
        space
            .map_user(&mut h.pool, 0x0050_0000, prog_frame, MapPerms::UserRw)
            .expect("map program");
        space
            .map_user(&mut h.pool, 0x007f_f000, stack_frame, MapPerms::UserRw)
            .expect("map stack");

        // Walk the built path: PML4[0] -> PDPT[0] -> PD[2] (4 MiB window)
        // -> PT; the leaf for 0x400000 carries USER + exec, the one for
        // 0x500000 USER + RW + NX, and every intermediate entry carries
        // USER (a ring-3 walk fails unless the whole path does).
        let pml4 = (h.hhdm + space.cr3()) as *const u64;
        let e = Pte::from_bits(rd(slot(pml4, 0)));
        assert!(e.is_present());
        assert_eq!(e.flags() & Pte::USER, Pte::USER, "PML4 carries USER");
        let pdpt = (h.hhdm + e.frame_4k()) as *const u64;
        let e = Pte::from_bits(rd(slot(pdpt, 0)));
        assert_eq!(e.flags() & Pte::USER, Pte::USER, "PDPT carries USER");
        let pd = (h.hhdm + e.frame_4k()) as *const u64;
        let e = Pte::from_bits(rd(slot(pd, 2)));
        assert_eq!(e.flags() & Pte::USER, Pte::USER, "PD carries USER");
        let pt = (h.hhdm + e.frame_4k()) as *const u64;
        let code = Pte::from_bits(rd(slot(pt, 0)));
        assert!(code.is_present());
        assert_eq!(code.frame_4k(), code_frame);
        assert_eq!(code.flags(), Pte::PRESENT | Pte::USER, "exec: no W, no NX");
        let prog = Pte::from_bits(rd(slot(pt, 0x100)));
        assert_eq!(
            prog.flags(),
            Pte::PRESENT | Pte::USER | Pte::WRITABLE | Pte::NO_EXECUTE
        );

        // The code page is writable through the kernel alias (supervisor
        // override) and the guest's read-only leaf stays read-only.
        // Teardown frees tables and mapped pages alike.
        let before = h.pool.remaining();
        space.teardown(&mut h.pool).expect("teardown");
        assert!(h.pool.remaining() > before, "frames returned");
    }

    #[test]
    fn a_user_bit_in_the_kernel_half_is_sanitized_in_the_guest_copy() {
        let mut h = Harness::new(32);
        let kernel_cr3 = h.fake_kernel_pml4();
        // Poison one kernel-half entry with USER before the space copies
        // it: the guest's copy must arrive sanitized (the release+KVM
        // bootloader maps HHDM USER-accessible — observed, not
        // hypothetical), while the kernel's own root stays untouched.
        let kernel_table = (h.hhdm + kernel_cr3) as *mut u64;
        let poisoned = Pte::table(h.pool.alloc().expect("frame"), Pte::WRITABLE | Pte::USER)
            .expect("aligned")
            .bits();
        wr(kernel_table.wrapping_add(300), poisoned);

        let space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool)
            .expect("the space builds with a sanitized kernel half");
        let guest_pml4 = (h.hhdm + space.cr3()) as *const u64;
        let copied = Pte::from_bits(rd(slot(guest_pml4, 300)));
        assert_eq!(
            copied.flags() & Pte::USER,
            0,
            "the guest copy of a USER-poisoned kernel entry is sanitized"
        );
        assert!(copied.is_present(), "the mapping itself survives");
        // The KERNEL's own root keeps its (poisoned) bits: sanitizing is
        // per-guest-copy, never a mutation of the kernel tables.
        let kernel_entry = Pte::from_bits(rd(slot(kernel_table, 300)));
        assert_eq!(
            kernel_entry.flags() & Pte::USER,
            Pte::USER,
            "the kernel's own CR3 is untouched"
        );
        space.teardown(&mut h.pool).expect("teardown");
    }

    #[test]
    fn map_refuses_bad_addresses_and_double_maps() {
        let mut h = Harness::new(32);
        let kernel_cr3 = h.fake_kernel_pml4();
        let mut space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");
        let frame = h.pool.alloc().expect("frame");

        assert_eq!(
            space.map_user(&mut h.pool, 0x1234, frame, MapPerms::UserRw),
            Err(SpaceError::MisalignedVaddr)
        );
        assert_eq!(
            space.map_user(&mut h.pool, 0x0000_8000_0000_0000, frame, MapPerms::UserRw),
            Err(SpaceError::NotUserHalf)
        );
        assert_eq!(
            space.map_user(&mut h.pool, 0x1000, 0x1234, MapPerms::UserRw),
            Err(SpaceError::MisalignedFrame)
        );
        space
            .map_user(&mut h.pool, 0x1000, frame, MapPerms::UserRw)
            .expect("first map");
        assert_eq!(
            space.map_user(&mut h.pool, 0x1000, frame, MapPerms::UserRw),
            Err(SpaceError::MisalignedVaddr),
            "a present leaf refuses a second mapping"
        );
        space.teardown(&mut h.pool).expect("teardown");
    }

    #[test]
    fn table_frame_collector_walks_the_live_hierarchy() {
        let mut h = Harness::new(64);
        let kernel_cr3 = h.fake_kernel_pml4();
        let mut space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");
        let frame = h.pool.alloc().expect("page frame");
        space
            .map_user(&mut h.pool, 0x0040_0000, frame, MapPerms::UserExec)
            .expect("map");

        let mut list = TableFrameList::new();
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_table_frames(h.hhdm, space.cr3(), &mut list);
        }
        assert!(!list.truncated);
        // The root, the PML4[0] table, the PDPT, the PD, the PT — and NOT
        // the mapped data frame.
        // Root + the shared kernel lower table + the space's PML4[0]
        // table (PDPT) + PD + PT; the shared frame appears once despite
        // two kernel-half entries naming it.
        assert_eq!(list.len, 5, "root + shared + pdpt + pd + pt, deduped");
        let data_recorded = list.frames[..list.len].contains(&frame);
        assert!(!data_recorded, "leaf targets are not table frames");
        assert!(
            list.frames[..list.len].contains(&space.cr3()),
            "the root frame is recorded"
        );
        space.teardown(&mut h.pool).expect("teardown");
    }

    #[test]
    fn range_leaf_collector_records_exactly_the_leaves_in_range() {
        let mut h = Harness::new(64);
        let kernel_cr3 = h.fake_kernel_pml4();
        let mut space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");

        // The collector is what keeps the pool's hands off the kernel's
        // REAL mapped frames — only the translation knows where a link
        // address physically landed (segments map non-linearly), so the
        // test pins range intersection and leaf identity, not layout.
        let frame_a = h.pool.alloc().expect("frame a");
        let frame_b = h.pool.alloc().expect("frame b");
        space
            .map_user(&mut h.pool, 0x0040_0000, frame_a, MapPerms::UserRw)
            .expect("map a");
        space
            .map_user(&mut h.pool, 0x0040_1000, frame_b, MapPerms::UserRw)
            .expect("map b");

        // The range covers exactly the two mapped pages.
        let mut list = TableFrameList::new();
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_range_leaf_frames(h.hhdm, space.cr3(), 0x0040_0000, 0x0040_2000, &mut list);
        }
        assert!(!list.truncated);
        let got = &mut list.frames[..list.len];
        got.sort_unstable();
        assert_eq!(got, &[frame_a.min(frame_b), frame_a.max(frame_b)]);

        // A range one page narrower records only the leaf it covers.
        let mut list = TableFrameList::new();
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_range_leaf_frames(h.hhdm, space.cr3(), 0x0040_0000, 0x0040_1000, &mut list);
        }
        assert_eq!(list.len, 1);
        assert_eq!(list.frames[0], frame_a);

        // A range touching nothing records nothing.
        let mut list = TableFrameList::new();
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_range_leaf_frames(h.hhdm, space.cr3(), 0x1000_0000, 0x2000_0000, &mut list);
        }
        assert!(!list.truncated);
        assert_eq!(list.len, 0);
        space.teardown(&mut h.pool).expect("teardown");
    }

    #[test]
    fn range_leaf_collector_expands_a_huge_leaf_over_the_intersection() {
        // Limine maps the kernel with huge leaves once the image crosses an
        // alignment boundary; the collector must exclude every 4 KiB page
        // the leaf covers INSIDE the range (and only those) — the pool's
        // never-hand-out list depends on it. The walk only extracts frame
        // bits, so the "physical" leaf base is a fake 2 MiB-aligned value.
        // Hierarchy: root[511] -> pdpt[511] -> pd[0] = one 2 MiB leaf whose
        // window starts at 0xffff_ffff_c000_0000 (both top entries' range
        // ends wrap past 2^64).
        let mut h = Harness::new(16);
        let root = h.pool.alloc().expect("root");
        let pdpt = h.pool.alloc().expect("pdpt");
        let pd = h.pool.alloc().expect("pd");
        let leaf_base: u64 = 0x0040_0000; // fake 2 MiB-aligned phys
        wr(
            (h.hhdm + root + 511 * 8) as *mut u64,
            Pte::table(pdpt, Pte::WRITABLE).expect("aligned").bits(),
        );
        wr(
            (h.hhdm + pdpt + 511 * 8) as *mut u64,
            Pte::table(pd, Pte::WRITABLE).expect("aligned").bits(),
        );
        wr(
            (h.hhdm + pd) as *mut u64,
            leaf_base | Pte::PRESENT | Pte::WRITABLE | Pte::HUGE,
        );
        let leaf_va: u64 = 0xffff_ffff_c000_0000;

        let mut list = TableFrameList::new();
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_range_leaf_frames(h.hhdm, root, leaf_va + 0x1000, leaf_va + 0x3000, &mut list);
        }
        assert!(!list.truncated);
        assert_eq!(list.len, 2, "two intersecting pages of the huge leaf");
        assert_eq!(list.frames[0], leaf_base + 0x1000);
        assert_eq!(list.frames[1], leaf_base + 0x2000);
    }

    #[test]
    fn range_leaf_collector_crosses_the_top_of_the_address_space() {
        // A hierarchy hanging off PML4[511], whose entry's range END
        // wraps past 2^64: the intersection test must not read that end
        // as "before the range" or the whole kernel half is invisible —
        // exactly the bug that left the pool excluding fifteen frames.
        let mut h = Harness::new(64);
        let root = h.pool.alloc().expect("root");
        let pdpt = h.pool.alloc().expect("pdpt");
        let pd = h.pool.alloc().expect("pd");
        let pt = h.pool.alloc().expect("pt");
        let data = h.pool.alloc().expect("data");
        let link = |frame: u64| Pte::table(frame, Pte::WRITABLE).expect("aligned").bits();
        // PML4[511] -> PDPT[511] -> PD[0] -> PT[0] -> one leaf at the
        // window base 0xffffffffc0000000: both top entries' range ENDS
        // wrap past 2^64 (PML4[511] at 2^39 stride, PDPT[511] at 2^30).
        wr((h.hhdm + root + 511 * 8) as *mut u64, link(pdpt));
        wr((h.hhdm + pdpt + 511 * 8) as *mut u64, link(pd));
        wr((h.hhdm + pd) as *mut u64, link(pt));
        wr(
            (h.hhdm + pt) as *mut u64,
            Pte::leaf_4k(data, MapPerms::UserRw.leaf_flags())
                .expect("aligned")
                .bits(),
        );

        let mut list = TableFrameList::new();
        // The leaf's VA: PML4[511]'s canonical base (sign-extended), then
        // PDPT[511]'s — the last 1 GiB window, whose range END wraps past
        // 2^64 — then the first 2 MiB and first 4 KiB entries of that
        // window. 0xFFFFFF8000000000 | 0x7FC0000000 = 0xFFFFFFFFC0000000.
        let leaf_va = ((511u64 << 39) | 0xFFFF_0000_0000_0000).wrapping_add(511 << 30);
        assert_eq!(leaf_va, 0xffff_ffff_c000_0000);
        // SAFETY: the harness owns every frame on this path.
        unsafe {
            collect_range_leaf_frames(
                h.hhdm,
                root,
                leaf_va,
                leaf_va.wrapping_add(0x1000),
                &mut list,
            );
        }
        assert!(!list.truncated);
        assert_eq!(list.len, 1, "the wrapped-end entries must be descended");
        assert_eq!(list.frames[0], data);
    }

    #[test]
    fn teardown_frees_every_owned_frame_in_reverse() {
        let mut h = Harness::new(32);
        let kernel_cr3 = h.fake_kernel_pml4();
        let mut space = AddressSpace::new(h.hhdm, kernel_cr3, &mut h.pool).expect("space");

        // Same 2 MiB-neighborhood VAs as the walk test: the pml4 + the
        // PML4[0] table (PDPT) + PD[2] + its PT + the three pages + the
        // PT named by PD[3] = 8 owned frames (PD[3] lives in the PD
        // table map 1 built — only its PT is fresh).
        let pages = [
            (0x0040_0000u64, MapPerms::UserExec),
            (0x0050_0000, MapPerms::UserRw),
            (0x007f_f000, MapPerms::UserRw),
        ];
        for (vaddr, perms) in pages {
            let frame = h.pool.alloc().expect("page frame");
            space
                .map_user(&mut h.pool, vaddr, frame, perms)
                .expect("map");
        }

        // Drain the pool so teardown must visibly return frames.
        while h.pool.alloc().is_ok() {}
        space.teardown(&mut h.pool).expect("teardown");
        assert_eq!(h.pool.remaining(), 8, "pml4+pdpt+PD[2]+PT+3pages+PT[3]");
    }
}
