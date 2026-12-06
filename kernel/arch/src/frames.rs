// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Boot-time frame allocation over the Limine memory map.
//!
//! The pool is deliberately small: a bump cursor per usable region plus a
//! bounded LIFO free stack. It exists so user-mode address spaces can be
//! built and torn down before the roadmap 1.4 `sol-mem` buddy allocator
//! takes over real memory policy — every allocation here is accounted by
//! its caller and the whole pool is a placeholder with a reversal date.
//! Pure bookkeeping lives on the host-tested side; the only physical
//! assumption is 4 KiB frames.

use crate::limine::{MEMMAP_USABLE, MemmapSnapshot};

/// Frame size every pool operation works in (4 KiB, the x86-64 base page).
pub const FRAME_SIZE: u64 = 0x1000;

/// Upper bound on usable regions tracked: the memmap snapshot bound
/// doubled, because an exclusion splits one region into at most two.
const MAX_REGIONS: usize = 2 * crate::limine::MAX_MEMMAP_ENTRIES;

/// Upper bound on simultaneously freed-then-unreclaimed frames. The guest
/// wave tears down eleven address spaces of at most ten frames each; a
/// full stack means a teardown bug, not a capacity question.
const MAX_FREE_STACK: usize = 512;

/// A bump region: frames are carved from the top downward, so the pool
/// hands out the highest free physical addresses of each region first and
/// the low firmware-visible pages stay untouched.
#[derive(Debug, Clone, Copy)]
struct BumpRegion {
    /// One past the next frame to hand out (physical).
    cursor_top: u64,
    /// Physical base of the region (never handed out past this).
    base: u64,
}

impl BumpRegion {
    /// Frames remaining in this region.
    const fn remaining(&self) -> u64 {
        (self.cursor_top - self.base) / FRAME_SIZE
    }
}

/// Allocation failures with distinct meanings for boot diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePoolError {
    /// Every region is exhausted and the free stack is empty.
    Exhausted,
    /// The free stack is full — a teardown bug, not a capacity question.
    FreeListFull,
    /// The value is not a frame this pool can represent.
    Misaligned,
    /// The frame is on the never-hand-out list: the caller is freeing a
    /// kernel-owned frame (a live translation's table or the kernel
    /// image's own data). Handing it back would let a guest zero it.
    KernelOwned,
    /// The frame is already on the free stack — freed twice. The LIFO
    /// would hand it to two owners, and the second owner's zero-fill
    /// destroys the first's page tables.
    DoubleFree,
}

/// Capacity of the never-hand-out list (the live hierarchy's table frames
/// plus the kernel image's expanded leaf frames — hundreds; the cap matches
/// the collectors').
pub const MAX_EXCLUDED: usize = crate::address_space::MAX_TABLE_FRAMES;

/// The boot frame pool: region cursors, a bounded free stack, and an
/// owned never-hand-out list (sorted ascending frame bases, copied in at
/// construction — the pool outlives the caller's list by design, and a
/// 4 KiB inline copy is cheaper than a lifetime argument at every call
/// site).
#[derive(Debug)]
pub struct FramePool {
    regions: [BumpRegion; MAX_REGIONS],
    region_count: usize,
    excluded: [u64; MAX_EXCLUDED],
    excluded_len: usize,
    free: [u64; MAX_FREE_STACK],
    free_len: usize,
}

impl FramePool {
    /// Whether `frame` is on the never-hand-out list (binary search; the
    /// list is small and sorted).
    fn is_excluded(&self, frame: u64) -> bool {
        self.excluded[..self.excluded_len]
            .binary_search(&frame)
            .is_ok()
    }
}

impl FramePool {
    /// Builds a pool over the usable regions of a Limine memmap snapshot,
    /// excluding nothing.
    #[must_use]
    pub fn from_snapshot(snapshot: &MemmapSnapshot) -> Self {
        Self::from_snapshot_excluding(snapshot, &[])
    }

    /// Builds a pool over the usable regions of a Limine memmap snapshot,
    /// never handing out the frames named in `excluded` (ascending 4 KiB
    /// frame bases; truncated at [`MAX_EXCLUDED`] — a truncated list is a
    /// caller bug the collector's cap already refuses).
    ///
    /// The exclusion exists because the memmap alone is a lie at boot:
    /// Limine builds the kernel's page tables out of plain *usable* RAM
    /// and never reserves them, so an allocator that trusts the map hands
    /// out the frames the running kernel is translated through.
    #[must_use]
    pub fn from_snapshot_excluding(snapshot: &MemmapSnapshot, excluded: &[u64]) -> Self {
        let mut pool = Self {
            regions: [BumpRegion {
                cursor_top: 0,
                base: 0,
            }; MAX_REGIONS],
            region_count: 0,
            excluded: [0; MAX_EXCLUDED],
            excluded_len: excluded.len().min(MAX_EXCLUDED),
            free: [0; MAX_FREE_STACK],
            free_len: 0,
        };
        pool.excluded[..pool.excluded_len].copy_from_slice(&excluded[..pool.excluded_len]);
        for entry in &snapshot.entries[..snapshot.len] {
            if entry.entry_type != MEMMAP_USABLE {
                continue;
            }
            let base = entry.base.div_ceil(FRAME_SIZE) * FRAME_SIZE;
            let end = entry.base.saturating_add(entry.length) / FRAME_SIZE * FRAME_SIZE;
            if end <= base {
                continue;
            }
            if pool.region_count >= MAX_REGIONS {
                break;
            }
            pool.regions[pool.region_count] = BumpRegion {
                cursor_top: end,
                base,
            };
            pool.region_count += 1;
        }
        pool
    }

    /// An empty pool (host tests, and the failure path that must not
    /// allocate).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            regions: [BumpRegion {
                cursor_top: 0,
                base: 0,
            }; MAX_REGIONS],
            region_count: 0,
            excluded: [0; MAX_EXCLUDED],
            excluded_len: 0,
            free: [0; MAX_FREE_STACK],
            free_len: 0,
        }
    }

    /// Allocates one 4 KiB physical frame: the free stack first (LIFO),
    /// then the highest-address bump cursor. Excluded frames are skipped
    /// and returned to nobody — the cursor walks straight past them.
    pub fn alloc(&mut self) -> Result<u64, FramePoolError> {
        if self.free_len > 0 {
            self.free_len -= 1;
            return Ok(self.free[self.free_len]);
        }
        // Pick the region whose cursor is highest: allocation walks
        // physical memory downward across regions.
        let mut best: Option<usize> = None;
        for (i, region) in self.regions[..self.region_count].iter().enumerate() {
            if region.remaining() == 0 {
                continue;
            }
            match best {
                Some(b) if self.regions[b].cursor_top >= region.cursor_top => {}
                _ => best = Some(i),
            }
        }
        let Some(i) = best else {
            return Err(FramePoolError::Exhausted);
        };
        let mut frame;
        loop {
            self.regions[i].cursor_top -= FRAME_SIZE;
            frame = self.regions[i].cursor_top;
            if !self.is_excluded(frame) {
                break;
            }
            if self.regions[i].remaining() == 0 {
                return Err(FramePoolError::Exhausted);
            }
        }
        Ok(frame)
    }

    /// Returns one frame to the pool.
    ///
    /// # Errors
    ///
    /// [`FramePoolError::Misaligned`] when `frame` is not 4 KiB aligned;
    /// [`FramePoolError::KernelOwned`] when `frame` is on the never-hand-
    /// out list — freeing it would let a later allocation zero-fill a live
    /// kernel translation (the silent post-SMP wedge class: this check is
    /// the trap that turns that bug into a loud boot failure);
    /// [`FramePoolError::DoubleFree`] when the free stack already holds
    /// `frame` (a linear scan — the stack is bounded and the boot wave
    /// frees only dozens of frames, so the scan is trivially cheap);
    /// [`FramePoolError::FreeListFull`] when the bounded free stack cannot
    /// take it (the caller treats that as a teardown bug).
    pub fn free(&mut self, frame: u64) -> Result<(), FramePoolError> {
        if !frame.is_multiple_of(FRAME_SIZE) {
            return Err(FramePoolError::Misaligned);
        }
        if self.is_excluded(frame) {
            return Err(FramePoolError::KernelOwned);
        }
        if self.free[..self.free_len].contains(&frame) {
            return Err(FramePoolError::DoubleFree);
        }
        if self.free_len >= MAX_FREE_STACK {
            return Err(FramePoolError::FreeListFull);
        }
        self.free[self.free_len] = frame;
        self.free_len += 1;
        Ok(())
    }

    /// Total frames the pool can still hand out, free stack included.
    /// Excluded frames inside a region's span are deducted — they are
    /// skipped at allocation, not held.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        let mut total = u64::from(self.free_len as u32);
        for region in &self.regions[..self.region_count] {
            let mut span = region.remaining();
            for &frame in &self.excluded[..self.excluded_len] {
                if frame >= region.base && frame < region.cursor_top {
                    span -= 1;
                }
            }
            total += span;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::limine::{MEMMAP_USABLE, MemmapEntry, MemmapSnapshot};

    fn snapshot(entries: &[(u64, u64)]) -> MemmapSnapshot {
        let mut snap = MemmapSnapshot::empty();
        for (i, (base, length)) in entries.iter().enumerate() {
            snap.entries[i] = MemmapEntry {
                base: *base,
                length: *length,
                entry_type: MEMMAP_USABLE,
            };
            snap.len += 1;
        }
        snap
    }

    #[test]
    fn pool_allocates_from_region_tops_downward() {
        // 0x1000..0x5000 = four frames; allocation must return the TOP
        // frame first and walk down.
        let mut pool = FramePool::from_snapshot(&snapshot(&[(0x1000, 0x4000)]));
        assert_eq!(pool.remaining(), 4);
        assert_eq!(pool.alloc(), Ok(0x4000));
        assert_eq!(pool.alloc(), Ok(0x3000));
        assert_eq!(pool.alloc(), Ok(0x2000));
        assert_eq!(pool.alloc(), Ok(0x1000));
        assert_eq!(pool.alloc(), Err(FramePoolError::Exhausted));
    }

    #[test]
    fn pool_aligns_region_bases_and_truncates_lengths() {
        // Base 0x1800 rounds up to 0x2000; end 0x5100 truncates down to
        // 0x5000: frames 0x2000..0x5000, allocation walks down from 0x4000.
        // A mid-frame region end must never produce a misaligned frame.
        let mut pool = FramePool::from_snapshot(&snapshot(&[(0x1800, 0x3900)]));
        assert_eq!(pool.remaining(), 3);
        assert_eq!(pool.alloc(), Ok(0x4000));
        assert_eq!(pool.alloc(), Ok(0x3000));
        assert_eq!(pool.alloc(), Ok(0x2000));
        assert_eq!(pool.alloc(), Err(FramePoolError::Exhausted));

        // A region too small for one frame is dropped whole.
        let mut empty = FramePool::from_snapshot(&snapshot(&[(0x10, 0x10)]));
        assert_eq!(empty.remaining(), 0);
        assert_eq!(
            empty.alloc(),
            Err(FramePoolError::Exhausted),
            "sub-frame regions are dropped"
        );
    }

    #[test]
    fn freed_frames_are_reused_lifo_before_the_bump_cursor() {
        let mut pool = FramePool::from_snapshot(&snapshot(&[(0x1000, 0x3000)]));
        let a = pool.alloc().expect("frame a");
        let b = pool.alloc().expect("frame b");
        pool.free(a).expect("free a");
        pool.free(b).expect("free b");
        // LIFO: b comes back first.
        assert_eq!(pool.alloc(), Ok(b));
        assert_eq!(pool.alloc(), Ok(a));
        // Then the bump cursor serves the rest.
        assert!(pool.alloc().is_ok());
    }

    #[test]
    fn free_refuses_misaligned_frames_and_reports_full_stack() {
        let mut pool = FramePool::from_snapshot(&snapshot(&[(0x1000, 0x2000)]));
        assert_eq!(pool.free(0x1234), Err(FramePoolError::Misaligned));

        // Fill the free stack to capacity: freeing one more must refuse.
        for i in 0..MAX_FREE_STACK {
            let frame = 0x100_0000 + u64::from(i as u32) * FRAME_SIZE;
            pool.free(frame).expect("freeing into an empty stack");
        }
        assert_eq!(pool.free(0x9000), Err(FramePoolError::FreeListFull));
    }

    #[test]
    fn free_refuses_kernel_owned_frames_and_double_frees() {
        // One excluded frame inside the region: the kernel-translation
        // stand-in whose stray free would poison a live guest.
        let mut pool =
            FramePool::from_snapshot_excluding(&snapshot(&[(0x1000, 0x9000)]), &[0x8000]);
        // Freeing the excluded frame refuses outright...
        assert_eq!(pool.free(0x8000), Err(FramePoolError::KernelOwned));
        // ...and allocation still walks past it (0x8000 skipped, top-down
        // from the region end 0xA000).
        let a = pool.alloc().expect("frame a");
        assert_eq!(a, 0x9000);
        // A second free of the same frame refuses: the LIFO handing one
        // frame to two owners is the double-allocation poison.
        pool.free(a).expect("first free");
        assert_eq!(pool.free(a), Err(FramePoolError::DoubleFree));
        // The refusal left the stack sane: the frame comes back exactly
        // once.
        assert_eq!(pool.alloc(), Ok(a));
    }

    #[test]
    fn allocation_prefers_the_highest_region_and_counts_everything() {
        let mut pool = FramePool::from_snapshot(&snapshot(&[
            (0x1000, 0x3000),    // low region: frames 0x1000..0x4000
            (0x10_0000, 0x3000), // high region: frames 0x10_0000..0x103000
        ]));
        assert_eq!(pool.remaining(), 6);
        // The highest cursor serves first, even across regions.
        assert_eq!(pool.alloc(), Ok(0x102_000));
        assert_eq!(pool.alloc(), Ok(0x101_000));
        assert_eq!(pool.alloc(), Ok(0x100_000));
        // Then it drops to the low region's top.
        assert_eq!(pool.alloc(), Ok(0x3000));
    }

    #[test]
    fn exclusion_frames_are_skipped_by_allocation() {
        // Region 0x1000..0x21000 (32 frames); exclude the kernel-span
        // frames 0x8000..0x18000 (16 frames) — allocation must walk
        // straight past them and never hand one out.
        let mut excluded = std::vec::Vec::new();
        let mut frame = 0x8000;
        while frame < 0x18000 {
            excluded.push(frame);
            frame += FRAME_SIZE;
        }
        excluded.sort_unstable();
        let mut pool =
            FramePool::from_snapshot_excluding(&snapshot(&[(0x1000, 0x20000)]), &excluded);
        assert_eq!(pool.remaining(), 32 - 16, "16 of 32 frames excluded");
        for _ in 0..16 {
            let got = pool.alloc().expect("a frame");
            assert!(
                !excluded.contains(&got),
                "allocated an excluded frame: {got:#x}"
            );
        }
        assert_eq!(
            pool.alloc(),
            Err(FramePoolError::Exhausted),
            "only the 16 clean frames remain"
        );
    }

    #[test]
    fn exclusion_outside_the_region_changes_nothing() {
        let mut pool = FramePool::from_snapshot_excluding(
            &snapshot(&[(0x1000, 0x3000)]),
            &[0x900_0000, 0xa00_0000],
        );
        assert_eq!(pool.remaining(), 3);
        assert_eq!(pool.alloc(), Ok(0x3000));
    }

    #[test]
    fn empty_pool_and_snapshot_edge_cases() {
        let mut pool = FramePool::empty();
        assert_eq!(pool.remaining(), 0);
        assert_eq!(pool.alloc(), Err(FramePoolError::Exhausted));

        // An all-zero snapshot entry ( Limine never sends one, but the
        // construction must not divide-by-zero or hand out frame 0 as a
        // region cursor artifact).
        let mut snap = MemmapSnapshot::empty();
        snap.entries[0] = MemmapEntry {
            base: 0,
            length: 0x2000,
            entry_type: MEMMAP_USABLE,
        };
        snap.len = 1;
        let mut pool = FramePool::from_snapshot(&snap);
        let f = pool.alloc().expect("frame");
        assert_eq!(f, 0x1000, "frame 0 is a real frame when the map says so");
        pool.free(f).expect("round trip");
    }
}
