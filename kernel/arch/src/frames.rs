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
    /// The buddy-backed window refused the free (the arena's leaf bitmap
    /// or cache validation rejected the frame — never allocated, already
    /// freed, or a foreign frame routed into the window).
    ArenaRefused,
}

/// Capacity of the never-hand-out list (the live hierarchy's table frames
/// plus the kernel image's expanded leaf frames — hundreds; the cap matches
/// the collectors').
pub const MAX_EXCLUDED: usize = crate::address_space::MAX_TABLE_FRAMES;

/// The embedded arena's per-CPU cache capacity (one LIFO stack; the sizing
/// is a policy stub — measured against Linux's pagesets in an efficiency
/// wave, per sol-mem's cache module).
const ARENA_CACHE: usize = 64;

/// CPUs the embedded arena serves. The wave runs on the BSP only; AP frame
/// allocation arrives with APs hosting guests (per-CPU caches are already
/// the arena's shape — this constant grows to the bank count then).
const ARENA_CPUS: usize = 1;

/// A window under this many frames is not worth a buddy's 24 KiB of
/// bitmaps: the pool stays the sole allocator and nothing is lost.
const ARENA_MIN_FRAMES: u64 = 64;

/// The frame pool's allocator tiers: the bump cursor/free stack that has
/// carried every wave so far, plus — seeded at launch when the memmap
/// allows — a buddy-backed window (sol-mem's `MemArena`: per-CPU cache over
/// a `NodeBuddy` span) carved from the top region's top. This is the
/// roadmap's slice B: the buddy takes over the frame path the pool was a
/// placeholder for, with the pool kept as the fallback so correctness
/// never depends on the seed succeeding.
pub struct FramePool {
    regions: [BumpRegion; MAX_REGIONS],
    region_count: usize,
    excluded: [u64; MAX_EXCLUDED],
    excluded_len: usize,
    free: [u64; MAX_FREE_STACK],
    free_len: usize,
    /// The buddy-backed window (frame numbers, `[base, base + frames)`).
    /// Set together with `arena_seeded` at seed time; unset means pool-only.
    window: sol_mem::FrameRange,
    arena: sol_mem::MemArena<1, ARENA_CPUS, ARENA_CACHE>,
    arena_seeded: bool,
}

impl core::fmt::Debug for FramePool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The arena has no Debug of its own; its cache stats carry the
        // interesting numbers anyway.
        f.debug_struct("FramePool")
            .field("region_count", &self.region_count)
            .field("excluded_len", &self.excluded_len)
            .field("free_len", &self.free_len)
            .field("window", &self.window)
            .field("arena", &self.arena_seeded)
            .finish()
    }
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
        let mut pool = Self::empty();
        pool.init_from_snapshot_excluding(snapshot, excluded);
        pool
    }

    /// Populates `self` in place over the usable regions of `snapshot`,
    /// avoiding a ~40 KiB `FramePool` stack temporary on bounded boot stacks.
    pub fn init_from_snapshot_excluding(&mut self, snapshot: &MemmapSnapshot, excluded: &[u64]) {
        self.region_count = 0;
        self.free_len = 0;
        self.window = sol_mem::FrameRange { base: 0, frames: 0 };
        self.arena_seeded = false;
        self.excluded_len = excluded.len().min(MAX_EXCLUDED);
        self.excluded[..self.excluded_len].copy_from_slice(&excluded[..self.excluded_len]);
        for entry in &snapshot.entries[..snapshot.len] {
            if entry.entry_type != MEMMAP_USABLE {
                continue;
            }
            let base = entry.base.div_ceil(FRAME_SIZE) * FRAME_SIZE;
            let end = entry.base.saturating_add(entry.length) / FRAME_SIZE * FRAME_SIZE;
            if end <= base {
                continue;
            }
            if self.region_count >= MAX_REGIONS {
                break;
            }
            self.regions[self.region_count] = BumpRegion {
                cursor_top: end,
                base,
            };
            self.region_count += 1;
        }
    }

    /// An empty pool (host tests, and the failure path that must not
    /// allocate). All-zero representation so static storage lands in `.bss`.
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
            window: sol_mem::FrameRange { base: 0, frames: 0 },
            arena: sol_mem::MemArena::empty(),
            arena_seeded: false,
        }
    }

    /// Carves the buddy-backed window from the highest region's top and
    /// seeds the embedded arena. Called once at launch, after the excluded
    /// list is final and before the wave allocates anything.
    ///
    /// The window stops above every excluded frame of the region — the
    /// buddy must never receive a kernel-owned frame, and the bump cursor
    /// retreats to the window's base so the pool can never hand the
    /// window's frames out twice. A region with no room above its excluded
    /// frames, or a window under [`ARENA_MIN_FRAMES`], skips the seed: the
    /// pool remains the sole allocator and correctness never depends on
    /// the seed succeeding.
    ///
    /// Returns the seeded frame count (0 = pool-only).
    #[must_use]
    pub fn seed_arena(&mut self) -> u64 {
        // The highest cursor: the same region the bump would drain first.
        let mut best: Option<usize> = None;
        for (i, region) in self.regions[..self.region_count].iter().enumerate() {
            match best {
                Some(b) if self.regions[b].cursor_top >= region.cursor_top => {}
                _ => best = Some(i),
            }
        }
        let Some(i) = best else {
            return 0;
        };
        let region = self.regions[i];
        let top_frame = region.cursor_top / FRAME_SIZE;
        let base_frame = region.base / FRAME_SIZE;
        if top_frame <= base_frame {
            return 0;
        }
        // Excluded frames inside the region bound the window from below:
        // the window is the run strictly above the highest of them. (The
        // excluded list holds PHYSICAL addresses; frames here are numbers.)
        let mut floor = base_frame;
        for &f in &self.excluded[..self.excluded_len] {
            let f = f / FRAME_SIZE;
            if f >= base_frame && f < top_frame {
                floor = floor.max(f + 1);
            }
        }
        if top_frame <= floor {
            return 0;
        }
        let want = (top_frame - floor)
            .min(1u64 << sol_mem::BUDDY_ORDER_CAP)
            .min(top_frame - base_frame);
        if want < ARENA_MIN_FRAMES {
            return 0;
        }
        let window_base = top_frame - want;
        let mut map = sol_mem::RegionMap::<1>::new();
        let added = map.add(sol_mem::RegionEntry {
            base: window_base * FRAME_SIZE,
            len: want * FRAME_SIZE,
            kind: sol_mem::RegionKind::Available,
            node: sol_mem::NodeId(0),
        });
        debug_assert!(added.is_ok(), "one entry always fits a one-slot map");
        if self.arena.init_from_plan(&map.plan()).is_err() {
            return 0;
        }
        if self.arena.bind_cpu(0, sol_mem::NodeId(0)).is_err() {
            return 0;
        }
        // Retreat the cursor below the window: the bump path can never
        // reach a frame the arena owns.
        self.regions[i].cursor_top = window_base * FRAME_SIZE;
        self.window = sol_mem::FrameRange {
            base: window_base,
            frames: want,
        };
        self.arena_seeded = true;
        want
    }

    /// Allocates one 4 KiB physical frame: the free stack first (LIFO),
    /// then the buddy-backed window when seeded, then the highest-address
    /// bump cursor. Excluded frames are skipped and returned to nobody —
    /// the cursor walks straight past them, and the window is carved above
    /// every excluded frame at seed time.
    pub fn alloc(&mut self) -> Result<u64, FramePoolError> {
        if self.free_len > 0 {
            self.free_len -= 1;
            return Ok(self.free[self.free_len]);
        }
        if self.arena_seeded {
            // A drained window falls through to the bump path below it:
            // the tiers are ordered by speed, not by exclusivity.
            if let Ok(f) = self.arena.alloc_frame(0) {
                return Ok(f * FRAME_SIZE);
            }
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

    /// Returns one frame to the pool: window frames route to the arena
    /// (whose leaf bitmap and cache validation refuse double frees
    /// natively), everything else to the bounded free stack.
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
    /// [`FramePoolError::ArenaRefused`] when the arena rejects a window
    /// frame (never allocated, already freed);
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
        if self.window.contains(frame / FRAME_SIZE) {
            if !self.arena_seeded {
                // Unreachable by construction (window and arena are set
                // together), but a refusal beats a corrupt free stack.
                return Err(FramePoolError::ArenaRefused);
            }
            return self
                .arena
                .free_frame(0, frame / FRAME_SIZE)
                .map_err(|_| FramePoolError::ArenaRefused);
        }
        if self.free_len >= MAX_FREE_STACK {
            return Err(FramePoolError::FreeListFull);
        }
        self.free[self.free_len] = frame;
        self.free_len += 1;
        Ok(())
    }

    /// Total frames the pool can still hand out: the free stack, the
    /// seeded window's buddy-free frames, and every region's undrained
    /// span. Excluded frames inside a region's span are deducted — they
    /// are skipped at allocation, not held. Frames sitting in the arena's
    /// cache count as taken (they are allocated in the buddy's bitmap);
    /// the arena's `CacheStats` tell them apart.
    #[must_use]
    pub fn remaining(&self) -> u64 {
        let mut total = u64::from(self.free_len as u32);
        if self.arena_seeded {
            total += self.arena.free_frames_on(sol_mem::NodeId(0));
        }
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

    /// The seeded window's stats (hits/misses/refills/drains), or `None`
    /// when the pool is pool-only.
    #[must_use]
    pub const fn arena_stats(&self) -> Option<sol_mem::CacheStats> {
        if self.arena_seeded {
            self.arena.stats(0)
        } else {
            None
        }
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

    /// Region frames 0x1..0x101 (256 frames); frame 0x80 excluded. The
    /// window must stop above it: frames 0x81..0x101 (128 frames), the
    /// bump cursor retreats to the window's base, and seeding never
    /// changes `remaining`.
    #[test]
    fn arena_seeds_above_excluded_frames_and_serves_the_window() {
        let mut pool =
            FramePool::from_snapshot_excluding(&snapshot(&[(0x1000, 0x10_0000)]), &[0x80 * 0x1000]);
        assert_eq!(pool.remaining(), 255);
        assert_eq!(pool.seed_arena(), 128, "the window is the run above 0x80");
        // The window's frames are served through the arena's cache: within
        // a refill batch the order is the cache LIFO (a policy detail),
        // but every served frame must be a window frame.
        let a = pool.alloc().expect("window frame");
        let b = pool.alloc().expect("window frame");
        assert!(pool.window.contains(a / 0x1000), "{a:#x} not in the window");
        assert!(pool.window.contains(b / 0x1000), "{b:#x} not in the window");
        assert_ne!(a, b);
        // Freed window frames come back through the arena's cache (LIFO).
        pool.free(a).expect("free a");
        assert_eq!(pool.alloc(), Ok(a), "cache hit returns the same frame");
        // A second free of a cached/allocated window frame is refused by
        // the arena's own validation.
        pool.free(a).expect("put it back");
        assert_eq!(pool.free(a), Err(FramePoolError::ArenaRefused));
        // Seeding never changes the accounting: the only frames not shown
        // as remaining are the refill batch (ARENA_CACHE / 4 = 16 by the
        // default policy) that sits in the arena's cache, counted as taken.
        assert_eq!(pool.remaining(), 255 - 16);
        // The arena's stats answer per-CPU.
        let stats = pool.arena_stats().expect("seeded");
        assert_eq!(stats.refills, 1, "one batch refill served the first allocs");
        assert!(stats.hits >= 1, "the free-then-alloc round trip was a hit");
    }

    /// Once the window drains, allocation falls through to the bump path
    /// below it — and the bump path still skips excluded frames.
    #[test]
    fn drained_window_falls_back_to_the_exclusion_aware_bump() {
        let mut pool =
            FramePool::from_snapshot_excluding(&snapshot(&[(0x1000, 0x10_0000)]), &[0x80 * 0x1000]);
        assert_eq!(pool.seed_arena(), 128);
        // Drain the whole window: exactly frames 0x81..0x101 come out,
        // each exactly once (the buddy never double-hands a frame).
        let mut served = std::vec::Vec::new();
        for _ in 0..128 {
            let got = pool.alloc().expect("window frame");
            assert!(pool.window.contains(got / 0x1000));
            served.push(got);
        }
        served.sort_unstable();
        let expect: std::vec::Vec<u64> = (0x81..0x101).map(|f| f * 0x1000).collect();
        assert_eq!(served, expect);
        // Window exhausted: the bump serves frame 0x7f (0x80 skipped).
        assert_eq!(pool.alloc(), Ok(0x7f * 0x1000));
        assert_eq!(pool.alloc(), Ok(0x7e * 0x1000));
    }

    /// No room above the region's excluded frames: no seed, pool-only
    /// behavior untouched.
    #[test]
    fn seed_skips_when_exclusions_reach_the_region_top() {
        let mut pool = FramePool::from_snapshot_excluding(
            &snapshot(&[(0x1000, 0x10_0000)]),
            &[0x100 * 0x1000],
        );
        assert_eq!(
            pool.seed_arena(),
            0,
            "only 0x1..0x100 remain below the exclusion"
        );
        assert!(pool.arena_stats().is_none());
        // Old top-down bump semantics: 0x100 skipped, 0xff served first.
        assert_eq!(pool.alloc(), Ok(0xff * 0x1000));
        assert_eq!(pool.remaining(), 254, "255 minus the one frame just served");
    }

    #[test]
    fn init_from_snapshot_excluding_populates_empty_pool_in_place() {
        let mut pool = FramePool::empty();
        assert_eq!(pool.remaining(), 0);
        pool.init_from_snapshot_excluding(&snapshot(&[(0x1000, 0x10_0000)]), &[0x80 * 0x1000]);
        assert_eq!(pool.remaining(), 255);
        assert_eq!(pool.seed_arena(), 128);
        let f = pool.alloc().expect("window frame");
        pool.free(f).expect("return frame");
    }
}
