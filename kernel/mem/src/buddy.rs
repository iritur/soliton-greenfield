// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The buddy frame allocator, one instance per NUMA-node span (ADR-008).
//!
//! Binary-tree bitmap design: tree node `i` covers a power-of-two block;
//! `bit[i]` set marks a *maximal entirely-free block*. The true nodes always
//! form an antichain — a bit-true node's children bits are stale by
//! convention and are rewritten on the next split — so every frame is
//! covered by exactly one free block or is used. A per-order free-block
//! counter array drives the search and carries the order-conservation
//! invariant, and a leaf bitmap of allocated/reserved frames turns double
//! frees, partial frees and reserved-frame frees into deterministic
//! refusals instead of silent corruption.
//!
//! This is the reference model of the production allocator: the tree is a flat
//! array (no allocation, no `unsafe`), the search scans one level's words, and
//! the per-CPU caches above it ([`crate::cache`]) absorb the hot order-0 path.
//! A production build swaps the level scan for intrusive per-order lists —
//! that swap is to be measured in an efficiency wave, not assumed.

use crate::region::NodeSpan;
use sol_abi::{ARGUMENT_INVALID_FIELD, INTERNAL_CORRUPT_STATE, RESOURCE_OUT_OF_MEMORY, SolError};

/// Deepest tree a buddy builds: `2^16` frames = 256 MiB per buddy span. Larger
/// firmware regions are chunked into several buddies by [`crate::cache::MemArena`]
/// — one cap everywhere keeps the bitmaps plain arrays (stable Rust forbids
/// array lengths computed from generic parameters without `generic_const_exprs`,
/// which ADR-006 excludes).
pub const BUDDY_ORDER_CAP: usize = 16;

/// Tree bitmap words for the cap (nodes `1 .. 2^(CAP+1)-1`).
const TREE_WORDS: usize = (1usize << (BUDDY_ORDER_CAP + 1)).div_ceil(64);

/// Leaf bitmap words (`2^CAP` frames, one bit each).
const LEAF_WORDS: usize = 1usize << (BUDDY_ORDER_CAP - 6);

/// Reserve slots per buddy: generous for a stub; the real kernel sizes this
/// from the kernel profile (direct map, I/O buffers, huge-page arena).
const RESERVE_SLOTS: usize = 8;

/// One buddy allocator over a single contiguous frame span.
///
/// The span may be any size from 1 frame up to `1 << BUDDY_ORDER_CAP` frames;
/// smaller spans are padded, and the padding is permanently taken.
pub struct NodeBuddy {
    /// First frame number of the span.
    base_frame: u64,
    /// `ceil(log2(span_frames))`: the root block's order (`<= BUDDY_ORDER_CAP`).
    order_max: u8,
    /// Real frames in the span (padding excluded).
    span_frames: u64,
    /// `bit[i]`: node `i`'s block is a maximal entirely-free block. Indices
    /// `1 .. 2^(order_max+1)-1`; bit 0 unused.
    entire_free: [u64; TREE_WORDS],
    /// `used[f]`: frame `f` is allocated or reserved (never free).
    used: [u64; LEAF_WORDS],
    /// Entirely-free block count per order. Carries the order-conservation
    /// invariant: `sum_o free_blocks[o] << o == free_frames`.
    free_blocks: [u32; BUDDY_ORDER_CAP + 1],
    /// Free frames, order-0 currency. Padding and reserves are not free.
    free_frames: u64,
    /// Contiguity reserve: an allocation whose best-fit block *is* a
    /// `contiguity_reserve_order` block (and would therefore split it) is
    /// refused while the free block count at that order is at most
    /// `contiguity_reserve_blocks`. Taking such a block whole is never
    /// refused — whole contiguous takes are what the reserve is kept for
    /// (large mappings, I/O buffers, the direct map; ADR-008 §3.6).
    contiguity_reserve_blocks: u32,
    contiguity_reserve_order: u8,
    /// Ranges pinned by [`NodeBuddy::reserve_contiguous`], so a later free is
    /// refused instead of returning reserved memory to the pool. Padding also
    /// lives here.
    reserved: [Option<ReserveSlot>; RESERVE_SLOTS],
}

#[derive(Clone, Copy)]
struct ReserveSlot {
    base_frame: u64,
    frames: u64,
}

/// `ceil(log2(frames))` for `frames >= 1`.
const fn ceil_log2(frames: u64) -> u8 {
    let floor = (63 - frames.leading_zeros()) as u8;
    if (1u64 << floor) < frames {
        floor + 1
    } else {
        floor
    }
}

impl NodeBuddy {
    /// An uninitialized zero-span buddy for `static` / in-place storage,
    /// completed by [`NodeBuddy::init`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            base_frame: 0,
            order_max: 0,
            span_frames: 0,
            entire_free: [0; TREE_WORDS],
            used: [0; LEAF_WORDS],
            free_blocks: [0; BUDDY_ORDER_CAP + 1],
            free_frames: 0,
            contiguity_reserve_blocks: 0,
            contiguity_reserve_order: 0,
            reserved: [const { None }; RESERVE_SLOTS],
        }
    }

    /// Build a buddy over `span` (`1 <= span.frames <= 1 << BUDDY_ORDER_CAP`).
    ///
    /// Frames beyond the next power of two are permanently taken, so a span of
    /// any size loses at most `2^order_max - span.frames` frames of *padding*,
    /// never real frames. The fresh tree holds exactly one free block — the
    /// root; splits carve it up on demand.
    pub fn new(span: NodeSpan) -> Result<Self, SolError> {
        let mut buddy = Self::empty();
        buddy.init(span)?;
        Ok(buddy)
    }

    /// Initialize `self` in place over `span` without staging the 24 KiB
    /// bitmaps on the caller's stack.
    pub fn init(&mut self, span: NodeSpan) -> Result<(), SolError> {
        if span.frames == 0 || span.frames > (1u64 << BUDDY_ORDER_CAP) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(span.frames as u32));
        }
        let order_max = ceil_log2(span.frames);
        let padded_frames = 1u64 << order_max;
        self.base_frame = span.base_frame;
        self.order_max = order_max;
        self.span_frames = span.frames;
        self.entire_free.fill(0);
        self.used.fill(0);
        self.free_blocks.fill(0);
        self.free_frames = padded_frames;
        self.contiguity_reserve_blocks = 0;
        self.contiguity_reserve_order = order_max;
        self.reserved.fill(None);
        self.set_bit(1);
        self.free_blocks[order_max as usize] = 1;
        let padding = NodeSpan {
            node: span.node,
            base_frame: span.base_frame + span.frames,
            frames: padded_frames - span.frames,
        };
        if padding.frames > 0 {
            // A fresh buddy is entirely free, so padding always reserves.
            self.reserve_contiguous(padding)
                .expect("padding of a fresh buddy is entirely free");
        }
        Ok(())
    }

    // ---- accessors -------------------------------------------------------

    /// First frame number of the span.
    #[must_use]
    pub const fn base_frame(&self) -> u64 {
        self.base_frame
    }

    /// Real frames in the span (padding excluded).
    #[must_use]
    pub const fn span_frames(&self) -> u64 {
        self.span_frames
    }

    /// The root block's order (`ceil(log2(span_frames))`).
    #[must_use]
    pub const fn order_max(&self) -> u8 {
        self.order_max
    }

    /// Free frames in order-0 currency. Padding and reserves are not free.
    #[must_use]
    pub const fn free_frames(&self) -> u64 {
        self.free_frames
    }

    /// Entirely-free block count at `order`.
    #[must_use]
    pub const fn free_blocks(&self, order: u8) -> u32 {
        self.free_blocks[order as usize]
    }

    /// Highest order with a free block (`0..=order_max`), or `None` if empty.
    #[must_use]
    pub const fn largest_free_order(&self) -> Option<u8> {
        let mut o = self.order_max;
        while o > 0 {
            if self.free_blocks[o as usize] > 0 {
                return Some(o);
            }
            o -= 1;
        }
        if self.free_blocks[0] > 0 {
            Some(0)
        } else {
            None
        }
    }

    /// Configure the contiguity reserve: an allocation that would split a
    /// free block *of order exactly `order`* is refused while the entirely
    /// free block count at `order` is at most `blocks`. Default is
    /// `(order_max, 0)` — unconstrained.
    pub fn set_contiguity_reserve(&mut self, order: u8, blocks: u32) -> Result<(), SolError> {
        if order as usize > self.order_max as usize {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(order as u32));
        }
        self.contiguity_reserve_order = order;
        self.contiguity_reserve_blocks = blocks;
        Ok(())
    }

    /// Frames currently held by contiguous reserves, padding included.
    #[must_use]
    pub const fn reserved_frames(&self) -> u64 {
        let mut total = 0;
        let mut i = 0;
        while i < RESERVE_SLOTS {
            if let Some(r) = self.reserved[i] {
                total += r.frames;
            }
            i += 1;
        }
        total
    }

    // ---- allocation and free ---------------------------------------------

    /// Allocate one entirely-free block of `2^order` frames; returns its first
    /// frame number.
    ///
    /// Best fit: the smallest free block at or above `order` is split down to
    /// `order` (the *demote* path), the leftmost block first, deterministically.
    /// Refusals:
    /// - `order > order_max` → `ARGUMENT_INVALID_FIELD`;
    /// - no block of `2^order` contiguous frames — including the case where
    ///   enough frames are free but fragmented — or a split that would dip
    ///   below the contiguity reserve → `RESOURCE_OUT_OF_MEMORY`
    ///   (detail: free frame count, the caller's next question).
    pub fn alloc_order(&mut self, order: u8) -> Result<u64, SolError> {
        if order as usize > self.order_max as usize {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(order as u32));
        }
        if (self.free_frames >> order) == 0 {
            return Err(RESOURCE_OUT_OF_MEMORY.with_detail(self.free_frames as u32));
        }
        let mut found: Option<u8> = None;
        for o in order..=self.order_max {
            if self.free_blocks[o as usize] > 0 {
                found = Some(o);
                break;
            }
        }
        let block_order = match found {
            Some(o) => o,
            None => return Err(RESOURCE_OUT_OF_MEMORY.with_detail(self.free_frames as u32)),
        };
        // Splitting a reserve-order block consumes one; a chain from a larger
        // block can only *grow* the count at that order (the split releases its
        // upper half there first), so only the exact-order split is guarded.
        if order < self.contiguity_reserve_order
            && block_order == self.contiguity_reserve_order
            && self.free_blocks[block_order as usize] <= self.contiguity_reserve_blocks
        {
            return Err(RESOURCE_OUT_OF_MEMORY.with_detail(self.free_frames as u32));
        }
        let idx = self
            .leftmost_free(block_order)
            .expect("free_blocks[order] > 0 implies a set bit");
        let frame = self.take_block(idx, block_order, order);
        debug_assert!(self.used_bit(frame));
        Ok(frame)
    }

    /// Free a block previously returned by [`NodeBuddy::alloc_order`].
    ///
    /// The *promote* path: the freed block coalesces with its buddy as long as
    /// the buddy is entirely free, climbing one order per merge, so a fully
    /// un-allocated span returns to a single root block. Refusals (all
    /// `INTERNAL_CORRUPT_STATE`, detail: the offending frame's low 32 bits —
    /// a free that corrupts the allocator is a kernel bug, not a caller
    /// error): unknown frame, unaligned or oversized block, double free,
    /// partial free (some frames of the block already free), or a
    /// reserved/padding frame.
    pub fn free_order(&mut self, frame: u64, order: u8) -> Result<(), SolError> {
        if order as usize > self.order_max as usize {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(order as u32));
        }
        let detail = frame as u32;
        let padded_frames = 1u64 << self.order_max;
        let Some(off) = frame.checked_sub(self.base_frame) else {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(detail));
        };
        if off >= padded_frames {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(detail));
        }
        let block = 1u64 << order;
        if off % block != 0 || off + block > padded_frames {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(detail));
        }
        // Every frame of the block must currently be allocated and unreserved:
        // a partial free (double free of one frame inside the block, or freeing
        // a larger block around an already-freed fragment or an interior
        // reserve/padding range) is rejected before any state moves.
        let mut f = frame;
        while f < frame + block {
            if !self.used_bit(f) || self.is_reserved(f) {
                return Err(INTERNAL_CORRUPT_STATE.with_detail(detail));
            }
            f += 1;
        }
        self.clear_used_range(frame, block);

        // Promote: merge with an entirely-free buddy while the tree allows.
        let mut idx = self.index_of(frame, order);
        let mut cur_order = order;
        while cur_order < self.order_max {
            let buddy_idx = idx ^ 1;
            if !self.bit(buddy_idx) {
                break;
            }
            self.clear_bit(buddy_idx);
            self.free_blocks[cur_order as usize] -= 1;
            idx >>= 1;
            cur_order += 1;
        }
        self.set_bit(idx);
        if cur_order >= 1 {
            // Children of an entirely-free node are stale by convention.
            self.clear_bit(idx * 2);
            self.clear_bit(idx * 2 + 1);
        }
        self.free_blocks[cur_order as usize] += 1;
        self.free_frames += block;
        Ok(())
    }

    /// Reserve a frame range for a consumer that needs it *contiguous and
    /// never handed out again* (the kernel direct map, I/O buffers, the
    /// huge-page arena — ADR-008 §3.6).
    ///
    /// The whole range must currently be free. Every frame is checked before
    /// anything is taken, so a refused reserve leaves no partial state.
    /// Refusals: empty or out-of-span range → `ARGUMENT_INVALID_FIELD`;
    /// not entirely free, or no reserve slot → `RESOURCE_OUT_OF_MEMORY`
    /// (detail: free frame count).
    pub fn reserve_contiguous(&mut self, range: NodeSpan) -> Result<(), SolError> {
        let padded_frames = 1u64 << self.order_max;
        let Some(off) = range.base_frame.checked_sub(self.base_frame) else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(range.base_frame as u32));
        };
        if range.frames == 0
            || off
                .checked_add(range.frames)
                .is_none_or(|end| end > padded_frames)
        {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(range.base_frame as u32));
        }
        // Transactional pre-check: used ⇔ allocated/reserved, so "no frame
        // used" is exactly "every frame free" (leaf-level invariant).
        let range_end = range.base_frame + range.frames;
        let mut f = range.base_frame;
        while f < range_end {
            if self.used_bit(f) {
                return Err(RESOURCE_OUT_OF_MEMORY.with_detail(self.free_frames as u32));
            }
            f += 1;
        }
        let slot_idx = self
            .reserved
            .iter()
            .position(|s| s.is_none())
            .ok_or(RESOURCE_OUT_OF_MEMORY.with_detail(self.free_frames as u32))?;
        self.take_range_into(1, self.order_max, range.base_frame, range_end);
        self.reserved[slot_idx] = Some(ReserveSlot {
            base_frame: range.base_frame,
            frames: range.frames,
        });
        Ok(())
    }

    /// Whether every frame in `range` is free (never allocated, never reserved).
    #[must_use]
    pub fn is_free_range(&self, range: NodeSpan) -> bool {
        if range.frames == 0 {
            return false;
        }
        let mut f = range.base_frame;
        while f < range.base_frame + range.frames {
            if self.used_bit(f) {
                return false;
            }
            f += 1;
        }
        true
    }

    /// Whether `frame` is currently allocated by this buddy (within the real
    /// span, marked used, and neither reserved nor padding). Used by the
    /// per-CPU cache layer to enforce the same double-free and reserved-frame
    /// refusal contract on its fast path.
    #[must_use]
    pub fn is_frame_allocated(&self, frame: u64) -> bool {
        let Some(off) = frame.checked_sub(self.base_frame) else {
            return false;
        };
        if off >= self.span_frames {
            return false;
        }
        self.used_bit(frame) && !self.is_reserved(frame)
    }

    /// Full audit of the allocator's invariants. O(tree size); for tests and
    /// debug builds.
    ///
    /// - order conservation: per-order counters sum to the free frame count;
    /// - the bitmap agrees with the counters at every level;
    /// - every frame is exactly one of {free, used};
    /// - padding is used and never counted as free;
    /// - reserves are recorded and their frames used.
    pub fn assert_invariants(&self) {
        let mut conserved: u64 = 0;
        for (o, count) in self.free_blocks.iter().enumerate() {
            conserved += (*count as u64) << o;
        }
        assert_eq!(conserved, self.free_frames, "order conservation violated");

        let mut nodes = 1usize;
        for o in (0..=self.order_max).rev() {
            let level_len = 1usize << (self.order_max - o);
            let mut count = 0u32;
            for k in 0..level_len {
                if self.bit(nodes + k) {
                    count += 1;
                }
            }
            assert_eq!(
                count, self.free_blocks[o as usize],
                "bitmap disagrees with free_blocks[{o}]"
            );
            nodes += level_len;
        }

        let padded_frames = 1u64 << self.order_max;
        for f in 0..padded_frames {
            let frame = self.base_frame + f;
            // Free means covered by a bit-true ancestor-or-self node (the tree
            // is an antichain, so the leaf bit alone is not authoritative).
            let mut idx = (1usize << self.order_max) + f as usize;
            let mut in_free_block = false;
            while idx >= 1 {
                if self.bit(idx) {
                    in_free_block = true;
                    break;
                }
                idx >>= 1;
            }
            assert_ne!(
                in_free_block,
                self.used_bit(frame),
                "frame {frame} free/used state inconsistent"
            );
            if f >= self.span_frames {
                assert!(self.used_bit(frame), "padding frame {frame} is free");
            }
        }

        let mut reserved_total = 0u64;
        for slot in self.reserved.iter().flatten() {
            reserved_total += slot.frames;
            let mut f = slot.base_frame;
            while f < slot.base_frame + slot.frames {
                assert!(self.used_bit(f), "reserved frame {f} is free");
                f += 1;
            }
        }
        assert_eq!(reserved_total, self.reserved_frames());
    }

    // ---- node geometry and primitives -------------------------------------

    /// Tree index of the block of `2^order` frames containing `frame`.
    const fn index_of(&self, frame: u64, order: u8) -> usize {
        let off = frame - self.base_frame;
        (1usize << (self.order_max - order)) + (off >> order) as usize
    }

    /// First frame number covered by tree node `idx`.
    const fn frame_of(&self, idx: usize) -> u64 {
        let depth = 63 - (idx as u64).leading_zeros();
        let order = self.order_max - depth as u8;
        let k = idx - (1usize << depth);
        self.base_frame + ((k as u64) << order)
    }

    /// Split-and-take tree node `idx` (entirely free, at `block_order`) down to
    /// `target_order`, mark the whole taken block used, and return its first
    /// frame. The *demote* path: each split level releases the right half as a
    /// fresh free block and descends left, deterministically.
    fn take_block(&mut self, idx: usize, block_order: u8, target_order: u8) -> u64 {
        debug_assert!(self.bit(idx), "take_block on a non-free node");
        let frame = self.frame_of(idx);
        let mut o = block_order;
        let mut cur = idx;
        while o > target_order {
            self.free_blocks[o as usize] -= 1;
            self.clear_bit(cur);
            self.set_bit(cur * 2);
            self.set_bit(cur * 2 + 1);
            self.free_blocks[(o - 1) as usize] += 2;
            cur *= 2;
            o -= 1;
        }
        // Take the target block whole.
        self.free_blocks[o as usize] -= 1;
        self.clear_bit(cur);
        if o >= 1 {
            self.clear_bit(cur * 2);
            self.clear_bit(cur * 2 + 1);
        }
        self.set_used_range(frame, 1u64 << o);
        self.free_frames -= 1u64 << o;
        frame
    }

    /// Take every free block fully inside `[range_base, range_end)` from the
    /// subtree of `idx`, splitting straddling free blocks on the way. Infallible
    /// by construction: [`NodeBuddy::reserve_contiguous`] pre-checks that every
    /// frame in the range is free, and free frames are exactly the bit-true
    /// leaves, so every in-range subtree yields.
    fn take_range_into(&mut self, idx: usize, order: u8, range_base: u64, range_end: u64) {
        let start = self.frame_of(idx);
        let end = start + (1u64 << order);
        if end <= range_base || start >= range_end {
            return; // disjoint: stays free at this level
        }
        if start >= range_base && end <= range_end {
            debug_assert!(
                self.bit(idx),
                "pre-scan guarantees every in-range frame free"
            );
            self.take_block(idx, order, order);
            return;
        }
        debug_assert!(
            order >= 1,
            "a single frame either fits its node (taken above) or is disjoint"
        );
        if self.bit(idx) {
            // Split the straddling free block so sub-blocks can be taken.
            self.free_blocks[order as usize] -= 1;
            self.clear_bit(idx);
            self.set_bit(idx * 2);
            self.set_bit(idx * 2 + 1);
            self.free_blocks[(order - 1) as usize] += 2;
        }
        self.take_range_into(idx * 2, order - 1, range_base, range_end);
        self.take_range_into(idx * 2 + 1, order - 1, range_base, range_end);
    }

    fn clear_used_range(&mut self, frame: u64, frames: u64) {
        let mut f = frame;
        while f < frame + frames {
            self.clear_used(f);
            f += 1;
        }
    }

    fn set_used_range(&mut self, frame: u64, frames: u64) {
        let mut f = frame;
        while f < frame + frames {
            self.set_used(f);
            f += 1;
        }
    }

    fn leftmost_free(&self, order: u8) -> Option<usize> {
        let level_start = 1usize << (self.order_max - order);
        let mut idx = level_start;
        while idx < level_start * 2 {
            if self.bit(idx) {
                return Some(idx);
            }
            idx += 1;
        }
        None
    }

    fn is_reserved(&self, frame: u64) -> bool {
        let mut i = 0;
        while i < RESERVE_SLOTS {
            if let Some(r) = self.reserved[i]
                && frame >= r.base_frame
                && frame < r.base_frame + r.frames
            {
                return true;
            }
            i += 1;
        }
        false
    }

    fn used_bit(&self, frame: u64) -> bool {
        let f = (frame - self.base_frame) as usize;
        self.used[f / 64] & (1 << (f % 64)) != 0
    }

    fn set_used(&mut self, frame: u64) {
        let f = (frame - self.base_frame) as usize;
        self.used[f / 64] |= 1 << (f % 64);
    }

    fn clear_used(&mut self, frame: u64) {
        let f = (frame - self.base_frame) as usize;
        self.used[f / 64] &= !(1 << (f % 64));
    }

    fn bit(&self, idx: usize) -> bool {
        self.entire_free[idx / 64] & (1 << (idx % 64)) != 0
    }

    fn set_bit(&mut self, idx: usize) {
        self.entire_free[idx / 64] |= 1 << (idx % 64);
    }

    fn clear_bit(&mut self, idx: usize) {
        self.entire_free[idx / 64] &= !(1 << (idx % 64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::{FRAME_BYTES, NodeId};

    fn span(base: u64, frames: u64) -> NodeSpan {
        NodeSpan {
            node: NodeId(1),
            base_frame: base,
            frames,
        }
    }

    fn buddy(base: u64, frames: u64) -> NodeBuddy {
        NodeBuddy::new(span(base, frames)).expect("valid span")
    }

    /// Fixed-capacity log of taken blocks; keeps the tests allocation-free in
    /// `no_std` (the crate links no allocator, not even under `cfg(test)`).
    #[derive(Clone, Copy)]
    struct BlockLog {
        buf: [(u64, u8); 4096],
        len: usize,
    }
    impl BlockLog {
        const fn new() -> Self {
            Self {
                buf: [(0, 0); 4096],
                len: 0,
            }
        }
        fn push(&mut self, v: (u64, u8)) {
            self.buf[self.len] = v;
            self.len += 1;
        }
        fn items(&self) -> &[(u64, u8)] {
            &self.buf[..self.len]
        }
    }

    #[test]
    fn exact_power_of_two_span_is_fully_free() {
        let b = buddy(0x1000 / FRAME_BYTES, 4096);
        assert_eq!(b.order_max(), 12);
        assert_eq!(b.free_frames(), 4096);
        assert_eq!(
            b.free_blocks(12),
            1,
            "the fresh tree holds exactly the root block"
        );
        assert_eq!(b.free_blocks(0), 0);
        assert_eq!(b.reserved_frames(), 0);
        assert_eq!(b.largest_free_order(), Some(12));
        b.assert_invariants();
    }

    #[test]
    fn non_power_of_two_span_is_padded_not_lost() {
        // 1000 frames → root order 10 (1024), 24 padding frames, all 1000 real
        // frames remain allocatable through the split levels.
        let mut b = buddy(100, 1000);
        assert_eq!(b.order_max(), 10);
        assert_eq!(b.free_frames(), 1000);
        assert_eq!(b.reserved_frames(), 24);
        let mut allocated = 0;
        while let Ok(f) = b.alloc_order(0) {
            assert!((100..1100).contains(&f), "frame {f} outside the real span");
            allocated += 1;
        }
        assert_eq!(allocated, 1000);
        assert_eq!(b.free_frames(), 0);
        b.assert_invariants();
    }

    #[test]
    fn alloc_splits_down_and_free_promotes_back() {
        let mut b = buddy(0, 4096);
        let f = b.alloc_order(9).expect("root block splits");
        assert_eq!(f, 0);
        // Splitting the 4096-frame root down to order 9 releases one free
        // block at each of orders 11, 10 and 9 ([512,1024) is the taken
        // block's upper half); the rest of the path was consumed.
        assert_eq!(b.free_blocks(11), 1);
        assert_eq!(b.free_blocks(10), 1);
        assert_eq!(b.free_blocks(9), 1);
        assert_eq!(b.free_frames(), 4096 - 512);
        b.assert_invariants();

        // Deplete everything else as well.
        while b.alloc_order(0).is_ok() {}
        assert_eq!(b.free_frames(), 0);
        b.assert_invariants();

        // Return one order-0 frame: no coalescing (buddy still allocated).
        b.free_order(256, 0).expect("allocated frame");
        assert_eq!(b.free_blocks(0), 1);
        assert_eq!(b.largest_free_order(), Some(0));
        b.assert_invariants();

        // Return its buddy: the two promote to order 1.
        b.free_order(257, 0).expect("allocated frame");
        assert_eq!(b.free_blocks(1), 1);
        assert_eq!(b.free_blocks(0), 0);
        assert_eq!(b.largest_free_order(), Some(1));
        b.assert_invariants();
    }

    #[test]
    fn full_free_cycle_restores_order_conservation_and_the_root() {
        let mut b = buddy(0, 4096);
        let mut taken = BlockLog::new();
        // Deterministic order mix — a fixed-seed LCG, no ambient randomness (I6).
        let mut lcg = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..600 {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let order = ((lcg >> 33) % 7) as u8;
            if let Ok(f) = b.alloc_order(order) {
                taken.push((f, order));
            }
        }
        let consumed: u64 = taken.items().iter().map(|(_, o)| 1u64 << o).sum();
        assert_eq!(b.free_frames(), 4096 - consumed);
        b.assert_invariants();

        for &(f, o) in taken.items().iter() {
            b.free_order(f, o)
                .expect("free of a block this buddy allocated");
        }
        assert_eq!(b.free_frames(), 4096);
        assert_eq!(
            b.free_blocks(12),
            1,
            "the root must have coalesced back whole"
        );
        b.assert_invariants();
    }

    #[test]
    fn double_partial_and_foreign_frees_are_refused() {
        let mut b = buddy(0, 1024);
        let f = b.alloc_order(0).unwrap();
        b.free_order(f, 0).unwrap();
        // Same frame twice.
        assert_eq!(
            b.free_order(f, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(f as u32))
        );
        // Never-allocated frame inside the span.
        assert_eq!(
            b.free_order(500, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(500))
        );
        // Frame outside the span entirely.
        let outside = b.base_frame() + 4096;
        assert_eq!(
            b.free_order(outside, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(outside as u32))
        );
        // Unaligned block start.
        let g = b.alloc_order(2).unwrap();
        assert_eq!(
            b.free_order(g + 1, 2),
            Err(INTERNAL_CORRUPT_STATE.with_detail((g + 1) as u32))
        );
        assert_eq!(b.free_order(g, 2), Ok(()));
        b.assert_invariants();
    }

    #[test]
    fn freeing_a_block_around_an_already_freed_fragment_is_refused() {
        let mut b = buddy(0, 1024);
        let f = b.alloc_order(3).unwrap(); // 8 frames, wholly allocated
        b.free_order(f + 2, 0).unwrap(); // one fragment returned early
        assert_eq!(
            b.free_order(f, 3),
            Err(INTERNAL_CORRUPT_STATE.with_detail(f as u32)),
            "the block is partially free; freeing it whole would double-count"
        );
        assert_eq!(
            b.free_order(f + 2, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail((f + 2) as u32)),
            "the fragment itself is already free"
        );
        b.assert_invariants();
    }

    #[test]
    fn order_out_of_range_and_empty_allocations_are_refused() {
        let mut b = buddy(0, 1024);
        assert_eq!(
            b.alloc_order(13),
            Err(ARGUMENT_INVALID_FIELD.with_detail(13u32))
        );
        while b.alloc_order(0).is_ok() {}
        assert_eq!(b.free_frames(), 0);
        assert_eq!(b.alloc_order(0), Err(RESOURCE_OUT_OF_MEMORY.with_detail(0)));
        // The detail answers the caller's next question: how much is free.
        b.free_order(0, 0).unwrap();
        assert_eq!(b.alloc_order(7), Err(RESOURCE_OUT_OF_MEMORY.with_detail(1)));
    }

    #[test]
    fn fragmentation_refuses_large_orders_despite_free_frames() {
        let mut b = buddy(0, 1024);
        let mut blocks = BlockLog::new();
        let mut count = 0;
        while let Ok(f) = b.alloc_order(4) {
            blocks.push((f, 4));
            count += 1;
        }
        assert_eq!(count, 64, "1024 frames = 64 order-4 blocks");
        // Free odd-indexed blocks: each loses its buddy (the adjacent even
        // block) to a live allocation, so nothing coalesces past order 4.
        for (j, &(f, o)) in blocks.items().iter().enumerate() {
            if j % 2 == 1 {
                b.free_order(f, o).unwrap();
            }
        }
        assert_eq!(b.free_frames(), 512);
        assert_eq!(
            b.alloc_order(8),
            Err(RESOURCE_OUT_OF_MEMORY.with_detail(512)),
            "512 frames are free but no 256-frame block exists"
        );
        // Return the evens: the span reforms into the root block.
        for (j, &(f, o)) in blocks.items().iter().enumerate() {
            if j % 2 == 0 {
                b.free_order(f, o).unwrap();
            }
        }
        assert_eq!(b.free_frames(), 1024);
        assert_eq!(b.free_blocks(10), 1);
        b.assert_invariants();
    }

    #[test]
    fn contiguous_reserve_survives_churn_and_refuses_free() {
        let mut b = buddy(0, 4096);
        b.reserve_contiguous(span(0, 512))
            .expect("fresh buddy is entirely free");
        assert_eq!(b.free_frames(), 4096 - 512);
        assert_eq!(b.reserved_frames(), 512);
        assert!(!b.is_free_range(span(0, 512)));
        assert!(b.is_free_range(span(512, 512)));
        b.assert_invariants();

        // Churn the rest of the span.
        let mut taken = BlockLog::new();
        while let Ok(f) = b.alloc_order(0) {
            taken.push((f, 0));
        }
        assert_eq!(b.free_frames(), 0);
        for &(f, o) in taken.items().iter() {
            b.free_order(f, o).unwrap();
        }
        // The reserve is intact: its frames never reappear.
        assert!(!b.is_free_range(span(0, 512)));
        assert_eq!(b.free_frames(), 4096 - 512);
        // Freeing into the reserve is a corruption refusal.
        assert_eq!(
            b.free_order(0, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(0))
        );
        b.assert_invariants();
    }

    #[test]
    fn oversized_free_covering_an_interior_reserve_or_padding_is_refused() {
        // Interior explicit reserve: frames 0..4 allocated, frames 4..8 reserved;
        // freeing the order-3 block [0, 8) has an unreserved base (frame 0) and
        // every frame marked used, yet must refuse because [4, 8) is reserved.
        let mut b = buddy(0, 16);
        let allocated = b.alloc_order(2).unwrap();
        assert_eq!(allocated, 0);
        b.reserve_contiguous(span(4, 4)).unwrap();
        let free_before = b.free_frames();
        assert_eq!(
            b.free_order(0, 3),
            Err(INTERNAL_CORRUPT_STATE.with_detail(0))
        );
        assert_eq!(b.free_frames(), free_before);
        assert!(!b.is_free_range(span(4, 4)));
        b.assert_invariants();

        // Interior padding reserve: 6 real frames padded to 8; allocating all 6
        // leaves [6, 8) as padding (used + reserved), so freeing [0, 8) must refuse.
        let mut padded = buddy(0, 6);
        while padded.alloc_order(0).is_ok() {}
        assert_eq!(padded.free_frames(), 0);
        assert_eq!(
            padded.free_order(0, 3),
            Err(INTERNAL_CORRUPT_STATE.with_detail(0))
        );
        assert_eq!(padded.free_frames(), 0);
        padded.assert_invariants();
    }

    #[test]
    fn reserve_refusal_leaves_no_partial_state() {
        let mut b = buddy(0, 4096);
        let hole = b.alloc_order(0).unwrap(); // frame 0 allocated
        assert_eq!(
            b.reserve_contiguous(span(0, 512)),
            Err(RESOURCE_OUT_OF_MEMORY.with_detail(4095)),
            "the range contains an allocated frame"
        );
        assert_eq!(b.free_frames(), 4095, "a refused reserve consumes nothing");
        assert_eq!(b.reserved_frames(), 0);
        b.free_order(hole, 0).unwrap();
        b.reserve_contiguous(span(0, 512))
            .expect("now entirely free");
        assert_eq!(b.reserved_frames(), 512);
        b.assert_invariants();
    }

    #[test]
    fn empty_or_oversized_reserves_are_refused() {
        let mut b = buddy(0, 4096);
        assert_eq!(
            b.reserve_contiguous(span(4096, 0)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(4096)),
            "empty range"
        );
        assert_eq!(
            b.reserve_contiguous(span(1_000_000, 4)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1_000_000)),
            "out of span"
        );
    }

    #[test]
    fn contiguity_reserve_keeps_large_blocks_whole() {
        let mut b = buddy(0, 4096);
        // Keep the single root (order 12) block from ever being split.
        b.set_contiguity_reserve(12, 1).expect("12 <= order_max");
        assert_eq!(
            b.alloc_order(0),
            Err(RESOURCE_OUT_OF_MEMORY.with_detail(4096)),
            "every small path would split the reserved root"
        );
        // Consuming the reserved block whole is what it is kept for.
        let root = b
            .alloc_order(12)
            .expect("whole-block take bypasses the reserve");
        assert_eq!(root, 0);
        assert_eq!(b.free_frames(), 0);
        b.assert_invariants();

        // A mid-order reserve: one order-9 block always stays unsplit. Small
        // allocations drain the 511 frames living in blocks below order 9…
        let mut b = buddy(0, 4096);
        b.set_contiguity_reserve(9, 1).unwrap();
        let mut count = 0;
        while b.alloc_order(0).is_ok() {
            count += 1;
        }
        assert_eq!(
            count, 512,
            "511 free frames below order 9, then the reserve binds"
        );
        assert_eq!(b.free_frames(), 4096 - 512);
        assert_eq!(b.free_blocks(9), 1, "the order-9 reserve remains");
        assert_eq!(b.free_blocks(10), 1, "larger blocks are intact too");
        assert_eq!(b.free_blocks(11), 1);
        b.assert_invariants();
    }

    #[test]
    fn reserve_order_above_max_is_refused() {
        let mut b = buddy(0, 64);
        assert_eq!(
            b.set_contiguity_reserve(7, 1),
            Err(ARGUMENT_INVALID_FIELD.with_detail(7u32))
        );
    }

    #[test]
    fn frames_never_leak_between_buddies() {
        let mut a = buddy(0, 1024);
        let mut b = buddy(1_000_000, 1024);
        let fa = a.alloc_order(0).unwrap();
        assert_eq!(fa, 0);
        // Freeing a's frame into b is refused; both stay intact.
        assert_eq!(
            b.free_order(fa, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(fa as u32))
        );
        assert_eq!(a.free_frames(), 1023);
        assert_eq!(b.free_frames(), 1024);
        a.assert_invariants();
        b.assert_invariants();
    }

    #[test]
    fn init_in_place_populates_empty_buddy_and_resets_prior_state() {
        let mut b = NodeBuddy::empty();
        assert_eq!(b.free_frames(), 0);
        b.init(span(16, 100)).expect("valid span");
        assert_eq!(b.base_frame(), 16);
        assert_eq!(b.span_frames(), 100);
        assert_eq!(b.free_frames(), 100);
        let f = b.alloc_order(0).expect("alloc");
        assert!((16..116).contains(&f), "frame {f} outside span 16..116");
        assert_eq!(b.free_frames(), 99);
        b.init(span(64, 32)).expect("re-init");
        assert_eq!(b.free_frames(), 32);
        b.assert_invariants();
    }
}
