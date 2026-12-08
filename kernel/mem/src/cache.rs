// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Per-CPU frame caches over the per-node buddy spans (ADR-008).
//!
//! The hot order-0 path never touches the buddy's tree: each CPU keeps a
//! bounded LIFO stack of frames it took in batches, and returns them in
//! batches when the stack is full. The arena owns the buddies and the stacks
//! side by side; a CPU's stack is reached only through `cpu` — kernel state is
//! per-CPU (invariant I4), and this module keeps it that way without any
//! shared mutable word. Only order-0 frames are cached; higher orders go
//! straight to the buddy, as in Linux's per-CPU pagesets.
//!
//! Sizing (`CACHE_CAP`, refill batch) is a policy stub: the numbers are to be
//! measured against Linux's pagesets in an efficiency wave (ADR-008 reversal).

use crate::buddy::{BUDDY_ORDER_CAP, NodeBuddy};
use crate::region::{NodeId, NodeSpan, RegionPlan};
use sol_abi::{ARGUMENT_INVALID_FIELD, INTERNAL_CORRUPT_STATE, RESOURCE_OUT_OF_MEMORY, SolError};

/// One CPU's frame cache: a bounded LIFO stack of order-0 frames.
struct CacheStack<const CAP: usize> {
    slots: [u64; CAP],
    len: u8,
}

impl<const CAP: usize> CacheStack<CAP> {
    const fn new() -> Self {
        Self {
            slots: [0; CAP],
            len: 0,
        }
    }

    const fn len(&self) -> usize {
        self.len as usize
    }

    const fn is_full(&self) -> bool {
        self.len as usize == CAP
    }

    /// LIFO push; caller guarantees capacity and uniqueness.
    fn push(&mut self, frame: u64) {
        let len = self.len as usize;
        debug_assert!(len < CAP, "push onto a full cache");
        self.slots[self.len as usize] = frame;
        self.len += 1;
    }

    /// LIFO pop.
    const fn pop(&mut self) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.slots[self.len as usize])
    }
}

/// Allocation/free counters for one CPU's cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Served from the cache without touching the buddy.
    pub hits: u64,
    /// Required a buddy refill.
    pub misses: u64,
    /// Batch refills performed.
    pub refills: u64,
    /// Batch drains back to the buddy performed.
    pub drains: u64,
}

/// One buddy span and the NUMA node it belongs to.
struct SpanSlot {
    node: NodeId,
    buddy: NodeBuddy,
}

impl SpanSlot {
    const fn empty() -> Self {
        Self {
            node: NodeId(0),
            buddy: NodeBuddy::empty(),
        }
    }
}

/// The frame allocator: per-NUMA-node buddy spans with per-CPU caches above
/// them. Generic parameters: `S` buddy spans (each plan span is chunked into
/// `1 << BUDDY_ORDER_CAP`-frame buddies), `C` CPUs, `K` per-CPU cache capacity.
pub struct MemArena<const S: usize, const C: usize, const K: usize> {
    spans: [SpanSlot; S],
    spans_len: usize,
    /// Which NUMA node each CPU draws from (`None` = unbound).
    cpu_node: [Option<NodeId>; C],
    caches: [CacheStack<K>; C],
    stats: [CacheStats; C],
    /// Frames fetched per refill; clamped to `1..=K`.
    refill_batch: usize,
}

impl<const S: usize, const C: usize, const K: usize> MemArena<S, C, K> {
    /// An empty arena suitable for `static` / in-place storage (all-zero
    /// representation so it lands in `.bss`), completed by
    /// [`MemArena::init_from_plan`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            spans: [const { SpanSlot::empty() }; S],
            spans_len: 0,
            cpu_node: [const { None }; C],
            caches: [const { CacheStack::new() }; C],
            stats: [CacheStats {
                hits: 0,
                misses: 0,
                refills: 0,
                drains: 0,
            }; C],
            refill_batch: 0,
        }
    }

    /// Build the arena from a region plan: each plan span is chunked into
    /// `1 << BUDDY_ORDER_CAP`-frame buddies (one buddy per chunk), in plan order.
    ///
    /// Refusal: the chunking produces more spans than `S` holds →
    /// `ARGUMENT_INVALID_FIELD` (detail: the span count needed).
    pub fn from_plan<const M: usize>(plan: &RegionPlan<M>) -> Result<Self, SolError> {
        let mut arena = Self::empty();
        arena.init_from_plan(plan)?;
        Ok(arena)
    }

    /// Populate `self` in place from `plan` without staging the buddy bitmaps
    /// on the caller's stack.
    pub fn init_from_plan<const M: usize>(&mut self, plan: &RegionPlan<M>) -> Result<(), SolError> {
        let per_buddy = 1u64 << BUDDY_ORDER_CAP;
        let mut needed = 0usize;
        for span in plan.spans().iter().flatten() {
            needed += span.frames.div_ceil(per_buddy) as usize;
        }
        if needed > S {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(needed as u32));
        }
        self.spans_len = 0;
        self.cpu_node.fill(None);
        for cache in &mut self.caches {
            cache.len = 0;
        }
        self.stats.fill(CacheStats::default());
        self.refill_batch = (K / 4).max(1);
        for span in plan.spans().iter().flatten() {
            let mut first = span.base_frame;
            let mut remaining = span.frames;
            while remaining > 0 {
                let chunk = remaining.min(per_buddy);
                let chunk_span = NodeSpan {
                    node: span.node,
                    base_frame: first,
                    frames: chunk,
                };
                let slot = &mut self.spans[self.spans_len];
                slot.node = span.node;
                if let Err(err) = slot.buddy.init(chunk_span) {
                    self.spans_len = 0;
                    return Err(err);
                }
                self.spans_len += 1;
                first += chunk;
                remaining -= chunk;
            }
        }
        Ok(())
    }

    /// Bind a CPU to a NUMA node. The CPU must exist and the node must have at
    /// least one buddy span, else `ARGUMENT_INVALID_FIELD` (detail: the node id).
    pub fn bind_cpu(&mut self, cpu: usize, node: NodeId) -> Result<(), SolError> {
        if cpu >= C {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32));
        }
        if !self.spans[..self.spans_len].iter().any(|s| s.node == node) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(node.0 as u32));
        }
        self.cpu_node[cpu] = Some(node);
        Ok(())
    }

    /// Set the refill batch size, clamped to `1..=K`.
    pub fn set_refill_batch(&mut self, batch: usize) {
        self.refill_batch = batch.clamp(1, K);
    }

    /// Per-CPU allocation counters.
    #[must_use]
    pub const fn stats(&self, cpu: usize) -> Option<CacheStats> {
        if cpu >= C {
            None
        } else {
            Some(self.stats[cpu])
        }
    }

    /// Total free frames across the given node's spans.
    #[must_use]
    pub fn free_frames_on(&self, node: NodeId) -> u64 {
        let mut total = 0;
        for slot in &self.spans[..self.spans_len] {
            if slot.node == node {
                total += slot.buddy.free_frames();
            }
        }
        total
    }

    /// Allocate one order-0 frame for `cpu`.
    ///
    /// Served from the CPU's cache when possible; a miss refills the cache
    /// from the CPU's node buddies (first span with free frames, in plan
    /// order). A fully drained node refuses with `RESOURCE_OUT_OF_MEMORY`
    /// (detail: 0 — the node's exact free count is answered by
    /// [`MemArena::free_frames_on`]).
    pub fn alloc_frame(&mut self, cpu: usize) -> Result<u64, SolError> {
        if cpu >= C {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32));
        }
        if let Some(frame) = self.caches[cpu].pop() {
            self.stats[cpu].hits += 1;
            return Ok(frame);
        }
        self.stats[cpu].misses += 1;
        let node = self
            .cpu_node
            .get(cpu)
            .copied()
            .flatten()
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32))?;
        // Refill a batch, then hand the top of the stack to the caller.
        let mut refilled = 0;
        let mut last_err = RESOURCE_OUT_OF_MEMORY.with_detail(0);
        while refilled < self.refill_batch {
            match self.alloc_from_node(node, 0) {
                Ok(frame) => {
                    self.caches[cpu].push(frame);
                    refilled += 1;
                }
                Err(err) => {
                    last_err = err;
                    break;
                }
            }
        }
        if refilled == 0 {
            return Err(last_err);
        }
        self.stats[cpu].refills += 1;
        let frame = self.caches[cpu].pop().expect("just refilled");
        Ok(frame)
    }

    /// Return an order-0 frame freed on `cpu`.
    ///
    /// Frames of the CPU's node go through its cache; a full stack drains half
    /// back to the buddy first. Foreign-node frames skip the cache and return
    /// straight to their span's buddy. Refusals mirror the buddy's: a frame the
    /// arena never allocated is `INTERNAL_CORRUPT_STATE`.
    pub fn free_frame(&mut self, cpu: usize, frame: u64) -> Result<(), SolError> {
        if cpu >= C {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32));
        }
        let Some(slot_idx) = self.span_of(frame) else {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(frame as u32));
        };
        let slot = &self.spans[slot_idx];
        // Validate against both the buddy's leaf state (catches frames never
        // allocated, already drained/freed back to the buddy, or reserved/padding)
        // and every CPU's cache (catches in-cache and cross-CPU double frees)
        // before mutating or draining anything.
        if !slot.buddy.is_frame_allocated(frame) || self.cached_anywhere(frame) {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(frame as u32));
        }
        let frame_node = slot.node;
        if Some(frame_node) != self.cpu_node.get(cpu).copied().flatten() {
            return self.free_in_span(slot_idx, frame, 0);
        }
        if self.caches[cpu].is_full() {
            self.drain_half(cpu)?;
            self.stats[cpu].drains += 1;
        }
        self.caches[cpu].push(frame);
        Ok(())
    }

    /// Allocate one `2^order`-frame block for `cpu`'s node; order `> 0`
    /// bypasses the cache by design (only order 0 is hot enough to cache).
    pub fn alloc_order(&mut self, cpu: usize, order: u8) -> Result<u64, SolError> {
        if cpu >= C {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32));
        }
        let node = self
            .cpu_node
            .get(cpu)
            .copied()
            .flatten()
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32))?;
        self.alloc_from_node(node, order)
    }

    /// Free a `2^order`-frame block; order `> 0` bypasses the cache.
    pub fn free_order(&mut self, cpu: usize, frame: u64, order: u8) -> Result<(), SolError> {
        if cpu >= C {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(cpu as u32));
        }
        let Some(slot_idx) = self.span_of(frame) else {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(frame as u32));
        };
        if order == 0 {
            return self.free_frame(cpu, frame);
        }
        let order_max = self.spans[slot_idx].buddy.order_max();
        if order > order_max {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(order as u32));
        }
        let block = 1u64 << order;
        let mut f = frame;
        while f < frame.saturating_add(block) {
            if self.cached_anywhere(f) {
                return Err(INTERNAL_CORRUPT_STATE.with_detail(frame as u32));
            }
            f += 1;
        }
        self.free_in_span(slot_idx, frame, order)
    }

    /// Audit: cache stacks hold no duplicates (within or across CPUs), every
    /// cached frame is allocated in its buddy, and every span's tree and leaf
    /// bitmap agree. O(total frames); tests and debug builds.
    pub fn assert_invariants(&self) {
        for (cpu, cache) in self.caches.iter().enumerate() {
            for i in 0..cache.len() {
                let frame = cache.slots[i];
                let slot_idx = self
                    .span_of(frame)
                    .expect("cached frame must belong to a span");
                assert!(
                    self.spans[slot_idx].buddy.is_frame_allocated(frame),
                    "cached frame {frame} on cpu {cpu} is not allocated in its buddy"
                );
                for &dup in &cache.slots[(i + 1)..cache.len()] {
                    assert_ne!(frame, dup, "frame {frame} cached twice on cpu {cpu}");
                }
                for (other_cpu, other) in self.caches.iter().enumerate().skip(cpu + 1) {
                    for &dup in &other.slots[..other.len()] {
                        assert_ne!(
                            frame, dup,
                            "frame {frame} cached on both cpu {cpu} and cpu {other_cpu}",
                        );
                    }
                }
            }
        }
        for slot in &self.spans[..self.spans_len] {
            slot.buddy.assert_invariants();
        }
    }

    // ---- internals --------------------------------------------------------

    /// First-fit allocate `2^order` frames from the node's spans, in plan
    /// order; deterministic. Refusal: every span refused.
    fn alloc_from_node(&mut self, node: NodeId, order: u8) -> Result<u64, SolError> {
        let mut first_err: Option<SolError> = None;
        for slot in &mut self.spans[..self.spans_len] {
            if slot.node == node {
                match slot.buddy.alloc_order(order) {
                    Ok(frame) => return Ok(frame),
                    Err(err) if first_err.is_none() => first_err = Some(err),
                    Err(_) => {}
                }
            }
        }
        Err(first_err.unwrap_or(RESOURCE_OUT_OF_MEMORY.with_detail(0)))
    }

    fn free_in_span(&mut self, slot_idx: usize, frame: u64, order: u8) -> Result<(), SolError> {
        self.spans[slot_idx].buddy.free_order(frame, order)
    }

    /// Index of the span whose real frames contain `frame`, if any.
    fn span_of(&self, frame: u64) -> Option<usize> {
        for (i, slot) in self.spans[..self.spans_len].iter().enumerate() {
            let end = slot.buddy.base_frame() + slot.buddy.span_frames();
            if frame >= slot.buddy.base_frame() && frame < end {
                return Some(i);
            }
        }
        None
    }

    /// Whether any CPU's cache currently holds `frame`.
    fn cached_anywhere(&self, frame: u64) -> bool {
        self.caches
            .iter()
            .any(|cache| (0..cache.len()).any(|i| cache.slots[i] == frame))
    }

    /// Return half of the CPU's cached frames (the LIFO top half) to the buddy.
    fn drain_half(&mut self, cpu: usize) -> Result<(), SolError> {
        let half = self.caches[cpu].len() / 2;
        for _ in 0..half {
            let frame = self.caches[cpu].pop().expect("drain below len");
            let slot_idx = self.span_of(frame).expect("cached frames live in a span");
            self.free_in_span(slot_idx, frame, 0)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::{FRAME_BYTES, RegionEntry, RegionKind, RegionMap};

    const MIB: u64 = 1024 * 1024;

    fn region(base: u64, len: u64, node: u8) -> RegionEntry {
        RegionEntry {
            base,
            len,
            kind: RegionKind::Available,
            node: NodeId(node),
        }
    }

    fn arena_2nodes_2cpus() -> MemArena<4, 2, 32> {
        let mut map = RegionMap::<8>::new();
        map.add(region(0, 64 * MIB, 0)).unwrap();
        map.add(region(64 * MIB, 64 * MIB, 1)).unwrap();
        let plan = map.plan();
        let mut arena = MemArena::<4, 2, 32>::from_plan(&plan).expect("fits");
        arena.bind_cpu(0, NodeId(0)).unwrap();
        arena.bind_cpu(1, NodeId(1)).unwrap();
        arena
    }

    #[test]
    fn plan_chunks_spans_into_buddies() {
        // 1280 MiB = 327680 frames chunks into 5 buddies of 2^16 frames; a
        // 4-range arena refuses with the needed count…
        let mut map = RegionMap::<4>::new();
        map.add(region(0, 1280 * MIB, 0)).unwrap();
        let plan = map.plan();
        assert_eq!(
            MemArena::<4, 2, 32>::from_plan(&plan).err(),
            Some(ARGUMENT_INVALID_FIELD.with_detail(5))
        );
        // …and a plan of two 4 KiB regions builds two single-chunk buddies.
        let mut small = RegionMap::<4>::new();
        small.add(region(0, FRAME_BYTES, 0)).unwrap();
        small.add(region(FRAME_BYTES, FRAME_BYTES, 0)).unwrap();
        let small_plan = small.plan();
        let arena = MemArena::<4, 4, 32>::from_plan(&small_plan).expect("two chunks");
        assert_eq!(arena.free_frames_on(NodeId(0)), 2);
        arena.assert_invariants();
    }

    #[test]
    fn alloc_frame_refills_from_the_cpu_node_and_frees_into_cache() {
        let mut arena = arena_2nodes_2cpus();
        let f0 = arena.alloc_frame(0).expect("node 0 has frames");
        let f1 = arena.alloc_frame(0).expect("second frame");
        // Refill batch = K/4 = 8: the first miss takes 8 frames and hands the
        // top one over; the second alloc is served by the cache. Both frames
        // come from node 0's span at frame 0.
        assert!(
            f0 < 16384 && f1 < 16384,
            "frames must come from the cpu's node"
        );
        assert_eq!(arena.free_frames_on(NodeId(0)), 16384 - 8);
        let stats = arena.stats(0).expect("cpu exists");
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.refills, 1);
        assert_eq!(stats.hits, 1);

        // Free both: they land in cpu 0's cache (no buddy free yet).
        arena.free_frame(0, f0).unwrap();
        arena.free_frame(0, f1).unwrap();
        assert_eq!(
            arena.free_frames_on(NodeId(0)),
            16384 - 8,
            "cached frees never reach the buddy"
        );
        // The next alloc is a cache hit (LIFO: f1 first).
        let again = arena.alloc_frame(0).expect("cache hit");
        assert_eq!(again, f1);
        assert_eq!(arena.stats(0).expect("cpu exists").hits, 2);
        arena.assert_invariants();
    }

    #[test]
    fn full_cache_drains_half_to_the_buddy() {
        let mut arena = arena_2nodes_2cpus();
        arena.set_refill_batch(4);
        // 33 allocs = 9 refill cycles of batch 4 (36 frames taken), leaving a
        // stack of 32 after the 33rd is handed out. Freeing 33 frames then
        // overflows the stack: the last free sees it full and drains half.
        let mut taken = BlockLog::new();
        for _ in 0..33 {
            taken.push(arena.alloc_frame(0).expect("plenty of frames"));
        }
        let stats = arena.stats(0).expect("cpu exists");
        assert_eq!(stats.misses, 9, "refill batch 4 over 33 allocs");
        assert_eq!(stats.hits, 24);
        for f in taken.iter() {
            arena
                .free_frame(0, *f)
                .expect("legitimately allocated frame");
        }
        // Free #33 found the stack full (K) and returned K/2 frames to the buddy.
        assert_eq!(arena.stats(0).expect("cpu exists").drains, 1);
        assert_eq!(
            arena.free_frames_on(NodeId(0)),
            16384 - 36 + 16,
            "only the drained half reached the buddy"
        );
        arena.assert_invariants();
    }

    #[test]
    fn cross_node_free_skips_the_cache() {
        let mut arena = arena_2nodes_2cpus();
        // cpu 0 frees a node-1 frame: it returns straight to node 1's buddy.
        let f = arena.alloc_frame(1).expect("node 1 frame");
        let node1_before = arena.free_frames_on(NodeId(1));
        arena
            .free_frame(0, f)
            .expect("foreign frame freed directly");
        assert_eq!(arena.free_frames_on(NodeId(1)), node1_before + 1);
        assert_eq!(arena.stats(0).expect("cpu exists").hits, 0);
        arena.assert_invariants();
    }

    #[test]
    fn high_orders_bypass_the_cache() {
        let mut arena = arena_2nodes_2cpus();
        let before = arena.free_frames_on(NodeId(0));
        let f = arena.alloc_order(0, 3).expect("8-frame block");
        assert_eq!(arena.free_frames_on(NodeId(0)), before - 8);
        arena.free_order(0, f, 3).expect("block freed");
        assert_eq!(arena.free_frames_on(NodeId(0)), before);
        assert_eq!(arena.stats(0).expect("cpu exists").hits, 0);
        arena.assert_invariants();
    }

    #[test]
    fn binding_and_cpu_bounds_are_deterministic_refusals() {
        let mut arena = arena_2nodes_2cpus();
        assert_eq!(
            arena.bind_cpu(2, NodeId(0)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(2))
        );
        assert_eq!(
            arena.bind_cpu(0, NodeId(7)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(7))
        );
        assert_eq!(
            arena.alloc_frame(5),
            Err(ARGUMENT_INVALID_FIELD.with_detail(5))
        );
        assert_eq!(arena.stats(2), None);
        // An unbound CPU has no node to draw from.
        let mut unbound = arena_2nodes_2cpus();
        unbound.cpu_node[0] = None;
        assert_eq!(
            unbound.alloc_frame(0),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
    }

    #[test]
    fn exhausted_node_refuses_with_zero_detail() {
        let mut map = RegionMap::<4>::new();
        map.add(region(0, 4 * FRAME_BYTES, 0)).unwrap();
        let plan = map.plan();
        let mut arena = MemArena::<2, 1, 32>::from_plan(&plan).expect("one chunk");
        arena.bind_cpu(0, NodeId(0)).expect("node exists");
        while arena.alloc_frame(0).is_ok() {}
        assert_eq!(arena.free_frames_on(NodeId(0)), 0);
        assert_eq!(
            arena.alloc_frame(0),
            Err(RESOURCE_OUT_OF_MEMORY.with_detail(0))
        );
        arena.assert_invariants();
    }

    #[test]
    fn same_sequence_allocates_identical_frames() {
        // Determinism (I6): two fresh arenas replaying the same operations
        // hand out identical frame numbers.
        let run = || {
            let mut arena = arena_2nodes_2cpus();
            let mut frames = BlockLog::new();
            for _ in 0..50 {
                frames.push(arena.alloc_frame(0).expect("plenty"));
            }
            for f in frames.iter().take(50).copied() {
                arena.free_frame(0, f).expect("allocated above");
            }
            for _ in 0..50 {
                frames.push(arena.alloc_frame(0).expect("plenty"));
            }
            frames
        };
        let a = run();
        let b = run();
        assert_eq!(a.buf[..a.len], b.buf[..b.len]);
    }

    #[test]
    fn double_free_after_drain_or_cross_node_free_is_refused() {
        // Reproduces the drain_half aliasing scenario: alloc -> free (cached) ->
        // drain_half returns frame to buddy -> second free must be refused.
        let mut arena = arena_2nodes_2cpus();
        arena.set_refill_batch(4);
        let mut taken = BlockLog::new();
        for _ in 0..33 {
            taken.push(arena.alloc_frame(0).expect("plenty of frames"));
        }
        // Freeing 33 frames triggers drain_half on the 33rd, returning the LIFO
        // top 16 frames (taken[16..32]) back to the buddy.
        for &f in taken.iter() {
            arena.free_frame(0, f).unwrap();
        }
        assert_eq!(arena.stats(0).unwrap().drains, 1);
        let drained_frame = taken.buf[31];
        assert_eq!(
            arena.free_frame(0, drained_frame),
            Err(INTERNAL_CORRUPT_STATE.with_detail(drained_frame as u32)),
            "a frame already drained back to the buddy must not be re-cached"
        );

        // Cross-node free returns the frame straight to node 0's buddy; freeing
        // it again on cpu 0 (local node) must also be refused.
        let f = arena.alloc_frame(0).unwrap();
        arena.free_frame(1, f).unwrap();
        assert_eq!(
            arena.free_frame(0, f),
            Err(INTERNAL_CORRUPT_STATE.with_detail(f as u32))
        );
        arena.assert_invariants();
    }

    #[test]
    fn never_allocated_padding_and_cross_cpu_cached_frees_are_refused() {
        // Non-power-of-two span of 5 frames (padded to 8: frames 5, 6, 7 are padding).
        let mut map = RegionMap::<4>::new();
        map.add(region(0, 5 * FRAME_BYTES, 0)).unwrap();
        let plan = map.plan();
        let mut arena = MemArena::<2, 2, 4>::from_plan(&plan).unwrap();
        arena.bind_cpu(0, NodeId(0)).unwrap();
        arena.bind_cpu(1, NodeId(0)).unwrap();
        arena.set_refill_batch(1);

        // Never-allocated real frame and padding frame are both refused.
        assert_eq!(
            arena.free_frame(0, 0),
            Err(INTERNAL_CORRUPT_STATE.with_detail(0))
        );
        assert_eq!(
            arena.free_frame(0, 5),
            Err(INTERNAL_CORRUPT_STATE.with_detail(5))
        );

        // Fill cpu 0's cache completely (cap 4), then attempt a duplicate free
        // of an already-cached frame: must refuse without draining.
        let mut taken = [0u64; 4];
        for slot in &mut taken {
            *slot = arena.alloc_frame(0).unwrap();
        }
        for &f in &taken {
            arena.free_frame(0, f).unwrap();
        }
        assert_eq!(arena.stats(0).unwrap().drains, 0);
        assert_eq!(
            arena.free_frame(0, taken[3]),
            Err(INTERNAL_CORRUPT_STATE.with_detail(taken[3] as u32))
        );
        assert_eq!(
            arena.stats(0).unwrap().drains,
            0,
            "refused duplicate free must not drain the cache"
        );
        // Cross-CPU duplicate free of a frame sitting in cpu 0's cache is refused.
        assert_eq!(
            arena.free_frame(1, taken[0]),
            Err(INTERNAL_CORRUPT_STATE.with_detail(taken[0] as u32))
        );
        arena.assert_invariants();
    }

    #[test]
    fn init_from_plan_populates_empty_arena_in_place() {
        let mut map = RegionMap::<4>::new();
        map.add(region(0, 64 * FRAME_BYTES, 0)).unwrap();
        let plan = map.plan();
        let mut arena = MemArena::<2, 1, 16>::empty();
        assert_eq!(arena.free_frames_on(NodeId(0)), 0);
        arena.init_from_plan(&plan).expect("fits");
        arena.bind_cpu(0, NodeId(0)).expect("node 0 exists");
        assert_eq!(arena.free_frames_on(NodeId(0)), 64);
        let f = arena.alloc_frame(0).expect("frame");
        arena.free_frame(0, f).expect("return");
        arena.assert_invariants();
    }

    /// Fixed-capacity log of frames; the tests stay allocation-free in
    /// `no_std` (the crate links no allocator, not even under `cfg(test)`).
    struct BlockLog {
        buf: [u64; 256],
        len: usize,
    }
    impl BlockLog {
        const fn new() -> Self {
            Self {
                buf: [0; 256],
                len: 0,
            }
        }
        fn push(&mut self, v: u64) {
            self.buf[self.len] = v;
            self.len += 1;
        }
        fn iter(&self) -> core::slice::Iter<'_, u64> {
            self.buf[..self.len].iter()
        }
    }
}
