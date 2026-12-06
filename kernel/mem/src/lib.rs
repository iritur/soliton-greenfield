//! Memory: frames, memory objects and accounts.
//!
//! Owns: the frame allocator (per-CPU caches over a buddy allocator), memory
//! objects and address regions, copy-on-write children, the pager protocol,
//! huge-page policy, and the per-component memory accounts.
//!
//! Must not: touch page tables or the TLB — that is `sol-arch`. Device and user
//! memory is untyped and reachable only through cursor types that never form a
//! reference (ADR-008).
//! Status: M1 1.4 in progress — the allocator (region map, per-node buddies,
//! per-CPU caches) is implemented as pure logic over frame numbers; page-table
//! integration, the pager protocol and huge-page promotion arrive with the
//! `sol-arch` wave (`docs/plan/21-roadmap.md`).

#![no_std]

// Tests format assert messages; the crate itself stays `core`-only.
#[cfg(test)]
extern crate std;

mod account;
mod buddy;
mod cache;
mod object;
mod own;
mod region;

pub use account::{
    AccountId, AccountLimits, FrameCredit, MemoryAccount, ObjectCredit, PinnedCredit, Usage,
};
pub use buddy::{BUDDY_ORDER_CAP, NodeBuddy};
pub use cache::{CacheStats, MemArena};
pub use object::{Backing, CowState, MemoryObject, ObjectId, PagerId};
pub use own::{MappedPages, PinnedFrames, VirtRange};
pub use region::{
    FRAME_BYTES, FRAME_SHIFT, FrameRange, NodeId, NodeSpan, RegionEntry, RegionKind, RegionMap,
    RegionPlan,
};
