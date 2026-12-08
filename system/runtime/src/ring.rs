// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Safe `&[AtomicU8]` SPSC ring wrapper over `sol_abi::wire` (ADR-004, §3.4).
//!
//! All shared-memory bytes stay behind `&[AtomicU8]` and `&RingHeader` — zero
//! `unsafe`, zero plain `&[u8]` references into peer-writable shared memory,
//! and zero locks in shared memory. Every access re-validates the untrusted
//! header against the geometry and epoch observed at [`Ring::attach`]:
//! - mutated magic, geometry, or lapped cursors fail closed with
//!   `ARGUMENT_INVALID_FIELD`;
//! - a bumped epoch fails closed with `PEER_RESTARTED`;
//! - full queues fail locally with `RESOURCE_RING_FULL`;
//! - entries are always copied into caller-owned private buffers before
//!   validation ("copy the entry out, then validate");
//! - doorbells ring only when the consumer armed `NEED_WAKEUP` behind the
//!   §3.4 Dekker `SeqCst` handshake.

use core::sync::atomic::{AtomicU8, Ordering};
use sol_abi::wire::{
    MAX_CAPACITY_POW2, MAX_ENTRY_BYTES_POW2, MIN_CAPACITY_POW2, MIN_ENTRY_BYTES_POW2, NEED_WAKEUP,
    RING_MAGIC, RingHeader, RingLayout, epoch_valid,
};
use sol_abi::{ARGUMENT_INVALID_FIELD, PEER_RESTARTED, RESOURCE_RING_FULL, SolError};

/// Byte offset of `RingHeader::magic`, carried in `ARGUMENT_INVALID_FIELD.detail`.
pub const MAGIC_OFFSET: u32 = 0;
/// Byte offset of `RingHeader::capacity_pow2`.
pub const CAPACITY_OFFSET: u32 = 4;
/// Byte offset of `RingHeader::entry_bytes_pow2`.
pub const ENTRY_BYTES_OFFSET: u32 = 8;
/// Byte offset of `RingHeader::producer`.
pub const PRODUCER_OFFSET: u32 = 64;
/// Byte offset of `RingHeader::consumer`.
pub const CONSUMER_OFFSET: u32 = 128;

const _: () = assert!(core::mem::offset_of!(RingHeader, magic) as u32 == MAGIC_OFFSET);
const _: () = assert!(core::mem::offset_of!(RingHeader, capacity_pow2) as u32 == CAPACITY_OFFSET);
const _: () =
    assert!(core::mem::offset_of!(RingHeader, entry_bytes_pow2) as u32 == ENTRY_BYTES_OFFSET);
const _: () = assert!(core::mem::offset_of!(RingHeader, producer) as u32 == PRODUCER_OFFSET);
const _: () = assert!(core::mem::offset_of!(RingHeader, consumer) as u32 == CONSUMER_OFFSET);

/// Encode `RESOURCE_RING_FULL` with `layout.capacity()` saturated to `u32::MAX`
/// so `MAX_CAPACITY_POW2 == 32` (`1u64 << 32`) never truncates to `0`.
const fn ring_full_error(layout: RingLayout) -> SolError {
    let cap = layout.capacity();
    let detail = if cap > u32::MAX as u64 {
        u32::MAX
    } else {
        cap as u32
    };
    RESOURCE_RING_FULL.with_detail(detail)
}

/// Validate that `region` is at least `layout.capacity() * layout.entry_bytes()`.
fn check_region_len(region: &[AtomicU8], layout: RingLayout) -> Result<(), SolError> {
    let needed = layout
        .capacity()
        .checked_mul(layout.entry_bytes())
        .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))?;
    if u64::try_from(region.len()).is_ok_and(|have| have >= needed) {
        Ok(())
    } else {
        Err(ARGUMENT_INVALID_FIELD.with_detail(needed.min(u64::from(u32::MAX)) as u32))
    }
}

/// Read-only validated user-space SPSC ring view over borrowed shared-memory
/// header and `&[AtomicU8]` entry region (`sol_abi::wire`).
///
/// Mutating operations are restricted to the exclusive `&mut self`
/// [`RingProducer`] and [`RingConsumer`] endpoints so safe Rust statically
/// enforces the SPSC invariant and tracks each endpoint's private cursor.
pub struct Ring<'a> {
    header: &'a RingHeader,
    region: &'a [AtomicU8],
    layout: RingLayout,
    epoch: u32,
}

impl core::fmt::Debug for Ring<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ring")
            .field("layout", &self.layout)
            .field("epoch", &self.epoch)
            .field("region_len", &self.region.len())
            .finish()
    }
}

impl<'a> Ring<'a> {
    /// Attach to a shared-memory ring header and entry region, returning the
    /// validated view along with the `(producer, consumer)` cursors observed at
    /// attach time.
    fn attach_with_cursors(
        header: &'a RingHeader,
        region: &'a [AtomicU8],
    ) -> Result<(Self, u64, u64), SolError> {
        if header.magic.load(Ordering::Relaxed) != RING_MAGIC {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAGIC_OFFSET));
        }
        let capacity_pow2 = header.capacity_pow2.load(Ordering::Relaxed);
        if !(MIN_CAPACITY_POW2..=MAX_CAPACITY_POW2).contains(&capacity_pow2) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET));
        }
        let entry_bytes_pow2 = header.entry_bytes_pow2.load(Ordering::Relaxed);
        if !(MIN_ENTRY_BYTES_POW2..=MAX_ENTRY_BYTES_POW2).contains(&entry_bytes_pow2) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(ENTRY_BYTES_OFFSET));
        }
        let layout = RingLayout::from_pows(capacity_pow2, entry_bytes_pow2)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))?;
        let producer = header.load_producer(Ordering::Relaxed);
        let consumer = header.load_consumer(Ordering::Relaxed);
        if !layout.distance_ok(producer, consumer) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        check_region_len(region, layout)?;
        let epoch = header.load_epoch(Ordering::Acquire);
        Ok((
            Self {
                header,
                region,
                layout,
                epoch,
            },
            producer,
            consumer,
        ))
    }

    /// Attach a read-only inspection view to a shared-memory ring header and
    /// entry region, validating magic, geometry, cursor coherence, and region
    /// size before recording the ring's immutable identity `(layout, epoch)`.
    ///
    /// # Errors
    ///
    /// Returns `ARGUMENT_INVALID_FIELD` if the header fails validation or if
    /// `region` is shorter than `capacity * entry_bytes`.
    pub fn attach(header: &'a RingHeader, region: &'a [AtomicU8]) -> Result<Self, SolError> {
        Self::attach_with_cursors(header, region).map(|(ring, _, _)| ring)
    }

    /// Re-validate untrusted header magic, epoch, and geometry against our
    /// recorded identity.
    fn validate_header(&self) -> Result<(), SolError> {
        if self.header.magic.load(Ordering::Relaxed) != RING_MAGIC {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAGIC_OFFSET));
        }
        let current_epoch = self.header.load_epoch(Ordering::Acquire);
        if !epoch_valid(current_epoch, self.epoch) {
            return Err(PEER_RESTARTED.with_detail(current_epoch));
        }
        let cap_pow2 = u64::from(self.header.capacity_pow2.load(Ordering::Relaxed));
        if cap_pow2 > u64::from(MAX_CAPACITY_POW2) || (1u64 << cap_pow2) != self.layout.capacity() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET));
        }
        let bytes_pow2 = u64::from(self.header.entry_bytes_pow2.load(Ordering::Relaxed));
        if bytes_pow2 > u64::from(MAX_ENTRY_BYTES_POW2)
            || (1u64 << bytes_pow2) != self.layout.entry_bytes()
        {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(ENTRY_BYTES_OFFSET));
        }
        Ok(())
    }

    /// Re-validate the untrusted shared header and cursor distance against our
    /// recorded identity.
    fn validate_now(&self) -> Result<(), SolError> {
        self.validate_header()?;
        let producer = self.header.load_producer(Ordering::Relaxed);
        let consumer = self.header.load_consumer(Ordering::Relaxed);
        if !self.layout.distance_ok(producer, consumer) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        Ok(())
    }

    /// Borrow the underlying shared-memory header.
    #[must_use]
    pub const fn header(&self) -> &'a RingHeader {
        self.header
    }

    /// Borrow the underlying `&[AtomicU8]` entry region.
    #[must_use]
    pub const fn region(&self) -> &'a [AtomicU8] {
        self.region
    }

    /// Decoded ring geometry captured at [`Ring::attach`].
    #[must_use]
    pub const fn layout(&self) -> RingLayout {
        self.layout
    }

    /// Ring epoch captured at [`Ring::attach`].
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Ring capacity in entries.
    #[must_use]
    pub const fn capacity(&self) -> u64 {
        self.layout.capacity()
    }

    /// Fixed byte length of one ring entry.
    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.layout.entry_bytes() as usize
    }

    /// Number of entries currently queued in the ring.
    pub fn pending(&self) -> Result<u64, SolError> {
        self.validate_now()?;
        let producer = self.header.load_producer(Ordering::Acquire);
        let consumer = self.header.load_consumer(Ordering::Acquire);
        let distance = RingLayout::distance(producer, consumer);
        if distance > self.layout.capacity() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        Ok(distance)
    }

    /// `true` iff no entries are waiting to be retired.
    pub fn is_empty(&self) -> Result<bool, SolError> {
        Ok(self.pending()? == 0)
    }

    /// `true` iff every slot is occupied.
    pub fn is_full(&self) -> Result<bool, SolError> {
        Ok(self.pending()? == self.layout.capacity())
    }

    /// Producer side (crate-internal): verify the shared producer cursor has
    /// not been tampered with relative to `*local_producer`, write `entry` into
    /// the next free slot, publish with `Release`, advance `*local_producer`,
    /// and return `true` iff `NEED_WAKEUP` was armed.
    pub(crate) fn publish_local(
        &self,
        local_producer: &mut u64,
        entry: &[u8],
    ) -> Result<bool, SolError> {
        self.validate_header()?;
        let shared_producer = self.header.load_producer(Ordering::Relaxed);
        if shared_producer != *local_producer {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET));
        }
        let consumer = self.header.load_consumer(Ordering::Acquire);
        let producer = *local_producer;
        let distance = RingLayout::distance(producer, consumer);
        if distance > self.layout.capacity() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let expected = self.entry_bytes();
        if entry.len() != expected {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(expected as u32));
        }
        if distance == self.layout.capacity() {
            return Err(ring_full_error(self.layout));
        }
        let offset = self
            .layout
            .byte_offset(producer)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET))?;
        let end = offset
            .checked_add(expected)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET))?;
        let slot = self
            .region
            .get(offset..end)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET))?;

        // Relaxed per-byte writes ordered by the Release producer store below.
        for (cell, byte) in slot.iter().zip(entry.iter()) {
            cell.store(*byte, Ordering::Relaxed);
        }
        let next_producer = producer.wrapping_add(1);
        self.header.store_producer(next_producer, Ordering::Release);
        *local_producer = next_producer;

        // Dekker handshake: SeqCst fence + atomic clear of NEED_WAKEUP.
        Ok(self.header.request_doorbell())
    }

    /// Consumer side (crate-internal): verify the shared consumer cursor has
    /// not been tampered with relative to `*local_consumer`, copy the oldest
    /// entry out of shared `&[AtomicU8]` into private buffer `dst`, then retire
    /// the slot with `Release` and advance `*local_consumer`.
    pub(crate) fn retire_local(
        &self,
        local_consumer: &mut u64,
        dst: &mut [u8],
    ) -> Result<Option<usize>, SolError> {
        self.validate_header()?;
        let shared_consumer = self.header.load_consumer(Ordering::Relaxed);
        if shared_consumer != *local_consumer {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let producer = self.header.load_producer(Ordering::Acquire);
        let consumer = *local_consumer;
        let distance = RingLayout::distance(producer, consumer);
        if distance > self.layout.capacity() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let expected = self.entry_bytes();
        if dst.len() < expected {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(expected as u32));
        }
        if distance == 0 {
            return Ok(None);
        }
        if self
            .layout
            .copy_entry_out(self.region, consumer, producer, dst)
            .is_none()
        {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET));
        }
        let next_consumer = consumer.wrapping_add(1);
        self.header.store_consumer(next_consumer, Ordering::Release);
        *local_consumer = next_consumer;
        Ok(Some(expected))
    }

    /// Consumer side (crate-internal): validate header and local cursor before
    /// arming `NEED_WAKEUP`, issue the `SeqCst` fence, and re-check the
    /// producer cursor with `Acquire` (§3.4 Dekker lost-wake-up guard).
    pub(crate) fn arm_and_recheck_local(&self, local_consumer: u64) -> Result<u64, SolError> {
        self.validate_header()?;
        if self.header.load_consumer(Ordering::Relaxed) != local_consumer {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let pre_producer = self.header.load_producer(Ordering::Acquire);
        if !self.layout.distance_ok(pre_producer, local_consumer) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        self.header.arm_need_wakeup();
        if self.header.load_consumer(Ordering::Relaxed) != local_consumer {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let producer = self.header.load_producer(Ordering::Acquire);
        let distance = RingLayout::distance(producer, local_consumer);
        if distance > self.layout.capacity() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        Ok(distance)
    }

    /// Consumer side (crate-internal): validate header and local cursor before
    /// clearing `NEED_WAKEUP`.
    pub(crate) fn disarm_local(&self, local_consumer: u64) -> Result<bool, SolError> {
        self.validate_header()?;
        if self.header.load_consumer(Ordering::Relaxed) != local_consumer {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        let producer = self.header.load_producer(Ordering::Acquire);
        if !self.layout.distance_ok(producer, local_consumer) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET));
        }
        Ok(self.header.flags.fetch_and(!NEED_WAKEUP, Ordering::Release) & NEED_WAKEUP != 0)
    }
}

/// Exclusive SPSC producer handle over a [`Ring`].
///
/// Non-`Copy`, non-`Clone`, with `&mut self` on publishing methods so Rust's
/// borrow checker enforces single-producer access statically. Tracks a private
/// `local_producer` cursor captured at attach and fails closed if a hostile
/// peer tampers with the shared producer cursor.
pub struct RingProducer<'a> {
    ring: Ring<'a>,
    local_producer: u64,
}

impl<'a> RingProducer<'a> {
    /// Attach as the single producer of a shared-memory ring.
    pub fn attach(header: &'a RingHeader, region: &'a [AtomicU8]) -> Result<Self, SolError> {
        let (ring, local_producer, _) = Ring::attach_with_cursors(header, region)?;
        Ok(Self {
            ring,
            local_producer,
        })
    }

    /// Decoded ring geometry.
    #[must_use]
    pub const fn layout(&self) -> RingLayout {
        self.ring.layout()
    }

    /// Ring epoch captured at attach.
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.ring.epoch()
    }

    /// Entry size in bytes.
    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.ring.entry_bytes()
    }

    /// Capacity in entries.
    #[must_use]
    pub const fn capacity(&self) -> u64 {
        self.ring.capacity()
    }

    /// Publish one entry; returns `true` iff a doorbell is owed.
    ///
    /// # Errors
    ///
    /// - `PEER_RESTARTED` if the header epoch moved.
    /// - `ARGUMENT_INVALID_FIELD` if the header was corrupted, the shared
    ///   producer cursor diverged from this producer's private cursor, cursors
    ///   lapped, or `entry.len() != self.entry_bytes()`.
    /// - `RESOURCE_RING_FULL` if the ring has no free slot.
    pub fn publish(&mut self, entry: &[u8]) -> Result<bool, SolError> {
        self.ring.publish_local(&mut self.local_producer, entry)
    }

    /// Publish one entry and call `doorbell` only when `NEED_WAKEUP` was set
    /// (§3.4 rule six). Returns whether the doorbell ran.
    pub fn publish_and_notify<F>(&mut self, entry: &[u8], doorbell: F) -> Result<bool, SolError>
    where
        F: FnOnce() -> Result<(), SolError>,
    {
        let should_ring = self.publish(entry)?;
        if should_ring {
            doorbell()?;
        }
        Ok(should_ring)
    }
}

/// Exclusive SPSC consumer handle over a [`Ring`].
///
/// Non-`Copy`, non-`Clone`, with `&mut self` on retiring methods so Rust's
/// borrow checker enforces single-consumer access statically. Tracks a private
/// `local_consumer` cursor captured at attach and fails closed if a hostile
/// peer tampers with the shared consumer cursor.
pub struct RingConsumer<'a> {
    ring: Ring<'a>,
    local_consumer: u64,
}

impl<'a> RingConsumer<'a> {
    /// Attach as the single consumer of a shared-memory ring.
    pub fn attach(header: &'a RingHeader, region: &'a [AtomicU8]) -> Result<Self, SolError> {
        let (ring, _, local_consumer) = Ring::attach_with_cursors(header, region)?;
        Ok(Self {
            ring,
            local_consumer,
        })
    }

    /// Decoded ring geometry.
    #[must_use]
    pub const fn layout(&self) -> RingLayout {
        self.ring.layout()
    }

    /// Ring epoch captured at attach.
    #[must_use]
    pub const fn epoch(&self) -> u32 {
        self.ring.epoch()
    }

    /// Entry size in bytes.
    #[must_use]
    pub const fn entry_bytes(&self) -> usize {
        self.ring.entry_bytes()
    }

    /// Capacity in entries.
    #[must_use]
    pub const fn capacity(&self) -> u64 {
        self.ring.capacity()
    }

    /// Copy the oldest entry into `dst` and retire it.
    ///
    /// # Errors
    ///
    /// - `PEER_RESTARTED` if the header epoch moved.
    /// - `ARGUMENT_INVALID_FIELD` if the header was corrupted, the shared
    ///   consumer cursor diverged from this consumer's private cursor, `dst`
    ///   is shorter than one entry, or cursors became incoherent mid-read.
    pub fn retire(&mut self, dst: &mut [u8]) -> Result<Option<usize>, SolError> {
        self.ring.retire_local(&mut self.local_consumer, dst)
    }

    /// Copy out, retire, and validate the private copy in `dst`.
    ///
    /// Because the slot is retired before validation runs, a malformed peer
    /// entry returns the validator's error without wedging entries behind it
    /// (§3.4 rule one).
    pub fn retire_validated<T, F>(
        &mut self,
        dst: &mut [u8],
        validate: F,
    ) -> Result<Option<T>, SolError>
    where
        F: FnOnce(&[u8]) -> Result<T, SolError>,
    {
        match self.retire(dst)? {
            None => Ok(None),
            Some(len) => validate(&dst[..len]).map(Some),
        }
    }

    /// Arm `NEED_WAKEUP`, fence, and re-check pending entry count.
    pub fn arm_and_recheck(&mut self) -> Result<u64, SolError> {
        self.ring.arm_and_recheck_local(self.local_consumer)
    }

    /// Withdraw a previously armed `NEED_WAKEUP` after validating the header
    /// and local cursor.
    pub fn disarm(&mut self) -> Result<bool, SolError> {
        self.ring.disarm_local(self.local_consumer)
    }
}

impl core::fmt::Debug for RingProducer<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RingProducer").field(&self.ring).finish()
    }
}

impl core::fmt::Debug for RingConsumer<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RingConsumer").field(&self.ring).finish()
    }
}

/// Owned host-side ring storage (`RingHeader` + `Box<[AtomicU8]>`), enabling
/// zero-`unsafe` host tests and in-process SPSC channels (Principle P4).
pub struct RingStorage {
    header: RingHeader,
    region: Box<[AtomicU8]>,
}

impl core::fmt::Debug for RingStorage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RingStorage")
            .field("epoch", &self.header.load_epoch(Ordering::Relaxed))
            .field("region_len", &self.region.len())
            .finish()
    }
}

impl RingStorage {
    /// Allocate a fresh zeroed ring with `1 << capacity_pow2` entries of
    /// `1 << entry_bytes_pow2` bytes stamped with `epoch`.
    ///
    /// # Errors
    ///
    /// Returns `ARGUMENT_INVALID_FIELD` if either power-of-two is outside the
    /// ABI's closed range or the total byte size overflows `usize`.
    pub fn new(capacity_pow2: u32, entry_bytes_pow2: u32, epoch: u32) -> Result<Self, SolError> {
        if !(MIN_CAPACITY_POW2..=MAX_CAPACITY_POW2).contains(&capacity_pow2) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET));
        }
        if !(MIN_ENTRY_BYTES_POW2..=MAX_ENTRY_BYTES_POW2).contains(&entry_bytes_pow2) {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(ENTRY_BYTES_OFFSET));
        }
        let layout = RingLayout::from_pows(capacity_pow2, entry_bytes_pow2)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))?;
        let total = layout
            .capacity()
            .checked_mul(layout.entry_bytes())
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))?;
        let region: Vec<AtomicU8> = (0..total).map(|_| AtomicU8::new(0)).collect();
        Ok(Self {
            header: RingHeader::new(capacity_pow2, entry_bytes_pow2, epoch),
            region: region.into_boxed_slice(),
        })
    }

    /// Borrow the underlying header.
    #[must_use]
    pub const fn header(&self) -> &RingHeader {
        &self.header
    }

    /// Borrow the underlying `&[AtomicU8]` entry region.
    #[must_use]
    pub fn region(&self) -> &[AtomicU8] {
        &self.region
    }

    /// Attach a [`Ring`] view to this storage.
    pub fn as_ring(&self) -> Result<Ring<'_>, SolError> {
        Ring::attach(&self.header, &self.region)
    }

    /// Split into one exclusive [`RingProducer`] and one exclusive
    /// [`RingConsumer`]. Taking `&mut self` ensures only one producer/consumer
    /// pair can be live for this storage at a time.
    pub fn split(&mut self) -> Result<(RingProducer<'_>, RingConsumer<'_>), SolError> {
        let producer = RingProducer::attach(&self.header, &self.region)?;
        let consumer = RingConsumer::attach(&self.header, &self.region)?;
        Ok((producer, consumer))
    }

    /// Advance the ring's epoch (simulating a peer restart) and return the new
    /// epoch value.
    pub fn bump_epoch(&self) -> u32 {
        self.header.bump_epoch()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use sol_abi::{ARGUMENT_UNKNOWN_OPCODE, DOMAIN_ARGUMENT, DOMAIN_PEER, DOMAIN_RESOURCE};
    use std::sync::Barrier;

    #[test]
    fn attach_validates_magic_geometry_cursors_and_region_length() {
        let storage = RingStorage::new(2, 5, 7).expect("4 x 32 ring");
        let ring = storage.as_ring().expect("fresh ring attaches");
        assert_eq!(ring.capacity(), 4);
        assert_eq!(ring.entry_bytes(), 32);
        assert_eq!(ring.epoch(), 7);
        assert!(ring.is_empty().expect("empty"));
        assert!(!ring.is_full().expect("not full"));

        // Invalid geometry rejected by RingStorage::new without panicking.
        assert_eq!(
            RingStorage::new(0, 5, 1).err(),
            Some(ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))
        );
        assert_eq!(
            RingStorage::new(2, 4, 1).err(),
            Some(ARGUMENT_INVALID_FIELD.with_detail(ENTRY_BYTES_OFFSET))
        );

        // Short region refused at attach.
        let short_region: Vec<AtomicU8> = (0..64).map(|_| AtomicU8::new(0)).collect();
        let err = Ring::attach(storage.header(), &short_region).expect_err("short region");
        assert_eq!(err.domain, DOMAIN_ARGUMENT);
        assert_eq!(err.code, ARGUMENT_INVALID_FIELD.code);
        assert_eq!(err.detail, 128);

        // Bad magic refused.
        let bad_magic = RingHeader::new(1, 5, 1);
        bad_magic.magic.store(0, Ordering::Relaxed);
        let region: Vec<AtomicU8> = (0..64).map(|_| AtomicU8::new(0)).collect();
        assert_eq!(
            Ring::attach(&bad_magic, &region).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(MAGIC_OFFSET)
        );

        // Lapped cursors refused.
        let lapped = RingHeader::new(1, 5, 1);
        lapped.store_producer(5, Ordering::Release);
        lapped.store_consumer(0, Ordering::Release);
        assert_eq!(
            Ring::attach(&lapped, &region).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET)
        );
    }

    #[test]
    fn publish_retire_fifo_wrap_and_full_refusal() {
        let mut storage = RingStorage::new(2, 5, 1).expect("4 x 32");
        let (mut prod, mut cons) = storage.split().expect("split");

        // Empty ring returns Ok(None).
        let mut dst = [0u8; 32];
        assert_eq!(cons.retire(&mut dst), Ok(None));

        // Wrong entry length on publish and short dst on retire are refused.
        assert_eq!(
            prod.publish(&[0xAA; 16]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(32))
        );
        let mut short = [0u8; 16];
        assert_eq!(
            cons.retire(&mut short),
            Err(ARGUMENT_INVALID_FIELD.with_detail(32))
        );

        // Fill all 4 slots; 5th fails with RESOURCE_RING_FULL.
        for i in 0u8..4 {
            let entry = [i + 1; 32];
            assert_eq!(prod.publish(&entry), Ok(false), "no doorbell without arm");
        }
        let err = prod.publish(&[0xFF; 32]).expect_err("full ring");
        assert_eq!(err.domain, DOMAIN_RESOURCE);
        assert_eq!(err.code, RESOURCE_RING_FULL.code);
        assert_eq!(err.detail, 4);

        // Drain 2, wrap 2 more, drain remaining 4 in strict FIFO order.
        for expected in 1u8..=2 {
            assert_eq!(cons.retire(&mut dst), Ok(Some(32)));
            assert_eq!(dst, [expected; 32]);
        }
        for next in 5u8..=6 {
            assert_eq!(prod.publish(&[next; 32]), Ok(false));
        }
        for expected in 3u8..=6 {
            assert_eq!(cons.retire(&mut dst), Ok(Some(32)));
            assert_eq!(dst, [expected; 32]);
        }
        assert_eq!(cons.retire(&mut dst), Ok(None));
    }

    #[test]
    fn epoch_bump_and_wrap_reject_stale_ring_views() {
        let storage = RingStorage::new(1, 5, u32::MAX).expect("ring");
        let ring = storage.as_ring().expect("attach view at u32::MAX");
        let mut stale_prod =
            RingProducer::attach(storage.header(), storage.region()).expect("attach prod");
        let mut stale_cons =
            RingConsumer::attach(storage.header(), storage.region()).expect("attach cons");
        assert_eq!(ring.epoch(), u32::MAX);
        assert_eq!(stale_prod.epoch(), u32::MAX);
        assert_eq!(stale_cons.epoch(), u32::MAX);

        // Wrap u32::MAX -> 0: stale endpoints and view must see PEER_RESTARTED(0).
        let new_epoch = storage.bump_epoch();
        assert_eq!(new_epoch, 0);

        assert_eq!(ring.pending(), Err(PEER_RESTARTED.with_detail(0)));
        let err = stale_prod
            .publish(&[1u8; 32])
            .expect_err("stale after wrap");
        assert_eq!(err.domain, DOMAIN_PEER);
        assert_eq!(err.code, PEER_RESTARTED.code);
        assert_eq!(err.detail, 0);

        let mut dst = [0u8; 32];
        assert_eq!(
            stale_cons.retire(&mut dst),
            Err(PEER_RESTARTED.with_detail(0))
        );

        // Re-attaching picks up the new epoch and succeeds.
        let mut fresh_prod =
            RingProducer::attach(storage.header(), storage.region()).expect("re-attach prod");
        assert_eq!(fresh_prod.epoch(), 0);
        assert_eq!(fresh_prod.publish(&[0x55; 32]), Ok(false));
    }

    #[test]
    fn post_attach_header_tampering_fails_closed() {
        let storage = RingStorage::new(1, 5, 3).expect("ring");
        let ring = storage.as_ring().expect("attach view");
        let mut prod =
            RingProducer::attach(storage.header(), storage.region()).expect("attach prod");

        // Hostile peer mutates capacity_pow2 to another otherwise-valid value.
        storage.header().capacity_pow2.store(2, Ordering::Relaxed);
        assert_eq!(
            prod.publish(&[0u8; 32]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CAPACITY_OFFSET))
        );

        // Restore capacity and corrupt magic.
        storage.header().capacity_pow2.store(1, Ordering::Relaxed);
        storage.header().magic.store(0xBAD0_0000, Ordering::Relaxed);
        assert_eq!(
            ring.pending(),
            Err(ARGUMENT_INVALID_FIELD.with_detail(MAGIC_OFFSET))
        );
    }

    #[test]
    fn stale_epoch_disarm_and_lapped_cursors_fail_closed() {
        let storage = RingStorage::new(2, 5, 1).expect("4 x 32 ring");
        let mut stale_cons =
            RingConsumer::attach(storage.header(), storage.region()).expect("attach stale");

        // Peer restarts and a fresh consumer arms NEED_WAKEUP in the new epoch.
        let new_epoch = storage.bump_epoch();
        let mut fresh_cons =
            RingConsumer::attach(storage.header(), storage.region()).expect("attach fresh");
        assert_eq!(fresh_cons.arm_and_recheck(), Ok(0));

        // Stale-epoch consumer must fail closed with PEER_RESTARTED without
        // clearing the active epoch's NEED_WAKEUP bit.
        assert_eq!(
            stale_cons.disarm(),
            Err(PEER_RESTARTED.with_detail(new_epoch))
        );
        assert_ne!(
            storage.header().flags.load(Ordering::Acquire) & NEED_WAKEUP,
            0,
            "stale disarm must not clear active epoch NEED_WAKEUP"
        );
        assert_eq!(fresh_cons.disarm(), Ok(true));

        // Hostile producer laps producer cursor (distance > capacity): consumer's
        // arm_and_recheck must fail closed without arming NEED_WAKEUP.
        storage.header().store_producer(10, Ordering::Release);
        storage.header().store_consumer(0, Ordering::Release);
        assert_eq!(
            fresh_cons.arm_and_recheck(),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET))
        );
        assert_eq!(
            storage.header().flags.load(Ordering::Acquire) & NEED_WAKEUP,
            0,
            "lapped arm_and_recheck must not arm NEED_WAKEUP"
        );

        // Hostile consumer corrupts consumer cursor so distance(local_producer, consumer)
        // exceeds capacity: publish must fail closed with ARGUMENT_INVALID_FIELD
        // rather than misreporting RESOURCE_RING_FULL.
        let storage2 = RingStorage::new(2, 5, 1).expect("4 x 32 ring");
        let mut fresh_prod =
            RingProducer::attach(storage2.header(), storage2.region()).expect("attach prod");
        fresh_prod.publish(&[0x11; 32]).expect("publish 1");
        storage2
            .header()
            .store_consumer(u64::MAX - 5, Ordering::Release);
        assert_eq!(
            fresh_prod.publish(&[0x22; 32]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET))
        );

        // MAX_CAPACITY_POW2 (32 -> 1u64 << 32) saturates RESOURCE_RING_FULL
        // detail to u32::MAX instead of truncating to 0.
        let max_layout = RingLayout::from_pows(MAX_CAPACITY_POW2, MIN_ENTRY_BYTES_POW2)
            .expect("max capacity layout");
        assert_eq!(
            ring_full_error(max_layout),
            RESOURCE_RING_FULL.with_detail(u32::MAX)
        );
    }

    #[test]
    fn hostile_peer_cursor_rewind_or_jump_fails_closed() {
        // 1. Hostile producer rewinds header.consumer to producer - 1 (which
        //    still satisfies distance_ok) to force the honest consumer to
        //    re-read an already-retired slot.
        let storage = RingStorage::new(2, 5, 1).expect("4 x 32 ring");
        let mut prod =
            RingProducer::attach(storage.header(), storage.region()).expect("attach prod");
        let mut cons =
            RingConsumer::attach(storage.header(), storage.region()).expect("attach cons");

        prod.publish(&[0xAA; 32]).expect("publish 0");
        prod.publish(&[0xBB; 32]).expect("publish 1");
        let mut dst = [0u8; 32];
        assert_eq!(cons.retire(&mut dst), Ok(Some(32)));
        assert_eq!(dst, [0xAA; 32]);
        assert_eq!(cons.retire(&mut dst), Ok(Some(32)));
        assert_eq!(dst, [0xBB; 32]);
        // Honest cursors are now producer == 2, consumer == 2.
        // Hostile producer rewinds shared consumer cursor to 1 (distance = 1 <= 4).
        storage.header().store_consumer(1, Ordering::Release);
        assert_eq!(
            cons.retire(&mut dst),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET))
        );
        assert_eq!(
            cons.arm_and_recheck(),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET))
        );
        assert_eq!(
            cons.disarm(),
            Err(ARGUMENT_INVALID_FIELD.with_detail(CONSUMER_OFFSET))
        );
        // Consumer never re-read or overwrote dst after tamper.
        assert_eq!(dst, [0xBB; 32]);

        // 2. Hostile consumer rewinds or jumps header.producer (while keeping
        //    distance_ok) to make the honest producer overwrite or skip slots.
        let storage2 = RingStorage::new(2, 5, 1).expect("4 x 32 ring");
        let mut prod2 =
            RingProducer::attach(storage2.header(), storage2.region()).expect("attach prod2");
        prod2.publish(&[0x11; 32]).expect("publish 0");
        prod2.publish(&[0x22; 32]).expect("publish 1");
        // Honest cursors are producer == 2, consumer == 0.
        // Hostile consumer rewinds shared producer cursor to 1 (distance = 1 <= 4).
        storage2.header().store_producer(1, Ordering::Release);
        assert_eq!(
            prod2.publish(&[0x33; 32]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET))
        );
        // Hostile consumer jumps shared producer cursor forward to 3 (distance = 3 <= 4).
        storage2.header().store_producer(3, Ordering::Release);
        assert_eq!(
            prod2.publish(&[0x33; 32]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(PRODUCER_OFFSET))
        );
    }

    #[test]
    fn doorbell_rings_only_when_need_wakeup_is_armed() {
        let mut storage = RingStorage::new(2, 5, 1).expect("ring");
        let (mut prod, mut cons) = storage.split().expect("split");

        // Under load without arming: doorbell callback never runs.
        let mut rings = 0u32;
        for i in 0u8..3 {
            let rung = prod
                .publish_and_notify(&[i; 32], || {
                    rings += 1;
                    Ok(())
                })
                .expect("publish");
            assert!(!rung);
        }
        assert_eq!(rings, 0);

        // Drain all 3, then arm before parking.
        let mut dst = [0u8; 32];
        for _ in 0..3 {
            assert!(cons.retire(&mut dst).expect("retire").is_some());
        }
        assert_eq!(cons.arm_and_recheck(), Ok(0));

        // First publish after arm rings exactly once; second publish is silent.
        let rung1 = prod
            .publish_and_notify(&[0xA1; 32], || {
                rings += 1;
                Ok(())
            })
            .expect("publish 1");
        let rung2 = prod
            .publish_and_notify(&[0xA2; 32], || {
                rings += 1;
                Ok(())
            })
            .expect("publish 2");
        assert!(rung1);
        assert!(!rung2);
        assert_eq!(rings, 1);

        // Arming when work is already queued reports pending > 0 and can disarm.
        assert_eq!(cons.arm_and_recheck(), Ok(2));
        assert_eq!(cons.disarm(), Ok(true));
        assert_eq!(cons.disarm(), Ok(false));
    }

    #[test]
    fn retire_validated_retires_bad_entry_without_wedging_queue() {
        let mut storage = RingStorage::new(2, 5, 1).expect("ring");
        let (mut prod, mut cons) = storage.split().expect("split");

        let mut bad = [0u8; 32];
        bad[0] = 0xFF; // bad opcode
        let mut good = [0u8; 32];
        good[0] = 1; // valid opcode
        good[1] = 0x42;

        prod.publish(&bad).expect("publish bad");
        prod.publish(&good).expect("publish good");

        let mut dst = [0u8; 32];
        let err = cons
            .retire_validated(&mut dst, |bytes| {
                if bytes[0] == 1 {
                    Ok(bytes[1])
                } else {
                    Err(ARGUMENT_UNKNOWN_OPCODE.with_detail(u32::from(bytes[0])))
                }
            })
            .expect_err("bad entry rejected");
        assert_eq!(err, ARGUMENT_UNKNOWN_OPCODE.with_detail(0xFF));

        // The bad entry was retired, so the good entry behind it is immediately readable.
        let val = cons
            .retire_validated(&mut dst, |bytes| {
                if bytes[0] == 1 {
                    Ok(bytes[1])
                } else {
                    Err(ARGUMENT_UNKNOWN_OPCODE.with_detail(u32::from(bytes[0])))
                }
            })
            .expect("good entry succeeds");
        assert_eq!(val, Some(0x42));
    }

    #[test]
    fn multithreaded_spsc_transfer_and_dekker_handshake() {
        const COUNT: u64 = 1024;
        let mut storage = RingStorage::new(4, 5, 9).expect("16 x 32");
        let (mut prod, mut cons) = storage.split().expect("split");

        std::thread::scope(|scope| {
            let producer = scope.spawn(move || {
                for seq in 0..COUNT {
                    let mut entry = [0u8; 32];
                    entry[..8].copy_from_slice(&seq.to_le_bytes());
                    loop {
                        match prod.publish(&entry) {
                            Ok(_) => break,
                            Err(err) if err.code == RESOURCE_RING_FULL.code => {
                                std::thread::yield_now();
                            }
                            Err(err) => panic!("unexpected publish error: {err:?}"),
                        }
                    }
                }
            });

            let mut dst = [0u8; 32];
            for expected in 0..COUNT {
                loop {
                    match cons.retire(&mut dst).expect("retire") {
                        Some(32) => {
                            let got = u64::from_le_bytes(dst[..8].try_into().expect("8 bytes"));
                            assert_eq!(got, expected);
                            break;
                        }
                        Some(n) => panic!("unexpected entry length {n}"),
                        None => std::thread::yield_now(),
                    }
                }
            }
            producer.join().expect("producer join");
        });

        // Two-thread Dekker lost-wakeup check through Ring::arm_and_recheck / publish.
        const ROUNDS: usize = 256;
        let mut dstorage = RingStorage::new(2, 5, 1).expect("4 x 32");
        let (mut dprod, mut dcons) = dstorage.split().expect("split");
        let start = Barrier::new(2);
        let done = Barrier::new(2);
        let parked = AtomicBool::new(false);
        let rung = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let p = scope.spawn(|| {
                let entry = [0xCC; 32];
                for _ in 0..ROUNDS {
                    start.wait();
                    if dprod.publish(&entry).expect("publish") {
                        rung.store(true, Ordering::Relaxed);
                    }
                    done.wait();
                }
            });

            let mut dst = [0u8; 32];
            for round in 0..ROUNDS {
                let _ = dcons.disarm().expect("disarm");
                parked.store(false, Ordering::Relaxed);
                rung.store(false, Ordering::Relaxed);
                start.wait();

                if dcons.arm_and_recheck().expect("arm") == 0 {
                    parked.store(true, Ordering::Relaxed);
                }

                done.wait();
                assert!(
                    rung.load(Ordering::Relaxed) || !parked.load(Ordering::Relaxed),
                    "lost wake-up on round {round}"
                );
                // Drain the single entry published in this round.
                assert_eq!(dcons.retire(&mut dst), Ok(Some(32)));
            }
            p.join().expect("producer join");
        });
    }
}
