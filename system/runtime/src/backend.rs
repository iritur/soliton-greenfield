// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Host-testable kernel transport trait ([`Backend`]) and deterministic
//! in-memory [`HostBackend`] (Principle P4, invariant I6).
//!
//! Ordinary components and tests run against [`Backend`] using typed
//! [`Handle<T>`] wrappers (`Channel`, `Port`, `Event`, `VmObject`). On host
//! platforms and in `tools/sim`, [`HostBackend`] provides full capability
//! enforcement — generation-carrying handle slots, per-type rights checks via
//! [`sol_abi::ObjType::valid_rights`] and [`sol_abi::Rights::narrow`],
//! iterative revocation reaching transitive and in-flight descendants, FIFO
//! channels with handle transfer, edge-triggered port observers with
//! cancellation packets, and copy-on-write `VmObject` snapshots — using only
//! deterministic collections (`Vec`, `VecDeque`, `BTreeMap`) with zero
//! `unsafe`, zero `std::time`, and zero ambient randomness.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use sol_abi::syscall::RightsRequirement;
use sol_abi::{
    ARGUMENT_INVALID_FIELD, AUTHORITY_MISSING_CAPABILITY, AUTHORITY_MISSING_RIGHT,
    AUTHORITY_REVOKED, ObjType, PEER_CLOSED, RESOURCE_QUOTA_EXHAUSTED, RESOURCE_RING_FULL, Rights,
    SolError,
};

use crate::handle::{AnyHandle, Channel, Event, Handle, HandleKind, Port, RawHandle, VmObject};

/// Maximum byte payload carried in one control-plane channel message
/// (matches `kernel/core/src/ipc/channel.rs::MAX_MSG_BYTES`).
pub const MAX_MSG_BYTES: usize = 256;

/// Maximum handles carried in one control-plane channel message
/// (matches `kernel/core/src/ipc/channel.rs::MAX_MSG_HANDLES`).
pub const MAX_MSG_HANDLES: usize = 8;

/// User-assertable signal bits on an `Event` (bits `0..=23`; high bits are
/// reserved for the kernel, matching `kernel/core/src/ipc/event.rs`).
pub const USER_SIGNAL_ALL: u32 = 0x00FF_FFFF;

/// Channel observer signal asserted when at least one message is queued in the
/// bound endpoint's inbox.
pub const SIGNAL_CHANNEL_READABLE: u32 = 1 << 0;

/// Channel observer signal asserted when the remote channel endpoint has been
/// closed.
pub const SIGNAL_CHANNEL_PEER_CLOSED: u32 = 1 << 1;

/// Valid channel observer trigger mask.
const CHANNEL_SIGNAL_ALL: u32 = SIGNAL_CHANNEL_READABLE | SIGNAL_CHANNEL_PEER_CLOSED;

/// Operand ordinal of `trigger` in `port_bind(source, port, key, trigger)`
/// (matches `kernel/core/src/ipc/port.rs::TRIGGER_FIELD`).
const TRIGGER_FIELD: u32 = 3;

/// Default per-backend handle table capacity for [`HostBackend::new`].
pub const DEFAULT_HANDLE_LIMIT: usize = 256;

/// Default per-channel shared message depth across both directions.
pub const DEFAULT_CHANNEL_DEPTH: usize = 16;

/// Default bounded FIFO packet depth per [`Port`].
pub const DEFAULT_PORT_DEPTH: usize = 64;

/// Default maximum observers armed on one waitable source.
pub const DEFAULT_OBSERVERS_PER_SOURCE: usize = 16;

/// How a [`PortPacket`] was delivered (matches `kernel/core/src/ipc/port.rs`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PacketStatus {
    /// A bound source's signals satisfied an armed observer's trigger.
    Signalled,
    /// An observer binding was cancelled, displaced, or its source died
    /// (cancellation is a status, never an error — ADR-026).
    Cancelled,
    /// Explicitly queued by a caller via `port_queue`.
    User,
}

/// One queued port event (matches `kernel/core/src/ipc/port.rs::Packet`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PortPacket {
    /// Caller-chosen binding key for multiplexing sources onto one port.
    pub key: u64,
    /// Observed signal mask at delivery time.
    pub signals: u32,
    /// How this packet entered the port queue.
    pub status: PacketStatus,
}

impl PortPacket {
    /// Packet emitted when an observer trigger fires.
    #[must_use]
    pub const fn signalled(key: u64, signals: u32) -> Self {
        Self {
            key,
            signals,
            status: PacketStatus::Signalled,
        }
    }

    /// Packet emitted when an observer binding is cancelled or orphaned.
    #[must_use]
    pub const fn cancelled(key: u64, signals: u32) -> Self {
        Self {
            key,
            signals,
            status: PacketStatus::Cancelled,
        }
    }

    /// Packet queued directly by user space via `port_queue`.
    #[must_use]
    pub const fn user(key: u64, signals: u32) -> Self {
        Self {
            key,
            signals,
            status: PacketStatus::User,
        }
    }
}

/// Raw channel message returned by [`Backend::channel_recv`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RawChannelMessage {
    /// Message payload bytes (at most [`MAX_MSG_BYTES`]).
    pub bytes: Vec<u8>,
    /// Transferred handles minted into the receiver's handle table along with
    /// their kernel type and rights mask.
    pub handles: Vec<(RawHandle, ObjType, Rights)>,
}

/// Typed channel message returned by [`Handle::<Channel>::recv`].
#[derive(PartialEq, Eq, Debug)]
pub struct ChannelMessage {
    /// Message payload bytes.
    pub bytes: Vec<u8>,
    /// Move-only transferred handles ready to downcast via
    /// [`AnyHandle::downcast`] or [`ChannelMessage::take_handle`].
    pub handles: Vec<AnyHandle>,
}

impl ChannelMessage {
    /// Remove and downcast the carried handle at `index` to [`Handle<T>`].
    ///
    /// Checks index bounds and object type *before* removing the handle so a
    /// wrong-type probe leaves the message intact.
    pub fn take_handle<T: HandleKind>(&mut self, index: usize) -> Result<Handle<T>, SolError> {
        let Some(entry) = self.handles.get(index) else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(index.min(u32::MAX as usize) as u32));
        };
        if entry.obj_type() != T::OBJ_TYPE {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(u32::from(entry.obj_type().id())));
        }
        self.handles.remove(index).downcast()
    }
}

/// Thin OS / transport abstraction behind `sol-runtime` (Principle P4).
///
/// Target builds implement this over `sol_syscall!`; host tests and `tools/sim`
/// implement it in memory via [`HostBackend`]. All methods take `&self` so
/// multiple handles can issue operations against one shared backend.
pub trait Backend {
    // ---- Handle lifecycle ----

    /// Resolve `handle` and return its `(ObjType, Rights)`.
    fn handle_info(&self, handle: RawHandle) -> Result<(ObjType, Rights), SolError>;

    /// Derive a child handle from `src` carrying `rights` (requires
    /// `Rights::DUPLICATE`; fails closed on widening or foreign bits).
    fn handle_duplicate(&self, src: RawHandle, rights: Rights) -> Result<RawHandle, SolError>;

    /// Close exactly one handle, splicing any derived children to its parent.
    fn handle_close(&self, handle: RawHandle) -> Result<(), SolError>;

    /// Revoke `handle` and every transitive derivation descendant, returning
    /// the total count of revoked handles (`>= 1`).
    fn handle_revoke(&self, handle: RawHandle) -> Result<u32, SolError>;

    // ---- Channel (`ObjType::CHANNEL`) ----

    /// Create a connected pair of channel endpoints with default rights.
    fn channel_create(&self) -> Result<(RawHandle, RawHandle), SolError>;

    /// Send `bytes` and transfer `handles` on `channel` (all-or-nothing;
    /// requires `CHANNEL_SEND` on `channel` and `TRANSFER` on every carried
    /// handle).
    fn channel_send(
        &self,
        channel: RawHandle,
        bytes: &[u8],
        handles: &[RawHandle],
    ) -> Result<(), SolError>;

    /// Receive the oldest queued message on `channel`, or `Ok(None)` when
    /// empty and the peer is still open. Drains queued messages before
    /// reporting `PEER_CLOSED`.
    fn channel_recv(&self, channel: RawHandle) -> Result<Option<RawChannelMessage>, SolError>;

    // ---- Event (`ObjType::EVENT`) ----

    /// Create an event with zero asserted signals and default rights.
    fn event_create(&self) -> Result<RawHandle, SolError>;

    /// Assert user signal bits in `signals`, returning newly asserted bits.
    fn event_signal(&self, event: RawHandle, signals: u32) -> Result<u32, SolError>;

    /// Clear user signal bits in `signals`.
    fn event_clear(&self, event: RawHandle, signals: u32) -> Result<(), SolError>;

    /// Read currently asserted signals on `event` (requires `EVENT_WAIT`).
    fn event_signals(&self, event: RawHandle) -> Result<u32, SolError>;

    // ---- Port (`ObjType::PORT`) ----

    /// Create a bounded FIFO port with default rights.
    fn port_create(&self) -> Result<RawHandle, SolError>;

    /// Enqueue a user packet onto `port` (requires `PORT_QUEUE`).
    fn port_queue(&self, port: RawHandle, packet: PortPacket) -> Result<(), SolError>;

    /// Dequeue the oldest waiting packet from `port`, or `Ok(None)` if empty
    /// (requires `PORT_WAIT`).
    fn port_try_wait(&self, port: RawHandle) -> Result<Option<PortPacket>, SolError>;

    /// Arm an observer binding `source` (`Event` or `Channel`) to `port` under
    /// `key` for signal mask `trigger` (one-shot when `!persistent`).
    fn port_bind(
        &self,
        source: RawHandle,
        port: RawHandle,
        key: u64,
        trigger: u32,
        persistent: bool,
    ) -> Result<(), SolError>;

    /// Withdraw any observer binding `(port, key)` and deliver a `Cancelled`
    /// packet when a binding existed. Returns `true` iff a binding was removed.
    fn port_cancel(&self, port: RawHandle, key: u64) -> Result<bool, SolError>;

    // ---- VmObject (`ObjType::VmObject`) ----

    /// Create a zero-initialized `VmObject` of `size` bytes (`size > 0`).
    fn vmo_create(&self, size: usize) -> Result<RawHandle, SolError>;

    /// Query the byte size of `vmo` (requires `INSPECT`).
    fn vmo_size(&self, vmo: RawHandle) -> Result<usize, SolError>;

    /// Read `dst.len()` bytes from `vmo` starting at `offset` (requires
    /// `VMO_READ`, bounds-checked).
    fn vmo_read(&self, vmo: RawHandle, offset: usize, dst: &mut [u8]) -> Result<usize, SolError>;

    /// Write `src` into `vmo` starting at `offset` (requires `VMO_WRITE`,
    /// bounds-checked; detaches CoW sharing transparently).
    fn vmo_write(&self, vmo: RawHandle, offset: usize, src: &[u8]) -> Result<usize, SolError>;

    /// Create an isolated copy-on-write snapshot child of `vmo` (requires
    /// `VMO_CHILD | VMO_READ`; child inherits parent's rights plus `VMO_WRITE`
    /// without widening non-write rights).
    fn vmo_create_child(&self, vmo: RawHandle) -> Result<RawHandle, SolError>;
}

// ============================================================================
// Typed ergonomic methods on Handle<T>
// ============================================================================

impl<T: HandleKind> Handle<T> {
    /// Derive a narrowed child handle through `backend`.
    pub fn duplicate(
        &self,
        backend: &(impl Backend + ?Sized),
        rights: Rights,
    ) -> Result<Self, SolError> {
        self.require_rights(Rights::DUPLICATE)?;
        let narrowed = self.narrow_rights(rights)?;
        let raw = backend.handle_duplicate(self.raw(), narrowed)?;
        Self::new(raw, narrowed)
    }

    /// Close this handle, consuming ownership so it cannot be reused.
    pub fn close(self, backend: &(impl Backend + ?Sized)) -> Result<(), SolError> {
        backend.handle_close(self.into_raw())
    }

    /// Revoke this handle and every transitive derivation descendant, consuming
    /// ownership and returning the revoked handle count.
    pub fn revoke(self, backend: &(impl Backend + ?Sized)) -> Result<u32, SolError> {
        backend.handle_revoke(self.into_raw())
    }

    /// Query the backend's authoritative `(ObjType, Rights)` for this handle.
    pub fn inspect_info(
        &self,
        backend: &(impl Backend + ?Sized),
    ) -> Result<(ObjType, Rights), SolError> {
        backend.handle_info(self.raw())
    }
}

impl Handle<Channel> {
    /// Create a connected pair of channel handles.
    pub fn create(backend: &(impl Backend + ?Sized)) -> Result<(Self, Self), SolError> {
        let (a, b) = backend.channel_create()?;
        let rights = ObjType::CHANNEL.default_rights();
        Ok((Self::new(a, rights)?, Self::new(b, rights)?))
    }

    /// Send `bytes` and transfer `handles` over this channel.
    ///
    /// All-or-nothing (§3.3): `handles` is cleared *only* after the backend
    /// accepts the message. On any refusal (including `RESOURCE_RING_FULL`,
    /// `PEER_CLOSED`, or missing `Rights::TRANSFER`), `handles` is left intact
    /// so the caller retains ownership of every unconsumed handle.
    pub fn send(
        &self,
        backend: &(impl Backend + ?Sized),
        bytes: &[u8],
        handles: &mut Vec<AnyHandle>,
    ) -> Result<(), SolError> {
        self.require_rights(Rights::CHANNEL_SEND)?;
        if handles.len() > MAX_MSG_HANDLES {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAX_MSG_HANDLES as u32));
        }
        let mut raw_handles = Vec::with_capacity(handles.len());
        for handle in handles.iter() {
            handle.narrow_rights(Rights::TRANSFER)?;
            raw_handles.push(handle.raw());
        }
        backend.channel_send(self.raw(), bytes, &raw_handles)?;
        handles.clear();
        Ok(())
    }

    /// Receive the next queued message, returning `Ok(None)` if empty and the
    /// peer is still open.
    pub fn recv(
        &self,
        backend: &(impl Backend + ?Sized),
    ) -> Result<Option<ChannelMessage>, SolError> {
        self.require_rights(Rights::CHANNEL_RECEIVE)?;
        let Some(raw_msg) = backend.channel_recv(self.raw())? else {
            return Ok(None);
        };
        let mut handles = Vec::with_capacity(raw_msg.handles.len());
        for (raw, obj_type, rights) in raw_msg.handles {
            handles.push(AnyHandle::new(raw, obj_type, rights)?);
        }
        Ok(Some(ChannelMessage {
            bytes: raw_msg.bytes,
            handles,
        }))
    }
}

impl Handle<Event> {
    /// Create a new event handle with default rights.
    pub fn create(backend: &(impl Backend + ?Sized)) -> Result<Self, SolError> {
        let raw = backend.event_create()?;
        Self::new(raw, ObjType::EVENT.default_rights())
    }

    /// Assert user signals, returning the bits newly asserted by this call.
    pub fn signal(&self, backend: &(impl Backend + ?Sized), signals: u32) -> Result<u32, SolError> {
        self.require_rights(Rights::EVENT_SIGNAL)?;
        backend.event_signal(self.raw(), signals)
    }

    /// Clear user signals on this event.
    pub fn clear(&self, backend: &(impl Backend + ?Sized), signals: u32) -> Result<(), SolError> {
        self.require_rights(Rights::EVENT_SIGNAL)?;
        backend.event_clear(self.raw(), signals)
    }

    /// Read the signals currently asserted on this event.
    pub fn signals(&self, backend: &(impl Backend + ?Sized)) -> Result<u32, SolError> {
        self.require_rights(Rights::EVENT_WAIT)?;
        backend.event_signals(self.raw())
    }
}

impl Handle<Port> {
    /// Create a new port handle with default rights.
    pub fn create(backend: &(impl Backend + ?Sized)) -> Result<Self, SolError> {
        let raw = backend.port_create()?;
        Self::new(raw, ObjType::PORT.default_rights())
    }

    /// Queue a user packet onto this port.
    pub fn queue(
        &self,
        backend: &(impl Backend + ?Sized),
        packet: PortPacket,
    ) -> Result<(), SolError> {
        self.require_rights(Rights::PORT_QUEUE)?;
        backend.port_queue(self.raw(), packet)
    }

    /// Pop the oldest packet from this port, or `Ok(None)` if none is waiting.
    pub fn try_wait(
        &self,
        backend: &(impl Backend + ?Sized),
    ) -> Result<Option<PortPacket>, SolError> {
        self.require_rights(Rights::PORT_WAIT)?;
        backend.port_try_wait(self.raw())
    }

    /// Arm an observer binding `source` onto this port.
    pub fn bind<S: HandleKind>(
        &self,
        backend: &(impl Backend + ?Sized),
        source: &Handle<S>,
        key: u64,
        trigger: u32,
        persistent: bool,
    ) -> Result<(), SolError> {
        self.require_rights(Rights::PORT_QUEUE)?;
        backend.port_bind(source.raw(), self.raw(), key, trigger, persistent)
    }

    /// Cancel an observer binding on this port.
    pub fn cancel(&self, backend: &(impl Backend + ?Sized), key: u64) -> Result<bool, SolError> {
        self.require_rights(Rights::PORT_QUEUE)?;
        backend.port_cancel(self.raw(), key)
    }
}

impl Handle<VmObject> {
    /// Create a new zero-initialized `VmObject` of `size` bytes.
    pub fn create(backend: &(impl Backend + ?Sized), size: usize) -> Result<Self, SolError> {
        let raw = backend.vmo_create(size)?;
        Self::new(raw, ObjType::VmObject.default_rights())
    }

    /// Query the byte length of this `VmObject`.
    pub fn size(&self, backend: &(impl Backend + ?Sized)) -> Result<usize, SolError> {
        self.require_rights(Rights::INSPECT)?;
        backend.vmo_size(self.raw())
    }

    /// Read bytes starting at `offset` into `dst`.
    pub fn read(
        &self,
        backend: &(impl Backend + ?Sized),
        offset: usize,
        dst: &mut [u8],
    ) -> Result<usize, SolError> {
        self.require_rights(Rights::VMO_READ)?;
        backend.vmo_read(self.raw(), offset, dst)
    }

    /// Write bytes from `src` starting at `offset`.
    pub fn write(
        &self,
        backend: &(impl Backend + ?Sized),
        offset: usize,
        src: &[u8],
    ) -> Result<usize, SolError> {
        self.require_rights(Rights::VMO_WRITE)?;
        backend.vmo_write(self.raw(), offset, src)
    }

    /// Create an isolated copy-on-write snapshot child of this `VmObject`
    /// (requires `VMO_CHILD | VMO_READ`; child keeps the parent's rights plus
    /// `VMO_WRITE` over its isolated copy without widening non-write rights).
    pub fn create_child(&self, backend: &(impl Backend + ?Sized)) -> Result<Self, SolError> {
        let required = Rights::VMO_CHILD.merge(Rights::VMO_READ);
        self.require_rights(required)?;
        let raw = backend.vmo_create_child(self.raw())?;
        Self::new(raw, self.rights().merge(Rights::VMO_WRITE))
    }
}

// ============================================================================
// Deterministic in-memory HostBackend
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ChannelSide {
    A = 0,
    B = 1,
}

impl ChannelSide {
    const fn other(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }

    const fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum ObjId {
    ChannelEnd { pair: u64, side: ChannelSide },
    Event(u64),
    Port(u64),
    Vmo(u64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ParentLink {
    slot: u32,
    generation: u32,
}

#[derive(Clone, Copy, Debug)]
struct HandleSlot {
    generation: u32,
    occupied: bool,
    obj_type: ObjType,
    obj_id: ObjId,
    rights: Rights,
    parent: Option<ParentLink>,
}

impl HandleSlot {
    const EMPTY: Self = Self {
        generation: 0,
        occupied: false,
        obj_type: ObjType::EVENT,
        obj_id: ObjId::Event(0),
        rights: Rights::EMPTY,
        parent: None,
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Observer {
    port_id: u64,
    key: u64,
    trigger: u32,
    persistent: bool,
}

#[derive(Clone, Copy, Debug)]
struct InFlightHandle {
    obj_type: ObjType,
    obj_id: ObjId,
    rights: Rights,
    parent: Option<ParentLink>,
    vacated: ParentLink,
    revoked: bool,
}

#[derive(Clone, Debug)]
struct QueuedMessage {
    bytes: Vec<u8>,
    handles: Vec<InFlightHandle>,
}

#[derive(Debug)]
struct ChannelState {
    inboxes: [VecDeque<QueuedMessage>; 2],
    refs: [usize; 2],
    closed: [bool; 2],
    observers: [Vec<Observer>; 2],
}

impl ChannelState {
    fn new() -> Self {
        Self {
            inboxes: [VecDeque::new(), VecDeque::new()],
            refs: [1, 1],
            closed: [false, false],
            observers: [Vec::new(), Vec::new()],
        }
    }

    fn total_queued(&self) -> usize {
        self.inboxes[0].len() + self.inboxes[1].len()
    }

    fn signals(&self, side: ChannelSide) -> u32 {
        let mut mask = 0u32;
        if !self.inboxes[side.idx()].is_empty() {
            mask |= SIGNAL_CHANNEL_READABLE;
        }
        if self.closed[side.other().idx()] {
            mask |= SIGNAL_CHANNEL_PEER_CLOSED;
        }
        mask
    }
}

#[derive(Debug)]
struct EventState {
    signals: u32,
    refs: usize,
    observers: Vec<Observer>,
}

#[derive(Debug)]
struct PortState {
    queue: VecDeque<PortPacket>,
    refs: usize,
}

#[derive(Debug)]
struct VmoState {
    data: Arc<Vec<u8>>,
    refs: usize,
}

#[derive(Debug)]
struct HostState {
    slots: Vec<HandleSlot>,
    next_obj_id: u64,
    channel_depth: usize,
    port_depth: usize,
    observers_per_source: usize,
    channels: BTreeMap<u64, ChannelState>,
    events: BTreeMap<u64, EventState>,
    ports: BTreeMap<u64, PortState>,
    vmos: BTreeMap<u64, VmoState>,
}

impl HostState {
    fn new(
        handle_limit: usize,
        channel_depth: usize,
        port_depth: usize,
        observers_per_source: usize,
    ) -> Self {
        Self {
            slots: vec![HandleSlot::EMPTY; handle_limit],
            next_obj_id: 1,
            channel_depth,
            port_depth,
            observers_per_source,
            channels: BTreeMap::new(),
            events: BTreeMap::new(),
            ports: BTreeMap::new(),
            vmos: BTreeMap::new(),
        }
    }

    fn alloc_obj_id(&mut self) -> u64 {
        let id = self.next_obj_id;
        self.next_obj_id = self.next_obj_id.wrapping_add(1).max(1);
        id
    }

    fn free_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| !s.occupied).count()
    }

    fn live_handle_count(&self) -> usize {
        self.slots.iter().filter(|s| s.occupied).count()
    }

    fn resolve(&self, handle: RawHandle) -> Result<usize, SolError> {
        let index = handle.index();
        if (index as usize) >= self.slots.len() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(index));
        }
        let slot = self.slots[index as usize];
        if slot.occupied && slot.generation == handle.generation() {
            return Ok(index as usize);
        }
        if handle.generation() == 0 {
            Err(AUTHORITY_MISSING_CAPABILITY.with_detail(index))
        } else {
            Err(AUTHORITY_REVOKED.with_detail(index))
        }
    }

    fn resolve_typed(
        &self,
        handle: RawHandle,
        expected_ty: ObjType,
        required: Rights,
    ) -> Result<(usize, ObjId, Rights), SolError> {
        let idx = self.resolve(handle)?;
        let slot = self.slots[idx];
        let req = RightsRequirement::on(expected_ty, required);
        if !req.satisfied_by(slot.obj_type, slot.rights) {
            let missing = if slot.obj_type != expected_ty {
                required.bits()
            } else {
                required.bits() & !slot.rights.bits()
            };
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(missing as u32));
        }
        Ok((idx, slot.obj_id, slot.rights))
    }

    fn first_free(&self) -> Result<usize, SolError> {
        self.slots
            .iter()
            .position(|slot| !slot.occupied)
            .ok_or_else(|| RESOURCE_QUOTA_EXHAUSTED.with_detail(self.slots.len() as u32))
    }

    fn mint(
        &mut self,
        obj_type: ObjType,
        obj_id: ObjId,
        rights: Rights,
        parent: Option<ParentLink>,
    ) -> Result<RawHandle, SolError> {
        if obj_type.valid_rights(rights).is_none() {
            let offending = rights.bits() & !obj_type.vocabulary().bits();
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(offending as u32));
        }
        let index = self.first_free()?;
        let mut generation = self.slots[index].generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.slots[index] = HandleSlot {
            generation,
            occupied: true,
            obj_type,
            obj_id,
            rights,
            parent,
        };
        Ok(RawHandle::from_raw(index as u32, generation))
    }

    fn inc_ref(&mut self, obj_id: ObjId) {
        match obj_id {
            ObjId::ChannelEnd { pair, side } => {
                if let Some(ch) = self.channels.get_mut(&pair) {
                    ch.refs[side.idx()] += 1;
                }
            }
            ObjId::Event(id) => {
                if let Some(ev) = self.events.get_mut(&id) {
                    ev.refs += 1;
                }
            }
            ObjId::Port(id) => {
                if let Some(port) = self.ports.get_mut(&id) {
                    port.refs += 1;
                }
            }
            ObjId::Vmo(id) => {
                if let Some(vmo) = self.vmos.get_mut(&id) {
                    vmo.refs += 1;
                }
            }
        }
    }

    fn queue_observer_packet(&mut self, port_id: u64, packet: PortPacket) {
        let Some(port) = self.ports.get_mut(&port_id) else {
            return;
        };
        if port.queue.len() < self.port_depth {
            port.queue.push_back(packet);
        }
    }

    fn relink_slice(handles: &mut [InFlightHandle], from: ParentLink, to: Option<ParentLink>) {
        for h in handles {
            if !h.revoked && h.parent == Some(from) {
                h.parent = to;
            }
        }
    }

    fn relink_all(&mut self, from: ParentLink, to: Option<ParentLink>) {
        for slot in &mut self.slots {
            if slot.occupied && slot.parent == Some(from) {
                slot.parent = to;
            }
        }
        for ch in self.channels.values_mut() {
            for inbox in &mut ch.inboxes {
                for msg in inbox.iter_mut() {
                    Self::relink_slice(&mut msg.handles, from, to);
                }
            }
        }
    }

    fn fire_observers(observers: &mut Vec<Observer>, old: u32, new: u32) -> Vec<(u64, PortPacket)> {
        let mut packets = Vec::new();
        let mut kept = Vec::with_capacity(observers.len());
        for obs in observers.drain(..) {
            let was_met = (old & obs.trigger) == obs.trigger;
            let now_met = (new & obs.trigger) == obs.trigger;
            if !was_met && now_met {
                packets.push((obs.port_id, PortPacket::signalled(obs.key, new)));
                if obs.persistent {
                    kept.push(obs);
                }
            } else {
                kept.push(obs);
            }
        }
        *observers = kept;
        packets
    }

    fn arm_observer(
        observers: &mut Vec<Observer>,
        limit: usize,
        port_id: u64,
        key: u64,
        trigger: u32,
        persistent: bool,
    ) -> Result<Option<Observer>, SolError> {
        let new_obs = Observer {
            port_id,
            key,
            trigger,
            persistent,
        };
        if let Some(pos) = observers
            .iter()
            .position(|o| o.port_id == port_id && o.key == key)
        {
            let old = observers[pos];
            observers[pos] = new_obs;
            return Ok(Some(old));
        }
        if observers.len() >= limit {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(limit as u32));
        }
        observers.push(new_obs);
        Ok(None)
    }

    fn close_channel_end(&mut self, pair: u64, side: ChannelSide, pending: &mut VecDeque<ObjId>) {
        let mut cancelled_observers = Vec::new();
        let mut peer_packets = Vec::new();
        let mut unread_handles = Vec::new();

        let Some(ch) = self.channels.get_mut(&pair) else {
            return;
        };
        if ch.closed[side.idx()] {
            return;
        }
        let peer = side.other();
        let old_peer_signals = ch.signals(peer);
        ch.refs[side.idx()] = 0;
        ch.closed[side.idx()] = true;
        let new_peer_signals = ch.signals(peer);

        cancelled_observers.append(&mut ch.observers[side.idx()]);
        if !ch.closed[peer.idx()] {
            peer_packets = Self::fire_observers(
                &mut ch.observers[peer.idx()],
                old_peer_signals,
                new_peer_signals,
            );
        }
        while let Some(msg) = ch.inboxes[side.idx()].pop_front() {
            unread_handles.extend(msg.handles);
        }
        let remove_pair = ch.closed[0] && ch.closed[1];

        if remove_pair {
            self.channels.remove(&pair);
        }
        for obs in cancelled_observers {
            self.queue_observer_packet(obs.port_id, PortPacket::cancelled(obs.key, 0));
        }
        for (port_id, pkt) in peer_packets {
            self.queue_observer_packet(port_id, pkt);
        }
        for i in 0..unread_handles.len() {
            let carried = unread_handles[i];
            if !carried.revoked {
                self.relink_all(carried.vacated, carried.parent);
                Self::relink_slice(
                    &mut unread_handles[i + 1..],
                    carried.vacated,
                    carried.parent,
                );
                pending.push_back(carried.obj_id);
            }
        }
    }

    /// Return every open channel endpoint unreachable from live handle-table
    /// slots through reachable channel inboxes (mirrors
    /// `kernel/core/src/kernel.rs::sweep_unreachable_channels`).
    fn find_unreachable_channel_ends(&self) -> Vec<(u64, ChannelSide)> {
        let mut reachable = BTreeSet::new();
        let mut worklist = VecDeque::new();

        for slot in &self.slots {
            if slot.occupied
                && let ObjId::ChannelEnd { pair, side } = slot.obj_id
                && reachable.insert((pair, side))
            {
                worklist.push_back((pair, side));
            }
        }

        while let Some((pair, side)) = worklist.pop_front() {
            let Some(ch) = self.channels.get(&pair) else {
                continue;
            };
            for msg in &ch.inboxes[side.idx()] {
                for carried in &msg.handles {
                    if !carried.revoked
                        && let ObjId::ChannelEnd {
                            pair: target_pair,
                            side: target_side,
                        } = carried.obj_id
                        && reachable.insert((target_pair, target_side))
                    {
                        worklist.push_back((target_pair, target_side));
                    }
                }
            }
        }

        let mut unreachable = Vec::new();
        for (&pair, ch) in &self.channels {
            for side in [ChannelSide::A, ChannelSide::B] {
                if !ch.closed[side.idx()] && !reachable.contains(&(pair, side)) {
                    unreachable.push((pair, side));
                }
            }
        }
        unreachable
    }

    /// Release one reference to each `ObjId`, running iterative object teardown
    /// (unread channel handles, peer-closed edges, observer cancellation, and
    /// unreachable channel cycle reclamation) with zero recursion.
    fn release_objects(&mut self, initial: Vec<ObjId>) {
        let mut pending = VecDeque::from(initial);
        loop {
            while let Some(obj_id) = pending.pop_front() {
                match obj_id {
                    ObjId::ChannelEnd { pair, side } => {
                        let should_close = if let Some(ch) = self.channels.get_mut(&pair) {
                            if ch.refs[side.idx()] > 0 {
                                ch.refs[side.idx()] -= 1;
                            }
                            ch.refs[side.idx()] == 0 && !ch.closed[side.idx()]
                        } else {
                            false
                        };
                        if should_close {
                            self.close_channel_end(pair, side, &mut pending);
                        }
                    }
                    ObjId::Event(id) => {
                        let mut dead = false;
                        if let Some(ev) = self.events.get_mut(&id) {
                            if ev.refs > 0 {
                                ev.refs -= 1;
                            }
                            dead = ev.refs == 0;
                        }
                        if dead && let Some(ev) = self.events.remove(&id) {
                            for obs in ev.observers {
                                self.queue_observer_packet(
                                    obs.port_id,
                                    PortPacket::cancelled(obs.key, 0),
                                );
                            }
                        }
                    }
                    ObjId::Port(id) => {
                        let mut dead = false;
                        if let Some(port) = self.ports.get_mut(&id) {
                            if port.refs > 0 {
                                port.refs -= 1;
                            }
                            dead = port.refs == 0;
                        }
                        if dead {
                            self.ports.remove(&id);
                            for ev in self.events.values_mut() {
                                ev.observers.retain(|o| o.port_id != id);
                            }
                            for ch in self.channels.values_mut() {
                                for obs_list in &mut ch.observers {
                                    obs_list.retain(|o| o.port_id != id);
                                }
                            }
                        }
                    }
                    ObjId::Vmo(id) => {
                        let mut dead = false;
                        if let Some(vmo) = self.vmos.get_mut(&id) {
                            if vmo.refs > 0 {
                                vmo.refs -= 1;
                            }
                            dead = vmo.refs == 0;
                        }
                        if dead {
                            self.vmos.remove(&id);
                        }
                    }
                }
            }

            let unreachable = self.find_unreachable_channel_ends();
            if unreachable.is_empty() {
                break;
            }
            for (pair, side) in unreachable {
                self.close_channel_end(pair, side, &mut pending);
            }
        }
    }
}

/// Deterministic, thread-safe, in-memory [`Backend`] for host tests and
/// `tools/sim` (Principle P4).
#[derive(Debug)]
pub struct HostBackend {
    state: Mutex<HostState>,
}

impl Default for HostBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl HostBackend {
    /// Create a host backend with default bounded limits.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(HostState::new(
                DEFAULT_HANDLE_LIMIT,
                DEFAULT_CHANNEL_DEPTH,
                DEFAULT_PORT_DEPTH,
                DEFAULT_OBSERVERS_PER_SOURCE,
            )),
        }
    }

    /// Create a host backend with explicit nonzero bounds (useful for testing
    /// quota and ring-full refusals).
    pub fn with_limits(
        handle_limit: usize,
        channel_depth: usize,
        port_depth: usize,
        observers_per_source: usize,
    ) -> Result<Self, SolError> {
        if handle_limit == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        if channel_depth == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(1));
        }
        if port_depth == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(2));
        }
        if observers_per_source == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(3));
        }
        Ok(Self {
            state: Mutex::new(HostState::new(
                handle_limit,
                channel_depth,
                port_depth,
                observers_per_source,
            )),
        })
    }

    /// Count of currently live handles in the backend's handle table.
    #[must_use]
    pub fn live_handles(&self) -> usize {
        self.lock().live_handle_count()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HostState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Backend for HostBackend {
    fn handle_info(&self, handle: RawHandle) -> Result<(ObjType, Rights), SolError> {
        let state = self.lock();
        let idx = state.resolve(handle)?;
        let slot = state.slots[idx];
        Ok((slot.obj_type, slot.rights))
    }

    fn handle_duplicate(&self, src: RawHandle, rights: Rights) -> Result<RawHandle, SolError> {
        let mut state = self.lock();
        let idx = state.resolve(src)?;
        let slot = state.slots[idx];
        if !slot.rights.contains(Rights::DUPLICATE) {
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(Rights::DUPLICATE.bits() as u32));
        }
        if slot.obj_type.valid_rights(rights).is_none() {
            let offending = rights.bits() & !slot.obj_type.vocabulary().bits();
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(offending as u32));
        }
        let Some(narrowed) = slot.rights.narrow(rights) else {
            let missing = rights.bits() & !slot.rights.bits();
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(missing as u32));
        };
        let parent = Some(ParentLink {
            slot: idx as u32,
            generation: slot.generation,
        });
        let child = state.mint(slot.obj_type, slot.obj_id, narrowed, parent)?;
        state.inc_ref(slot.obj_id);
        Ok(child)
    }

    fn handle_close(&self, handle: RawHandle) -> Result<(), SolError> {
        let mut state = self.lock();
        let idx = state.resolve(handle)?;
        let slot = state.slots[idx];
        let dying = ParentLink {
            slot: idx as u32,
            generation: slot.generation,
        };
        state.relink_all(dying, slot.parent);
        state.slots[idx].occupied = false;
        state.release_objects(vec![slot.obj_id]);
        Ok(())
    }

    fn handle_revoke(&self, handle: RawHandle) -> Result<u32, SolError> {
        let mut state = self.lock();
        let root_idx = state.resolve(handle)?;
        let root_slot = state.slots[root_idx];
        state.slots[root_idx].occupied = false;

        let mut dead = vec![ParentLink {
            slot: root_idx as u32,
            generation: root_slot.generation,
        }];
        let mut released = vec![root_slot.obj_id];
        let mut revoked = 1u32;

        loop {
            let mut progress = false;

            for i in 0..state.slots.len() {
                let slot = state.slots[i];
                if slot.occupied && slot.parent.is_some_and(|p| dead.contains(&p)) {
                    state.slots[i].occupied = false;
                    dead.push(ParentLink {
                        slot: i as u32,
                        generation: slot.generation,
                    });
                    released.push(slot.obj_id);
                    revoked += 1;
                    progress = true;
                }
            }

            for ch in state.channels.values_mut() {
                for inbox in &mut ch.inboxes {
                    for msg in inbox.iter_mut() {
                        for carried in &mut msg.handles {
                            if !carried.revoked && carried.parent.is_some_and(|p| dead.contains(&p))
                            {
                                carried.revoked = true;
                                dead.push(carried.vacated);
                                released.push(carried.obj_id);
                                revoked += 1;
                                progress = true;
                            }
                        }
                    }
                }
            }

            if !progress {
                break;
            }
        }

        state.release_objects(released);
        Ok(revoked)
    }

    fn channel_create(&self) -> Result<(RawHandle, RawHandle), SolError> {
        let mut state = self.lock();
        if state.free_slot_count() < 2 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }
        let pair = state.alloc_obj_id();
        state.channels.insert(pair, ChannelState::new());
        let rights = ObjType::CHANNEL.default_rights();
        let a = state.mint(
            ObjType::CHANNEL,
            ObjId::ChannelEnd {
                pair,
                side: ChannelSide::A,
            },
            rights,
            None,
        )?;
        let b = state.mint(
            ObjType::CHANNEL,
            ObjId::ChannelEnd {
                pair,
                side: ChannelSide::B,
            },
            rights,
            None,
        )?;
        Ok((a, b))
    }

    fn channel_send(
        &self,
        channel: RawHandle,
        bytes: &[u8],
        handles: &[RawHandle],
    ) -> Result<(), SolError> {
        let mut state = self.lock();
        let (ch_idx, obj_id, _) =
            state.resolve_typed(channel, ObjType::CHANNEL, Rights::CHANNEL_SEND)?;
        let ObjId::ChannelEnd { pair, side } = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };

        if bytes.len() > MAX_MSG_BYTES {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAX_MSG_BYTES as u32));
        }
        if handles.len() > MAX_MSG_HANDLES {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(MAX_MSG_HANDLES as u32));
        }

        // Validate every carried handle before mutating anything (all-or-nothing).
        let mut resolved_indices = Vec::with_capacity(handles.len());
        for &raw in handles {
            let idx = state.resolve(raw)?;
            if idx == ch_idx {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(raw.index()));
            }
            if resolved_indices.contains(&idx) {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(raw.index()));
            }
            let slot = state.slots[idx];
            if !slot.rights.contains(Rights::TRANSFER) {
                return Err(AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32));
            }
            resolved_indices.push(idx);
        }

        // Check peer liveness and bounded channel depth before taking handles.
        let channel_depth = state.channel_depth;
        {
            let Some(ch) = state.channels.get(&pair) else {
                return Err(PEER_CLOSED);
            };
            if ch.closed[side.idx()] || ch.closed[side.other().idx()] {
                return Err(PEER_CLOSED);
            }
            if ch.total_queued() >= channel_depth {
                return Err(RESOURCE_RING_FULL.with_detail(channel_depth as u32));
            }
        }

        // Commit: take carried handles from the table into the in-flight message.
        let mut carried = Vec::with_capacity(resolved_indices.len());
        for idx in resolved_indices {
            let slot = state.slots[idx];
            state.slots[idx].occupied = false;
            carried.push(InFlightHandle {
                obj_type: slot.obj_type,
                obj_id: slot.obj_id,
                rights: slot.rights,
                parent: slot.parent,
                vacated: ParentLink {
                    slot: idx as u32,
                    generation: slot.generation,
                },
                revoked: false,
            });
        }

        let peer = side.other();
        let packets = {
            let ch = state.channels.get_mut(&pair).ok_or(PEER_CLOSED)?;
            let old_signals = ch.signals(peer);
            ch.inboxes[peer.idx()].push_back(QueuedMessage {
                bytes: bytes.to_vec(),
                handles: carried,
            });
            let new_signals = ch.signals(peer);
            HostState::fire_observers(&mut ch.observers[peer.idx()], old_signals, new_signals)
        };

        for (port_id, pkt) in packets {
            state.queue_observer_packet(port_id, pkt);
        }
        Ok(())
    }

    fn channel_recv(&self, channel: RawHandle) -> Result<Option<RawChannelMessage>, SolError> {
        let mut state = self.lock();
        let (_, obj_id, _) =
            state.resolve_typed(channel, ObjType::CHANNEL, Rights::CHANNEL_RECEIVE)?;
        let ObjId::ChannelEnd { pair, side } = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };

        let needed_slots = {
            let Some(ch) = state.channels.get(&pair) else {
                return Err(PEER_CLOSED);
            };
            if ch.closed[side.idx()] {
                return Err(PEER_CLOSED);
            }
            match ch.inboxes[side.idx()].front() {
                Some(front) => front.handles.iter().filter(|h| !h.revoked).count(),
                None if ch.closed[side.other().idx()] => return Err(PEER_CLOSED),
                None => return Ok(None),
            }
        };

        if state.free_slot_count() < needed_slots {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }

        let mut msg = state
            .channels
            .get_mut(&pair)
            .and_then(|ch| ch.inboxes[side.idx()].pop_front())
            .ok_or(PEER_CLOSED)?;

        let mut minted = Vec::with_capacity(needed_slots);
        for i in 0..msg.handles.len() {
            let carried = msg.handles[i];
            if carried.revoked {
                continue;
            }
            let raw = state.mint(
                carried.obj_type,
                carried.obj_id,
                carried.rights,
                carried.parent,
            )?;
            let landed = ParentLink {
                slot: raw.index(),
                generation: raw.generation(),
            };
            state.relink_all(carried.vacated, Some(landed));
            HostState::relink_slice(&mut msg.handles[i + 1..], carried.vacated, Some(landed));
            minted.push((raw, carried.obj_type, carried.rights));
        }

        Ok(Some(RawChannelMessage {
            bytes: msg.bytes,
            handles: minted,
        }))
    }

    fn event_create(&self) -> Result<RawHandle, SolError> {
        let mut state = self.lock();
        if state.free_slot_count() < 1 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }
        let id = state.alloc_obj_id();
        state.events.insert(
            id,
            EventState {
                signals: 0,
                refs: 1,
                observers: Vec::new(),
            },
        );
        state.mint(
            ObjType::EVENT,
            ObjId::Event(id),
            ObjType::EVENT.default_rights(),
            None,
        )
    }

    fn event_signal(&self, event: RawHandle, signals: u32) -> Result<u32, SolError> {
        let offending = signals & !USER_SIGNAL_ALL;
        if offending != 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
        }
        let mut state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(event, ObjType::EVENT, Rights::EVENT_SIGNAL)?;
        let ObjId::Event(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };

        let (newly_asserted, packets) = {
            let ev = state
                .events
                .get_mut(&id)
                .ok_or(AUTHORITY_REVOKED.with_detail(event.index()))?;
            let old = ev.signals;
            let newly = signals & !old;
            ev.signals |= signals;
            let new = ev.signals;
            let packets = HostState::fire_observers(&mut ev.observers, old, new);
            (newly, packets)
        };
        for (port_id, pkt) in packets {
            state.queue_observer_packet(port_id, pkt);
        }
        Ok(newly_asserted)
    }

    fn event_clear(&self, event: RawHandle, signals: u32) -> Result<(), SolError> {
        let offending = signals & !USER_SIGNAL_ALL;
        if offending != 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
        }
        let mut state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(event, ObjType::EVENT, Rights::EVENT_SIGNAL)?;
        let ObjId::Event(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let ev = state
            .events
            .get_mut(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(event.index()))?;
        ev.signals &= !signals;
        Ok(())
    }

    fn event_signals(&self, event: RawHandle) -> Result<u32, SolError> {
        let state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(event, ObjType::EVENT, Rights::EVENT_WAIT)?;
        let ObjId::Event(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let ev = state
            .events
            .get(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(event.index()))?;
        Ok(ev.signals)
    }

    fn port_create(&self) -> Result<RawHandle, SolError> {
        let mut state = self.lock();
        if state.free_slot_count() < 1 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }
        let id = state.alloc_obj_id();
        state.ports.insert(
            id,
            PortState {
                queue: VecDeque::new(),
                refs: 1,
            },
        );
        state.mint(
            ObjType::PORT,
            ObjId::Port(id),
            ObjType::PORT.default_rights(),
            None,
        )
    }

    fn port_queue(&self, port: RawHandle, mut packet: PortPacket) -> Result<(), SolError> {
        let mut state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(port, ObjType::PORT, Rights::PORT_QUEUE)?;
        let ObjId::Port(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let limit = state.port_depth;
        let port_state = state
            .ports
            .get_mut(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(port.index()))?;
        if port_state.queue.len() >= limit {
            return Err(RESOURCE_RING_FULL.with_detail(limit as u32));
        }
        packet.status = PacketStatus::User;
        port_state.queue.push_back(packet);
        Ok(())
    }

    fn port_try_wait(&self, port: RawHandle) -> Result<Option<PortPacket>, SolError> {
        let mut state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(port, ObjType::PORT, Rights::PORT_WAIT)?;
        let ObjId::Port(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let port_state = state
            .ports
            .get_mut(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(port.index()))?;
        Ok(port_state.queue.pop_front())
    }

    fn port_bind(
        &self,
        source: RawHandle,
        port: RawHandle,
        key: u64,
        trigger: u32,
        persistent: bool,
    ) -> Result<(), SolError> {
        if trigger == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(TRIGGER_FIELD));
        }
        let mut state = self.lock();
        let (_, port_obj, _) = state.resolve_typed(port, ObjType::PORT, Rights::PORT_QUEUE)?;
        let ObjId::Port(port_id) = port_obj else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(1));
        };

        let src_idx = state.resolve(source)?;
        let src_slot = state.slots[src_idx];
        let limit = state.observers_per_source;

        let displaced = match src_slot.obj_id {
            ObjId::Event(event_id) => {
                if !src_slot.rights.contains(Rights::EVENT_WAIT) {
                    return Err(
                        AUTHORITY_MISSING_RIGHT.with_detail(Rights::EVENT_WAIT.bits() as u32)
                    );
                }
                let offending = trigger & !USER_SIGNAL_ALL;
                if offending != 0 {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
                }
                let ev = state
                    .events
                    .get_mut(&event_id)
                    .ok_or(AUTHORITY_REVOKED.with_detail(source.index()))?;
                HostState::arm_observer(
                    &mut ev.observers,
                    limit,
                    port_id,
                    key,
                    trigger,
                    persistent,
                )?
            }
            ObjId::ChannelEnd { pair, side } => {
                if !src_slot.rights.contains(Rights::CHANNEL_RECEIVE) {
                    return Err(
                        AUTHORITY_MISSING_RIGHT.with_detail(Rights::CHANNEL_RECEIVE.bits() as u32)
                    );
                }
                let offending = trigger & !CHANNEL_SIGNAL_ALL;
                if offending != 0 {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
                }
                let ch = state
                    .channels
                    .get_mut(&pair)
                    .ok_or(AUTHORITY_REVOKED.with_detail(source.index()))?;
                HostState::arm_observer(
                    &mut ch.observers[side.idx()],
                    limit,
                    port_id,
                    key,
                    trigger,
                    persistent,
                )?
            }
            ObjId::Port(_) | ObjId::Vmo(_) => {
                return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
            }
        };

        if let Some(old) = displaced {
            state.queue_observer_packet(old.port_id, PortPacket::cancelled(old.key, 0));
        }
        Ok(())
    }

    fn port_cancel(&self, port: RawHandle, key: u64) -> Result<bool, SolError> {
        let mut state = self.lock();
        let (_, port_obj, _) = state.resolve_typed(port, ObjType::PORT, Rights::PORT_QUEUE)?;
        let ObjId::Port(port_id) = port_obj else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };

        let mut removed = false;
        for ev in state.events.values_mut() {
            let before = ev.observers.len();
            ev.observers
                .retain(|o| !(o.port_id == port_id && o.key == key));
            if ev.observers.len() != before {
                removed = true;
            }
        }
        for ch in state.channels.values_mut() {
            for obs_list in &mut ch.observers {
                let before = obs_list.len();
                obs_list.retain(|o| !(o.port_id == port_id && o.key == key));
                if obs_list.len() != before {
                    removed = true;
                }
            }
        }
        if removed {
            state.queue_observer_packet(port_id, PortPacket::cancelled(key, 0));
        }
        Ok(removed)
    }

    fn vmo_create(&self, size: usize) -> Result<RawHandle, SolError> {
        if size == 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        }
        let mut state = self.lock();
        if state.free_slot_count() < 1 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }
        let id = state.alloc_obj_id();
        state.vmos.insert(
            id,
            VmoState {
                data: Arc::new(vec![0u8; size]),
                refs: 1,
            },
        );
        state.mint(
            ObjType::VmObject,
            ObjId::Vmo(id),
            ObjType::VmObject.default_rights(),
            None,
        )
    }

    fn vmo_size(&self, vmo: RawHandle) -> Result<usize, SolError> {
        let state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(vmo, ObjType::VmObject, Rights::INSPECT)?;
        let ObjId::Vmo(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let obj = state
            .vmos
            .get(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(vmo.index()))?;
        Ok(obj.data.len())
    }

    fn vmo_read(&self, vmo: RawHandle, offset: usize, dst: &mut [u8]) -> Result<usize, SolError> {
        let state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(vmo, ObjType::VmObject, Rights::VMO_READ)?;
        let ObjId::Vmo(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let obj = state
            .vmos
            .get(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(vmo.index()))?;
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(1))?;
        let slice = obj
            .data
            .get(offset..end)
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(1))?;
        dst.copy_from_slice(slice);
        Ok(dst.len())
    }

    fn vmo_write(&self, vmo: RawHandle, offset: usize, src: &[u8]) -> Result<usize, SolError> {
        let mut state = self.lock();
        let (_, obj_id, _) = state.resolve_typed(vmo, ObjType::VmObject, Rights::VMO_WRITE)?;
        let ObjId::Vmo(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        let obj = state
            .vmos
            .get_mut(&id)
            .ok_or(AUTHORITY_REVOKED.with_detail(vmo.index()))?;
        let end = offset
            .checked_add(src.len())
            .ok_or_else(|| ARGUMENT_INVALID_FIELD.with_detail(1))?;
        if end > obj.data.len() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(1));
        }
        // Detach copy-on-write snapshot buffer transparently on mutation.
        let buf = Arc::make_mut(&mut obj.data);
        buf[offset..end].copy_from_slice(src);
        Ok(src.len())
    }

    fn vmo_create_child(&self, vmo: RawHandle) -> Result<RawHandle, SolError> {
        let mut state = self.lock();
        let required = Rights::VMO_CHILD.merge(Rights::VMO_READ);
        let (_, obj_id, parent_rights) = state.resolve_typed(vmo, ObjType::VmObject, required)?;
        let ObjId::Vmo(id) = obj_id else {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
        };
        if state.free_slot_count() < 1 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(state.slots.len() as u32));
        }
        let shared = Arc::clone(
            &state
                .vmos
                .get(&id)
                .ok_or(AUTHORITY_REVOKED.with_detail(vmo.index()))?
                .data,
        );
        let child_rights = parent_rights.merge(Rights::VMO_WRITE);
        let child_id = state.alloc_obj_id();
        state.vmos.insert(
            child_id,
            VmoState {
                data: shared,
                refs: 1,
            },
        );
        state.mint(ObjType::VmObject, ObjId::Vmo(child_id), child_rights, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sol_abi::{DOMAIN_ARGUMENT, DOMAIN_AUTHORITY, DOMAIN_PEER, DOMAIN_RESOURCE};

    #[test]
    fn handle_generation_reuse_forged_and_type_confusion_fail_closed() {
        let backend = HostBackend::with_limits(8, 8, 8, 8).expect("limits");
        let ev = Handle::<Event>::create(&backend).expect("event");
        let old_raw = ev.raw();
        assert_eq!(old_raw.index(), 0);
        assert_eq!(old_raw.generation(), 1);
        assert_eq!(backend.live_handles(), 1);

        // Close and re-mint the same slot as a Port: generation bumps and stale
        // Event handle must never resolve to the new Port.
        ev.close(&backend).expect("close");
        let port = Handle::<Port>::create(&backend).expect("port");
        assert_eq!(port.raw().index(), old_raw.index());
        assert_eq!(port.raw().generation(), old_raw.generation() + 1);

        assert_eq!(
            backend.handle_info(old_raw),
            Err(AUTHORITY_REVOKED.with_detail(old_raw.index()))
        );
        assert_eq!(
            backend.handle_info(RawHandle::from_raw(port.raw().index(), 0)),
            Err(AUTHORITY_MISSING_CAPABILITY.with_detail(port.raw().index()))
        );
        assert_eq!(
            backend.handle_info(RawHandle::from_raw(99, 1)),
            Err(ARGUMENT_INVALID_FIELD.with_detail(99))
        );

        // Type confusion: passing a Port raw handle to event_signal fails closed.
        let err = backend
            .event_signal(port.raw(), 1)
            .expect_err("Port must not satisfy Event operation");
        assert_eq!(err.domain, DOMAIN_AUTHORITY);
        assert_eq!(err.code, AUTHORITY_MISSING_RIGHT.code);
    }

    #[test]
    fn duplicate_narrowing_close_splicing_and_transitive_revoke() {
        let backend = HostBackend::new();
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let send_dup = Rights::DUPLICATE.merge(Rights::CHANNEL_SEND);

        let child = a.duplicate(&backend, send_dup).expect("narrow child");
        assert_eq!(child.rights(), send_dup);

        // Child cannot widen back to CHANNEL_RECEIVE (both locally and on backend).
        assert_eq!(
            child
                .duplicate(&backend, ObjType::CHANNEL.default_rights())
                .unwrap_err()
                .code,
            AUTHORITY_MISSING_RIGHT.code
        );
        assert_eq!(
            backend
                .handle_duplicate(child.raw(), ObjType::CHANNEL.default_rights())
                .unwrap_err()
                .code,
            AUTHORITY_MISSING_RIGHT.code
        );

        let grandchild = child
            .duplicate(&backend, Rights::CHANNEL_SEND)
            .expect("grandchild");
        // Grandchild lacks DUPLICATE and cannot derive further.
        assert_eq!(
            grandchild
                .duplicate(&backend, Rights::EMPTY)
                .unwrap_err()
                .detail,
            Rights::DUPLICATE.bits() as u32
        );

        // Closing the middle handle splices grandchild to root `a`.
        child.close(&backend).expect("close child");
        assert!(grandchild.inspect_info(&backend).is_ok());

        // Revoking root `a` reaches the spliced grandchild too.
        let revoked = a.revoke(&backend).expect("revoke root");
        assert_eq!(revoked, 2);
        assert_eq!(
            grandchild.inspect_info(&backend).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );

        // Peer `b` now observes PEER_CLOSED because all handles to `a`'s end died.
        assert_eq!(b.recv(&backend), Err(PEER_CLOSED));
    }

    #[test]
    fn channel_fifo_handle_transfer_drain_before_peer_closed_and_limits() {
        let backend = HostBackend::with_limits(32, 2, 16, 8).expect("limits");
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");

        // Send a message carrying a narrowed VmObject handle.
        let vmo = Handle::<VmObject>::create(&backend, 16).expect("vmo");
        vmo.write(&backend, 0, b"soliton!").expect("write");
        let ro_vmo = vmo
            .duplicate(&backend, Rights::TRANSFER.merge(Rights::VMO_READ))
            .expect("ro dup");
        let transferred_raw = ro_vmo.raw();

        let mut send_handles = vec![ro_vmo.into_any()];
        a.send(&backend, b"msg-1", &mut send_handles)
            .expect("send 1");
        assert!(send_handles.is_empty(), "consumed handles cleared on Ok");
        // Sender's transferred slot is no longer valid in the handle table.
        assert_eq!(
            backend.handle_info(transferred_raw).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );

        // Fill channel depth (2); 3rd message fails locally with RESOURCE_RING_FULL.
        a.send(&backend, b"msg-2", &mut Vec::new()).expect("send 2");
        let err = a
            .send(&backend, b"msg-3", &mut Vec::new())
            .expect_err("depth full");
        assert_eq!(err.domain, DOMAIN_RESOURCE);
        assert_eq!(err, RESOURCE_RING_FULL.with_detail(2));

        // Self-transfer and missing TRANSFER right are refused all-or-nothing.
        let no_xfer = vmo
            .duplicate(&backend, Rights::VMO_READ)
            .expect("no transfer");
        assert_eq!(
            backend
                .channel_send(b.raw(), b"bad", &[no_xfer.raw()])
                .unwrap_err()
                .code,
            AUTHORITY_MISSING_RIGHT.code
        );
        assert!(no_xfer.inspect_info(&backend).is_ok(), "nothing consumed");
        assert_eq!(
            backend
                .channel_send(b.raw(), b"self", &[b.raw()])
                .unwrap_err()
                .domain,
            DOMAIN_ARGUMENT
        );

        // Close sender `a` while two messages are still queued: `b` drains both
        // FIFO before seeing PEER_CLOSED.
        a.close(&backend).expect("close sender");

        let mut msg1 = b.recv(&backend).expect("recv 1").expect("some msg 1");
        assert_eq!(msg1.bytes, b"msg-1");
        // Wrong downcast leaves the handle intact; matching downcast succeeds.
        assert!(msg1.take_handle::<Event>(0).is_err());
        let recv_vmo: Handle<VmObject> = msg1.take_handle::<VmObject>(0).expect("vmo");
        let mut buf = [0u8; 8];
        recv_vmo.read(&backend, 0, &mut buf).expect("read");
        assert_eq!(&buf, b"soliton!");
        assert_eq!(
            recv_vmo.write(&backend, 0, b"nope").unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code
        );

        let msg2 = b.recv(&backend).expect("recv 2").expect("some msg 2");
        assert_eq!(msg2.bytes, b"msg-2");
        assert!(msg2.handles.is_empty());

        let err = b.recv(&backend).expect_err("peer closed after drain");
        assert_eq!(err.domain, DOMAIN_PEER);
        assert_eq!(err, PEER_CLOSED);

        // Revoking the original `vmo` ancestor still revokes `recv_vmo` even
        // after it crossed a channel transfer!
        let revoked = vmo.revoke(&backend).expect("revoke vmo ancestor");
        assert_eq!(revoked, 3, "vmo + no_xfer + transferred recv_vmo");
        assert_eq!(
            recv_vmo.read(&backend, 0, &mut buf).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );
    }

    #[test]
    fn revoke_kills_in_flight_handles_before_receive() {
        let backend = HostBackend::new();
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let ev = Handle::<Event>::create(&backend).expect("event");
        let child = ev
            .duplicate(&backend, Rights::TRANSFER.merge(Rights::EVENT_SIGNAL))
            .expect("child");

        let mut handles = vec![child.into_any()];
        a.send(&backend, b"with-ev", &mut handles).expect("send");
        assert!(handles.is_empty());
        // Revoke ancestor while `child` sits unread in the channel inbox.
        let revoked = ev.revoke(&backend).expect("revoke");
        assert_eq!(revoked, 2, "root plus in-flight child");

        let msg = b.recv(&backend).expect("recv").expect("msg");
        assert_eq!(msg.bytes, b"with-ev");
        assert!(
            msg.handles.is_empty(),
            "revoked in-flight handle must never land in receiver"
        );
    }

    #[test]
    fn revoke_reaches_parent_and_child_received_in_same_message() {
        let backend = HostBackend::new();
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let root = Handle::<Event>::create(&backend).expect("event");
        let xfer_dup = Rights::TRANSFER
            .merge(Rights::DUPLICATE)
            .merge(Rights::EVENT_SIGNAL);
        let parent = root.duplicate(&backend, xfer_dup).expect("parent");
        let child = parent
            .duplicate(&backend, Rights::TRANSFER.merge(Rights::EVENT_SIGNAL))
            .expect("child");

        // Send [parent, child] in the same message; receiving parent must
        // relink child's parent pointer before child lands in the table.
        a.send(
            &backend,
            b"pair",
            &mut vec![parent.into_any(), child.into_any()],
        )
        .expect("send [parent, child]");

        let mut msg = b.recv(&backend).expect("recv").expect("msg");
        let recv_parent: Handle<Event> = msg.take_handle(0).expect("recv parent");
        let recv_child: Handle<Event> = msg.take_handle(0).expect("recv child");

        // Revoking the received parent must transitively revoke the received child.
        let revoked = recv_parent.revoke(&backend).expect("revoke recv_parent");
        assert_eq!(revoked, 2, "recv_parent + recv_child");
        assert_eq!(
            recv_child.inspect_info(&backend).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );
        // Root ancestor remains alive.
        assert!(root.inspect_info(&backend).is_ok());
    }

    #[test]
    fn revoke_reaches_live_descendant_after_closing_channel_with_unread_parent_chain() {
        let backend = HostBackend::new();
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let ancestor = Handle::<Event>::create(&backend).expect("event");
        let xfer_dup = Rights::TRANSFER
            .merge(Rights::DUPLICATE)
            .merge(Rights::EVENT_SIGNAL);

        // Chain: ancestor -> child -> grandchild -> live_great_grandchild.
        // Put [child, grandchild] unread into b's inbox (same message) and a
        // second chain [child2] / [grandchild2] across two unread messages.
        let child = ancestor.duplicate(&backend, xfer_dup).expect("child");
        let grandchild = child.duplicate(&backend, xfer_dup).expect("grandchild");
        let live_descendant = grandchild
            .duplicate(&backend, Rights::EVENT_SIGNAL)
            .expect("live_descendant");

        let child2 = ancestor.duplicate(&backend, xfer_dup).expect("child2");
        let grandchild2 = child2.duplicate(&backend, xfer_dup).expect("grandchild2");
        let live_descendant2 = grandchild2
            .duplicate(&backend, Rights::EVENT_SIGNAL)
            .expect("live_descendant2");

        a.send(
            &backend,
            b"same-msg",
            &mut vec![child.into_any(), grandchild.into_any()],
        )
        .expect("send same-msg");
        a.send(&backend, b"msg-child2", &mut vec![child2.into_any()])
            .expect("send child2");
        a.send(
            &backend,
            b"msg-grandchild2",
            &mut vec![grandchild2.into_any()],
        )
        .expect("send grandchild2");

        // Closing receiver `b` drops unread [child, grandchild] and [child2, grandchild2];
        // both live descendants must splice all the way back to `ancestor`.
        b.close(&backend).expect("close receiver b");
        assert!(live_descendant.inspect_info(&backend).is_ok());
        assert!(live_descendant2.inspect_info(&backend).is_ok());

        let revoked = ancestor.revoke(&backend).expect("revoke ancestor");
        assert_eq!(revoked, 3, "ancestor + both spliced live descendants");
        assert_eq!(
            live_descendant.inspect_info(&backend).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );
        assert_eq!(
            live_descendant2.inspect_info(&backend).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );
    }

    #[test]
    fn event_signals_and_port_observers_edge_persistent_cancel_and_death() {
        let backend = HostBackend::new();
        let ev = Handle::<Event>::create(&backend).expect("event");
        let port = Handle::<Port>::create(&backend).expect("port");

        // Reserved high signal bit (> bit 23) refused without mutating state.
        let reserved = 1u32 << 24;
        assert_eq!(
            ev.signal(&backend, reserved),
            Err(ARGUMENT_INVALID_FIELD.with_detail(reserved))
        );
        assert_eq!(ev.signals(&backend), Ok(0));

        // Zero trigger refused.
        assert_eq!(
            port.bind(&backend, &ev, 1, 0, false),
            Err(ARGUMENT_INVALID_FIELD.with_detail(TRIGGER_FIELD))
        );

        // One-shot observer on key 10, persistent observer on key 20.
        port.bind(&backend, &ev, 10, 0b01, false).expect("one-shot");
        port.bind(&backend, &ev, 20, 0b10, true)
            .expect("persistent");

        // User packet queues FIFO.
        port.queue(&backend, PortPacket::user(99, 0xCAFE))
            .expect("user pkt");
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::user(99, 0xCAFE)))
        );

        // Signal both bits -> both observers fire once.
        assert_eq!(ev.signal(&backend, 0b11), Ok(0b11));
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::signalled(10, 0b11)))
        );
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::signalled(20, 0b11)))
        );
        assert_eq!(port.try_wait(&backend), Ok(None));

        // Re-asserting already-set bits is NOT an edge.
        assert_eq!(ev.signal(&backend, 0b11), Ok(0));
        assert_eq!(port.try_wait(&backend), Ok(None));

        // Clear and re-assert: only the persistent observer (key 20) fires again.
        ev.clear(&backend, 0b11).expect("clear");
        assert_eq!(ev.signal(&backend, 0b11), Ok(0b11));
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::signalled(20, 0b11)))
        );
        assert_eq!(port.try_wait(&backend), Ok(None));

        // Explicit cancel withdraws key 20 and queues a Cancelled packet.
        assert_eq!(port.cancel(&backend, 20), Ok(true));
        assert_eq!(port.cancel(&backend, 20), Ok(false));
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::cancelled(20, 0)))
        );

        // Re-bind key 30 and close source event -> orphaned binding delivers Cancelled.
        port.bind(&backend, &ev, 30, 0b01, false).expect("bind 30");
        ev.close(&backend).expect("close event");
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::cancelled(30, 0)))
        );
    }

    #[test]
    fn channel_port_binding_notifies_readable_and_peer_closed() {
        let backend = HostBackend::new();
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let port = Handle::<Port>::create(&backend).expect("port");

        port.bind(&backend, &b, 1, SIGNAL_CHANNEL_READABLE, false)
            .expect("bind readable");
        port.bind(&backend, &b, 2, SIGNAL_CHANNEL_PEER_CLOSED, false)
            .expect("bind peer closed");

        a.send(&backend, b"ping", &mut Vec::new()).expect("send");
        let pkt = port.try_wait(&backend).expect("wait").expect("readable");
        assert_eq!(pkt.key, 1);
        assert_eq!(pkt.status, PacketStatus::Signalled);
        assert_ne!(pkt.signals & SIGNAL_CHANNEL_READABLE, 0);

        a.close(&backend).expect("close peer");
        let pkt = port.try_wait(&backend).expect("wait").expect("peer closed");
        assert_eq!(pkt.key, 2);
        assert_eq!(pkt.status, PacketStatus::Signalled);
        assert_ne!(pkt.signals & SIGNAL_CHANNEL_PEER_CLOSED, 0);
    }

    #[test]
    fn channel_transfer_cycles_reclaim_objects_and_deliver_cancelled_packets() {
        let backend = HostBackend::new();
        let port = Handle::<Port>::create(&backend).expect("port");

        // 1. Peer-in-own-inbox: send `b` + trapped Event + trapped VMO over `a`,
        //    then close `a`. The reachability sweep must reclaim channel, Event,
        //    and VMO and deliver Cancelled packets for every trapped observer.
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let trapped_ev = Handle::<Event>::create(&backend).expect("ev");
        let trapped_vmo = Handle::<VmObject>::create(&backend, 16).expect("vmo");
        port.bind(&backend, &b, 101, SIGNAL_CHANNEL_READABLE, true)
            .expect("bind b");
        port.bind(&backend, &trapped_ev, 102, 0b01, false)
            .expect("bind trapped_ev");

        a.send(
            &backend,
            b"self-pin",
            &mut vec![b.into_any(), trapped_ev.into_any(), trapped_vmo.into_any()],
        )
        .expect("send b into own inbox");
        // Sending on `a` fired the persistent READABLE observer on `b`; drain it.
        assert_eq!(
            port.try_wait(&backend),
            Ok(Some(PortPacket::signalled(101, SIGNAL_CHANNEL_READABLE)))
        );

        a.close(&backend).expect("close a");
        {
            let state = backend.lock();
            assert!(
                state.channels.is_empty(),
                "peer-in-own-inbox channel must be reclaimed"
            );
            assert!(state.events.is_empty(), "trapped event must be reclaimed");
            assert!(state.vmos.is_empty(), "trapped vmo must be reclaimed");
        }
        // Closing `a` first delivered peer-closed (not observed by key 101),
        // then sweep cancelled observer 101 on `b` and observer 102 on `trapped_ev`.
        let mut cancelled_keys = Vec::new();
        while let Some(pkt) = port.try_wait(&backend).expect("wait") {
            assert_eq!(pkt.status, PacketStatus::Cancelled);
            cancelled_keys.push(pkt.key);
        }
        assert_eq!(cancelled_keys, vec![101, 102]);

        // 2. Two-channel cycle: a1 sends b2 + ev1, a2 sends b1 + vmo2, then both
        //    a1 and a2 close. Neither channel nor any carried object may leak.
        let (a1, b1) = Handle::<Channel>::create(&backend).expect("pair 1");
        let (a2, b2) = Handle::<Channel>::create(&backend).expect("pair 2");
        let ev1 = Handle::<Event>::create(&backend).expect("ev1");
        let vmo2 = Handle::<VmObject>::create(&backend, 32).expect("vmo2");
        port.bind(&backend, &b1, 201, SIGNAL_CHANNEL_PEER_CLOSED, false)
            .expect("bind b1");
        port.bind(&backend, &b2, 202, SIGNAL_CHANNEL_PEER_CLOSED, false)
            .expect("bind b2");
        port.bind(&backend, &ev1, 203, 0b01, false)
            .expect("bind ev1");

        a1.send(&backend, b"c1", &mut vec![b2.into_any(), ev1.into_any()])
            .expect("send b2 on a1");
        a2.send(&backend, b"c2", &mut vec![b1.into_any(), vmo2.into_any()])
            .expect("send b1 on a2");
        a1.close(&backend).expect("close a1");
        a2.close(&backend).expect("close a2");

        {
            let state = backend.lock();
            assert!(
                state.channels.is_empty(),
                "two-channel cycle must be reclaimed"
            );
            assert!(state.events.is_empty(), "cycle-trapped event reclaimed");
            assert!(state.vmos.is_empty(), "cycle-trapped vmo reclaimed");
        }
        // Keys 201/202 fired Signalled on peer-close of a1/a2 (one-shot), and
        // trapped ev1's observer 203 received Cancelled on teardown.
        let mut saw_ev1_cancelled = false;
        while let Some(pkt) = port.try_wait(&backend).expect("wait cycle") {
            if pkt.key == 203 && pkt.status == PacketStatus::Cancelled {
                saw_ev1_cancelled = true;
            }
        }
        assert!(
            saw_ev1_cancelled,
            "observer on event trapped in two-channel cycle must receive Cancelled"
        );
    }

    #[test]
    fn channel_send_preserves_handles_on_ring_full_and_missing_transfer() {
        let backend = HostBackend::with_limits(16, 1, 8, 8).expect("limits");
        let (a, b) = Handle::<Channel>::create(&backend).expect("pair");
        let vmo = Handle::<VmObject>::create(&backend, 16).expect("vmo");
        vmo.write(&backend, 0, b"keep").expect("write");

        // Fill channel depth (1) so the next send hits RESOURCE_RING_FULL.
        a.send(&backend, b"fill", &mut Vec::new()).expect("fill");

        let xfer_vmo = vmo
            .duplicate(&backend, Rights::TRANSFER.merge(Rights::VMO_READ))
            .expect("xfer dup");
        let xfer_raw = xfer_vmo.raw();
        let mut carried = vec![xfer_vmo.into_any()];
        assert_eq!(
            a.send(&backend, b"retry-me", &mut carried).unwrap_err(),
            RESOURCE_RING_FULL.with_detail(1)
        );
        // Handle ownership and backend table liveness survive RESOURCE_RING_FULL.
        assert_eq!(carried.len(), 1);
        assert_eq!(carried[0].raw(), xfer_raw);
        assert!(backend.handle_info(xfer_raw).is_ok());

        // Drain the blocking message, then retry the exact same Vec successfully.
        assert_eq!(
            b.recv(&backend).expect("recv fill").expect("fill").bytes,
            b"fill"
        );
        a.send(&backend, b"retry-me", &mut carried)
            .expect("retry succeeds");
        assert!(carried.is_empty(), "successful send clears handles");
        assert_eq!(
            backend.handle_info(xfer_raw).unwrap_err().code,
            AUTHORITY_REVOKED.code
        );
        let mut delivered = b.recv(&backend).expect("recv retry").expect("retry msg");
        let recv_vmo: Handle<VmObject> = delivered.take_handle(0).expect("recv vmo");
        let mut buf = [0u8; 4];
        recv_vmo.read(&backend, 0, &mut buf).expect("read");
        assert_eq!(&buf, b"keep");

        // Missing-TRANSFER refusal through Handle::<Channel>::send leaves both
        // a valid preceding handle and the non-transferable handle intact.
        let good = Handle::<Event>::create(&backend).expect("good event");
        let no_xfer = vmo
            .duplicate(&backend, Rights::VMO_READ)
            .expect("no transfer");
        let good_raw = good.raw();
        let no_xfer_raw = no_xfer.raw();
        let mut mixed = vec![good.into_any(), no_xfer.into_any()];
        assert_eq!(
            a.send(&backend, b"bad", &mut mixed).unwrap_err(),
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32)
        );
        assert_eq!(mixed.len(), 2);
        assert_eq!(mixed[0].raw(), good_raw);
        assert_eq!(mixed[1].raw(), no_xfer_raw);
        assert!(backend.handle_info(good_raw).is_ok());
        assert!(backend.handle_info(no_xfer_raw).is_ok());

        // Caller still owns both handles and can recover/close them cleanly.
        let recovered_no_xfer: Handle<VmObject> = mixed.pop().unwrap().downcast().expect("vmo");
        let recovered_good: Handle<Event> = mixed.pop().unwrap().downcast().expect("event");
        recovered_no_xfer.close(&backend).expect("close no_xfer");
        recovered_good.close(&backend).expect("close good");
    }

    #[test]
    fn vmo_read_write_bounds_rights_and_cow_snapshot_isolation() {
        let backend = HostBackend::new();

        // Zero-sized VMO refused.
        assert_eq!(
            Handle::<VmObject>::create(&backend, 0).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(0)
        );

        let parent = Handle::<VmObject>::create(&backend, 32).expect("32-byte vmo");
        assert_eq!(parent.size(&backend), Ok(32));
        parent.write(&backend, 4, b"hello").expect("write");

        // Out-of-bounds read/write fail closed.
        let mut oob = [0u8; 8];
        assert_eq!(
            parent.read(&backend, 28, &mut oob),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );
        assert_eq!(
            parent.write(&backend, 30, b"1234"),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );

        // CoW child sees parent's snapshot bytes, then diverges on write without
        // mutating parent (and parent writes do not mutate child).
        let child = parent.create_child(&backend).expect("cow child");
        let mut buf = [0u8; 5];
        child.read(&backend, 4, &mut buf).expect("read child");
        assert_eq!(&buf, b"hello");

        child.write(&backend, 4, b"world").expect("write child");
        parent.read(&backend, 4, &mut buf).expect("read parent");
        assert_eq!(&buf, b"hello", "child write must not mutate parent");

        parent.write(&backend, 4, b"SOLIT").expect("write parent");
        child.read(&backend, 4, &mut buf).expect("read child again");
        assert_eq!(&buf, b"world", "parent write must not mutate child");

        // Rights enforcement: read-only duplicate cannot write or create_child.
        let ro = parent
            .duplicate(&backend, Rights::VMO_READ)
            .expect("read-only");
        assert_eq!(
            ro.write(&backend, 0, b"x").unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code
        );
        assert_eq!(
            ro.create_child(&backend).unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code
        );
        assert_eq!(
            ro.size(&backend).unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code
        );
    }

    #[test]
    fn vmo_create_child_refuses_rights_escalation_and_checks_authority_before_quota() {
        let backend = HostBackend::new();
        let parent = Handle::<VmObject>::create(&backend, 16).expect("vmo");
        parent.write(&backend, 0, b"secret!!").expect("write");

        // A handle carrying VMO_CHILD without VMO_READ cannot create a child
        // (neither through Handle<VmObject> nor raw Backend::vmo_create_child).
        let child_only = parent
            .duplicate(&backend, Rights::VMO_CHILD)
            .expect("child-only dup");
        assert_eq!(
            child_only.create_child(&backend).unwrap_err(),
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::VMO_READ.bits() as u32)
        );
        assert_eq!(
            backend.vmo_create_child(child_only.raw()).unwrap_err(),
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::VMO_READ.bits() as u32)
        );

        // A handle with VMO_CHILD | VMO_READ (and no INSPECT/TRANSFER/DUPLICATE)
        // produces a CoW child that may read/write its private copy without
        // widening non-write rights.
        let read_child = parent
            .duplicate(&backend, Rights::VMO_CHILD.merge(Rights::VMO_READ))
            .expect("read+child dup");
        let snap = read_child.create_child(&backend).expect("snapshot child");
        let expected_rights = Rights::VMO_CHILD
            .merge(Rights::VMO_READ)
            .merge(Rights::VMO_WRITE);
        assert_eq!(snap.rights(), expected_rights);
        assert_eq!(
            snap.inspect_info(&backend),
            Ok((ObjType::VmObject, expected_rights))
        );
        let mut buf = [0u8; 8];
        snap.read(&backend, 0, &mut buf).expect("read snap");
        assert_eq!(&buf, b"secret!!");
        snap.write(&backend, 0, b"private!").expect("write snap");
        parent.read(&backend, 0, &mut buf).expect("parent intact");
        assert_eq!(&buf, b"secret!!");
        assert_eq!(
            snap.size(&backend).unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code,
            "INSPECT must not be widened"
        );
        assert_eq!(
            snap.duplicate(&backend, Rights::VMO_READ).unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code,
            "DUPLICATE must not be widened"
        );

        // Full handle table: authority checks must run *before* quota checks so
        // forged, stale, or unauthorized handles receive AUTHORITY_* instead of
        // RESOURCE_QUOTA_EXHAUSTED.
        let tight = HostBackend::with_limits(1, 2, 2, 1).expect("tight");
        let ev = Handle::<Event>::create(&tight).expect("fill sole slot");
        let stale_raw = ev.raw();
        assert_eq!(
            tight
                .vmo_create_child(RawHandle::from_raw(0, 0))
                .unwrap_err(),
            AUTHORITY_MISSING_CAPABILITY.with_detail(0)
        );
        assert_eq!(
            tight
                .vmo_create_child(RawHandle::from_raw(0, stale_raw.generation() + 1))
                .unwrap_err(),
            AUTHORITY_REVOKED.with_detail(0)
        );
        assert_eq!(
            tight.vmo_create_child(ev.raw()).unwrap_err().code,
            AUTHORITY_MISSING_RIGHT.code
        );
        ev.close(&tight).expect("free slot");

        let full_vmo = Handle::<VmObject>::create(&tight, 8).expect("fill sole slot with vmo");
        // Authorized handle on a full table gets RESOURCE_QUOTA_EXHAUSTED cleanly
        // without leaking an extra VmoState.
        assert_eq!(
            full_vmo.create_child(&tight).unwrap_err(),
            RESOURCE_QUOTA_EXHAUSTED.with_detail(1)
        );
        assert_eq!(tight.lock().vmos.len(), 1);
    }

    #[test]
    fn host_backend_is_send_and_sync_across_threads() {
        let backend = HostBackend::new();
        let (tx, rx) = Handle::<Channel>::create(&backend).expect("pair");

        std::thread::scope(|scope| {
            let sender = scope.spawn(|| {
                for i in 0u8..8 {
                    tx.send(&backend, &[i; 4], &mut Vec::new()).expect("send");
                }
                tx.close(&backend).expect("close tx");
            });

            let mut received = Vec::new();
            loop {
                match rx.recv(&backend) {
                    Ok(Some(msg)) => received.push(msg.bytes),
                    Ok(None) => std::thread::yield_now(),
                    Err(err) if err == PEER_CLOSED => break,
                    Err(err) => panic!("unexpected recv error: {err:?}"),
                }
            }
            sender.join().expect("sender join");
            assert_eq!(received.len(), 8);
            for (i, payload) in received.iter().enumerate() {
                assert_eq!(payload.as_slice(), &[i as u8; 4]);
            }
        });
    }

    #[test]
    fn dyn_backend_quotas_displacement_oversize_and_generation_wrap() {
        // Zero limits fail closed.
        assert_eq!(
            HostBackend::with_limits(0, 1, 1, 1).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(0)
        );
        assert_eq!(
            HostBackend::with_limits(1, 0, 1, 1).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(1)
        );
        assert_eq!(
            HostBackend::with_limits(1, 1, 0, 1).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(2)
        );
        assert_eq!(
            HostBackend::with_limits(1, 1, 1, 0).unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(3)
        );

        // Exercise `&dyn Backend` trait-object dispatch across all object types.
        let host = HostBackend::with_limits(4, 2, 2, 1).expect("limits");
        let backend: &dyn Backend = &host;

        let ev = Handle::<Event>::create(backend).expect("event");
        let port = Handle::<Port>::create(backend).expect("port");
        let (a, b) = Handle::<Channel>::create(backend).expect("pair");
        // Handle table is now full (4/4): creating a 5th fails with RESOURCE_QUOTA_EXHAUSTED.
        assert_eq!(
            Handle::<VmObject>::create(backend, 8).unwrap_err(),
            RESOURCE_QUOTA_EXHAUSTED.with_detail(4)
        );

        // Oversize channel payload refused without mutating state.
        assert_eq!(
            a.send(backend, &[0u8; MAX_MSG_BYTES + 1], &mut Vec::new())
                .unwrap_err(),
            ARGUMENT_INVALID_FIELD.with_detail(MAX_MSG_BYTES as u32)
        );

        // Re-binding the same `(port, key)` displaces the old observer with Cancelled.
        port.bind(backend, &ev, 7, 0b01, false).expect("first bind");
        port.bind(backend, &ev, 7, 0b10, false)
            .expect("displace bind");
        assert_eq!(
            port.try_wait(backend),
            Ok(Some(PortPacket::cancelled(7, 0)))
        );

        // Observer limit (1) refuses a second distinct key on the same event.
        assert_eq!(
            port.bind(backend, &ev, 8, 0b01, false).unwrap_err(),
            RESOURCE_QUOTA_EXHAUSTED.with_detail(1)
        );

        // Port queue depth (2) refuses a 3rd packet with RESOURCE_RING_FULL.
        port.queue(backend, PortPacket::user(1, 1)).expect("pkt 1");
        port.queue(backend, PortPacket::user(2, 2)).expect("pkt 2");
        assert_eq!(
            port.queue(backend, PortPacket::user(3, 3)).unwrap_err(),
            RESOURCE_RING_FULL.with_detail(2)
        );

        // Close a/b/port/ev, age slot 0 to u32::MAX, and verify re-mint skips 0.
        a.close(backend).expect("close a");
        b.close(backend).expect("close b");
        port.close(backend).expect("close port");
        ev.close(backend).expect("close ev");
        host.lock().slots[0].generation = u32::MAX;

        let vmo = Handle::<VmObject>::create(backend, 16).expect("vmo after wrap");
        assert_eq!(vmo.raw().index(), 0);
        assert_eq!(
            vmo.raw().generation(),
            1,
            "generation wrap must skip 0 so zeroed handles stay invalid"
        );
        // Checked-add overflow in VMO read/write fails closed.
        let mut byte = [0u8; 1];
        assert_eq!(
            vmo.read(backend, usize::MAX, &mut byte),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );
        assert_eq!(
            vmo.write(backend, usize::MAX, &[1]),
            Err(ARGUMENT_INVALID_FIELD.with_detail(1))
        );
    }
}
