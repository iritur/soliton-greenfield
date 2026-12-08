// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The kernel: the object table, its per-kind pools, and the one place
//! where references are counted (§3.2, M1 1.3).
//!
//! [`Kernel`] owns one fixed-capacity pool per object kind plus the
//! [`ObjectTable`] that names them. Everything a caller can do to kernel
//! state — create, mint a handle, drop a handle, transfer, exit, kill — is
//! a method here, because every one of those steps moves a reference count,
//! and the count is only correct if it moves at exactly one choke point.
//!
//! Rules this module exists to enforce (§3.2, F A20/A21, ADR-028):
//!
//! - **Create and mint are separate steps, always adjacent.** A fresh
//!   object holds no reference; the create path mints the first handle (or
//!   adds the structural link) back-to-back, and a failure after the alloc
//!   destroys the object again — a refused call changes nothing.
//! - **The creator pays.** Every object records the process charged for it;
//!   the charge is checked against that process's quota *before* anything
//!   is allocated, and refunded at destruction — even after the payer
//!   exited (its tombstone record keeps the counter).
//! - **Structural references mirror the tree.** A child job holds one
//!   reference on its parent, a process on its job and on its root Vmar, a
//!   thread on its process. They are added at creation and released at
//!   destruction — never at exit, which is why a tombstone survives while
//!   its threads are referenced.
//! - **Destruction is a queue, not a stack.** `drain` destroys
//!   lowest-index-first until quiet; a destructor that releases the last
//!   reference of a dependency queues it for the same loop. Kill cascades
//!   of any depth cost no call stack.
//! - **A revoke crosses every table.** Wave-1 revoke handled one table;
//!   here the dead slots are recorded absolutely (owner, slot, generation)
//!   and waves run over every process's table and every in-flight transfer
//!   until nothing more dies — a copy transferred to another process is
//!   still a child (§3.2), and its death is the point of the exercise.
//!
//! Capacities are the M1 skeleton's generous constants; they move into the
//! kernel profile configuration (`17-architecture.md` §3.9) when sol-core
//! links into the boot binary.
//!
//! Status: M1 1.3 (`docs/plan/21-roadmap.md`); the IPC object kinds
//! (channels, ports, events, futexes — `ipc`) and the syscall dispatcher
//! join in the integration slice.

#![deny(unsafe_code)]

use core::result::Result;
use sol_abi::{
    ARGUMENT_INVALID_FIELD, AUTHORITY_MISSING_RIGHT, AUTHORITY_REVOKED, INTERNAL_CORRUPT_STATE,
    ObjType, PEER_CLOSED, RESOURCE_QUOTA_EXHAUSTED, Rights, SolError,
};

use crate::handle::{Handle, Link, RemovedHandle};
use crate::ipc::Waiter;
use crate::ipc::{
    ChannelPair, Event as IpcEvent, Futex as IpcFutex, ObserverSet, Packet, PacketQueue, Side,
    WaitQueue,
};
use crate::job::{JOB_CHILDREN, JOB_PROCESSES, Job};
use crate::koid::KoId;
use crate::object::{ObjSnapshot, ObjectTable};
use crate::process::{PROCESS_KILLED, Process, ProcessLimits, ProcessState};
use crate::thread::{Thread, ThreadState};
use crate::vmar::Vmar;

/// Object-table capacity: every object of every kind, at once.
pub const OBJECTS: usize = 256;
/// Job pool capacity.
pub const JOBS: usize = 32;
/// Process pool capacity.
pub const PROCESSES: usize = 64;
/// Thread pool capacity.
pub const THREADS: usize = 64;
/// Vmar pool capacity.
pub const VMARS: usize = 64;
/// In-flight transfer records (handles travelling through a channel).
pub const IN_FLIGHT: usize = 16;
/// Event pool capacity.
pub const EVENTS: usize = 16;
/// Port pool capacity.
pub const PORTS: usize = 16;
/// Futex pool capacity.
pub const FUTEXES: usize = 16;
/// Channel pool capacity (one object = one pair of endpoints).
pub const CHANNELS: usize = 16;

/// Most observers one waitable source carries.
const OBSERVERS: usize = 8;
/// Most packets one port queues.
const PORT_QUEUE_DEPTH: usize = 16;
/// Most threads parked on one port or futex.
const PARK_DEPTH: usize = 8;
/// Most messages one channel pair queues (both directions, shared).
const CHANNEL_DEPTH: usize = 4;

/// An event: the signal word plus the observers armed on it. The bindings
/// live on the source so a signal change finds its ports without walking
/// the kernel.
pub(crate) struct EventCore {
    pub(crate) event: crate::ipc::Event,
    pub(crate) observers: crate::ipc::ObserverSet<OBSERVERS>,
}

/// A port: the bounded packet queue plus the threads parked on it. A
/// parked thread re-calls `port_wait` when the scheduler glue resumes it;
/// packets accumulate in the queue meanwhile.
pub(crate) struct PortCore {
    pub(crate) queue: crate::ipc::PacketQueue<PORT_QUEUE_DEPTH>,
    pub(crate) waiting: crate::ipc::WaitQueue<PARK_DEPTH>,
}

/// A futex: the waiter queue over a word that lives in user memory.
pub(crate) struct FutexCore {
    pub(crate) futex: crate::ipc::Futex<PARK_DEPTH>,
}

/// A channel: the message pipe. A carried handle travels as its
/// in-flight record's slot index (the record holds the reference while
/// the message queues).
///
/// Slice limitation, stated where it will be read: today every send writes
/// one shared FIFO and every receive drains it — per-endpoint identity
/// (`Side`'s two inboxes), `endpoint_closed` and `PEER_CLOSED` arrive with
/// the endpoint-object slice. SEND and RECEIVE rights still gate each
/// direction at dispatch.
pub(crate) struct ChannelCore {
    /// The channel's own identity — what the reachability sweep keys on
    /// (a pool slot does not know its object's id).
    pub(crate) id: KoId,
    /// Set when the channel's first handle mints. The sweep ignores an
    /// un-armed channel: the create-then-mint window is legitimate (the
    /// dispatcher mints within one operation), and an un-armed channel
    /// that never gets a handle is a dispatcher bug the ledger tests
    /// catch, not a leak the sweep must reclaim.
    pub(crate) armed: bool,
    pub(crate) pair: crate::ipc::ChannelPair<CHANNEL_DEPTH, u16>,
}

/// Every slot that can die in one revoke: every handle slot of every
/// process, plus every in-flight record.
const REVOKE_DEAD: usize = PROCESSES * crate::process::PROCESS_HANDLES + IN_FLIGHT;

/// Who called the kernel: a process and one of its threads.
///
/// Explicit, never ambient (invariant I6's sibling rule for authority):
/// the dispatcher receives a `Caller` from the entry path; nothing in
/// sol-core holds a "current thread".
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Caller {
    /// The calling process.
    pub process: KoId,
    /// The calling thread.
    pub thread: KoId,
}

/// One handle travelling through a channel, out of any table.
///
/// The record holds the reference the handle held; [`Kernel::transfer_in`]
/// mints it into the destination table (still a child of the lineage it
/// came from), [`Kernel::discard_in_flight`] releases it when the message
/// dies unread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct InFlight {
    obj: KoId,
    ty: ObjType,
    rights: Rights,
    lineage: Link,
    /// The absolute location of the slot the handle vacated when it was
    /// taken. Descendants derived from the handle BEFORE the transfer keep
    /// pointing at this slot; a revoke must know it died here (else they
    /// escape — the F A20 failure), and a landing or an unread death must
    /// re-link them.
    vacated: Link,
}

/// The kernel.
pub struct Kernel {
    objects: ObjectTable<OBJECTS>,
    jobs: [Option<Job>; JOBS],
    processes: [Option<Process>; PROCESSES],
    threads: [Option<Thread>; THREADS],
    vmars: [Option<Vmar>; VMARS],
    in_flight: [Option<InFlight>; IN_FLIGHT],
    events: [Option<EventCore>; EVENTS],
    ports: [Option<PortCore>; PORTS],
    futexes: [Option<FutexCore>; FUTEXES],
    channels: [Option<ChannelCore>; CHANNELS],
}

impl Kernel {
    /// An unbooted, all-empty kernel suitable for `static` placement and
    /// in-place initialization via [`Kernel::boot_in_place`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            objects: ObjectTable::new(),
            jobs: [const { None }; JOBS],
            processes: [const { None }; PROCESSES],
            threads: [const { None }; THREADS],
            vmars: [const { None }; VMARS],
            in_flight: [const { None }; IN_FLIGHT],
            events: [const { None }; EVENTS],
            ports: [const { None }; PORTS],
            futexes: [const { None }; FUTEXES],
            channels: [const { None }; CHANNELS],
        }
    }

    /// Boot the kernel: a root job, an initial process (with a root Vmar and
    /// one running thread), and the bootstrap handles in the initial
    /// process's table — the minimal form of §3.8's bootstrap set: a handle
    /// to the root job (to create under), to its own process, and to its
    /// root Vmar. Nothing else is inherited (F A22): authority arrives by
    /// grant, never by descent.
    ///
    /// The initial process pays for all four bootstrap objects, so its
    /// object quota applies from the first `process_create`; `limits` must
    /// leave room for them (four objects) or the boot refuses.
    ///
    /// Returns the kernel and the [`Caller`] of the initial thread.
    pub fn boot(limits: ProcessLimits) -> Result<(Kernel, Caller), SolError> {
        let mut kernel = Self::empty();
        let caller = kernel.boot_in_place(limits)?;
        Ok((kernel, caller))
    }

    /// Initializes an [`Kernel::empty`] instance in place without staging a
    /// full `Kernel` value on the caller's stack — critical on bounded boot
    /// stacks where unoptimized debug codegen would otherwise materialize
    /// multiple ~115 KiB copies of `Kernel`.
    pub fn boot_in_place(&mut self, limits: ProcessLimits) -> Result<Caller, SolError> {
        if self.processes[0].is_some() || self.jobs[0].is_some() {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(0));
        }

        // The initial process's identity must exist before anything can name
        // it as payer; the slot is allocated first and its record completed
        // below.
        let placeholder = KoId::from_packed(0);
        let process = self.objects.alloc(ObjType::PROCESS, 0, placeholder)?;
        let job = self.objects.alloc(ObjType::JOB, 0, process)?;
        let vmar = self.objects.alloc(ObjType::VMAR, 0, process)?;
        let thread = self.objects.alloc(ObjType::THREAD, 0, process)?;
        self.set_payer(process, process)?;

        // Charge before placing anything: four objects, and the refusal (a
        // limits set too small to boot with) must not leave a half-booted
        // kernel behind.
        let mut init = Process::new(process, job, limits);
        for _ in 0..4 {
            init.charge_object()?;
        }

        self.jobs[0] = Some(Job::new(None));
        self.vmars[0] = Some(Vmar::new());
        self.threads[0] = Some(Thread::new(process));
        {
            let record = &mut self.processes[0];
            *record = Some(init);
            let placed = record.as_mut().expect("just placed");
            placed.set_vmar(vmar)?;
            placed.add_thread(thread)?;
        }
        // The initial process is a member of the root job — without this
        // listing, kill_job(root) skips it and its pinned handles keep every
        // tombstone in the tree alive forever.
        self.jobs[0]
            .as_mut()
            .expect("the root job was just placed")
            .add_process(process)?;

        // Structural references: process -> job, process -> vmar,
        // thread -> process.
        self.objects.add_ref(job)?;
        self.objects.add_ref(vmar)?;
        self.objects.add_ref(process)?;

        // Bootstrap handles, full default rights (§3.2: creation grants the
        // type's default set; only derivation narrows).
        self.mint_handle(
            process,
            job,
            ObjType::JOB,
            ObjType::JOB.vocabulary(),
            Link::NONE,
        )?;
        self.mint_handle(
            process,
            process,
            ObjType::PROCESS,
            ObjType::PROCESS.vocabulary(),
            Link::NONE,
        )?;
        self.mint_handle(
            process,
            vmar,
            ObjType::VMAR,
            ObjType::VMAR.vocabulary(),
            Link::NONE,
        )?;
        // The initial thread, too: an object nothing references would sit at
        // refs == 0 forever — never queued for destruction — while its
        // structural reference pins the process. Every created object is
        // made reachable in the same breath (the dispatcher mints after
        // every create; boot is no exception).
        self.mint_handle(
            process,
            thread,
            ObjType::THREAD,
            ObjType::THREAD.vocabulary(),
            Link::NONE,
        )?;

        Ok(Caller { process, thread })
    }

    /// The boot process's identity, for callers that keep only the
    /// [`Caller`].
    #[must_use]
    pub const fn boot_process(caller: &Caller) -> KoId {
        caller.process
    }

    // ---- resolution ----

    /// What a live handle names: its type, rights and kernel object.
    pub fn resolve_handle(
        &mut self,
        owner: KoId,
        handle: Handle,
    ) -> Result<(ObjType, Rights, Option<KoId>), SolError> {
        let process = self.process_record(owner)?;
        process.table().lookup_full(handle)
    }

    /// Snapshot an object id, refusing stale identities as revoked
    /// authority (a live handle should never name a dead object — the
    /// reference counting would have kept it alive — so this refusal is a
    /// kernel bug, reported as such).
    fn snapshot(&self, id: KoId) -> Result<ObjSnapshot, SolError> {
        self.objects
            .snapshot(id)
            .ok_or_else(|| INTERNAL_CORRUPT_STATE.with_detail(id.index()))
    }

    /// The process record for `id`, copied out.
    pub(crate) fn process_record(&self, id: KoId) -> Result<Process, SolError> {
        let snap = self.snapshot(id)?;
        if snap.kind != ObjType::PROCESS {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(id.index()));
        }
        self.processes[snap.cell as usize].ok_or(INTERNAL_CORRUPT_STATE.with_detail(snap.cell))
    }

    /// Mutable process record.
    fn process_mut(&mut self, id: KoId) -> Result<&mut Process, SolError> {
        let snap = self.snapshot(id)?;
        if snap.kind != ObjType::PROCESS {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(id.index()));
        }
        self.processes[snap.cell as usize]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(snap.cell))
    }

    /// Fix a slot's payer (bootstrap only: the initial process pays for
    /// itself, and its id did not exist when the slot was allocated).
    fn set_payer(&mut self, id: KoId, payer: KoId) -> Result<(), SolError> {
        self.objects.set_payer(id, payer)
    }

    // ---- the reference choke point ----

    /// Mint a handle for `obj` into `owner`'s table, counting the
    /// reference. The owner's handle quota is checked first; a refused
    /// mint changes nothing.
    pub(crate) fn mint_handle(
        &mut self,
        owner: KoId,
        obj: KoId,
        ty: ObjType,
        rights: Rights,
        parent: Link,
    ) -> Result<Handle, SolError> {
        {
            let process = self.process_record(owner)?;
            let bound = process.limits().effective_handles();
            if process.table().live_handles() >= bound {
                return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
            }
        }
        self.objects.add_ref(obj)?;
        self.objects.note_table_mint(obj)?;
        if ty == ObjType::CHANNEL {
            let cell = self.ipc_cell(obj, ObjType::CHANNEL)?;
            if let Some(core) = self.channels[cell].as_mut() {
                core.armed = true;
            }
        }
        let minted = self
            .process_mut(owner)?
            .table_mut()
            .mint_linked_internal(ty, rights, obj, parent);
        if minted.is_err() {
            // The quota check precludes the capacity failure, but the
            // rollback is the invariant: a refused mint releases the
            // reference it took.
            self.objects.release_ref(obj)?;
            self.drain()?;
        }
        minted
    }

    /// Close a handle, releasing its reference and draining what dies with
    /// it. Returns the record the kernel dropped (the dispatcher's
    /// `handle_close` arm ignores it).
    pub(crate) fn drop_handle(
        &mut self,
        owner: KoId,
        handle: Handle,
    ) -> Result<RemovedHandle, SolError> {
        let record = self.process_mut(owner)?.table_mut().splice_remove(handle)?;
        if let Some(obj) = record.obj {
            self.objects.release_ref(obj)?;
            self.table_handle_removed(obj)?;
        }
        self.drain()?;
        Ok(record)
    }

    /// Release one reference; the caller drains. Private shortcut that
    /// keeps the `INTERNAL` refusal on kernel bugs.
    fn release(&mut self, obj: KoId) -> Result<(), SolError> {
        self.objects.release_ref(obj)?;
        Ok(())
    }

    /// A table handle naming `obj` went away. If the object is a CHANNEL
    /// and no table handle names it anywhere, it is unreachable forever —
    /// its own queued records pin its refs — so reachability, not raw
    /// refs, queues its destruction. The drain discards the records and
    /// their releases ride the same pass (a cascade may release an
    /// already-dead peer: `release_tolerant`).
    fn table_handle_removed(&mut self, obj: KoId) -> Result<(), SolError> {
        // The count alone decides nothing here: a zero can be the transient
        // of a transfer (the handle is in flight, about to land). The
        // drain's reachability sweep (`sweep_unreachable_channels`) is what
        // turns sustained zero — no table handle, no queued record — into
        // destruction.
        self.objects.note_table_drop(obj)?;
        Ok(())
    }

    /// Release one reference during a destruction cascade. Several queued
    /// records can hold references on one object; the first release kills
    /// it, the rest find it dead — that is the cascade working, not a
    /// bookkeeping bug, so it is tolerated here and only here.
    fn release_tolerant(&mut self, obj: KoId) -> Result<(), SolError> {
        if self.objects.snapshot(obj).is_none() {
            return Ok(());
        }
        self.objects.release_ref(obj)?;
        Ok(())
    }

    /// The lifecycle state of a process — what diagnostics and the negative
    /// suite probe without reaching into the pool.
    pub fn process_state(&self, id: KoId) -> Result<ProcessState, SolError> {
        Ok(self.process_record(id)?.state())
    }

    /// The job a process hangs off — what the negative suite pins authority
    /// flow against.
    pub fn process_job(&self, id: KoId) -> Result<KoId, SolError> {
        Ok(self.process_record(id)?.job())
    }

    /// Objects a process is still the payer of — the quota counter.
    pub fn charged_objects(&self, id: KoId) -> Result<u32, SolError> {
        Ok(self.process_record(id)?.charged_objects())
    }

    // ---- creation (check, allocate, link, charge — in that order) ----

    /// Create a child job under `parent`, charged to `creator`.
    pub(crate) fn create_job(&mut self, creator: KoId, parent: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        let parent_snap = self.snapshot(parent)?;
        if parent_snap.kind != ObjType::JOB {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(parent.index()));
        }
        let parent_cell = parent_snap.cell as usize;
        let parent_job =
            self.jobs[parent_cell].ok_or(INTERNAL_CORRUPT_STATE.with_detail(parent_cell as u32))?;

        // Every bound is checked before anything is allocated.
        if !parent_job.has_child_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(JOB_CHILDREN as u32));
        }
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..JOBS).find(|i| self.jobs[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(JOBS as u32));
        };

        let job = self.objects.alloc(ObjType::JOB, cell as u32, creator)?;
        self.jobs[cell] = Some(Job::new(Some(parent)));
        self.jobs[parent_cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(parent_cell as u32))?
            .add_child(job)?;
        // Structural: the child holds one reference on its parent.
        self.objects.add_ref(parent)?;
        self.process_mut(creator)?.charge_object()?;
        Ok(job)
    }

    /// Create a process under `job` — with its root Vmar — charged to
    /// `creator`. Returns `(process, vmar)`: the pair `process_create`
    /// returns, per its declared signature.
    pub(crate) fn create_process(
        &mut self,
        creator: KoId,
        job: KoId,
    ) -> Result<(KoId, KoId), SolError> {
        let creator_record = self.process_record(creator)?;
        let job_snap = self.snapshot(job)?;
        if job_snap.kind != ObjType::JOB {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(job.index()));
        }
        let job_cell = job_snap.cell as usize;
        let parent_job =
            self.jobs[job_cell].ok_or(INTERNAL_CORRUPT_STATE.with_detail(job_cell as u32))?;

        // Two objects (process and root Vmar) at once: both bounds checked
        // up front, so a refusal leaves nothing behind.
        if !parent_job.has_process_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(JOB_PROCESSES as u32));
        }
        if creator_record.charged_objects() + 2 > creator_record.limits().max_objects {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if self.objects.live_objects() + 2 > OBJECTS as u32 {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(process_cell) = (0..PROCESSES).find(|i| self.processes[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(PROCESSES as u32));
        };
        let Some(vmar_cell) = (0..VMARS).find(|i| self.vmars[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(VMARS as u32));
        };

        let process = self
            .objects
            .alloc(ObjType::PROCESS, process_cell as u32, creator)?;
        let vmar = self
            .objects
            .alloc(ObjType::VMAR, vmar_cell as u32, creator)?;
        // A child process inherits its creator's limits (the template rule
        // of §3.8; the manifest model refines it at WP 1.5).
        let limits = creator_record.limits();
        let mut record = Process::new(process, job, limits);
        record.set_vmar(vmar)?;
        self.processes[process_cell] = Some(record);
        self.vmars[vmar_cell] = Some(Vmar::new());
        self.jobs[job_cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(job_cell as u32))?
            .add_process(process)?;
        // Structural: process -> job, process -> its root Vmar.
        self.objects.add_ref(job)?;
        self.objects.add_ref(vmar)?;
        self.process_mut(creator)?.charge_object()?;
        self.process_mut(creator)?.charge_object()?;
        Ok((process, vmar))
    }

    /// Create a not-yet-running thread in `process`, charged to `creator`.
    pub(crate) fn create_thread(&mut self, creator: KoId, process: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        let snap = self.snapshot(process)?;
        if snap.kind != ObjType::PROCESS {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(process.index()));
        }
        let target = self.processes[snap.cell as usize]
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(snap.cell))?;
        // The `state` escape (ADR-028 #10): an exited process takes no new
        // threads, and the authority to act on a live one is gone.
        if target.state() != ProcessState::Alive {
            return Err(AUTHORITY_REVOKED.with_detail(process.index()));
        }
        if !target.has_thread_room() {
            return Err(
                RESOURCE_QUOTA_EXHAUSTED.with_detail(crate::process::PROCESS_THREADS as u32)
            );
        }
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..THREADS).find(|i| self.threads[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(THREADS as u32));
        };

        let thread = self.objects.alloc(ObjType::THREAD, cell as u32, creator)?;
        self.threads[cell] = Some(Thread::new(process));
        self.process_mut(process)?.add_thread(thread)?;
        // Structural: the thread holds one reference on its process.
        self.objects.add_ref(process)?;
        self.process_mut(creator)?.charge_object()?;
        Ok(thread)
    }

    // ---- lifecycle ----

    /// Exit one thread. When it was the last live thread of an alive
    /// process, the process exits with the same code (§3.8).
    pub(crate) fn exit_thread(&mut self, thread: KoId, code: u64) -> Result<(), SolError> {
        let snap = self.snapshot(thread)?;
        if snap.kind != ObjType::THREAD {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(thread.index()));
        }
        let Some(thread) = self.threads[snap.cell as usize] else {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(snap.cell));
        };
        if let Some(placed) = self.threads[snap.cell as usize].as_mut() {
            placed.exit(code);
        }
        let owner = thread.process();
        if !self.process_has_live_threads(owner)
            && self.process_record(owner)?.state() == ProcessState::Alive
        {
            self.exit_process(owner, code)?;
        }
        Ok(())
    }

    /// Exit a process: the state moves on, its remaining threads exit with
    /// the same code, its job is notified, and every handle it holds is
    /// released. The record survives as a tombstone while referenced.
    pub(crate) fn exit_process(&mut self, process: KoId, code: u64) -> Result<(), SolError> {
        let snap = self.snapshot(process)?;
        if snap.kind != ObjType::PROCESS {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(process.index()));
        }
        let record = self.processes[snap.cell as usize]
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(snap.cell))?;
        if let Some(placed) = self.processes[snap.cell as usize].as_mut() {
            placed.exit(code)?;
        }

        // The remaining threads exit with the process; they stay listed —
        // their records die when their last reference does, and until then
        // they are honest tombstones of the process they name.
        for thread in record.threads() {
            if let Some(thread_snap) = self.objects.snapshot(thread)
                && let Some(placed) = self.threads[thread_snap.cell as usize].as_mut()
            {
                placed.exit(code);
            }
        }
        // Notify the job: one counter step, no asynchronous delivery (§3.7).
        if let Some(job_snap) = self.objects.snapshot(record.job())
            && let Some(job) = self.jobs[job_snap.cell as usize].as_mut()
        {
            job.note_process_exit();
        }
        // Release every handle the process held. Splice order does not
        // matter — the table dies as a whole.
        let (count, mut records) = self.process_mut(process)?.table_mut().take_all();
        for slot in records.iter_mut().take(count as usize) {
            if let Some(released) = slot.take()
                && let Some(obj) = released.obj
            {
                self.release(obj)?;
                self.table_handle_removed(obj)?;
            }
        }
        self.drain()?;
        Ok(())
    }

    /// Whether any thread of `process` is still un-exited.
    fn process_has_live_threads(&self, process: KoId) -> bool {
        let Ok(snap) = self.snapshot(process) else {
            return false;
        };
        let Some(record) = self.processes[snap.cell as usize] else {
            return false;
        };
        record.threads().any(|thread| {
            self.objects.snapshot(thread).is_some_and(|thread_snap| {
                self.threads[thread_snap.cell as usize]
                    .is_some_and(|t| !matches!(t.state(), ThreadState::Exited { .. }))
            })
        })
    }

    /// Kill a process: it exits with [`PROCESS_KILLED`]. Killing a process
    /// that already exited — or one whose destruction a sibling kill's
    /// drain already finished — succeeds: the goal state already holds.
    pub fn kill_process(&mut self, process: KoId) -> Result<(), SolError> {
        let Some(snap) = self.objects.snapshot(process) else {
            return Ok(());
        };
        if snap.kind != ObjType::PROCESS {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(process.index()));
        }
        if self.process_record(process)?.state() == ProcessState::Alive {
            self.exit_process(process, PROCESS_KILLED)?;
        }
        Ok(())
    }

    /// Kill a job: every member process of it and of every descendant job
    /// exits. Iterative by construction — the descendant jobs are collected
    /// into a bounded worklist (a job is enqueued exactly once: it has one
    /// parent), then their processes are killed lowest-job-first. No
    /// recursion, whatever the depth.
    pub fn kill_job(&mut self, job: KoId) -> Result<(), SolError> {
        let Some(snap) = self.objects.snapshot(job) else {
            return Ok(());
        };
        if snap.kind != ObjType::JOB {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(job.index()));
        }

        // Collect the subtree, breadth-first.
        let mut work = [const { None::<KoId> }; JOBS];
        let mut count = 1usize;
        work[0] = Some(job);
        let mut head = 0usize;
        while head < count {
            let current = work[head].expect("in range by construction");
            head += 1;
            // An earlier kill in this loop may already have destroyed this
            // job (its members died, the unwind took the job with them):
            // the goal state holds, so it is skipped like an exited
            // process.
            let Some(cell) = self.snapshot(current).ok().map(|snap| snap.cell as usize) else {
                continue;
            };
            let Some(listed) = self.jobs[cell] else {
                continue;
            };
            for child in listed.children() {
                // A corrupt tree could theoretically loop; the worklist is
                // exactly JOBS wide, and a tree of JOBS nodes fits. Skip an
                // overrun instead of panicking — the kill still proceeds.
                if count < JOBS {
                    work[count] = Some(child);
                    count += 1;
                }
            }
        }

        // Kill every member process, lowest job first: the exit cascade is
        // the drain's business, not a call stack.
        for current in work.iter().take(count).copied().flatten() {
            let Some(cell) = self.snapshot(current).ok().map(|snap| snap.cell as usize) else {
                continue;
            };
            let Some(listed) = self.jobs[cell] else {
                continue;
            };
            for member in listed.processes() {
                self.kill_process(member)?;
            }
        }
        Ok(())
    }

    /// Start a thread: `Initial` becomes `Ready`. The state machine and its
    /// refusal tags live on [`Thread::start`].
    pub(crate) fn start_thread(&mut self, thread: KoId) -> Result<(), SolError> {
        let snap = self.snapshot(thread)?;
        if snap.kind != ObjType::THREAD {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(thread.index()));
        }
        let Some(placed) = self.threads[snap.cell as usize].as_mut() else {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(snap.cell));
        };
        placed.start()
    }

    // ---- IPC objects (M1.3 wave 2) ----

    /// Create an event charged to `creator`.
    pub(crate) fn create_event(&mut self, creator: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..EVENTS).find(|i| self.events[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(EVENTS as u32));
        };
        let event = self.objects.alloc(ObjType::EVENT, cell as u32, creator)?;
        self.events[cell] = Some(EventCore {
            event: IpcEvent::new(),
            observers: ObserverSet::new(),
        });
        self.process_mut(creator)?.charge_object()?;
        Ok(event)
    }

    /// Create a port charged to `creator`.
    pub(crate) fn create_port(&mut self, creator: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..PORTS).find(|i| self.ports[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(PORTS as u32));
        };
        let port = self.objects.alloc(ObjType::PORT, cell as u32, creator)?;
        self.ports[cell] = Some(PortCore {
            queue: PacketQueue::new(),
            waiting: WaitQueue::new(),
        });
        self.process_mut(creator)?.charge_object()?;
        Ok(port)
    }

    /// Create a futex charged to `creator`.
    pub(crate) fn create_futex(&mut self, creator: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..FUTEXES).find(|i| self.futexes[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(FUTEXES as u32));
        };
        let futex = self.objects.alloc(ObjType::FUTEX, cell as u32, creator)?;
        self.futexes[cell] = Some(FutexCore {
            futex: IpcFutex::new(),
        });
        self.process_mut(creator)?.charge_object()?;
        Ok(futex)
    }

    /// Create a channel (one object, two endpoints) charged to `creator`.
    pub(crate) fn create_channel(&mut self, creator: KoId) -> Result<KoId, SolError> {
        let creator_record = self.process_record(creator)?;
        if !creator_record.has_object_room() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(creator_record.limits().max_objects));
        }
        if !self.objects.has_free() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(OBJECTS as u32));
        }
        let Some(cell) = (0..CHANNELS).find(|i| self.channels[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(CHANNELS as u32));
        };
        let channel = self.objects.alloc(ObjType::CHANNEL, cell as u32, creator)?;
        self.channels[cell] = Some(ChannelCore {
            id: channel,
            armed: false,
            pair: ChannelPair::new(),
        });
        self.process_mut(creator)?.charge_object()?;
        Ok(channel)
    }

    /// The pool record for an IPC object id, as `(cell, kind-specific
    /// snapshot)` — the resolve-then-operate pattern the arms use.
    fn ipc_cell(&self, id: KoId, kind: ObjType) -> Result<usize, SolError> {
        let snap = self.snapshot(id)?;
        if snap.kind != kind {
            return Err(INTERNAL_CORRUPT_STATE.with_detail(id.index()));
        }
        Ok(snap.cell as usize)
    }

    /// Assert signals on an event and fire its observers: every newly
    /// satisfied binding queues a packet on its port. Returns the newly
    /// asserted bits (the edge).
    pub(crate) fn event_signal(&mut self, event: KoId, set: u32) -> Result<u32, SolError> {
        let cell = self.ipc_cell(event, ObjType::EVENT)?;
        let core = self.events[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        let old = core.event.signals();
        let newly = core.event.signal(set)?;
        if newly != 0 {
            let report = core.observers.on_signals(old, old | newly);
            // The borrow of the event core ends here; queue the packets.
            for observer in report.iter() {
                self.queue_observer_packet(
                    observer.port,
                    Packet::signalled(observer.key, old | newly),
                );
            }
        }
        Ok(newly)
    }

    /// Withdraw signals from an event. Observers fire on EDGES: clearing a
    /// satisfied trigger does not queue anything, but it re-arms the edge
    /// for the next assertion.
    pub(crate) fn event_clear(&mut self, event: KoId, clear: u32) -> Result<(), SolError> {
        let cell = self.ipc_cell(event, ObjType::EVENT)?;
        let core = self.events[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        core.event.clear(clear)
    }

    /// Arm an observer on an event source: when the event's signals come to
    /// satisfy `trigger`, a packet lands on `port` under `key`. Returns the
    /// displaced binding, if the same `(port, key)` was armed (the caller
    /// queues its Cancelled packet).
    pub(crate) fn event_bind(
        &mut self,
        event: KoId,
        port: KoId,
        key: u64,
        trigger: u32,
        persistent: bool,
    ) -> Result<Option<crate::ipc::Observer>, SolError> {
        // The trigger must stay inside the user's signal vocabulary.
        let offending = trigger & !crate::ipc::USER_SIGNAL_ALL;
        if offending != 0 {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
        }
        let cell = self.ipc_cell(event, ObjType::EVENT)?;
        let core = self.events[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        let displaced = core
            .observers
            .arm(port.packed(), key, trigger, persistent)?;
        if let Some(old) = displaced {
            self.queue_observer_packet(old.port, Packet::cancelled(old.key, 0));
        }
        Ok(displaced)
    }

    /// Queue a packet on a port, if the port still exists. Fire-and-forget
    /// by design: a packet for a dying port is dropped with the port.
    fn queue_observer_packet(&mut self, port_ref: u64, packet: Packet) {
        let port = KoId::from_packed(port_ref);
        let Ok(cell) = self.ipc_cell(port, ObjType::PORT) else {
            return;
        };
        if let Some(core) = self.ports[cell].as_mut() {
            // A full port drops nothing here — `push` refuses; the
            // observer's packet is lost to the bound (the port chose the
            // depth, and its waiter learns from the queue's state). The
            // refusal is the port owner's own bound, not the kernel's
            // failure (§3.4 rule one).
            let _ = core.queue.push(packet);
        }
    }

    /// Queue a user packet on a port, propagating a full queue. Drain-side
    /// deliveries use [`Self::queue_observer_packet`] (a full port there
    /// is the port owner's own bound, not a kernel error); host tests use
    /// this variant directly.
    #[cfg(test)]
    pub(crate) fn port_queue_packet(&mut self, port: KoId, packet: Packet) -> Result<(), SolError> {
        let cell = self.ipc_cell(port, ObjType::PORT)?;
        let core = self.ports[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        core.queue.push(packet)
    }

    /// Queue a user packet and hand back the parked waiters the queued
    /// packets will satisfy — the scheduler glue marks them runnable, and
    /// each resumed thread re-calls `port_wait` and pops in FIFO order.
    /// The wake count is bounded by PACKETS, not by waiters: after the
    /// push, one queued packet feeds at most one resumed re-call, so
    /// waking more waiters than there are packets would send threads
    /// back to sleep empty-handed (they would re-park, but a wake that
    /// delivers nothing is a lie the scheduler should never hear).
    pub(crate) fn port_queue_wake(
        &mut self,
        port: KoId,
        packet: Packet,
        woken: &mut [Waiter],
    ) -> Result<usize, SolError> {
        let cell = self.ipc_cell(port, ObjType::PORT)?;
        let core = self.ports[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        core.queue.push(packet)?;
        let packets = core.queue.len();
        let mut count = 0usize;
        while count < woken.len() && count < packets {
            match core.waiting.dequeue() {
                Some(waiter) => {
                    woken[count] = waiter;
                    count += 1;
                }
                None => break,
            }
        }
        Ok(count)
    }

    /// Cancel the binding `(port, key)` — the `port_cancel` syscall. The
    /// bindings live on the SOURCES; the withdrawn binding's Cancelled
    /// packet lands on the port (cancellation is a status, never an error
    /// — ADR-026). Returns whether a binding was withdrawn; cancelling
    /// nothing is not an error, but delivers nothing either.
    pub(crate) fn port_cancel(&mut self, port: KoId, key: u64) -> Result<bool, SolError> {
        let cell = self.ipc_cell(port, ObjType::PORT)?;
        let _ = cell;
        // Walk every source kind that can carry observers (events in this
        // slice; channels join when they gain signal state).
        let mut withdrawn = false;
        let mut fired = [const { None }; EVENTS];
        for (index, core) in self.events.iter_mut().enumerate() {
            if let Some(observer) = core
                .as_mut()
                .and_then(|event_core| event_core.observers.cancel(port.packed(), key))
            {
                withdrawn = true;
                fired[index] = Some(observer);
            }
        }
        for observer in fired.iter().flatten() {
            self.queue_observer_packet(observer.port, Packet::cancelled(observer.key, 0));
        }
        Ok(withdrawn)
    }

    /// Try to deliver the oldest packet of a port to the calling thread.
    /// `Ok(None)` with the thread parked: the queue was empty, the thread's
    /// id now sits in the port's wait queue, and the scheduler glue will
    /// resume it when it chooses — the thread re-calls `port_wait` and
    /// finds the packet. The waiter id is the calling THREAD's packed
    /// identity: wait queues name threads, and the scheduler's wake lists
    /// come back in the same currency.
    pub fn port_wait(&mut self, port: KoId, waiter: Waiter) -> Result<Option<Packet>, SolError> {
        let cell = self.ipc_cell(port, ObjType::PORT)?;
        let core = self.ports[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        match core.queue.pop() {
            Some(packet) => Ok(Some(packet)),
            None => {
                core.waiting.enqueue(waiter)?;
                Ok(None)
            }
        }
    }

    /// Park a thread on a futex word — the slow path of a user-space lock.
    /// The word is read through a checked copy at the call boundary; this
    /// core receives what the kernel saw.
    pub fn futex_wait(
        &mut self,
        futex: KoId,
        waiter: Waiter,
        expected: u32,
        word_now: u32,
    ) -> Result<(), SolError> {
        let cell = self.ipc_cell(futex, ObjType::FUTEX)?;
        let core = self.futexes[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        core.futex.wait(waiter, expected, word_now)
    }

    /// Wake up to `count` parked threads of a futex, oldest first.
    pub fn futex_wake(
        &mut self,
        futex: KoId,
        count: u32,
        woken: &mut [Waiter],
    ) -> Result<usize, SolError> {
        let cell = self.ipc_cell(futex, ObjType::FUTEX)?;
        let core = self.futexes[cell]
            .as_mut()
            .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
        Ok(core.futex.wake(count, woken))
    }

    /// Send on a channel: copies the payload and moves the caller's
    /// handles into in-flight records carried by the message. All-or-
    /// nothing: a refused send leaves every handle in the caller's table
    /// and nothing queued. The carried-handle capacity of one call is
    /// [`crate::ipc::MAX_MSG_HANDLES`] — the SysArgs operand slots bound
    /// it further in this slice.
    pub(crate) fn channel_send(
        &mut self,
        caller: KoId,
        channel: KoId,
        bytes: &[u8],
        handles: &[Handle],
    ) -> Result<(), SolError> {
        if handles.len() > crate::ipc::MAX_MSG_HANDLES {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(crate::ipc::MAX_MSG_HANDLES as u32));
        }
        // Every carried handle must be transferable BEFORE anything moves:
        // the rights check rides `transfer_out`, so probe it first — in
        // the CALLER's table, which is where those handles live.
        for handle in handles {
            let (_, rights, _) = self.resolve_handle(caller, *handle)?;
            if !rights.contains(Rights::TRANSFER) {
                return Err(AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32));
            }
        }
        #[cfg(test)]
        std::eprintln!(
            "PROBE send entry channel={channel:?} snap={:?}",
            self.objects.snapshot(channel)
        );
        let cell = self.ipc_cell(channel, ObjType::CHANNEL)?;
        // Free in-flight records and pair depth, checked before any handle
        // leaves its table.
        let free_records = self.in_flight.iter().filter(|held| held.is_none()).count();
        if free_records < handles.len() {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(IN_FLIGHT as u32));
        }
        {
            let core = self.channels[cell]
                .as_mut()
                .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
            if !core.pair.is_open(crate::ipc::Side::A) {
                return Err(PEER_CLOSED);
            }
        }
        // Move the handles into records.
        let mut record_slots: [u16; crate::ipc::MAX_MSG_HANDLES] = [0; crate::ipc::MAX_MSG_HANDLES];
        for (index, handle) in handles.iter().enumerate() {
            match self.transfer_out(caller, *handle) {
                Ok(record_slot) => record_slots[index] = record_slot as u16,
                Err(err) => {
                    #[cfg(test)]
                    std::eprintln!(
                        "PROBE send transfer_out err={err:?} handle_slot={}",
                        handle.index()
                    );
                    // Roll the already-taken records back into the
                    // caller's table: the refused send changed nothing.
                    for slot in record_slots.iter().take(index) {
                        let _ = self.transfer_in(caller, *slot as usize);
                    }
                    return Err(err);
                }
            }
        }
        // Queue the message; on a full pair the records return home.
        let result = {
            let core = self.channels[cell]
                .as_mut()
                .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
            core.pair
                .write(crate::ipc::Side::A, bytes, &record_slots[..handles.len()])
        };
        if result.is_err() {
            #[cfg(test)]
            std::eprintln!("PROBE send pair.write err={result:?}");
            for slot in record_slots.iter().take(handles.len()) {
                let _ = self.transfer_in(caller, *slot as usize);
            }
            self.drain()?;
            return result;
        }
        #[cfg(test)]
        std::eprintln!("PROBE send pre-drain");
        let drained = self.drain();
        #[cfg(test)]
        std::eprintln!("PROBE send drain={drained:?}");
        drained?;
        Ok(())
    }

    /// Receive from a channel: the oldest message's payload is copied out
    /// and every carried record lands in the caller's table as a new
    /// handle. Try-shaped in this slice — an empty queue delivers nothing
    /// (`Ok((0, 0))`); the blocking form arrives with the scheduling
    /// integration. All-or-nothing: the message's shape is peeked and the
    /// caller's payload/handle room checked before anything leaves the
    /// queue.
    pub(crate) fn channel_recv(
        &mut self,
        caller: KoId,
        channel: KoId,
        payload_out: &mut [u8],
        handle_out: &mut [Option<Handle>],
    ) -> Result<(usize, usize), SolError> {
        let cell = self.ipc_cell(channel, ObjType::CHANNEL)?;
        let (byte_len, handle_len) = {
            let core = self.channels[cell]
                .as_mut()
                .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
            match core.pair.front(crate::ipc::Side::B) {
                Some(message) => (message.byte_len(), message.handle_len()),
                None => return Ok((0, 0)),
            }
        };
        // The receiver's room: payload buffer, handle out-slots, table
        // quota. Checked before the message moves.
        if payload_out.len() < byte_len {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(byte_len as u32));
        }
        if handle_out.len() < handle_len {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(handle_len as u32));
        }
        {
            let record = self.process_record(caller)?;
            let bound = record.limits().effective_handles();
            if record.table().live_handles() + handle_len as u32 > bound {
                return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
            }
        }

        // Deliver: pop the message, transfer each record in, copy the
        // payload.
        let message = {
            let core = self.channels[cell]
                .as_mut()
                .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
            core.pair
                .read(crate::ipc::Side::B)?
                .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?
        };
        let mut delivered = 0usize;
        for record_slot in message.carried() {
            let handle = self.transfer_in(caller, usize::from(record_slot))?;
            handle_out[delivered] = Some(handle);
            delivered += 1;
        }
        payload_out[..byte_len].copy_from_slice(message.bytes());
        self.drain()?;
        Ok((byte_len, delivered))
    }

    // ---- transfer ----    // ---- transfer ----

    /// Take a handle out of its table and hold it in flight — the kernel
    /// side of putting a handle into a channel message. Requires
    /// [`Rights::TRANSFER`]; the record keeps the reference and the
    /// lineage, and the lineage's owner is normalized to an absolute
    /// location so revocation can still reach it from anywhere.
    pub fn transfer_out(&mut self, owner: KoId, handle: Handle) -> Result<usize, SolError> {
        {
            let process = self.process_record(owner)?;
            let (_, rights, _) = process.table().lookup_full(handle)?;
            if !rights.contains(Rights::TRANSFER) {
                return Err(AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32));
            }
        }
        let Some(slot) = (0..IN_FLIGHT).find(|i| self.in_flight[*i].is_none()) else {
            return Err(RESOURCE_QUOTA_EXHAUSTED.with_detail(IN_FLIGHT as u32));
        };
        let (ty, rights, obj_opt) = self.resolve_handle(owner, handle)?;
        let obj = obj_opt.ok_or_else(|| INTERNAL_CORRUPT_STATE.with_detail(handle.index()))?;
        let mut record = self.process_mut(owner)?.table_mut().take(handle)?;
        if record.lineage.is_linked() && record.lineage.owner.is_none() {
            record.lineage.owner = Some(owner);
        }
        if let Some(obj) = record.obj {
            #[cfg(test)]
            std::eprintln!(
                "PROBE xfer_out handle_slot={} obj={obj:?} lineage_owner={:?}",
                record.slot,
                record.lineage.owner
            );
            self.table_handle_removed(obj)?;
        }
        self.in_flight[slot] = Some(InFlight {
            obj,
            ty,
            rights,
            lineage: record.lineage,
            vacated: Link {
                owner: Some(owner),
                slot: record.slot,
                generation: record.slot_generation,
            },
        });
        Ok(slot)
    }

    /// Mint an in-flight handle into `owner`'s table — the kernel side of
    /// receiving a message. The handle arrives as a child of the lineage it
    /// came from; a full table leaves the record in flight, untouched.
    pub fn transfer_in(&mut self, owner: KoId, slot: usize) -> Result<Handle, SolError> {
        let record = *self
            .in_flight
            .get(slot)
            .and_then(|held| held.as_ref())
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(slot as u32))?;
        let minted =
            self.mint_handle(owner, record.obj, record.ty, record.rights, record.lineage)?;
        // The handle landed: its source-table children re-parent to the
        // landed handle's new location, so a revoke of the landed handle
        // reaches them and a revoke of the original ancestor still reaches
        // them through it.
        self.relink_lineage_children(
            record.vacated,
            Link {
                owner: Some(owner),
                slot: minted.index(),
                generation: minted.generation(),
            },
        )?;
        self.in_flight[slot] = None;
        // The record's reference is handed over, not duplicated: the new
        // handle adds one and the record's own is released, so exactly one
        // handle-reference exists before and after.
        self.release(record.obj)?;
        self.drain()?;
        Ok(minted)
    }

    /// [`Self::discard_in_flight`], tolerant of the carried object already
    /// being destroyed: a destruction cascade (a self-pinning channel
    /// cycle unwinding) can release the same object through several
    /// records; the first release kills it, the rest find it dead.
    fn discard_in_flight_cascade(&mut self, slot: usize) -> Result<(), SolError> {
        let record = *self
            .in_flight
            .get(slot)
            .and_then(|held| held.as_ref())
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(slot as u32))?;
        self.relink_lineage_children(record.vacated, record.lineage)?;
        let obj = record.obj;
        self.in_flight[slot] = None;
        self.release_tolerant(obj)?;
        self.drain()?;
        Ok(())
    }

    /// Release an in-flight record — the message died unread, and the
    /// handle it carried is released through the same choke point.
    pub fn discard_in_flight(&mut self, slot: usize) -> Result<(), SolError> {
        let record = *self
            .in_flight
            .get(slot)
            .and_then(|held| held.as_ref())
            .ok_or(ARGUMENT_INVALID_FIELD.with_detail(slot as u32))?;
        // The handle died unread: its source-table children re-parent to
        // the record's lineage, mirroring close's splice across tables.
        self.relink_lineage_children(record.vacated, record.lineage)?;
        let obj = record.obj;
        self.in_flight[slot] = None;
        self.release(obj)?;
        self.drain()?;
        Ok(())
    }

    // ---- revocation across tables ----

    /// Re-parent every handle whose lineage names `from` (absolute) onto
    /// `to` (absolute), across every process's table: the cross-table
    /// splice that a transfer's landing or unread death performs. A child
    /// whose parent link lives in another table (`owner: None` meaning
    /// this table) is resolved the same way the revoke waves resolve
    /// links. Returns the number of children re-linked.
    fn relink_lineage_children(&mut self, from: Link, to: Link) -> Result<u32, SolError> {
        let mut count = 0u32;
        for pool in self.processes.iter_mut() {
            let Some(table) = pool.as_mut() else {
                continue;
            };
            let table_owner = table.id();
            count += table.table_mut().relink_children(table_owner, from, to);
        }
        Ok(count)
    }

    /// Revoke a handle and every derivation descendant of it — across
    /// every process's table and every in-flight record (§3.2, F A20: a
    /// copy made for transfer is a child, and "a revoke that a copy
    /// escapes" is the bug this exists to make impossible).
    ///
    /// Iterative: the root dies, then waves free every handle whose
    /// lineage names a slot that died in this revoke, recording each new
    /// death until a wave frees nothing. Returns the number of handles
    /// revoked (always >= 1).
    pub fn revoke(&mut self, owner: KoId, handle: Handle) -> Result<u32, SolError> {
        // Validate first: a forged or stale root refuses before anything
        // dies.
        self.resolve_handle(owner, handle)?;
        let root = self.process_mut(owner)?.table_mut().take(handle)?;

        // The dead set: absolute (owner, slot, generation) triples.
        let mut dead = [(None::<KoId>, 0u32, 0u32); REVOKE_DEAD];
        let mut dead_count = 1usize;
        dead[0] = (Some(owner), root.slot, root.slot_generation);
        if let Some(obj) = root.obj {
            self.release(obj)?;
        }
        let mut revoked = 1u32;

        let mut freed: [Option<RemovedHandle>; crate::process::PROCESS_HANDLES] =
            [const { None }; crate::process::PROCESS_HANDLES];
        loop {
            let mut died_this_wave = 0u32;

            for index in 0..PROCESSES {
                let Some(record) = self.processes[index] else {
                    continue;
                };
                let table_owner = record.id();
                let mut is_dead = |parent_owner: Option<KoId>, slot: u32, generation: u32| {
                    dead.iter().take(dead_count).any(|entry| {
                        let (who, died_slot, died_gen) = *entry;
                        who == parent_owner && died_slot == slot && died_gen == generation
                    })
                };
                let count = self.process_mut(table_owner)?.table_mut().reclaim_dead(
                    table_owner,
                    &mut is_dead,
                    &mut freed,
                );
                for slot in freed.iter_mut().take(count as usize) {
                    let Some(record) = slot.take() else {
                        continue;
                    };
                    if dead_count < REVOKE_DEAD {
                        dead[dead_count] = (Some(table_owner), record.slot, record.slot_generation);
                        dead_count += 1;
                    }
                    if let Some(obj) = record.obj {
                        self.release(obj)?;
                        self.table_handle_removed(obj)?;
                    }
                    died_this_wave += 1;
                }
            }

            // In-flight records: a handle travelling in a message dies with
            // its lineage too — and takes the slot it vacated with it into
            // the dead set, because descendants derived before the transfer
            // still point at that slot.
            for slot_index in 0..IN_FLIGHT {
                let Some(record) = self.in_flight[slot_index] else {
                    continue;
                };
                let parent = record.lineage;
                if parent.is_linked()
                    && dead.iter().take(dead_count).any(|entry| {
                        let (who, died_slot, died_gen) = *entry;
                        who == parent.owner
                            && died_slot == parent.slot
                            && died_gen == parent.generation
                    })
                {
                    self.in_flight[slot_index] = None;
                    // The record dies with its lineage — and so does the
                    // slot it vacated: descendants derived from the
                    // transferred handle BEFORE the transfer still point
                    // there, and they die with the ancestor (F A20).
                    if dead_count < REVOKE_DEAD {
                        dead[dead_count] = (
                            record.vacated.owner,
                            record.vacated.slot,
                            record.vacated.generation,
                        );
                        dead_count += 1;
                    }
                    self.release(record.obj)?;
                    died_this_wave += 1;
                }
            }

            if died_this_wave == 0 {
                break;
            }
            revoked += died_this_wave;
        }
        self.drain()?;
        Ok(revoked)
    }

    // ---- destruction ----

    /// Destroy every channel no table handle and no queued record can
    /// still reach — the reachability sweep that keeps a channel from
    /// pinning itself (or a peer) through its own queued records (the
    /// F A20 shape at pool scale: 16 self-sends would wedge `channel_create`
    /// and every handle-carrying send kernel-wide).
    ///
    /// Reachability: a channel is reachable when a table handle names it
    /// (the counter), or when a record QUEUED IN a reachable channel names
    /// it — the carrier lends its reachability to everything it carries.
    /// A bare record (taken from a table, queued nowhere) grants nothing:
    /// within a single kernel operation no drain can observe it, and at
    /// drain time an unqueued record is exactly one whose message never
    /// left. Unreachable channels are queued for destruction; the destroy
    /// arm discards their records and the cascade releases the peers.
    fn sweep_unreachable_channels(&mut self) -> Result<(), SolError> {
        // Seed: channels table handles name.
        let mut reachable = [false; CHANNELS];
        let mut worklist: [Option<KoId>; CHANNELS] = [const { None }; CHANNELS];
        let mut work_count = 0usize;
        for (cell, core) in self.channels.iter_mut().enumerate() {
            let Some(core) = core else {
                continue;
            };
            if !core.armed {
                continue;
            }
            if self.objects.handles_of(core.id) > 0 {
                reachable[cell] = true;
                worklist[work_count] = Some(core.id);
                work_count += 1;
            }
        }

        // Walk: a reachable channel's queued records lend reachability to
        // the objects they carry — including other channels.
        let mut head = 0usize;
        while head < work_count {
            let current = worklist[head].expect("in range by construction");
            head += 1;
            let cell = self.ipc_cell(current, ObjType::CHANNEL)?;
            let carried: [Option<u16>; CHANNEL_DEPTH * 2] = {
                let core = self
                    .channels
                    .get_mut(cell)
                    .and_then(Option::as_mut)
                    .ok_or(INTERNAL_CORRUPT_STATE.with_detail(cell as u32))?;
                let mut slots = [const { None }; CHANNEL_DEPTH * 2];
                let mut n = 0usize;
                for side in [Side::A, Side::B] {
                    for record_slot in core.pair.carried_unread(side) {
                        slots[n] = Some(record_slot);
                        n += 1;
                    }
                }
                slots
            };
            for slot in carried.iter().flatten() {
                let Some(record) = self
                    .in_flight
                    .get(usize::from(*slot))
                    .and_then(|held| held.as_ref())
                else {
                    continue;
                };
                let obj = record.obj;
                if self.objects.kind_of(obj) != Some(ObjType::CHANNEL) {
                    continue;
                }
                let obj_cell = self.ipc_cell(obj, ObjType::CHANNEL)?;
                if !reachable[obj_cell] {
                    reachable[obj_cell] = true;
                    if work_count < CHANNELS {
                        worklist[work_count] = Some(obj);
                        work_count += 1;
                    }
                }
            }
        }

        // Everything live, unseeded, and unvisited is unreachable.
        for (cell, core) in self.channels.iter_mut().enumerate() {
            let Some(core) = core else {
                continue;
            };
            if core.armed && !reachable[cell] {
                self.objects.mark_pending(core.id)?;
            }
        }
        Ok(())
    }

    /// Destroy everything queued for destruction, lowest index first,
    /// until quiet. A destructor that releases references queues more
    /// objects for this same loop — kill cascades cost no call stack.
    fn drain(&mut self) -> Result<(), SolError> {
        self.sweep_unreachable_channels()?;
        while let Some(pending) = self.objects.take_pending() {
            match pending.kind {
                ObjType::JOB => {
                    let Some(job) = self.jobs[pending.cell as usize].take() else {
                        continue;
                    };
                    // Delist from the parent, and release the child's
                    // structural reference on it — create_job added one, and
                    // a chain of jobs unwinds bottom-up exactly through this
                    // release.
                    if let Some(parent) = job.parent() {
                        if let Some(parent_snap) = self.objects.snapshot(parent)
                            && parent_snap.kind == ObjType::JOB
                            && let Some(parent_job) = self.jobs[parent_snap.cell as usize].as_mut()
                        {
                            parent_job.remove_child(pending.id);
                        }
                        let _ = self.release(parent);
                    }
                }
                ObjType::PROCESS => {
                    let Some(record) = self.processes[pending.cell as usize].take() else {
                        continue;
                    };
                    // Whatever handles the tombstone still held (it exited,
                    // then something kept the record alive and new handles
                    // could not be minted — so this is normally empty).
                    let mut leftover = record;
                    let (count, mut records) = leftover.table_mut().take_all();
                    for slot in records.iter_mut().take(count as usize) {
                        if let Some(released) = slot.take()
                            && let Some(obj) = released.obj
                        {
                            let _ = self.release(obj);
                        }
                    }
                    if let Some(vmar) = record.vmar() {
                        let _ = self.release(vmar);
                    }
                    if let Some(job_snap) = self.objects.snapshot(record.job())
                        && job_snap.kind == ObjType::JOB
                        && let Some(parent_job) = self.jobs[job_snap.cell as usize].as_mut()
                    {
                        parent_job.remove_process(pending.id);
                    }
                    self.release(record.job())?;
                }
                ObjType::THREAD => {
                    let Some(thread) = self.threads[pending.cell as usize].take() else {
                        continue;
                    };
                    let owner = thread.process();
                    if let Some(owner_snap) = self.objects.snapshot(owner)
                        && owner_snap.kind == ObjType::PROCESS
                        && let Some(record) = self.processes[owner_snap.cell as usize].as_mut()
                    {
                        record.remove_thread(pending.id);
                    }
                    let _ = self.release(owner);
                }
                ObjType::VMAR => {
                    self.vmars[pending.cell as usize] = None;
                }
                ObjType::EVENT => {
                    let Some(mut core) = self.events[pending.cell as usize].take() else {
                        continue;
                    };
                    // The source is dying: every still-armed binding gets
                    // its Cancelled packet (cancellation is a status, never
                    // an error — ADR-026), delivered while the ports can
                    // still receive.
                    for observer in core.observers.take_all().iter() {
                        self.queue_observer_packet(
                            observer.port,
                            Packet::cancelled(observer.key, 0),
                        );
                    }
                }
                ObjType::PORT => {
                    let Some(core) = self.ports[pending.cell as usize].take() else {
                        continue;
                    };
                    // The queue dies with the port; its packets are user
                    // data (no carried handles in this slice). The parkers
                    // are cancelled by the object's death — their next
                    // wait resolves nothing, which is the honest answer.
                    let _ = core.waiting;
                    // Every source holding bindings to this port detaches
                    // them: a dying port owes no packets.
                    let dead = pending.id.packed();
                    for core in self.events.iter_mut().flatten() {
                        let _ = core.observers.remove_port(dead);
                    }
                }
                ObjType::FUTEX => {
                    let core = self.futexes[pending.cell as usize].take();
                    // The waiters are cancelled by the object's death; a
                    // parked thread's next futex op resolves nothing. The
                    // scheduler glue reports the cancellation when it
                    // lands.
                    let _ = core;
                }
                ObjType::CHANNEL => {
                    let Some(mut core) = self.channels[pending.cell as usize].take() else {
                        continue;
                    };
                    // Every unread message's carried handles are released
                    // through the same path a close would take (the
                    // records re-link their source-table children onto the
                    // lineage, then release the reference).
                    for side in [crate::ipc::Side::A, crate::ipc::Side::B] {
                        while let Some(message) = core.pair.pop_unread(side) {
                            for record_slot in message.carried() {
                                self.discard_in_flight_cascade(usize::from(record_slot))?;
                            }
                        }
                    }
                }
                // A new kind MUST add its arm: reaching this wildcard
                // means an object is about to be marked dead while its
                // pool record leaks forever — fail loudly, never silently.
                _ => {
                    return Err(INTERNAL_CORRUPT_STATE.with_detail(pending.index as u32));
                }
            }
            self.objects.finish_destroy(pending.index);
            // Refund the payer — its record may itself be a tombstone (or
            // already destroyed, in which case there is no counter left to
            // credit and the refund is honestly skipped).
            if let Some(payer_snap) = self.objects.snapshot(pending.payer)
                && payer_snap.kind == ObjType::PROCESS
                && let Some(record) = self.processes[payer_snap.cell as usize].as_mut()
            {
                record.refund_object();
            }
        }
        Ok(())
    }

    // ---- diagnostics ----

    /// Live objects of every kind — tests and diagnostics.
    #[must_use]
    pub const fn live_objects(&self) -> u32 {
        self.objects.live_objects()
    }

    /// Live objects of one kind.
    #[must_use]
    pub const fn count_kind(&self, kind: ObjType) -> u32 {
        self.objects.count_kind(kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::PROCESS_HANDLES;
    use std::boxed::Box;
    use std::vec::Vec;

    /// Limits that leave a test tree room: eight handles (the bootstrap
    /// set plus a spawn's pair), forty objects (a small forest).
    const LIMITS: ProcessLimits = ProcessLimits {
        max_handles: 8,
        max_objects: 40,
    };

    /// A booted kernel and its initial caller. Boxed: `Kernel` is a very
    /// large type (it will be embedded in a static on the kernel target),
    /// and test threads do not owe two instances a stack frame.
    fn booted() -> (Box<Kernel>, Caller) {
        let (kernel, caller) = Kernel::boot(LIMITS).expect("a bootable kernel");
        (Box::new(kernel), caller)
    }

    /// The kernel OBJECT the initial process's bootstrap job handle names.
    fn root_job_obj(kernel: &mut Kernel, caller: &Caller) -> KoId {
        let (ty, _, obj) = kernel
            .resolve_handle(caller.process, Handle::from_raw(0, 1))
            .expect("the bootstrap job handle is slot 0");
        assert_eq!(ty, ObjType::JOB);
        obj.expect("kernel-minted handles name objects")
    }

    /// The thread object `owner`'s table names for `process` (the one
    /// `spawn_thread` just minted a handle to).
    fn member_thread(kernel: &Kernel, owner: KoId, process: KoId) -> KoId {
        let record = kernel.process_record(owner).expect("the owner");
        for slot in 0..PROCESS_HANDLES {
            if let Some(handle) = record.table().live_slot(slot)
                && let Ok((ObjType::THREAD, _, Some(obj))) = record.table().lookup_full(handle)
                && let Some(snap) = kernel.objects.snapshot(obj)
                && snap.kind == ObjType::THREAD
            {
                let thread_cell = snap.cell;
                if let Some(t) = kernel.threads[thread_cell as usize]
                    && t.process() == process
                {
                    return obj;
                }
            }
        }
        panic!("no live thread handle names a thread of the process");
    }

    /// The live handle in `owner`'s table that names `obj`.
    fn handle_naming(kernel: &Kernel, owner: KoId, obj: KoId) -> Handle {
        let record = kernel.process_record(owner).expect("the owner");
        for slot in 0..PROCESS_HANDLES {
            if let Some(handle) = record.table().live_slot(slot)
                && let Ok((_, _, Some(named))) = record.table().lookup_full(handle)
                && named == obj
            {
                return handle;
            }
        }
        panic!("no live handle in the table names the object");
    }

    /// The highest-slot live handle of `owner`'s table (tests mint in slot
    /// order, so this is the most recent mint).
    fn last_handle_of(kernel: &mut Kernel, owner: KoId) -> Handle {
        let record = kernel.process_record(owner).expect("the owner");
        for slot in (0..PROCESS_HANDLES).rev() {
            if let Some(handle) = record.table().live_slot(slot) {
                return handle;
            }
        }
        panic!("the table has no live handle");
    }

    /// Create a process the way the dispatcher's `process_create` arm
    /// does: create, then mint the process and Vmar handles into the
    /// creator's table.
    fn spawn_process(kernel: &mut Kernel, creator: KoId, job: KoId) -> (KoId, KoId) {
        let (process, vmar) = kernel.create_process(creator, job).expect("created");
        kernel
            .mint_handle(
                creator,
                process,
                ObjType::PROCESS,
                ObjType::PROCESS.vocabulary(),
                Link::NONE,
            )
            .expect("the process handle mints");
        kernel
            .mint_handle(
                creator,
                vmar,
                ObjType::VMAR,
                ObjType::VMAR.vocabulary(),
                Link::NONE,
            )
            .expect("the vmar handle mints");
        (process, vmar)
    }

    /// Create a thread the way the dispatcher's `thread_create` arm does.
    fn spawn_thread(kernel: &mut Kernel, creator: KoId, process: KoId) -> KoId {
        let thread = kernel.create_thread(creator, process).expect("thread");
        kernel
            .mint_handle(
                creator,
                thread,
                ObjType::THREAD,
                ObjType::THREAD.vocabulary(),
                Link::NONE,
            )
            .expect("the thread handle mints");
        thread
    }

    /// Create a child job the way the dispatcher's `job_create` arm does.
    fn spawn_job(kernel: &mut Kernel, creator: KoId, parent: KoId) -> KoId {
        let job = kernel.create_job(creator, parent).expect("job");
        kernel
            .mint_handle(
                creator,
                job,
                ObjType::JOB,
                ObjType::JOB.vocabulary(),
                Link::NONE,
            )
            .expect("the job handle mints");
        job
    }

    #[test]
    fn boot_provides_the_root_job_self_and_vmar_bootstrap_handles() {
        let (mut kernel, caller) = booted();

        // The bootstrap set: root job (slot 0), the process itself (slot 1),
        // its root Vmar (slot 2), its initial thread (slot 3). Nothing else
        // is inherited (F A22).
        assert_eq!(caller.process.index(), 0);
        let (ty0, _, job0) = kernel
            .resolve_handle(caller.process, Handle::from_raw(0, 1))
            .expect("slot 0");
        let (ty1, _, proc1) = kernel
            .resolve_handle(caller.process, Handle::from_raw(1, 1))
            .expect("slot 1");
        let (ty2, _, vmar2) = kernel
            .resolve_handle(caller.process, Handle::from_raw(2, 1))
            .expect("slot 2");
        let (ty3, _, thread3) = kernel
            .resolve_handle(caller.process, Handle::from_raw(3, 1))
            .expect("slot 3");
        assert_eq!(
            (ty0, ty1, ty2, ty3),
            (
                ObjType::JOB,
                ObjType::PROCESS,
                ObjType::VMAR,
                ObjType::THREAD
            )
        );
        assert_eq!(
            kernel.objects.kind_of(job0.expect("named")),
            Some(ObjType::JOB)
        );
        assert_eq!(
            kernel.objects.kind_of(proc1.expect("named")),
            Some(ObjType::PROCESS)
        );
        assert_eq!(
            kernel.objects.kind_of(vmar2.expect("named")),
            Some(ObjType::VMAR)
        );
        assert_eq!(
            kernel.objects.kind_of(thread3.expect("named")),
            Some(ObjType::THREAD)
        );

        // The boot objects: root job, initial process, thread, vmar — and
        // the initial process paid for all four.
        assert_eq!(kernel.live_objects(), 4);
        assert_eq!(kernel.count_kind(ObjType::JOB), 1);
        assert_eq!(kernel.count_kind(ObjType::PROCESS), 1);
        assert_eq!(kernel.count_kind(ObjType::THREAD), 1);
        assert_eq!(kernel.count_kind(ObjType::VMAR), 1);
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            4
        );
    }

    #[test]
    fn the_handle_quota_is_local_and_names_its_bound() {
        let (mut kernel, caller) = booted();
        let job = root_job_obj(&mut kernel, &caller);

        // A sibling first: spawning mints into the creator's table, and the
        // flood below fills it to the bound.
        let (child, _) = spawn_process(&mut kernel, caller.process, job);

        // Fill the table (bootstrap four plus the spawn's pair) to the
        // bound of eight.
        let live = kernel
            .process_record(caller.process)
            .expect("creator")
            .table()
            .live_handles();
        for _ in live..LIMITS.max_handles {
            kernel
                .mint_handle(
                    caller.process,
                    job,
                    ObjType::JOB,
                    ObjType::JOB.vocabulary(),
                    Link::NONE,
                )
                .expect("fits under the bound");
        }
        let err = kernel
            .mint_handle(
                caller.process,
                job,
                ObjType::JOB,
                ObjType::JOB.vocabulary(),
                Link::NONE,
            )
            .expect_err("the quota is spent");
        assert_eq!(
            err,
            RESOURCE_QUOTA_EXHAUSTED.with_detail(LIMITS.max_handles)
        );

        // The sibling's own quota runs separately, untouched by the flood
        // above.
        kernel
            .mint_handle(
                child,
                job,
                ObjType::JOB,
                ObjType::JOB.vocabulary(),
                Link::NONE,
            )
            .expect("the child's own quota");
        assert_eq!(
            kernel
                .process_record(child)
                .expect("child")
                .table()
                .live_handles(),
            1
        );
    }

    #[test]
    fn the_creator_pays_for_every_object_it_causes_and_refunds_restore_capacity() {
        // A tight object budget: the bootstrap four, four spawned
        // processes at two objects each — the fifth spawn refuses, and
        // killing one spawn with its handles frees exactly its pair.
        let (mut kernel, caller) = Kernel::boot(ProcessLimits {
            max_handles: 14,
            max_objects: 12,
        })
        .expect("boot");
        let job = root_job_obj(&mut kernel, &caller);

        let mut spawned = Vec::new();
        for _ in 0..4 {
            spawned.push(spawn_process(&mut kernel, caller.process, job));
        }
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            12
        );
        let err = kernel
            .create_process(caller.process, job)
            .expect_err("the budget is spent");
        assert_eq!(err, RESOURCE_QUOTA_EXHAUSTED.with_detail(12));

        // Kill one spawn and release the creator's handles to it: the
        // tombstone and its Vmar die, and the refund lands.
        let (dead, dead_vmar) = spawned.pop().expect("one spawned");
        kernel.kill_process(dead).expect("kill");
        kernel
            .drop_handle(caller.process, handle_naming(&kernel, caller.process, dead))
            .expect("drop the process handle");
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, dead_vmar),
            )
            .expect("drop the vmar handle");
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            10
        );

        // Capacity restored, deterministically.
        spawn_process(&mut kernel, caller.process, job);
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            12
        );

        // And when the payer itself exits, its whole table releases: every
        // tombstone it kept alive dies with it, and the tree unwinds to
        // nothing — the root job included (no handles, no members left).
        kernel
            .exit_process(caller.process, 0)
            .expect("the creator exits");
        assert_eq!(kernel.live_objects(), 0);
    }

    #[test]
    fn the_last_thread_exits_its_process_and_the_tombstone_survives_while_referenced() {
        let (mut kernel, caller) = booted();
        let job = root_job_obj(&mut kernel, &caller);

        let (child, _) = spawn_process(&mut kernel, caller.process, job);
        let thread = spawn_thread(&mut kernel, caller.process, child);
        assert_eq!(
            kernel.process_record(child).expect("child").state(),
            ProcessState::Alive
        );

        // The last thread exits: the process exits with the same code…
        kernel.exit_thread(thread, 42).expect("exit");
        assert_eq!(
            kernel.process_record(child).expect("child").state(),
            ProcessState::Exited { code: 42 }
        );
        // …but the tombstone lives: two references remain — the creator's
        // handle and the exited thread's structural link. Dropping either
        // keeps it alive; both take it down.
        assert_eq!(kernel.count_kind(ObjType::PROCESS), 2);
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, child),
            )
            .expect("drop the creator's handle");
        assert_eq!(
            kernel.count_kind(ObjType::PROCESS),
            2,
            "the thread still references it"
        );
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, thread),
            )
            .expect("drop the thread handle");
        assert_eq!(
            kernel.count_kind(ObjType::PROCESS),
            1,
            "only the boot process remains"
        );
        assert_eq!(
            kernel.process_record(caller.process).expect("boot").state(),
            ProcessState::Alive
        );
    }

    #[test]
    fn process_exit_releases_every_handle_and_notifies_the_job() {
        let (mut kernel, caller) = booted();
        let job_obj = root_job_obj(&mut kernel, &caller);

        let (child, _) = spawn_process(&mut kernel, caller.process, job_obj);
        // The child holds a handle to the root job, minted by its creator
        // into the child's table (the bootstrap-grant shape of §3.8).
        kernel
            .mint_handle(
                child,
                job_obj,
                ObjType::JOB,
                ObjType::JOB.vocabulary(),
                Link::NONE,
            )
            .expect("the child holds the job");

        let refs_before = kernel.objects.snapshot(job_obj).expect("job").refs;
        kernel.exit_process(child, 7).expect("exit");

        // The child's handle is released, the job is notified…
        let job_snap = kernel.objects.snapshot(job_obj).expect("job");
        assert_eq!(job_snap.refs, refs_before - 1);
        let root_cell = kernel.objects.snapshot(job_obj).expect("job").cell as usize;
        assert_eq!(
            kernel.jobs[root_cell].expect("root job").exits_notified(),
            1,
            "the exit was recorded, not delivered"
        );
        // …the tombstone survives (the creator's handle), and the exit code
        // is the one it exited with. A second exit is refused with the
        // state tag.
        assert_eq!(kernel.count_kind(ObjType::PROCESS), 2);
        assert_eq!(
            kernel.process_record(child).expect("tombstone").state(),
            ProcessState::Exited { code: 7 }
        );
        let err = kernel.exit_process(child, 8).expect_err("already exited");
        assert_eq!(
            err,
            ARGUMENT_INVALID_FIELD.with_detail(crate::process::STATE_EXITED)
        );
    }

    #[test]
    fn killing_a_process_names_the_kill_and_stays_killed() {
        let (mut kernel, caller) = booted();
        let job = root_job_obj(&mut kernel, &caller);
        let (child, _) = spawn_process(&mut kernel, caller.process, job);

        kernel.kill_process(child).expect("first kill");
        assert_eq!(
            kernel.process_record(child).expect("tombstone").state(),
            ProcessState::Exited {
                code: PROCESS_KILLED
            },
            "a killed process is never mistaken for a clean exit"
        );
        // Killing it again succeeds: the goal state already holds.
        kernel.kill_process(child).expect("idempotent");
    }

    #[test]
    fn kill_job_takes_the_whole_subtree_and_leaves_nothing_reachable() {
        // Sixteen handle slots: the creator holds every chain member's
        // handle while building, so the tree is pinned by handles as well
        // as by structure.
        let (mut kernel, caller) = Kernel::boot(ProcessLimits {
            max_handles: PROCESS_HANDLES as u32,
            max_objects: 40,
        })
        .expect("boot");
        let root = root_job_obj(&mut kernel, &caller);

        // A chain of jobs, each under the previous, each holding a process
        // with a thread — plus a wide fan under the root. Structural
        // references hold the tree up (child -> parent, process -> job,
        // thread -> process); the creator's handles pin the members.
        let mut parent = root;
        for _ in 0..8 {
            let nested = spawn_job(&mut kernel, caller.process, parent);
            // The member must exist BEFORE the job handle drops: the
            // member's structural reference is what keeps the job out of
            // the drain (a drop that empties an object's references destroys
            // it in the same drain — the invariant the whole crate runs on).
            let (member, member_vmar) = spawn_process(&mut kernel, caller.process, nested);
            spawn_thread(&mut kernel, caller.process, member);
            let job_handle = handle_naming(&kernel, caller.process, nested);
            kernel
                .drop_handle(caller.process, job_handle)
                .expect("drop the job handle");
            // The thread and Vmar handles can go too: the thread dies, the
            // Vmar tombstone dies, and the member survives on its kept
            // process handle.
            let thread_handle = handle_naming(
                &kernel,
                caller.process,
                member_thread(&kernel, caller.process, member),
            );
            kernel
                .drop_handle(caller.process, thread_handle)
                .expect("drop the thread handle");
            let vmar_handle = handle_naming(&kernel, caller.process, member_vmar);
            kernel
                .drop_handle(caller.process, vmar_handle)
                .expect("drop the vmar handle");
            parent = nested;
        }
        for _ in 0..1 {
            let (member, _) = spawn_process(&mut kernel, caller.process, root);
            spawn_thread(&mut kernel, caller.process, member);
        }

        let before = kernel.live_objects();
        assert!(before > 4, "the forest was built: {before} objects");

        // The kill descends the whole subtree iteratively (a job is
        // enqueued exactly once — one parent each). The initial process is
        // a member of the root job too, so it dies as well; every thread,
        // Vmar and tombstone follows when the drain reaches it.
        kernel.kill_job(root).expect("the subtree dies");
        // The boot process is itself a member of the root job, so the kill
        // exits it too — and its wholesale handle release (including every
        // pinning handle the test held) unwinds the tombstones in the same
        // drain: the kernel ends empty, and the unwinding cost no call
        // stack anywhere.
        assert_eq!(kernel.live_objects(), 0, "nothing survives a root job kill");
    }

    /// Mint a root handle for `obj` into `owner`'s table with the type's
    /// full default rights (what every dispatcher create-arm does).
    fn mint_default(kernel: &mut Kernel, owner: KoId, obj: KoId, ty: ObjType) -> Handle {
        kernel
            .mint_handle(owner, obj, ty, ty.vocabulary(), Link::NONE)
            .expect("the default handle mints")
    }

    #[test]
    fn ipc_objects_are_created_charged_and_destroyed_with_refunds() {
        let (mut kernel, caller) = booted();
        let before = kernel
            .charged_objects(caller.process)
            .expect("the boot payer");

        let event = kernel.create_event(caller.process).expect("event");
        let port = kernel.create_port(caller.process).expect("port");
        let futex = kernel.create_futex(caller.process).expect("futex");
        let channel = kernel.create_channel(caller.process).expect("channel");
        assert_eq!(
            kernel.charged_objects(caller.process).expect("payer"),
            before + 4,
            "four objects charged"
        );
        assert_eq!(kernel.count_kind(ObjType::EVENT), 1);
        assert_eq!(kernel.count_kind(ObjType::PORT), 1);
        assert_eq!(kernel.count_kind(ObjType::FUTEX), 1);
        assert_eq!(kernel.count_kind(ObjType::CHANNEL), 1);

        // Each object becomes reachable through a handle, then dies when
        // the handle closes: create-then-mint, the invariant the
        // dispatcher arms run.
        for (obj, ty) in [
            (event, ObjType::EVENT),
            (port, ObjType::PORT),
            (futex, ObjType::FUTEX),
            (channel, ObjType::CHANNEL),
        ] {
            let handle = mint_default(&mut kernel, caller.process, obj, ty);
            kernel.drop_handle(caller.process, handle).expect("close");
        }
        assert_eq!(
            kernel.charged_objects(caller.process).expect("payer"),
            before,
            "every charge refunded"
        );
        assert_eq!(
            kernel.live_objects(),
            4,
            "only the bootstrap objects remain"
        );
    }

    #[test]
    fn event_signals_fire_armed_observers_onto_their_ports() {
        let (mut kernel, caller) = booted();
        let event = kernel.create_event(caller.process).expect("event");
        let port = kernel.create_port(caller.process).expect("port");

        // Persistent: the fixture exercises the clear/re-arm edge twice.
        kernel
            .event_bind(event, port, 0xA11CE, 0b0100, true)
            .expect("the binding arms");

        // No edge, no packet.
        kernel.event_signal(event, 0b0100).expect("signalled");
        let port_cell = kernel.ipc_cell(port, ObjType::PORT).expect("port");
        assert_eq!(
            kernel.ports[port_cell].as_ref().expect("port").queue.len(),
            1,
            "the edge fired"
        );

        // Re-asserting is not an edge: no second packet.
        kernel.event_signal(event, 0b0100).expect("signalled");
        assert_eq!(
            kernel.ports[port_cell].as_ref().expect("port").queue.len(),
            1
        );

        // Clearing re-arms the edge; the next assertion fires once more.
        kernel.event_clear(event, 0b0100).expect("cleared");
        kernel.event_signal(event, 0b0100).expect("signalled");
        assert_eq!(
            kernel.ports[port_cell].as_ref().expect("port").queue.len(),
            2
        );

        // The packets name the key they were bound under.
        let packet = kernel.ports[port_cell]
            .as_ref()
            .expect("port")
            .queue
            .iter()
            .next()
            .expect("queued");
        assert_eq!(packet.key, 0xA11CE);
        assert_eq!(packet.status, crate::ipc::PacketStatus::Signalled);
        let _ = caller;
    }

    #[test]
    fn port_cancel_withdraws_the_binding_and_delivers_a_cancelled_packet() {
        let (mut kernel, caller) = booted();
        let event = kernel.create_event(caller.process).expect("event");
        let port = kernel.create_port(caller.process).expect("port");
        kernel
            .event_bind(event, port, 7, 0b0001, false)
            .expect("armed");

        assert!(
            kernel.port_cancel(port, 7).expect("cancel"),
            "the binding was withdrawn"
        );
        assert!(
            !kernel.port_cancel(port, 7).expect("second cancel"),
            "nothing left to withdraw"
        );

        // The Cancelled packet is on the port; a later signal fires
        // nothing (the binding is gone).
        let port_cell = kernel.ipc_cell(port, ObjType::PORT).expect("port");
        assert_eq!(
            kernel.ports[port_cell].as_ref().expect("port").queue.len(),
            1
        );
        kernel.event_signal(event, 0b0001).expect("signalled");
        assert_eq!(
            kernel.ports[port_cell].as_ref().expect("port").queue.len(),
            1,
            "no packet for a cancelled binding"
        );
        let packet = kernel.ports[port_cell]
            .as_ref()
            .expect("port")
            .queue
            .iter()
            .next()
            .expect("queued");
        assert_eq!(packet.status, crate::ipc::PacketStatus::Cancelled);
        let _ = caller;
    }

    #[test]
    fn port_wait_delivers_or_parks_the_calling_thread() {
        let (mut kernel, caller) = booted();
        let port = kernel.create_port(caller.process).expect("port");
        let waiter = caller.thread.packed();

        // Empty: the thread parks.
        let delivered = kernel.port_wait(port, waiter).expect("parked");
        assert!(delivered.is_none(), "nothing to deliver");
        let port_cell = kernel.ipc_cell(port, ObjType::PORT).expect("port");
        assert_eq!(
            kernel.ports[port_cell]
                .as_ref()
                .expect("port")
                .waiting
                .len(),
            1,
            "the thread is parked"
        );

        // A user packet arrives; the next wait delivers it FIFO.
        kernel
            .port_queue_packet(port, Packet::user(0xFEED, 0b1))
            .expect("queued");
        let delivered = kernel
            .port_wait(port, waiter)
            .expect("delivered")
            .expect("a packet");
        assert_eq!(delivered.key, 0xFEED);
        assert_eq!(delivered.status, crate::ipc::PacketStatus::User);
        assert_eq!(
            kernel.ports[port_cell]
                .as_ref()
                .expect("port")
                .waiting
                .len(),
            1,
            "the park record stays until the scheduler glue withdraws it"
        );
    }

    #[test]
    fn futex_park_and_wake_run_fifo_across_the_kernel_object() {
        let (mut kernel, caller) = booted();
        let futex = kernel.create_futex(caller.process).expect("futex");
        let first = caller.thread.packed();
        let second = first + 1;

        kernel.futex_wait(futex, first, 1, 1).expect("parked");
        kernel.futex_wait(futex, second, 1, 1).expect("parked");

        // The word moved: a fresh wait on the old expectation refuses.
        let err = kernel
            .futex_wait(futex, first, 1, 0)
            .expect_err("the word no longer says locked");
        assert_eq!(
            err,
            ARGUMENT_INVALID_FIELD.with_detail(crate::ipc::futex::EXPECTED_FIELD)
        );

        let mut woken = [0 as Waiter; 2];
        assert_eq!(kernel.futex_wake(futex, 2, &mut woken).expect("wake"), 2);
        assert_eq!(woken, [first, second], "oldest parked, first woken");
    }

    #[test]
    fn channel_round_trip_moves_handles_between_processes() {
        let (mut kernel, caller) = booted();
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let channel = kernel.create_channel(caller.process).expect("channel");
        let channel_handle = mint_default(&mut kernel, caller.process, channel, ObjType::CHANNEL);
        // The peer receives its endpoint handle through a transfer.
        let flying = kernel
            .transfer_out(caller.process, channel_handle)
            .expect("transferable");
        let peer_channel = kernel.transfer_in(peer, flying).expect("received");

        // The caller sends the peer a handle to its root Vmar THROUGH the
        // channel: the handle leaves the caller's table while the message
        // queues.
        let vmar_handle = Handle::from_raw(2, 1); // the bootstrap Vmar handle
        let vmar_obj = kernel
            .resolve_handle(caller.process, vmar_handle)
            .expect("live")
            .2
            .expect("named");
        kernel
            .channel_send(caller.process, channel, b"here", &[vmar_handle])
            .expect("sent");
        assert!(
            kernel.resolve_handle(caller.process, vmar_handle).is_err(),
            "the sent handle left the caller's table"
        );
        assert_eq!(
            kernel
                .objects
                .snapshot(vmar_obj)
                .expect("the vmar lives")
                .refs,
            2,
            "the in-flight record holds the moved handle reference; the process's structural reference rides along"
        );

        // The peer receives: the handle lands in the PEER's table.
        let mut payload = [0u8; 64];
        let mut handles = [const { None }; crate::ipc::MAX_MSG_HANDLES];
        let (bytes, delivered) = kernel
            .channel_recv(peer, channel, &mut payload, &mut handles)
            .expect("received");
        assert_eq!(bytes, 4);
        assert_eq!(delivered, 1);
        let landed = handles[0].expect("the carried handle landed");
        let (ty, _, obj) = kernel.resolve_handle(peer, landed).expect("live");
        assert_eq!(ty, ObjType::VMAR);
        assert_eq!(obj, Some(vmar_obj), "the same object, now the peer's");
        assert_eq!(
            kernel.objects.snapshot(vmar_obj).expect("live").refs,
            2,
            "the ref was handed over, not duplicated: record plus the peer's structural reference"
        );

        // An empty channel delivers nothing (the try shape).
        let (bytes, delivered) = kernel
            .channel_recv(peer, channel, &mut payload, &mut handles)
            .expect("empty");
        assert_eq!((bytes, delivered), (0, 0));
        let _ = peer_channel;
    }

    #[test]
    fn a_dying_channel_releases_every_unread_carried_handle() {
        let (mut kernel, caller) = booted();
        let vmar_handle = Handle::from_raw(2, 1);
        let vmar_obj = kernel
            .resolve_handle(caller.process, vmar_handle)
            .expect("live")
            .2
            .expect("named");

        let channel = kernel.create_channel(caller.process).expect("channel");
        // The create-then-mint invariant: the dispatcher mints the handle
        // right after the object exists; here the kernel-level test does
        // the same before anything can drain.
        let channel_handle = mint_default(&mut kernel, caller.process, channel, ObjType::CHANNEL);
        kernel
            .channel_send(caller.process, channel, b"unread", &[vmar_handle])
            .expect("sent");

        // The channel object dies: its only handle closes, and the unread
        // message's carried record dies with it.
        kernel
            .drop_handle(caller.process, channel_handle)
            .expect("the channel closes");
        assert_eq!(
            kernel.count_kind(ObjType::CHANNEL),
            0,
            "the channel is gone"
        );

        // The unread message's carried handle was released: the Vmar's
        // refcount is back to exactly the creator's bootstrap handle.
        assert_eq!(kernel.objects.snapshot(vmar_obj).expect("live").refs, 1);
        // The handle VALUE was sent — it left the caller's table at the
        // send and stays dead; the OBJECT survives on its process's
        // structural reference.
        assert!(kernel.resolve_handle(caller.process, vmar_handle).is_err());
        assert_eq!(
            kernel.count_kind(ObjType::VMAR),
            1,
            "the object survives the message's death"
        );
    }

    #[test]
    fn a_channel_sent_through_itself_is_reclaimed_not_pinned() {
        // The security review's HIGH: a channel's last handle sent through
        // the channel itself leaves refs > 0 with no table handle — the
        // reachability sweep must reclaim it (16 self-sends would wedge
        // `channel_create` kernel-wide), and the IN_FLIGHT slot the record
        // held must come back.
        let (mut kernel, caller) = booted();
        let channel = kernel.create_channel(caller.process).expect("channel");
        let channel_handle = mint_default(&mut kernel, caller.process, channel, ObjType::CHANNEL);

        // The self-send: the channel's own handle travels through the
        // channel.
        kernel
            .channel_send(caller.process, channel, b"self", &[channel_handle])
            .expect("the self-send is accepted");

        // At the send's drain the sweep finds the channel unreachable: no
        // table handle names it, and its only record sits in its own
        // queues.
        assert_eq!(
            kernel.count_kind(ObjType::CHANNEL),
            0,
            "the self-pinned channel is reclaimed"
        );
        let free_records = kernel
            .in_flight
            .iter()
            .filter(|held| held.is_none())
            .count();
        assert_eq!(free_records, IN_FLIGHT, "every record slot came back");

        // The pool is usable again — the wedge would refuse here.
        let again = kernel
            .create_channel(caller.process)
            .expect("the pool freed");
        let _ = again;
    }

    #[test]
    fn mutually_pinned_channels_are_reclaimed_together() {
        // C1's handle queued in C2, C2's handle queued in C1: neither is
        // table-reachable, and neither alone explains the other. The sweep
        // walks the cycle and reclaims both.
        let (mut kernel, caller) = booted();
        let one = kernel.create_channel(caller.process).expect("one");
        let two = kernel.create_channel(caller.process).expect("two");
        let one_handle = mint_default(&mut kernel, caller.process, one, ObjType::CHANNEL);
        let two_handle = mint_default(&mut kernel, caller.process, two, ObjType::CHANNEL);

        kernel
            .channel_send(caller.process, two, b"c1 into c2", &[one_handle])
            .expect("C1's handle queues in C2");
        kernel
            .channel_send(caller.process, one, b"c2 into c1", &[two_handle])
            .expect("C2's handle queues in C1");

        // Both unreachable: reclaimed together, records released.
        assert_eq!(
            kernel.count_kind(ObjType::CHANNEL),
            0,
            "the cycle is reclaimed"
        );
        let free_records = kernel
            .in_flight
            .iter()
            .filter(|held| held.is_none())
            .count();
        assert_eq!(free_records, IN_FLIGHT);
    }

    #[test]
    fn a_channel_mid_transfer_survives_the_sweep() {
        // The transient window: the endpoint's only handle is taken and
        // sits in a bare in-flight record (queued nowhere yet). The sweep
        // must NOT destroy the channel — the transfer lands in the same
        // operation, and the landing re-raises the handle count.
        let (mut kernel, caller) = booted();
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);
        let channel = kernel.create_channel(caller.process).expect("channel");
        let channel_handle = mint_default(&mut kernel, caller.process, channel, ObjType::CHANNEL);

        let flying = kernel
            .transfer_out(caller.process, channel_handle)
            .expect("the endpoint transfers");
        // The bare record: handles == 0, queued nowhere. Land it.
        let landed = kernel.transfer_in(peer, flying).expect("received");
        assert!(
            kernel.resolve_handle(peer, landed).is_ok(),
            "the channel survived its own transfer"
        );
        assert_eq!(kernel.count_kind(ObjType::CHANNEL), 1);
    }

    #[test]
    fn a_dying_event_sends_cancelled_packets_to_its_ports() {
        let (mut kernel, caller) = booted();
        let event = kernel.create_event(caller.process).expect("event");
        let port = kernel.create_port(caller.process).expect("port");
        kernel
            .event_bind(event, port, 3, 0b0010, true)
            .expect("armed persistent");

        let event_handle = mint_default(&mut kernel, caller.process, event, ObjType::EVENT);
        kernel
            .drop_handle(caller.process, event_handle)
            .expect("the event closes");
        assert_eq!(kernel.count_kind(ObjType::EVENT), 0);

        let port_cell = kernel.ipc_cell(port, ObjType::PORT).expect("port");
        let packet = kernel.ports[port_cell]
            .as_ref()
            .expect("port")
            .queue
            .iter()
            .next()
            .expect("the cancellation packet");
        assert_eq!(packet.key, 3);
        assert_eq!(packet.status, crate::ipc::PacketStatus::Cancelled);
        let _ = caller;
    }

    /// What the dispatcher's `handle_duplicate` arm will do: derive a
    /// narrowed child in `owner`'s table, parented on `src` (which lives in
    /// that same table here — the transfer tests cover the cross-table
    /// lineage through `transfer_out`'s normalization).
    fn duplicate_like_dispatch(
        kernel: &mut Kernel,
        owner: KoId,
        src: Handle,
        keep: Rights,
    ) -> Handle {
        let (ty, rights, obj) = kernel.resolve_handle(owner, src).expect("live source");
        assert!(rights.contains(Rights::DUPLICATE), "the source can derive");
        let narrowed = rights.narrow(keep).expect("a subset request");
        kernel
            .mint_handle(
                owner,
                obj.expect("kernel-minted"),
                ty,
                narrowed,
                Link::local(src.index(), src.generation()),
            )
            .expect("the derivation fits")
    }

    /// A narrowed but still useful job mask: derive and transfer, nothing
    /// else.
    fn send_only() -> Rights {
        Rights::from_bits_retain(
            Rights::DUPLICATE.bits() | Rights::TRANSFER.bits() | Rights::JOB_CREATE_JOB.bits(),
        )
    }

    #[test]
    fn a_cross_table_revoke_reaches_every_descendant_and_nothing_else() {
        // The flagship case (ADR-028 #6, F A20): a narrowed copy is
        // transferred to another process, a grandchild is derived there,
        // and the revoke of the root still reaches all of it.
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1); // the bootstrap job handle
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only());
        let in_flight = kernel
            .transfer_out(caller.process, child)
            .expect("transferable");
        let received = kernel.transfer_in(peer, in_flight).expect("received");

        // The peer derives a grandchild from the received handle.
        let grandchild =
            duplicate_like_dispatch(&mut kernel, peer, received, Rights::JOB_CREATE_JOB);

        // Revoke the root: the root, the transferred child and the
        // grandchild die — every derivation descendant, wherever it lives.
        let revoked = kernel.revoke(caller.process, root).expect("live root");
        assert_eq!(revoked, 3, "root, transferred child, grandchild");

        for (owner, handle) in [(caller.process, root), (peer, received), (peer, grandchild)] {
            let err = kernel
                .resolve_handle(owner, handle)
                .expect_err("every descendant is dead");
            assert_eq!(err.code, AUTHORITY_REVOKED.code);
        }

        // The root JOB OBJECT survives with exact algebra: before the
        // revoke it carried two structural references (boot process, peer)
        // and three handle references (root; the transferred child's
        // landing, whose record consumed the child's own; the grandchild)
        // = 5. The revoke releases exactly the three lineage handles.
        assert_eq!(
            kernel
                .objects
                .snapshot(job_obj)
                .expect("the job survives")
                .refs,
            2,
            "only the two structural references remain"
        );
        assert_eq!(kernel.count_kind(ObjType::JOB), 1);

        // And the peer itself is untouched beyond the dead handles.
        assert_eq!(
            kernel.process_record(peer).expect("peer").state(),
            ProcessState::Alive
        );
    }

    #[test]
    fn descendants_derived_before_a_transfer_die_with_the_ancestor() {
        // The security review's HIGH, pinned: a grandchild derived from a
        // handle BEFORE that handle was transferred out still points at the
        // vacated slot — the revoke must take it with the ancestor (F A20),
        // the in-flight record's death feeds the vacated slot into the
        // dead set.
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1);
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let send_only = Rights::from_bits_retain(
            Rights::DUPLICATE.bits() | Rights::TRANSFER.bits() | Rights::JOB_CREATE_JOB.bits(),
        );
        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only);
        // The grandchild is derived in the PARENT's table BEFORE the
        // transfer: its lineage names the slot that is about to be vacated.
        let grandchild =
            duplicate_like_dispatch(&mut kernel, caller.process, child, Rights::JOB_CREATE_JOB);

        let in_flight = kernel
            .transfer_out(caller.process, child)
            .expect("transferable");

        // Revoke the root: root, the transferred handle, the grandchild
        // derived before the transfer — all of it.
        let revoked = kernel.revoke(caller.process, root).expect("live root");
        assert_eq!(
            revoked, 3,
            "root, transferred child, pre-transfer grandchild"
        );

        let err = kernel
            .resolve_handle(caller.process, grandchild)
            .expect_err("the pre-transfer grandchild is dead");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);

        // And the record died with the lineage: nothing lands afterwards.
        let err = kernel
            .transfer_in(peer, in_flight)
            .expect_err("the record died");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(in_flight as u32));
        let _ = job_obj;
    }

    #[test]
    fn a_landing_re_parents_the_source_table_descendants() {
        // transfer_in re-links the children of the vacated slot onto the
        // landed handle: a revoke of the LANDED handle now reaches them,
        // and a revoke of the original ancestor still does (through the
        // landing's lineage).
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1);
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let send_only = Rights::from_bits_retain(
            Rights::DUPLICATE.bits() | Rights::TRANSFER.bits() | Rights::JOB_CREATE_JOB.bits(),
        );
        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only);
        let grandchild =
            duplicate_like_dispatch(&mut kernel, caller.process, child, Rights::DUPLICATE);

        let in_flight = kernel
            .transfer_out(caller.process, child)
            .expect("transferable");
        let received = kernel.transfer_in(peer, in_flight).expect("received");

        // The landing: revoking the LANDED handle takes the source-table
        // grandchild with it.
        let revoked = kernel.revoke(peer, received).expect("live landing");
        assert_eq!(
            revoked, 2,
            "the landed handle and its re-parented grandchild"
        );
        let err = kernel
            .resolve_handle(caller.process, grandchild)
            .expect_err("the re-parented grandchild died with the landing");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);
        let _ = job_obj;
    }

    #[test]
    fn an_unread_death_re_parents_the_source_table_descendants_to_the_lineage() {
        // The message died unread: the children splice onto the record's
        // lineage (their grandparent), mirroring close's splice — a revoke
        // of the original ancestor still reaches them.
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1);
        let job_obj = root_job_obj(&mut kernel, &caller);
        spawn_process(&mut kernel, caller.process, job_obj);

        let send_only = Rights::from_bits_retain(
            Rights::DUPLICATE.bits() | Rights::TRANSFER.bits() | Rights::JOB_CREATE_JOB.bits(),
        );
        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only);
        let grandchild =
            duplicate_like_dispatch(&mut kernel, caller.process, child, Rights::DUPLICATE);

        let in_flight = kernel
            .transfer_out(caller.process, child)
            .expect("transferable");
        kernel
            .discard_in_flight(in_flight)
            .expect("the message died unread");

        // The grandchild survives the unread death (close does not
        // cascade)…
        assert!(kernel.resolve_handle(caller.process, grandchild).is_ok());
        // …but the ancestor's revoke reaches it through the spliced
        // lineage.
        let revoked = kernel.revoke(caller.process, root).expect("live root");
        assert_eq!(revoked, 2, "root and the spliced grandchild");
        let err = kernel
            .resolve_handle(caller.process, grandchild)
            .expect_err("the spliced grandchild died with the root");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);
        let _ = job_obj;
    }

    #[test]
    fn an_in_flight_record_dies_with_its_lineage() {
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1);
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only());
        let slot = kernel
            .transfer_out(caller.process, child)
            .expect("in flight");

        // The revoke kills the root and the child; the message carrying the
        // child dies with its lineage.
        kernel.revoke(caller.process, root).expect("live root");
        let err = kernel.transfer_in(peer, slot).expect_err("the record died");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(slot as u32));
    }

    #[test]
    fn a_close_does_not_cascade_across_tables_and_the_survivor_keeps_its_rights() {
        let (mut kernel, caller) = booted();
        let root = Handle::from_raw(0, 1);
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let child = duplicate_like_dispatch(&mut kernel, caller.process, root, send_only());
        let slot = kernel
            .transfer_out(caller.process, child)
            .expect("in flight");
        let received = kernel.transfer_in(peer, slot).expect("received");

        // The ROOT handle is closed (not revoked): the derivation child in
        // the peer SURVIVES — closing releases exactly one reference (§3.3)
        // — and keeps its narrowed rights.
        kernel
            .drop_handle(caller.process, root)
            .expect("close the root");
        let (_, rights, _) = kernel
            .resolve_handle(peer, received)
            .expect("the copy survives");
        assert!(rights.contains(Rights::TRANSFER));
        assert_eq!(kernel.count_kind(ObjType::PROCESS), 2);
    }

    #[test]
    fn transfer_requires_the_transfer_right_and_leaves_nothing_behind() {
        let (mut kernel, caller) = booted();
        let job_obj = root_job_obj(&mut kernel, &caller);

        // A handle minted without TRANSFER (the dispatcher's narrow path
        // produces exactly such masks) cannot travel.
        let rooted =
            Rights::from_bits_retain(Rights::DUPLICATE.bits() | Rights::JOB_CREATE_JOB.bits());
        let held = kernel
            .mint_handle(caller.process, job_obj, ObjType::JOB, rooted, Link::NONE)
            .expect("minted");
        let err = kernel
            .transfer_out(caller.process, held)
            .expect_err("no TRANSFER right");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32)
        );
        // Nothing was taken: the handle still resolves in its table.
        assert!(kernel.resolve_handle(caller.process, held).is_ok());

        // With TRANSFER, the round trip lands in a peer's table carrying
        // the same rights.
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);
        let transferable = Rights::from_bits_retain(rooted.bits() | Rights::TRANSFER.bits());
        let moving = kernel
            .mint_handle(
                caller.process,
                job_obj,
                ObjType::JOB,
                transferable,
                Link::NONE,
            )
            .expect("minted");
        let slot = kernel.transfer_out(caller.process, moving).expect("taken");
        assert!(
            kernel.resolve_handle(caller.process, moving).is_err(),
            "taken from the table"
        );
        let arrived = kernel.transfer_in(peer, slot).expect("delivered");
        let (_, arrived_rights, _) = kernel.resolve_handle(peer, arrived).expect("resolves");
        assert_eq!(arrived_rights, transferable, "rights travel unchanged");

        // An unknown in-flight slot refuses with the slot named.
        let err = kernel.transfer_in(peer, 7).expect_err("no record there");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(7));
    }

    #[test]
    fn a_full_destination_table_leaves_the_record_in_flight() {
        let (mut kernel, caller) = Kernel::boot(ProcessLimits::generous()).expect("boot");
        let job_obj = root_job_obj(&mut kernel, &caller);
        let (peer, _) = spawn_process(&mut kernel, caller.process, job_obj);

        let transferable = ObjType::JOB.vocabulary();
        let moving = kernel
            .mint_handle(
                caller.process,
                job_obj,
                ObjType::JOB,
                transferable,
                Link::NONE,
            )
            .expect("minted");
        let slot = kernel.transfer_out(caller.process, moving).expect("taken");

        // Fill the peer's table (it started empty) to its inherited bound.
        let bound = kernel
            .process_record(peer)
            .expect("peer")
            .limits()
            .effective_handles();
        for _ in 0..bound {
            kernel
                .mint_handle(peer, job_obj, ObjType::JOB, transferable, Link::NONE)
                .expect("filling the peer's table");
        }
        let err = kernel
            .transfer_in(peer, slot)
            .expect_err("the peer's table is full");
        assert_eq!(err, RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));

        // The record is intact: free one slot and the delivery succeeds.
        let newest = last_handle_of(&mut kernel, peer);
        kernel.drop_handle(peer, newest).expect("free one slot");
        kernel
            .transfer_in(peer, slot)
            .expect("the record survived the refusal");
    }

    #[test]
    fn a_destroyed_object_never_resolves_again_even_after_slot_reuse() {
        let (mut kernel, caller) = booted();
        let job = root_job_obj(&mut kernel, &caller);
        let (child, _) = spawn_process(&mut kernel, caller.process, job);
        let stale = child;
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, child),
            )
            .expect("drop the child's last handle");
        assert_eq!(kernel.objects.snapshot(stale), None, "destroyed");

        // The slot is reused by the next process; the stale id still
        // refuses.
        let (next, _) = spawn_process(&mut kernel, caller.process, job);
        assert_eq!(next.index(), stale.index(), "first-fit took the slot");
        assert_ne!(
            next.generation(),
            stale.generation(),
            "the generation moved"
        );
        assert_eq!(kernel.objects.snapshot(stale), None);
        assert!(kernel.objects.snapshot(next).is_some());
    }

    #[test]
    fn destroying_a_dependency_queues_its_dependents_for_the_same_drain() {
        // A thread references its process; dropping the last handle of the
        // thread after its process exited cascades: the thread dies, its
        // structural reference releases the process tombstone, the
        // tombstone's destruction releases the job and Vmar references —
        // one drain per drop, no recursion, whatever the dependency depth.
        let (mut kernel, caller) = booted();
        let job = root_job_obj(&mut kernel, &caller);
        let (child, child_vmar) = spawn_process(&mut kernel, caller.process, job);
        let thread = spawn_thread(&mut kernel, caller.process, child);

        // Exit the child's thread: the child process exits with it.
        kernel.exit_thread(thread, 0).expect("the thread exits");
        assert_eq!(
            kernel.process_record(child).expect("tombstone").state(),
            ProcessState::Exited { code: 0 }
        );

        // Drop the creator's child handle first: the tombstone survives on
        // the exited thread's structural link alone.
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, child),
            )
            .expect("drop the child handle");
        assert_eq!(
            kernel.count_kind(ObjType::PROCESS),
            2,
            "the thread still pins it"
        );

        // Drop the thread handle: the thread dies, and its structural
        // reference takes the child tombstone (and its Vmar) with it — one
        // drain, no recursion.
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, thread),
            )
            .expect("drop the thread handle");
        assert_eq!(
            kernel.count_kind(ObjType::THREAD),
            1,
            "only the boot thread remains"
        );
        assert_eq!(
            kernel.count_kind(ObjType::PROCESS),
            1,
            "only the boot process remains"
        );
        assert_eq!(
            kernel.count_kind(ObjType::VMAR),
            2,
            "the child's Vmar survives on the creator's handle"
        );

        // Dropping that last handle unwinds the Vmar too.
        kernel
            .drop_handle(
                caller.process,
                handle_naming(&kernel, caller.process, child_vmar),
            )
            .expect("drop the child's vmar handle");
        assert_eq!(
            kernel.count_kind(ObjType::VMAR),
            1,
            "only the boot Vmar remains"
        );
    }

    #[test]
    fn boot_in_place_initializes_empty_kernel_and_refuses_double_boot() {
        let mut kernel = Kernel::empty();
        let limits = ProcessLimits {
            max_handles: 16,
            max_objects: 16,
        };
        let caller = kernel.boot_in_place(limits).expect("in-place boot");
        assert_eq!(kernel.live_objects(), 4);
        assert_eq!(Kernel::boot_process(&caller), caller.process);
        assert_eq!(
            kernel.boot_in_place(limits),
            Err(INTERNAL_CORRUPT_STATE.with_detail(0))
        );
    }
}
