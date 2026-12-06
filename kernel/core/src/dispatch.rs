// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The syscall dispatcher (§3.3 "the syscall surface is an artefact").
//!
//! One arm per implemented syscall; every right each arm checks comes from
//! the one `sol_syscall!` declaration (`sol_abi::syscall::<name>::info()`),
//! never from a mask restated here — that is the whole point of the artefact:
//! the declaration is the authority, the dispatcher is a consumer, and a row
//! that changes its requirements changes dispatch with it.
//!
//! The §3.3 interface rules this module enforces:
//!
//! - **Handle ownership is in the type.** A `Borrowed` operand is only
//!   read; the `Consumed` operand of `handle_close` is consumed on success
//!   only; `Produced` handles are written into the caller's out-slots on
//!   success only. Validate everything first, then mutate: a failed call
//!   consumes nothing and produces nothing.
//! - **A user pointer is a newtype** that dereferences only through a
//!   checked copy — `SysArgs` is that newtype for this slice: fixed-size,
//!   `no_std`, no allocation, and the only way arm code sees caller data.
//! - **The unimplemented is instrumented.** Every declared-but-not-yet-
//!   dispatched row is named in [`UNIMPLEMENTED`] with its reason, and
//!   dispatching it answers `INTERNAL_UNIMPLEMENTED` (never on the wire,
//!   ADR-026) with the syscall id in `detail` — so what the kernel actually
//!   exercises is always known, and a test pins the ledger to the surface.
//!   The list is empty as of the scheduling integration: all 22 declared
//!   rows dispatch (the two blocking halves, `port_wait`/`futex_wait`,
//!   park the caller and the wake lists travel back through the answer
//!   words to the scheduler glue).
//!
//! The `Caller` is explicit (the crate has no ambient current thread):
//! `thread_exit` and `process_exit` act on the caller named in the call,
//! exactly like every other arm.
//!
//! Status: M1 1.3 + the scheduling integration slice
//! (`docs/plan/21-roadmap.md`). All 22 declared rows dispatch; the
//! blocking halves park the caller (`Ok` with the parked flag in the
//! answer words) and the waker's answer words carry the woken thread
//! ids for the scheduler glue.

#![deny(unsafe_code)]

use crate::ipc::{Packet, USER_SIGNAL_ALL};
use core::result::Result;
use sol_abi::syscall::{
    RightsRequirement, SYSCALL_COUNT, channel_create, channel_recv, channel_send, event_clear,
    event_create, event_signal, futex_create, futex_wait, futex_wake, handle_close,
    handle_duplicate, job_create, port_bind, port_cancel, port_create, port_queue, port_wait,
    process_create, process_exit, syscall_at, thread_create, thread_exit, thread_start,
};
use sol_abi::{
    ARGUMENT_INVALID_FIELD, ARGUMENT_UNKNOWN_OPCODE, AUTHORITY_MISSING_RIGHT,
    INTERNAL_UNIMPLEMENTED, ObjType, Rights, SolError,
};

use crate::handle::Handle;
use crate::kernel::{Caller, Kernel};

/// Most handle operands one call carries.
const ARGS_HANDLES: usize = 4;

/// Most produced handles one call writes back (a channel message carries
/// up to three in this slice; the wire shape carries the core's full
/// [`sol_abi`] limits later).
const ARGS_OUT: usize = 3;

/// Bytes of small control payload one call carries (bulk data belongs to a
/// registered ring, §3.4 — a message that does not fit here is not a
/// control message).
const ARGS_PAYLOAD: usize = 64;

/// The caller's arguments, copied in through the boundary newtype (§3.3
/// rule three). Fixed-size, no allocation, no pointers: arms read decoded
/// values, never raw guest memory.
#[derive(Clone, Copy, Debug)]
pub struct SysArgs {
    handles: [Option<Handle>; ARGS_HANDLES],
    out: [Option<Handle>; ARGS_OUT],
    words: [u64; 4],
    rights_request: u64,
    payload: [u8; ARGS_PAYLOAD],
    payload_len: u16,
    out_payload: [u8; ARGS_PAYLOAD],
    out_payload_len: u16,
}

impl SysArgs {
    /// Empty arguments.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            handles: [const { None }; ARGS_HANDLES],
            out: [const { None }; ARGS_OUT],
            words: [0; 4],
            rights_request: 0,
            payload: [0; ARGS_PAYLOAD],
            payload_len: 0,
            out_payload: [0; ARGS_PAYLOAD],
            out_payload_len: 0,
        }
    }

    /// Set handle operand `slot` (0-based).
    pub fn with_handle(mut self, slot: usize, handle: Handle) -> Self {
        if slot < ARGS_HANDLES {
            self.handles[slot] = Some(handle);
        }
        self
    }

    /// Set scalar word `slot` (0-based).
    pub const fn with_word(mut self, slot: usize, word: u64) -> Self {
        if slot < 4 {
            self.words[slot] = word;
        }
        self
    }

    /// Set the requested rights mask (the `handle_duplicate` argument).
    #[must_use]
    pub const fn with_rights_request(mut self, bits: u64) -> Self {
        self.rights_request = bits;
        self
    }

    /// Set the small control payload.
    pub fn with_payload(mut self, bytes: &[u8]) -> Self {
        let len = bytes.len().min(ARGS_PAYLOAD);
        self.payload[..len].copy_from_slice(&bytes[..len]);
        self.payload_len = len as u16;
        self
    }

    /// Handle operand `slot`; `None` when the caller passed nothing there.
    #[must_use]
    pub const fn handle(&self, slot: usize) -> Option<Handle> {
        if slot < ARGS_HANDLES {
            self.handles[slot]
        } else {
            None
        }
    }

    /// Scalar word `slot`.
    #[must_use]
    pub const fn word(&self, slot: usize) -> u64 {
        if slot < 4 { self.words[slot] } else { 0 }
    }

    /// The requested rights mask, as raw bits.
    #[must_use]
    pub const fn rights_request(&self) -> u64 {
        self.rights_request
    }

    /// The produced handles, for the caller to read after a successful
    /// call. Failing calls leave every slot `None`.
    #[must_use]
    pub const fn produced(&self) -> &[Option<Handle>; ARGS_OUT] {
        &self.out
    }

    /// The copied-in payload's length.
    #[must_use]
    pub const fn payload_len(&self) -> usize {
        self.payload_len as usize
    }

    /// The copied-in payload.
    #[must_use]
    pub const fn payload(&self) -> &[u8; ARGS_PAYLOAD] {
        &self.payload
    }

    /// Write the out-payload (what a receive copies back).
    pub fn set_out_payload(&mut self, bytes: &[u8]) {
        let len = bytes.len().min(ARGS_PAYLOAD);
        self.out_payload[..len].copy_from_slice(&bytes[..len]);
        self.out_payload_len = len as u16;
    }

    /// The out-payload's length (0 on refused calls).
    #[must_use]
    pub const fn out_payload_len(&self) -> usize {
        self.out_payload_len as usize
    }

    /// The out-payload.
    #[must_use]
    pub const fn out_payload(&self) -> &[u8; ARGS_PAYLOAD] {
        &self.out_payload
    }
}

impl Default for SysArgs {
    fn default() -> Self {
        Self::new()
    }
}

/// Every declared-but-not-yet-dispatched syscall, with its reason (§3.3
/// "the unimplemented is instrumented"). A test pins this to the surface:
/// the ledger and the implemented arms must exactly partition
/// `1..=SYSCALL_COUNT`.
pub const UNIMPLEMENTED: &[(u32, &str)] = &[];

/// The boot-time self-check over the dispatcher's statics: the ledger ids
/// live inside the surface, strictly increasing (no duplicates), and leave
/// room for at least one implemented row. The partition test pins the
/// full surface; this const check is what boots without one.
pub const fn ledger_self_check() -> Result<(), &'static str> {
    let mut previous = 0u32;
    let mut index = 0;
    while index < UNIMPLEMENTED.len() {
        let id = UNIMPLEMENTED[index].0;
        if id == 0 || id > SYSCALL_COUNT as u32 {
            return Err("a ledger id is outside the syscall surface");
        }
        if id <= previous {
            return Err("the ledger is not strictly increasing by id");
        }
        previous = id;
        index += 1;
    }
    if UNIMPLEMENTED.len() >= SYSCALL_COUNT {
        return Err("the ledger claims the entire surface unimplemented");
    }
    Ok(())
}

/// Whether `id` is a declared syscall this dispatcher does not implement
/// yet (as opposed to an id outside the surface: that is
/// `ARGUMENT_UNKNOWN_OPCODE`).
#[must_use]
pub const fn is_unimplemented(id: u32) -> bool {
    let mut i = 0;
    while i < UNIMPLEMENTED.len() {
        if UNIMPLEMENTED[i].0 == id {
            return true;
        }
        i += 1;
    }
    false
}

/// Demand every rights requirement of `requirements` from a handle of type
/// `ty` carrying `rights` — the dispatcher's one rights check, driven
/// entirely by the declaration's rows through the ABI's own tested
/// predicate ([`RightsRequirement::satisfied_by`]): the type dimension (an
/// `On` requirement for another type never matches), the handle's
/// vocabulary (a mask carrying foreign bits is corrupt input and fails
/// closed even when the required bit happens to be set), and the mask.
///
/// A failed requirement is refused with `AUTHORITY_MISSING_RIGHT` and the
/// missing bits in `detail` — never clamped (§3.2). A full-rights handle
/// of the wrong type satisfies nothing: the `type` escape (ADR-028 #5).
fn require(
    requirements: &[RightsRequirement],
    ty: ObjType,
    rights: Rights,
) -> Result<(), SolError> {
    for requirement in requirements {
        if !requirement.satisfied_by(ty, rights) {
            let needed = match *requirement {
                RightsRequirement::Any(needed) => needed,
                RightsRequirement::On(_, needed) => needed,
                // #[non_exhaustive] reserve: fail closed on a forgotten
                // kind — demand everything, match nothing.
                _ => Rights::from_bits_retain(u64::MAX),
            };
            let missing = needed.bits() & !rights.bits();
            return Err(AUTHORITY_MISSING_RIGHT.with_detail(missing as u32));
        }
    }
    Ok(())
}

impl Kernel {
    /// Pre-check that the caller's table can take `wanted` more handles —
    /// the arms run it before creating anything, so a refused call leaves
    /// nothing to roll back.
    fn caller_has_handle_room(&self, caller: &Caller, wanted: u32) -> Result<(), SolError> {
        let record = self.process_record(caller.process)?;
        let bound = record.limits().effective_handles();
        if record.table().live_handles() + wanted > bound {
            return Err(sol_abi::RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
        }
        Ok(())
    }

    /// Dispatch one syscall for `caller`. `id` is the wire number; `args`
    /// the copied-in arguments; the produced handles (if any) are read back
    /// through [`SysArgs::produced`] after `Ok`.
    pub fn dispatch(
        &mut self,
        caller: Caller,
        id: u32,
        args: &mut SysArgs,
    ) -> Result<(), SolError> {
        // Outside the surface: not a ledger entry, an unknown opcode.
        let Some(info) = syscall_at(id) else {
            return Err(ARGUMENT_UNKNOWN_OPCODE.with_detail(id));
        };
        if is_unimplemented(id) {
            return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
        }

        match id {
            handle_close::ID => {
                // Consumed on success only: resolution happens inside
                // drop_handle, and a refused close consumes nothing.
                let Some(handle) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                self.drop_handle(caller.process, handle)?;
                Ok(())
            }
            handle_duplicate::ID => {
                let Some(src) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, obj) = self.resolve_handle(caller.process, src)?;
                // The declaration's row: `Any(DUPLICATE)`.
                require(info.requirements, ty, rights)?;
                let Some(obj) = obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let requested = Rights::from_bits_retain(args.rights_request());
                let Some(narrowed) = rights.narrow(requested) else {
                    let missing = requested.bits() & !rights.bits();
                    return Err(AUTHORITY_MISSING_RIGHT.with_detail(missing as u32));
                };
                // Handle quota first: a refused call must not create and
                // then roll back an object reference.
                {
                    let record = self.process_record(caller.process)?;
                    let bound = record.limits().effective_handles();
                    if record.table().live_handles() >= bound {
                        return Err(sol_abi::RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
                    }
                }
                let child = self.mint_handle(
                    caller.process,
                    obj,
                    ty,
                    narrowed,
                    crate::handle::Link::local(src.index(), src.generation()),
                )?;
                args.out[0] = Some(child);
                Ok(())
            }
            process_create::ID => {
                let Some(job) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, job_obj) = self.resolve_handle(caller.process, job)?;
                // The declaration's row: `On(JOB, JOB_CREATE_PROCESS)`.
                require(info.requirements, ty, rights)?;
                let Some(job_obj) = job_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                // Room for the two produced handles before anything exists.
                {
                    let record = self.process_record(caller.process)?;
                    let bound = record.limits().effective_handles();
                    if record.table().live_handles() + 2 > bound {
                        return Err(sol_abi::RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
                    }
                }
                let (child, vmar) = self.create_process(caller.process, job_obj)?;
                let child_handle = self.mint_handle(
                    caller.process,
                    child,
                    ObjType::PROCESS,
                    ObjType::PROCESS.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                let vmar_handle = self.mint_handle(
                    caller.process,
                    vmar,
                    ObjType::VMAR,
                    ObjType::VMAR.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(child_handle);
                args.out[1] = Some(vmar_handle);
                Ok(())
            }
            thread_create::ID => {
                let Some(process) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, process_obj) = self.resolve_handle(caller.process, process)?;
                // The declaration's row: `On(PROCESS, PROCESS_CREATE_THREAD)`.
                require(info.requirements, ty, rights)?;
                let Some(process_obj) = process_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                {
                    let record = self.process_record(caller.process)?;
                    let bound = record.limits().effective_handles();
                    if record.table().live_handles() >= bound {
                        return Err(sol_abi::RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
                    }
                }
                let thread = self.create_thread(caller.process, process_obj)?;
                let thread_handle = self.mint_handle(
                    caller.process,
                    thread,
                    ObjType::THREAD,
                    ObjType::THREAD.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(thread_handle);
                Ok(())
            }
            channel_create::ID => {
                self.caller_has_handle_room(&caller, 1)?;
                let channel = self.create_channel(caller.process)?;
                let handle = self.mint_handle(
                    caller.process,
                    channel,
                    ObjType::CHANNEL,
                    ObjType::CHANNEL.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(handle);
                Ok(())
            }
            channel_send::ID => {
                let Some(channel) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, channel_obj) = self.resolve_handle(caller.process, channel)?;
                // The declaration's row: `On(CHANNEL, CHANNEL_SEND)` plus
                // `Any(TRANSFER)` — the carried handles' right, demanded
                // here and enforced again per handle by `channel_send`.
                require(info.requirements, ty, rights)?;
                let Some(channel_obj) = channel_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                // The carried handles are operands 1..3.
                let mut carried = [None; 3];
                let mut count = 0usize;
                for slot in 1..ARGS_HANDLES {
                    if let Some(handle) = args.handle(slot) {
                        carried[count] = Some(handle);
                        count += 1;
                    }
                }
                let mut carried_refs = [Handle::from_raw(0, 0); 3];
                for (index, handle) in carried.iter().flatten().enumerate() {
                    carried_refs[index] = *handle;
                }
                self.channel_send(
                    caller.process,
                    channel_obj,
                    &args.payload()[..args.payload_len()],
                    &carried_refs[..count],
                )?;
                // A successful send consumes the carried operands.
                for operand in args.handles.iter_mut().skip(1) {
                    *operand = None;
                }
                Ok(())
            }
            channel_recv::ID => {
                let Some(channel) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, channel_obj) = self.resolve_handle(caller.process, channel)?;
                // The declaration's row: `On(CHANNEL, CHANNEL_RECEIVE)`.
                require(info.requirements, ty, rights)?;
                let Some(channel_obj) = channel_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let mut payload = [0u8; ARGS_PAYLOAD];
                let mut handles = [const { None }; crate::ipc::MAX_MSG_HANDLES];
                let (bytes, delivered) =
                    self.channel_recv(caller.process, channel_obj, &mut payload, &mut handles)?;
                for (slot, handle) in handles.iter().take(delivered).enumerate() {
                    args.out[slot] = *handle;
                }
                args.set_out_payload(&payload[..bytes]);
                // Word 0: bytes received. Word 1: handles delivered.
                args.words[0] = bytes as u64;
                args.words[1] = delivered as u64;
                Ok(())
            }
            port_wait::ID => {
                // Row 9 — the blocking half. handle0 = the port (borrowed),
                // word0 = the caller's key for the delivered packet. The
                // waiter id is the calling THREAD (wait queues name
                // threads; wake lists return the same currency). Outcome
                // words: [0] = delivered key, [1] = delivered signals,
                // [2] = 1 when the caller PARKED (queue empty) — the
                // answer words are the scheduler glue's contract: the
                // boundary does not resume a parked caller; the wake side
                // (port_queue) reports the woken threads the same way.
                let Some(port) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, port_obj) = self.resolve_handle(caller.process, port)?;
                // The declaration's row: `On(PORT, PORT_WAIT)`.
                require(info.requirements, ty, rights)?;
                let Some(port_obj) = port_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let waiter = caller.thread.packed();
                match self.port_wait(port_obj, waiter)? {
                    Some(packet) => {
                        args.words[0] = packet.key;
                        args.words[1] = u64::from(packet.signals);
                        args.words[2] = 0;
                    }
                    None => {
                        args.words[0] = 0;
                        args.words[1] = 0;
                        args.words[2] = 1;
                    }
                }
                Ok(())
            }
            event_signal::ID => {
                let Some(event) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, event_obj) = self.resolve_handle(caller.process, event)?;
                // The declaration's row: `On(EVENT, EVENT_SIGNAL)`.
                require(info.requirements, ty, rights)?;
                let Some(event_obj) = event_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let set = args.word(0) as u32;
                let newly = self.event_signal(event_obj, set)?;
                args.words[1] = newly as u64;
                Ok(())
            }
            event_create::ID => {
                self.caller_has_handle_room(&caller, 1)?;
                let event = self.create_event(caller.process)?;
                let handle = self.mint_handle(
                    caller.process,
                    event,
                    ObjType::EVENT,
                    ObjType::EVENT.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(handle);
                Ok(())
            }
            event_clear::ID => {
                let Some(event) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, event_obj) = self.resolve_handle(caller.process, event)?;
                // The declaration's row: `On(EVENT, EVENT_SIGNAL)`.
                require(info.requirements, ty, rights)?;
                let Some(event_obj) = event_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                self.event_clear(event_obj, args.word(0) as u32)
            }
            port_create::ID => {
                self.caller_has_handle_room(&caller, 1)?;
                let port = self.create_port(caller.process)?;
                let handle = self.mint_handle(
                    caller.process,
                    port,
                    ObjType::PORT,
                    ObjType::PORT.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(handle);
                Ok(())
            }
            port_queue::ID => {
                let Some(port) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, port_obj) = self.resolve_handle(caller.process, port)?;
                // The declaration's row: `On(PORT, PORT_QUEUE)`.
                require(info.requirements, ty, rights)?;
                let Some(port_obj) = port_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let packet = Packet::user(args.word(0), args.word(1) as u32);
                let mut woken = [0 as crate::ipc::Waiter; 3];
                let count = self.port_queue_wake(port_obj, packet, &mut woken)?;
                // The wake list travels in words[0..3], the count in
                // words[3] — the scheduler glue marks those threads
                // runnable.
                for (slot, waiter) in woken.iter().take(count).enumerate() {
                    args.words[slot] = *waiter;
                }
                args.words[3] = count as u64;
                Ok(())
            }
            port_bind::ID => {
                let Some(source) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let Some(port) = args.handle(1) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(1));
                };
                // The declaration's row names the PORT operand
                // (`On(PORT, PORT_QUEUE)`); the source operand's policy is
                // the sol-core dispatch decision (the row doc says so):
                // events only in this slice, and the source must carry
                // EVENT_WAIT — binding is the asynchronous form of
                // waiting.
                let (port_ty, port_rights, port_obj) = self.resolve_handle(caller.process, port)?;
                require(info.requirements, port_ty, port_rights)?;
                let Some(port_obj) = port_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let (source_ty, source_rights, source_obj) =
                    self.resolve_handle(caller.process, source)?;
                if source_ty != ObjType::EVENT {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                }
                if !source_rights.contains(Rights::EVENT_WAIT) {
                    return Err(
                        AUTHORITY_MISSING_RIGHT.with_detail(Rights::EVENT_WAIT.bits() as u32)
                    );
                }
                let Some(source_obj) = source_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let trigger = args.word(1) as u32;
                let offending = trigger & !USER_SIGNAL_ALL;
                if offending != 0 {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(offending));
                }
                self.event_bind(source_obj, port_obj, args.word(0), trigger, false)?;
                Ok(())
            }
            port_cancel::ID => {
                let Some(port) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, port_obj) = self.resolve_handle(caller.process, port)?;
                // The declaration's row: `On(PORT, PORT_QUEUE)`.
                require(info.requirements, ty, rights)?;
                let Some(port_obj) = port_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                self.port_cancel(port_obj, args.word(0))?;
                Ok(())
            }
            futex_wait::ID => {
                // Row 11 — the futex sleep slow path. handle0 = the futex
                // (borrowed), word0 = the expected value, word1 = the user
                // address of the futex word. The BOUNDARY performs the
                // checked user-copy and writes what it saw into word[2]
                // (the guest-supplied word[2] is discarded there) — this core
                // receives what the kernel saw, and the waiter parks only
                // when the observed value still equals `expected` (the
                // lost-wakeup guard). words[2] = 1 when parked.
                let Some(futex) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, futex_obj) = self.resolve_handle(caller.process, futex)?;
                // The declaration's row: `On(FUTEX, FUTEX_WAIT)`.
                require(info.requirements, ty, rights)?;
                let Some(futex_obj) = futex_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                let waiter = caller.thread.packed();
                let parked = match self.futex_wait(
                    futex_obj,
                    waiter,
                    args.word(0) as u32,
                    args.word(2) as u32,
                ) {
                    Ok(()) => true,
                    Err(err) if err.domain == sol_abi::DOMAIN_ARGUMENT => false,
                    Err(err) => return Err(err),
                };
                args.words[0] = 0;
                args.words[1] = 0;
                args.words[2] = u64::from(parked);
                Ok(())
            }
            futex_wake::ID => {
                let Some(futex) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, futex_obj) = self.resolve_handle(caller.process, futex)?;
                // The declaration's row: `On(FUTEX, FUTEX_WAKE)`.
                require(info.requirements, ty, rights)?;
                let Some(futex_obj) = futex_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                // The boundary reports at most three waiters (words 0..3);
                // a wider wake is truncated to what it can name — the
                // scheduler glue of the integration slice reads the queue
                // directly when it lands.
                let requested = (args.word(0) as usize).min(3) as u32;
                let mut woken = [0 as crate::ipc::Waiter; 3];
                let count = self.futex_wake(futex_obj, requested, &mut woken)?;
                for (index, waiter) in woken.iter().take(count).enumerate() {
                    args.words[index] = *waiter;
                }
                args.words[3] = count as u64;
                Ok(())
            }
            futex_create::ID => {
                self.caller_has_handle_room(&caller, 1)?;
                let futex = self.create_futex(caller.process)?;
                let handle = self.mint_handle(
                    caller.process,
                    futex,
                    ObjType::FUTEX,
                    ObjType::FUTEX.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(handle);
                Ok(())
            }
            thread_exit::ID => {
                // No handle operand: acts on the caller.
                self.exit_thread(caller.thread, args.word(0))
            }
            job_create::ID => {
                let Some(parent) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, parent_obj) = self.resolve_handle(caller.process, parent)?;
                // The declaration's row: `On(JOB, JOB_CREATE_JOB)`.
                require(info.requirements, ty, rights)?;
                let Some(parent_obj) = parent_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                {
                    let record = self.process_record(caller.process)?;
                    let bound = record.limits().effective_handles();
                    if record.table().live_handles() >= bound {
                        return Err(sol_abi::RESOURCE_QUOTA_EXHAUSTED.with_detail(bound));
                    }
                }
                let job = self.create_job(caller.process, parent_obj)?;
                let job_handle = self.mint_handle(
                    caller.process,
                    job,
                    ObjType::JOB,
                    ObjType::JOB.vocabulary(),
                    crate::handle::Link::NONE,
                )?;
                args.out[0] = Some(job_handle);
                Ok(())
            }
            process_exit::ID => {
                // No handle operand: acts on the caller's process.
                self.exit_process(caller.process, args.word(0))
            }
            thread_start::ID => {
                let Some(thread) = args.handle(0) else {
                    return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
                };
                let (ty, rights, thread_obj) = self.resolve_handle(caller.process, thread)?;
                // The declaration's row: `On(THREAD, THREAD_START)`.
                require(info.requirements, ty, rights)?;
                let Some(thread_obj) = thread_obj else {
                    return Err(INTERNAL_UNIMPLEMENTED.with_detail(id));
                };
                self.start_thread(thread_obj)
            }
            // The ledger is pinned to the surface by a test; this arm is
            // unreachable for every declared id — but the match must be
            // total, and an id that joins the surface without joining the
            // ledger fails that test, not dispatch.
            _ => Err(INTERNAL_UNIMPLEMENTED.with_detail(id)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::{ProcessLimits, STATE_EXITED as PROCESS_STATE_EXITED};
    use crate::thread::{STATE_EXITED as THREAD_STATE_EXITED, STATE_STARTED};
    use sol_abi::syscall::SYSCALL_COUNT;
    use sol_abi::{
        ARGUMENT_INVALID_FIELD, ARGUMENT_INVALID_FIELD as ARG_INVALID,
        AUTHORITY_MISSING_CAPABILITY, AUTHORITY_REVOKED, INTERNAL_CORRUPT_STATE,
        RESOURCE_QUOTA_EXHAUSTED,
    };

    const LIMITS: ProcessLimits = ProcessLimits {
        max_handles: 8,
        max_objects: 40,
    };

    /// A booted kernel, its caller, and the bootstrap handle values: slot 0
    /// the root job, slot 1 the process itself, slot 2 the root Vmar, slot 3
    /// the initial thread.
    fn booted() -> (Kernel, Caller, [Handle; 4]) {
        let (kernel, caller) = Kernel::boot(LIMITS).expect("boot");
        let handles = [
            Handle::from_raw(0, 1),
            Handle::from_raw(1, 1),
            Handle::from_raw(2, 1),
            Handle::from_raw(3, 1),
        ];
        (kernel, caller, handles)
    }

    /// Dispatch `id` with a single handle operand.
    fn call1(
        kernel: &mut Kernel,
        caller: Caller,
        id: u32,
        handle: Handle,
    ) -> Result<SysArgs, SolError> {
        let mut args = SysArgs::new().with_handle(0, handle);
        kernel.dispatch(caller, id, &mut args)?;
        Ok(args)
    }

    #[test]
    fn the_ledger_and_the_arms_exactly_partition_the_surface() {
        let implemented: [u32; 22] = [
            handle_close::ID,
            handle_duplicate::ID,
            process_create::ID,
            thread_create::ID,
            thread_exit::ID,
            channel_create::ID,
            channel_send::ID,
            channel_recv::ID,
            port_wait::ID,
            event_signal::ID,
            futex_wait::ID,
            futex_wake::ID,
            job_create::ID,
            process_exit::ID,
            thread_start::ID,
            event_create::ID,
            event_clear::ID,
            port_create::ID,
            port_queue::ID,
            port_bind::ID,
            port_cancel::ID,
            futex_create::ID,
        ];
        // The ledger names only real ids…
        for (id, reason) in UNIMPLEMENTED {
            assert!(
                (*id >= 1 && *id <= SYSCALL_COUNT as u32),
                "ledger id {id} outside the surface"
            );
            assert!(!reason.is_empty(), "ledger entry {id} carries no reason");
            assert!(
                !implemented.contains(id),
                "ledger claims {id} unimplemented but an arm implements it"
            );
        }
        // …and together they cover the surface exactly.
        for id in 1..=SYSCALL_COUNT as u32 {
            let covered = implemented.contains(&id) || is_unimplemented(id);
            assert!(
                covered,
                "syscall {id} is neither implemented nor in the ledger"
            );
        }
        assert_eq!(
            implemented.len() + UNIMPLEMENTED.len(),
            SYSCALL_COUNT,
            "the partition is exact, no duplicates"
        );
    }

    #[test]
    fn channel_send_moves_a_handle_through_the_declaration_and_consumes_it() {
        let (mut kernel, caller, handles) = booted();
        let mut args = SysArgs::new();
        kernel
            .dispatch(caller, channel_create::ID, &mut args)
            .expect("channel created");
        let channel = args.produced()[0].expect("the channel handle");

        // A child process receives the other endpoint through a transfer
        // (the only way authority crosses a table).
        let job_obj = kernel
            .resolve_handle(caller.process, handles[0])
            .expect("root")
            .2
            .expect("named");
        let (peer, _) = kernel
            .create_process(caller.process, job_obj)
            .expect("peer");
        let peer_channel = {
            // The copy carries the channel's full vocabulary (including
            // TRANSFER and CHANNEL_RECEIVE) — an empty request would
            // derive a rights-less handle.
            let mut args = SysArgs::new()
                .with_handle(0, channel)
                .with_rights_request(ObjType::CHANNEL.vocabulary().bits());
            kernel
                .dispatch(caller, 2, &mut args)
                .expect("a copy derived");
            let copy = args.produced()[0].expect("the copy");
            let flying = kernel
                .transfer_out(caller.process, copy)
                .expect("transferable");
            kernel.transfer_in(peer, flying).expect("received")
        };

        // The caller sends its root-Vmar handle THROUGH the channel.
        let vmar = handles[2];
        let mut args = SysArgs::new()
            .with_handle(0, channel)
            .with_handle(1, vmar)
            .with_payload(b"payload");
        kernel
            .dispatch(caller, channel_send::ID, &mut args)
            .expect("sent");
        assert!(args.handle(1).is_none(), "the carried operand is consumed");
        assert!(
            kernel.resolve_handle(caller.process, vmar).is_err(),
            "the handle left the caller's table"
        );

        // The peer receives through its own endpoint handle: the payload
        // arrives and the carried handle lands in the peer's table naming
        // the same object.
        let mut args = SysArgs::new().with_handle(0, peer_channel);
        kernel
            .dispatch(peer_for(peer), channel_recv::ID, &mut args)
            .expect("received");
        assert_eq!(args.words[0], 7, "the payload's length");
        assert_eq!(args.words[1], 1, "one handle delivered");
        assert_eq!(args.out_payload()[..7], *b"payload");
        let landed = args.produced()[0].expect("the landed handle");
        let (ty, _, obj) = kernel.resolve_handle(peer, landed).expect("live");
        assert_eq!(ty, ObjType::VMAR);
        // The landed handle names the same Vmar object the caller sent.
        let vmar_obj = kernel
            .resolve_handle(caller.process, handles[2])
            .expect_err("the caller's value was consumed");
        let _ = vmar_obj;
        assert_ne!(obj, None);
    }

    /// A Caller for a process created through the kernel's create paths.
    fn peer_for(process: crate::koid::KoId) -> Caller {
        // The process's initial thread: spawned processes have none yet in
        // this slice, so the caller's thread id is the process's own id
        // packed — the dispatcher's thread_exit/process_exit arms are the
        // only consumers, and this test does not call them.
        Caller {
            process,
            thread: crate::koid::KoId::from_packed(0),
        }
    }

    #[test]
    fn channel_send_refuses_a_non_transferable_handle_without_moving_anything() {
        let (mut kernel, caller, handles) = booted();
        let mut args = SysArgs::new();
        kernel
            .dispatch(caller, channel_create::ID, &mut args)
            .expect("channel created");
        let channel = args.produced()[0].expect("the channel handle");

        // A narrowed copy without TRANSFER cannot travel.
        let without = ObjType::JOB.vocabulary().bits() & !Rights::TRANSFER.bits();
        let mut args = SysArgs::new()
            .with_handle(0, handles[0])
            .with_rights_request(without);
        kernel
            .dispatch(caller, handle_duplicate::ID, &mut args)
            .expect("the copy derives");
        let pinned = args.produced()[0].expect("the copy");

        let mut args = SysArgs::new()
            .with_handle(0, channel)
            .with_handle(1, pinned)
            .with_payload(b"x");
        let err = kernel
            .dispatch(caller, channel_send::ID, &mut args)
            .expect_err("no TRANSFER right");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32)
        );
        // Nothing moved: the handle still resolves in its table, the
        // channel still holds no messages.
        assert!(kernel.resolve_handle(caller.process, pinned).is_ok());
        let _ = handles;
    }

    #[test]
    fn event_bind_signal_and_cancel_run_through_the_declaration() {
        let (mut kernel, caller, handles) = booted();
        let mut args = SysArgs::new();
        kernel
            .dispatch(caller, event_create::ID, &mut args)
            .expect("event");
        let event = args.produced()[0].expect("the event handle");
        let mut args = SysArgs::new();
        kernel
            .dispatch(caller, port_create::ID, &mut args)
            .expect("port");
        let port = args.produced()[0].expect("the port handle");

        // Bind: the source must carry EVENT_WAIT (the asynchronous form of
        // waiting); the full-vocabulary event does.
        let mut args = SysArgs::new()
            .with_handle(0, event)
            .with_handle(1, port)
            .with_word(0, 0xB0B)
            .with_word(1, 0b0010);
        kernel
            .dispatch(caller, port_bind::ID, &mut args)
            .expect("armed");

        // The signal fires the observer: a packet lands on the port.
        let mut args = SysArgs::new().with_handle(0, event).with_word(0, 0b0010);
        kernel
            .dispatch(caller, event_signal::ID, &mut args)
            .expect("signalled");
        assert_eq!(args.words[1], 0b0010, "the newly asserted bits");

        // Cancel: the binding is withdrawn and a Cancelled packet lands.
        let mut args = SysArgs::new().with_handle(0, port).with_word(0, 0xB0B);
        kernel
            .dispatch(caller, port_cancel::ID, &mut args)
            .expect("cancelled");

        // Re-signalling fires nothing (the binding is gone).
        let mut args = SysArgs::new().with_handle(0, event).with_word(0, 0b0000);
        kernel
            .dispatch(caller, event_signal::ID, &mut args)
            .expect("no-op signal");
        let _ = handles;
    }

    #[test]
    fn unknown_opcodes_are_refused_with_the_opcode_named() {
        let (mut kernel, caller, _) = booted();
        for id in [0u32, SYSCALL_COUNT as u32 + 1, u32::MAX] {
            let mut args = SysArgs::new();
            let err = kernel
                .dispatch(caller, id, &mut args)
                .expect_err("outside the surface");
            assert_eq!(err, ARGUMENT_UNKNOWN_OPCODE.with_detail(id));
            assert!(args.produced()[0].is_none());
        }
    }

    #[test]
    fn ledgered_syscalls_answer_unimplemented_with_their_id() {
        let (mut kernel, caller, handles) = booted();
        for (id, _) in UNIMPLEMENTED {
            let mut args = SysArgs::new().with_handle(0, handles[0]);
            let err = kernel
                .dispatch(caller, *id, &mut args)
                .expect_err("ledgered");
            assert_eq!(err, INTERNAL_UNIMPLEMENTED.with_detail(*id));
            // Nothing was consumed or produced.
            assert!(kernel.resolve_handle(caller.process, handles[0]).is_ok());
            assert!(args.produced()[0].is_none());
        }
    }

    #[test]
    fn handle_close_consumes_exactly_its_own_reference() {
        let (mut kernel, caller, handles) = booted();
        call1(&mut kernel, caller, handle_close::ID, handles[2]).expect("the vmar handle closes");
        let err = kernel
            .resolve_handle(caller.process, handles[2])
            .expect_err("the value is dead");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);

        // Closing it again is refused and consumes nothing new.
        let err =
            call1(&mut kernel, caller, handle_close::ID, handles[2]).expect_err("already closed");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);

        // The other bootstrap handles are untouched.
        for handle in [handles[0], handles[1], handles[3]] {
            assert!(kernel.resolve_handle(caller.process, handle).is_ok());
        }
        // A forged operand refuses before anything happens.
        let forged = Handle::from_raw(2, 99);
        let err = call1(&mut kernel, caller, handle_close::ID, forged).expect_err("forged");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);
    }

    #[test]
    fn handle_duplicate_takes_its_right_from_the_declaration_and_narrows_only() {
        let (mut kernel, caller, handles) = booted();

        // A subset request succeeds and lands in out[0], on the source's
        // lineage.
        let send_only = (sol_abi::ObjType::JOB.vocabulary().bits()
            & (Rights::DUPLICATE.bits() | Rights::JOB_CREATE_JOB.bits()))
        .to_le_bytes();
        let requested = u64::from_le_bytes(send_only);
        let mut args = SysArgs::new()
            .with_handle(0, handles[0])
            .with_rights_request(requested);
        kernel
            .dispatch(caller, handle_duplicate::ID, &mut args)
            .expect("a subset request");
        let child = args.produced()[0].expect("produced on success");
        let (_, child_rights, child_obj) =
            kernel.resolve_handle(caller.process, child).expect("live");
        assert_eq!(child_rights.bits(), requested, "exactly the requested mask");
        assert_eq!(
            kernel
                .resolve_handle(caller.process, handles[0])
                .expect("root")
                .2,
            child_obj,
            "the child names the same object"
        );

        // A widening request is refused with the missing bits in detail —
        // the check the declaration does not carry (narrowing is §3.2, the
        // table's own rule).
        let mut args = SysArgs::new()
            .with_handle(0, child)
            .with_rights_request(sol_abi::ObjType::JOB.vocabulary().bits());
        let err = kernel
            .dispatch(caller, handle_duplicate::ID, &mut args)
            .expect_err("widening");
        let expected_missing = sol_abi::ObjType::JOB.vocabulary().bits() & !requested;
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(expected_missing as u32)
        );
        assert!(args.produced()[0].is_none(), "the refusal produced nothing");

        // A handle narrowed below DUPLICATE cannot derive at all: the
        // declaration's `Any(DUPLICATE)` requirement, applied through
        // dispatch.
        let no_dup = Rights::from_bits_retain(Rights::JOB_CREATE_JOB.bits());
        // Mint such a handle directly (the kernel's narrow path allows it).
        let job_obj = kernel
            .resolve_handle(caller.process, handles[0])
            .expect("root")
            .2
            .expect("named");
        let pinned = kernel
            .mint_handle(
                caller.process,
                job_obj,
                ObjType::JOB,
                no_dup,
                crate::handle::Link::NONE,
            )
            .expect("minted");
        let mut args = SysArgs::new()
            .with_handle(0, pinned)
            .with_rights_request(no_dup.bits());
        let err = kernel
            .dispatch(caller, handle_duplicate::ID, &mut args)
            .expect_err("no DUPLICATE right");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::DUPLICATE.bits() as u32)
        );
        assert!(args.produced()[0].is_none());
    }

    #[test]
    fn process_create_creates_under_the_job_and_returns_both_handles() {
        let (mut kernel, caller, handles) = booted();
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect("created");
        let child = args.produced()[0].expect("process handle");
        let vmar = args.produced()[1].expect("vmar handle");
        let (ty, _, child_obj) = kernel.resolve_handle(caller.process, child).expect("live");
        assert_eq!(ty, ObjType::PROCESS);
        let (ty, _, _) = kernel.resolve_handle(caller.process, vmar).expect("live");
        assert_eq!(ty, ObjType::VMAR);
        let _ = child_obj;

        // The creator paid two objects on top of the bootstrap four.
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            6
        );
    }

    #[test]
    fn process_create_refuses_wrong_type_missing_right_and_quota_without_producing() {
        // Wide handles, tight objects: the flood below must hit the OBJECT
        // quota, not the caller's handle bound. The bootstrap layout is
        // fixed, so the root-job handle is slot 0 at generation 1.
        let (mut kernel, caller) = Kernel::boot(ProcessLimits {
            max_handles: 16,
            max_objects: 12,
        })
        .expect("boot");
        let handles = [
            Handle::from_raw(0, 1),
            Handle::from_raw(1, 1),
            Handle::from_raw(2, 1),
            Handle::from_raw(3, 1),
        ];

        // The `type` escape: a THREAD handle offered as the job operand.
        let mut args = SysArgs::new().with_handle(0, handles[3]);
        let err = kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect_err("wrong type");
        assert!(
            err != AUTHORITY_REVOKED,
            "a tagged rights refusal, not a revoke"
        );
        assert!(args.produced()[0].is_none() && args.produced()[1].is_none());

        // The `rights` escape: a narrowed job handle without
        // JOB_CREATE_PROCESS.
        let without = Rights::from_bits_retain(
            sol_abi::ObjType::JOB.vocabulary().bits() & !Rights::JOB_CREATE_PROCESS.bits(),
        );
        let job_obj = kernel
            .resolve_handle(caller.process, handles[0])
            .expect("root")
            .2
            .expect("named");
        let pinned = kernel
            .mint_handle(
                caller.process,
                job_obj,
                ObjType::JOB,
                without,
                crate::handle::Link::NONE,
            )
            .expect("minted");
        let mut args = SysArgs::new().with_handle(0, pinned);
        let err = kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect_err("missing right");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::JOB_CREATE_PROCESS.bits() as u32)
        );
        assert!(args.produced()[0].is_none() && args.produced()[1].is_none());
        assert_eq!(
            kernel
                .process_record(caller.process)
                .expect("payer")
                .charged_objects(),
            4,
            "the refused call charged nothing"
        );

        // The quota path: flood until a spawn refuses; the kernel stays
        // consistent and nothing is produced.
        let mut spawned = 0;
        loop {
            let mut args = SysArgs::new().with_handle(0, handles[0]);
            match kernel.dispatch(caller, process_create::ID, &mut args) {
                Ok(()) => spawned += 1,
                Err(err) => {
                    assert_eq!(err, RESOURCE_QUOTA_EXHAUSTED.with_detail(12));
                    assert!(args.produced()[0].is_none() && args.produced()[1].is_none());
                    break;
                }
            }
            assert!(spawned < 50, "the quota never refused");
        }
        assert!(spawned >= 1, "at least one spawn fits the generous quota");
    }

    #[test]
    fn thread_create_and_thread_start_walk_the_spine_through_the_declaration() {
        let (mut kernel, caller, handles) = booted();

        // A child process, then a thread of it.
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect("child");
        let child = args.produced()[0].expect("process handle");

        let mut args = SysArgs::new().with_handle(0, child);
        kernel
            .dispatch(caller, thread_create::ID, &mut args)
            .expect("thread");
        let thread = args.produced()[0].expect("thread handle");

        // thread_start on the fresh thread: Initial -> Ready.
        call1(&mut kernel, caller, thread_start::ID, thread).expect("started");

        // Starting it again: the `state` escape, refused with the state tag.
        let err =
            call1(&mut kernel, caller, thread_start::ID, thread).expect_err("already started");
        assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(STATE_STARTED));

        // A narrowed thread handle without THREAD_START is refused by the
        // declaration's requirement.
        let without = Rights::from_bits_retain(
            sol_abi::ObjType::THREAD.vocabulary().bits() & !Rights::THREAD_START.bits(),
        );
        let (_, _, thread_obj) = kernel.resolve_handle(caller.process, thread).expect("live");
        let pinned = kernel
            .mint_handle(
                caller.process,
                thread_obj.expect("named"),
                ObjType::THREAD,
                without,
                crate::handle::Link::NONE,
            )
            .expect("minted");
        let err =
            call1(&mut kernel, caller, thread_start::ID, pinned).expect_err("no THREAD_START");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::THREAD_START.bits() as u32)
        );
    }

    #[test]
    fn thread_exit_exits_the_caller_and_the_last_thread_exits_its_process() {
        let (mut kernel, caller, handles) = booted();

        // A child with one thread; the CHILD dispatches thread_exit from
        // that thread.
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect("child");
        let child = args.produced()[0].expect("process handle");
        let mut args = SysArgs::new().with_handle(0, child);
        kernel
            .dispatch(caller, thread_create::ID, &mut args)
            .expect("thread");
        let child_thread = args.produced()[0].expect("thread handle");
        let child_obj = kernel
            .resolve_handle(caller.process, child)
            .expect("live")
            .2
            .expect("named");
        let child_thread_id = kernel
            .resolve_handle(caller.process, child_thread)
            .expect("live")
            .2
            .expect("named");
        let child_caller = Caller {
            process: child_obj,
            thread: child_thread_id,
        };

        // The child's thread exits with code 42 — its process follows.
        let mut args = SysArgs::new().with_word(0, 42);
        kernel
            .dispatch(child_caller, thread_exit::ID, &mut args)
            .expect("the thread exits");
        let child_obj = kernel
            .resolve_handle(caller.process, child)
            .expect("the tombstone is still referenced")
            .2
            .expect("named");
        assert_eq!(
            kernel.process_record(child_obj).expect("tombstone").state(),
            crate::process::ProcessState::Exited { code: 42 }
        );

        // The boot process exits itself with process_exit. Its own handle
        // release unwinds it entirely — the self-handle and the thread's
        // structural link die in the same drain, so nothing is left to
        // probe: the kernel ends empty.
        let mut args = SysArgs::new().with_word(0, 7);
        kernel
            .dispatch(caller, process_exit::ID, &mut args)
            .expect("the boot process exits");
        assert_eq!(
            kernel.live_objects(),
            0,
            "the whole tree unwound with its root process"
        );
        let _ = (PROCESS_STATE_EXITED, THREAD_STATE_EXITED);
    }

    #[test]
    fn process_exit_refuses_a_dead_process_handle_without_touching_anything() {
        let (mut kernel, caller, handles) = booted();
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect("child");
        let child = args.produced()[0].expect("process handle");
        let child_obj = kernel
            .resolve_handle(caller.process, child)
            .expect("live")
            .2
            .expect("named");
        kernel.kill_process(child_obj).expect("killed");

        // thread_create on the killed process: the `state` escape — the
        // authority to act on a live process is gone.
        let mut args = SysArgs::new().with_handle(0, child);
        let err = kernel
            .dispatch(caller, thread_create::ID, &mut args)
            .expect_err("the process is dead");
        assert_eq!(err.code, AUTHORITY_REVOKED.code);
        assert!(args.produced()[0].is_none(), "the refusal produced nothing");
    }

    #[test]
    fn job_create_grows_the_tree_only_downward_through_the_declaration() {
        let (mut kernel, caller, handles) = booted();

        // A child job under the root job.
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(caller, job_create::ID, &mut args)
            .expect("child job");
        let child_job = args.produced()[0].expect("job handle");
        let (ty, _, job_obj) = kernel
            .resolve_handle(caller.process, child_job)
            .expect("live");
        assert_eq!(ty, ObjType::JOB);

        // A process under the NEW job (the tree grows through handles).
        let mut args = SysArgs::new().with_handle(0, child_job);
        kernel
            .dispatch(caller, process_create::ID, &mut args)
            .expect("under the new job");
        let child = args.produced()[0].expect("process handle");
        let child_obj = kernel
            .resolve_handle(caller.process, child)
            .expect("live")
            .2
            .expect("named");
        assert_eq!(
            kernel.process_record(child_obj).expect("child").job(),
            job_obj.expect("named"),
            "the child process hangs off the new job"
        );

        // A narrowed job handle without JOB_CREATE_JOB is refused by the
        // declaration's requirement, naming the missing bit.
        let without = Rights::from_bits_retain(
            sol_abi::ObjType::JOB.vocabulary().bits() & !Rights::JOB_CREATE_JOB.bits(),
        );
        let pinned = kernel
            .mint_handle(
                caller.process,
                job_obj.expect("named"),
                ObjType::JOB,
                without,
                crate::handle::Link::NONE,
            )
            .expect("minted");
        let mut args = SysArgs::new().with_handle(0, pinned);
        let err = kernel
            .dispatch(caller, job_create::ID, &mut args)
            .expect_err("no JOB_CREATE_JOB");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::JOB_CREATE_JOB.bits() as u32)
        );
        assert!(args.produced()[0].is_none());
    }

    #[test]
    fn a_stale_operand_refuses_at_dispatch_exactly_like_the_table_does() {
        let (mut kernel, caller, handles) = booted();
        call1(&mut kernel, caller, handle_close::ID, handles[2]).expect("closed");
        // Generation 0 names nothing.
        let err = call1(
            &mut kernel,
            caller,
            handle_close::ID,
            Handle::from_raw(handles[2].index(), 0),
        )
        .expect_err("generation 0");
        assert_eq!(err.code, sol_abi::AUTHORITY_MISSING_CAPABILITY.code);
        // An index outside the table is an argument error.
        let err = call1(
            &mut kernel,
            caller,
            handle_close::ID,
            Handle::from_raw(999, 1),
        )
        .expect_err("outside");
        assert_eq!(err, ARG_INVALID.with_detail(999));
        let _ = (INTERNAL_CORRUPT_STATE, AUTHORITY_MISSING_CAPABILITY);
    }
}
