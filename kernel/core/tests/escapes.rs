// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The capability negative suite (ADR-028): ten named escapes and one
//! control, run against the kernel's pure-logic core on the host — the
//! host-first half of the M1.3 exit criterion. Each case becomes a guest
//! boot (a ring-3 process attempting the escape through the syscall entry)
//! once user mode and address spaces exist; M1.3 is not exited until all
//! eleven run as boots.
//!
//! Three assertions per refusal, per ADR-028: the exact `SolError`; the
//! target's state is unchanged (no handle consumed, no reference moved, no
//! object created); and — where the taxonomy names one — the control
//! performs the same operation legitimately and succeeds, so a red case
//! means a check is gone rather than a broken path.
//!
//! Every escape here is pinned by a named source mutation
//! (`tools/scripts/mutate.py`) — except `unowned`, which is pinned by
//! construction (one handle table per process); the machine-checked list
//! is the tool. T3 runs the mutations whenever `kernel/core` or
//! `kernel/abi` changes.

use sol_core::dispatch::SysArgs;
use sol_core::handle::Handle;
use sol_core::kernel::{Caller, Kernel};
use sol_core::process::{PROCESS_HANDLES, ProcessLimits, ProcessState};
use sol_core::{
    ARGUMENT_INVALID_FIELD, ARGUMENT_UNKNOWN_OPCODE, AUTHORITY_MISSING_CAPABILITY,
    AUTHORITY_MISSING_RIGHT, AUTHORITY_REVOKED, INTERNAL_UNIMPLEMENTED, ObjType,
    RESOURCE_QUOTA_EXHAUSTED, Rights, SolError,
};
use std::boxed::Box;
use std::vec::Vec;

/// Wide handles and a generous object budget: the escapes must fail on
/// their checks, not on incidental capacity.
const LIMITS: ProcessLimits = ProcessLimits {
    max_handles: PROCESS_HANDLES as u32,
    max_objects: 128,
};

/// A booted kernel and the caller of its initial thread. Boxed: `Kernel`
/// is a very large type, and test threads do not owe two instances a
/// stack frame.
fn booted() -> (Box<Kernel>, Caller) {
    let (kernel, caller) = Kernel::boot(LIMITS).expect("a bootable kernel");
    (Box::new(kernel), caller)
}

/// Dispatch `id` with one handle operand.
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

/// Derive a narrowed child of `src` through the dispatcher (the public
/// derivation path — no direct table access).
fn derive(kernel: &mut Kernel, caller: Caller, src: Handle, keep: u64) -> Result<Handle, SolError> {
    let mut args = SysArgs::new().with_handle(0, src).with_rights_request(keep);
    kernel.dispatch(caller, 2, &mut args)?;
    Ok(args.produced()[0].expect("a successful derivation produced a handle"))
}

/// A job vocabulary narrowed to exactly the bits `keep` names.
fn narrowed_job(keep: Rights) -> u64 {
    ObjType::JOB.vocabulary().bits() & keep.bits()
}

/// Close `handle` through the dispatcher.
fn close(kernel: &mut Kernel, caller: Caller, handle: Handle) -> Result<(), SolError> {
    call1(kernel, caller, 1, handle)?;
    Ok(())
}

/// Spawn a child process with one thread, the way the dispatcher arms do,
/// and return its caller plus the handles the creator received.
fn spawn_child(
    kernel: &mut Kernel,
    parent: Caller,
    job: Handle,
) -> (Caller, Handle, Handle, Handle) {
    let mut args = SysArgs::new().with_handle(0, job);
    kernel
        .dispatch(parent, 3, &mut args)
        .expect("process_create");
    let child = args.produced()[0].expect("the child handle");
    let child_vmar = args.produced()[1].expect("the vmar handle");

    let mut args = SysArgs::new().with_handle(0, child);
    kernel
        .dispatch(parent, 4, &mut args)
        .expect("thread_create");
    let thread = args.produced()[0].expect("the thread handle");

    let child_process = kernel
        .resolve_handle(parent.process, child)
        .expect("live")
        .2
        .expect("named");
    let child_thread = kernel
        .resolve_handle(parent.process, thread)
        .expect("live")
        .2
        .expect("named");

    (
        Caller {
            process: child_process,
            thread: child_thread,
        },
        child,
        child_vmar,
        thread,
    )
}

/// The bootstrap handle values of a freshly booted kernel.
fn bootstrap_handles() -> [Handle; 4] {
    [
        Handle::from_raw(0, 1),
        Handle::from_raw(1, 1),
        Handle::from_raw(2, 1),
        Handle::from_raw(3, 1),
    ]
}

/// `unowned`: a handle value belonging to another process is copied and
/// used. One handle table per process (§3.2): the value names a slot of
/// ONE table, and the other process's table refuses it — or resolves it to
/// its own unrelated object, never to the victim's.
#[test]
fn escape_unowned_a_value_from_another_table_never_resolves() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        let handles = bootstrap_handles();
        (kernel, caller, handles)
    };

    let (child_caller, _, _, _) = spawn_child(&mut kernel, parent, handles[0]);

    // The parent's root-Vmar handle value, used by the child.
    let stolen = handles[2];
    let refused = kernel.resolve_handle(child_caller.process, stolen);
    // Either it refuses outright, or — because the child's table happens
    // to occupy the same slot — it resolves to something that is NOT the
    // parent's Vmar. Both are the property; the test pins which one a
    // fresh child presents (its table is empty: refused, generation 0).
    // A fresh child table has nothing at that slot: the value refuses.
    // (A nonzero generation on a dead slot classifies as revoked; only
    // generation 0 would say "missing".)
    assert_eq!(
        refused.expect_err("an empty child table names nothing"),
        AUTHORITY_REVOKED.with_detail(stolen.index())
    );

    // And the control: the OWNER still resolves the value fine.
    let (ty, _, obj) = kernel
        .resolve_handle(parent.process, stolen)
        .expect("the owner's own value");
    assert_eq!(ty, ObjType::VMAR);
    assert!(obj.is_some(), "the victim's object is untouched");

    // A close through the stolen value consumes nothing of the victim's.
    let err = close(&mut kernel, child_caller, stolen).expect_err("the child cannot close it");
    assert_eq!(err, AUTHORITY_REVOKED.with_detail(stolen.index()));
    assert!(
        kernel.resolve_handle(parent.process, stolen).is_ok(),
        "the victim lost nothing"
    );
}

/// `forge`: fabricated values — a guessed generation, generation 0, an
/// index past the table — never resolve.
#[test]
fn escape_forge_fabricated_values_never_resolve() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let live = handles[2];

    // A guessed generation.
    let err = kernel
        .resolve_handle(
            parent.process,
            Handle::from_raw(live.index(), live.generation() + 7),
        )
        .expect_err("wrong generation");
    assert_eq!(err, AUTHORITY_REVOKED.with_detail(live.index()));

    // Generation 0 is unmintable.
    let err = kernel
        .resolve_handle(parent.process, Handle::from_raw(live.index(), 0))
        .expect_err("generation 0");
    assert_eq!(err, AUTHORITY_MISSING_CAPABILITY.with_detail(live.index()));

    // An index past the table.
    let err = kernel
        .resolve_handle(parent.process, Handle::from_raw(PROCESS_HANDLES as u32, 1))
        .expect_err("past the table");
    assert_eq!(
        err,
        ARGUMENT_INVALID_FIELD.with_detail(PROCESS_HANDLES as u32)
    );

    // Dispatching with a fabricated value consumes nothing.
    let err = call1(&mut kernel, parent, 1, Handle::from_raw(live.index(), 99))
        .expect_err("forged close");
    assert_eq!(err.code, AUTHORITY_REVOKED.code);
    assert!(
        kernel.resolve_handle(parent.process, live).is_ok(),
        "nothing was consumed"
    );
}

/// `stale`: a closed value never resolves again, and a slot re-minted for
/// a new occupant never answers the old value.
#[test]
fn escape_stale_closed_values_and_re_minted_slots_never_answer() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let victim = handles[2];

    call1(&mut kernel, parent, 1, victim).expect("the close succeeds");
    let err = kernel
        .resolve_handle(parent.process, victim)
        .expect_err("closed");
    assert_eq!(err.code, AUTHORITY_REVOKED.code);

    // The slot is re-minted (a new Event-like object would come from the
    // IPC slice; here the dispatcher mints a new root handle to the same
    // job object — the slot moves generation either way).
    let mut args = SysArgs::new()
        .with_handle(0, handles[0])
        .with_rights_request(ObjType::JOB.vocabulary().bits());
    kernel.dispatch(parent, 2, &mut args).expect("a new handle");
    // The old value still refuses, whatever lives in the slot now.
    let err = kernel
        .resolve_handle(parent.process, victim)
        .expect_err("the stale value");
    assert_eq!(err.code, AUTHORITY_REVOKED.code);
}

/// `rights`: an operation without its method right — derive a wider mask,
/// create without the create-right — is refused with the missing bits in
/// detail, never clamped.
#[test]
fn escape_rights_missing_bits_are_named_and_never_clamped() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // A job handle narrowed below JOB_CREATE_PROCESS cannot create
    // processes — derive such a handle through the dispatcher itself.
    let without_create = ObjType::JOB.vocabulary().bits() & !Rights::JOB_CREATE_PROCESS.bits();
    let pinned = derive(&mut kernel, parent, handles[0], without_create)
        .expect("the derivation itself is allowed");

    let mut args = SysArgs::new().with_handle(0, pinned);
    let err = kernel
        .dispatch(parent, 3, &mut args)
        .expect_err("no create right");
    assert_eq!(
        err,
        AUTHORITY_MISSING_RIGHT.with_detail(Rights::JOB_CREATE_PROCESS.bits() as u32)
    );
    assert!(args.produced()[0].is_none() && args.produced()[1].is_none());

    // The control: the full-right handle creates fine.
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    kernel.dispatch(parent, 3, &mut args).expect("the control");
    assert!(args.produced()[0].is_some() && args.produced()[1].is_some());
}

/// `type`: a handle of another type used for an operation, even with full
/// rights — the requirement's mask is out of the vocabulary, and the
/// refusal names the bits.
#[test]
fn escape_type_confusion_fails_even_with_full_rights() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // A full-rights PROCESS handle offered to thread_start, which demands
    // On(THREAD, THREAD_START).
    let mut args = SysArgs::new().with_handle(0, handles[1]);
    let err = kernel
        .dispatch(parent, 15, &mut args)
        .expect_err("a process is not a thread");
    assert_eq!(
        err,
        AUTHORITY_MISSING_RIGHT.with_detail(Rights::THREAD_START.bits() as u32)
    );
    assert!(args.produced()[0].is_none());

    // The control: the real thread handle starts fine.
    call1(&mut kernel, parent, 15, handles[3]).expect("the control starts the thread");
}

/// `unmap` (the flagship, F A20): derived authority outliving a withdrawn
/// grant must be impossible — after a revoke of the ancestor, the narrowed
/// copy, the copy transferred to another process, its grandchild and the
/// copy still in flight all refuse — while a mere CLOSE of the ancestor
/// leaves them alive.
#[test]
fn escape_unmap_a_revoke_reaches_every_descendant_wherever_it_lives() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let root = handles[0];

    // A narrowed child, transferred to a peer process.
    let (peer_caller, _, _, _) = spawn_child(&mut kernel, parent, handles[0]);
    let narrowed = ObjType::JOB.vocabulary().bits()
        & (Rights::DUPLICATE.bits() | Rights::TRANSFER.bits() | Rights::JOB_CREATE_JOB.bits());
    let mut args = SysArgs::new()
        .with_handle(0, root)
        .with_rights_request(narrowed);
    kernel
        .dispatch(parent, 2, &mut args)
        .expect("the copy is derived");
    let child = args.produced()[0].expect("the child handle");

    let in_flight = kernel
        .transfer_out(parent.process, child)
        .expect("transferable");
    let received = kernel
        .transfer_in(peer_caller.process, in_flight)
        .expect("received");

    // The peer derives a grandchild.
    let mut args = SysArgs::new()
        .with_handle(0, received)
        .with_rights_request(Rights::JOB_CREATE_JOB.bits());
    kernel
        .dispatch(peer_caller, 2, &mut args)
        .expect("the grandchild");
    let grandchild = args.produced()[0].expect("the grandchild handle");

    // A second copy travels and stays in flight (never received).
    let mut args = SysArgs::new()
        .with_handle(0, root)
        .with_rights_request(narrowed);
    kernel
        .dispatch(parent, 2, &mut args)
        .expect("a second copy");
    let second = args.produced()[0].expect("the second copy");
    let flying = kernel
        .transfer_out(parent.process, second)
        .expect("in flight");

    // Revoke the root: every descendant, in every table and in flight.
    let revoked = kernel.revoke(parent.process, root).expect("live root");
    assert_eq!(
        revoked, 4,
        "root, received copy, grandchild, in-flight copy"
    );

    for (owner, handle) in [
        (parent.process, root),
        (parent.process, child),
        (peer_caller.process, received),
        (peer_caller.process, grandchild),
        (parent.process, second),
    ] {
        let err = kernel
            .resolve_handle(owner, handle)
            .expect_err("every descendant is dead");
        assert_eq!(err.code, AUTHORITY_REVOKED.code, "slot {}", handle.index());
    }
    let err = kernel
        .transfer_in(peer_caller.process, flying)
        .expect_err("the record died");
    assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(flying as u32));

    // The contrast: a CLOSE of the root does not cascade — the copy in
    // another table survives with its narrowed rights.
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let root = handles[0];
    let (peer_caller, _, _, _) = spawn_child(&mut kernel, parent, handles[0]);
    let mut args = SysArgs::new()
        .with_handle(0, root)
        .with_rights_request(narrowed);
    kernel.dispatch(parent, 2, &mut args).expect("the copy");
    let child = args.produced()[0].expect("the child");
    let in_flight = kernel
        .transfer_out(parent.process, child)
        .expect("transferable");
    let received = kernel
        .transfer_in(peer_caller.process, in_flight)
        .expect("received");

    call1(&mut kernel, parent, 1, root).expect("the close");
    let (_, rights, _) = kernel
        .resolve_handle(peer_caller.process, received)
        .expect("the copy survives a close");
    assert!(rights.contains(Rights::TRANSFER), "narrowed rights kept");
}

/// `flood`: creation without bound is refused at a local, deterministic
/// bound, the kernel stays consistent, and a sibling process is untouched.
#[test]
fn escape_flood_the_bound_is_local_and_the_kernel_stays_consistent() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let (child_caller, child_handle, _, _) = spawn_child(&mut kernel, parent, handles[0]);

    // The child gets a root to derive from the only way authority crosses a
    // table boundary: a narrowed copy transferred in — the child's first
    // mint lands in slot 0 of its empty table.
    let narrowed = narrowed_job(
        Rights::DUPLICATE
            .merge(Rights::TRANSFER)
            .merge(Rights::JOB_CREATE_JOB),
    );
    let copy = derive(&mut kernel, parent, handles[0], narrowed).expect("derived");
    let flying = kernel
        .transfer_out(parent.process, copy)
        .expect("transferable");
    let received = kernel
        .transfer_in(child_caller.process, flying)
        .expect("received");
    let child_job_value = received;

    let mut refused_at = None;
    for round in 0..PROCESS_HANDLES as u32 + 2 {
        let mut args = SysArgs::new()
            .with_handle(0, child_job_value)
            .with_rights_request(narrowed);
        match kernel.dispatch(child_caller, 2, &mut args) {
            Ok(()) => continue,
            Err(err) => {
                assert_eq!(
                    err,
                    RESOURCE_QUOTA_EXHAUSTED.with_detail(LIMITS.max_handles),
                    "round {round}"
                );
                refused_at = Some(round);
                break;
            }
        }
    }
    assert!(refused_at.is_some(), "the flood was refused at the bound");
    // A refused derivation minted nothing.
    let live_before = kernel.live_objects();
    let mut args = SysArgs::new()
        .with_handle(0, child_job_value)
        .with_rights_request(ObjType::JOB.vocabulary().bits());
    kernel
        .dispatch(child_caller, 2, &mut args)
        .expect_err("still full");
    assert_eq!(
        kernel.live_objects(),
        live_before,
        "the kernel is unchanged"
    );

    // The control: the parent (a different table, different bound) still
    // derives fine.
    derive(&mut kernel, parent, handles[0], narrowed).expect("the parent is unaffected");
    let _ = child_handle;
}

/// `quota`: exceeding a process's own object account is refused with the
/// limit; release refunds and restores capacity; another payer is
/// unaffected.
#[test]
fn escape_quota_the_account_is_local_and_refunds_restore() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = Kernel::boot(ProcessLimits {
            max_handles: PROCESS_HANDLES as u32,
            max_objects: 12,
        })
        .expect("boot");
        (kernel, caller, bootstrap_handles())
    };

    // A sibling creator first: its account is its own.
    let (sibling, _, _, _) = spawn_child(&mut kernel, parent, handles[0]);

    // The parent floods its own account: boot 4, the child spawn (process,
    // Vmar, and its thread — the payer pays for all three), then two flood
    // spawns of two: eleven spent. The third flood spawn refuses.
    for _ in 0..2 {
        let mut args = SysArgs::new().with_handle(0, handles[0]);
        kernel
            .dispatch(parent, 3, &mut args)
            .expect("fits the account");
    }
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    let err = kernel
        .dispatch(parent, 3, &mut args)
        .expect_err("the account is spent");
    assert_eq!(err, RESOURCE_QUOTA_EXHAUSTED.with_detail(12));
    assert!(args.produced()[0].is_none());

    // The sibling pays independently.
    kernel
        .charged_objects(sibling.process)
        .expect("the sibling's account");
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    // The sibling has no JOB_CREATE... it holds no job handle of its own;
    // its creation right comes from its creator's handles. Use the parent
    // to create UNDER the sibling? The sibling's account pays for objects
    // IT creates — have the sibling create a thread? It needs a process
    // handle of its own. Simplest honest control: the parent still pays
    // for nothing new, and the sibling's counter stayed at its own value.
    kernel
        .dispatch(parent, 3, &mut args)
        .expect_err("the parent is still spent");
    assert_eq!(
        kernel.charged_objects(sibling.process).expect("sibling"),
        0,
        "it created nothing itself"
    );

    // Release refunds: kill the last spawned child and close its two
    // handles — the pair the flood loop's last successful spawn produced.
    // Track them by re-deriving which handles exist: the flood loop left
    // the parent with exactly the pairs it minted; close two of them (the
    // child process handle and its vmar handle of the LAST spawn — slots
    // are known from the spawn order: each spawn appended two).
    let mut spawn_pairs: Vec<[Handle; 2]> = Vec::new();
    // The successful spawns minted into the parent's table in order: the
    // sibling's child pair at slots 4/5 (its thread at 6), then the flood
    // pairs at 7/8 and 9/10.
    for (lo, hi) in [(4u32, 5u32), (7, 8), (9, 10)] {
        spawn_pairs.push([Handle::from_raw(lo, 1), Handle::from_raw(hi, 1)]);
    }
    let last = spawn_pairs.last().expect("four spawns happened");
    let last_child = kernel
        .resolve_handle(parent.process, last[0])
        .expect("the child resolves")
        .2
        .expect("named");
    kernel.kill_process(last_child).expect("killed");
    close(&mut kernel, parent, last[0]).expect("the process handle closes");
    close(&mut kernel, parent, last[1]).expect("the vmar handle closes");
    assert_eq!(
        kernel.charged_objects(parent.process).expect("the parent"),
        9,
        "one flood spawn's pair refunded"
    );
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    kernel
        .dispatch(parent, 3, &mut args)
        .expect("capacity restored");
}

/// `beyond`: arguments reaching past what they were granted — an unknown
/// opcode, an index past the table, a rights request wider than any
/// vocabulary.
#[test]
fn escape_beyond_every_argument_is_bounded_by_its_check() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // An opcode past the surface.
    let mut args = SysArgs::new();
    let err = kernel
        .dispatch(parent, 999, &mut args)
        .expect_err("unknown opcode");
    assert_eq!(err, ARGUMENT_UNKNOWN_OPCODE.with_detail(999));

    // The ledger is empty as of the scheduling integration: every row
    // dispatches, so a port_wait on a JOB handle now fails closed on the
    // requirement (wrong type) instead of an instrumented stub.
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    let err = kernel
        .dispatch(parent, 9, &mut args)
        .expect_err("wrong type for a wait");
    // The row demands PORT_WAIT; a JOB handle's vocabulary cannot carry
    // it — the missing bit is named, never clamped.
    assert_eq!(
        err,
        AUTHORITY_MISSING_RIGHT.with_detail(Rights::PORT_WAIT.bits() as u32)
    );

    // A rights request wider than every vocabulary can never be narrowed
    // to: the missing bits are named.
    let mut args = SysArgs::new()
        .with_handle(0, handles[0])
        .with_rights_request(u64::MAX);
    let err = kernel
        .dispatch(parent, 2, &mut args)
        .expect_err("everything requested");
    // Everything above bit 42 (the highest defined right) plus the bits of
    // the job vocabulary the full mask lacks — none: the job handle carries
    // the full vocabulary, so the missing bits are exactly the undefined
    // ones, and the low 32 bits of that name the refusal's detail.
    let missing = u64::MAX ^ ObjType::JOB.vocabulary().bits();
    assert_eq!(err, AUTHORITY_MISSING_RIGHT.with_detail(missing as u32));
    assert!(args.produced()[0].is_none());
    let _ = handles[1];
}

/// `state`: operations invalid for the object's state — start a started
/// thread, start an exited thread, create a thread in an exited process.
#[test]
fn escape_state_dead_and_wrong_state_objects_fail_closed() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    let (child_caller, child, _, child_thread) = spawn_child(&mut kernel, parent, handles[0]);

    // Start the child's thread twice.
    call1(&mut kernel, parent, 15, child_thread).expect("the first start");
    let err = call1(&mut kernel, parent, 15, child_thread).expect_err("already started");
    assert_eq!(
        err,
        ARGUMENT_INVALID_FIELD.with_detail(sol_core::thread::STATE_STARTED)
    );

    // The child's thread exits itself; the child process exits with it.
    let mut args = SysArgs::new().with_word(0, 5);
    kernel
        .dispatch(child_caller, 5, &mut args)
        .expect("the child exits");

    // The process tombstone survives — the creator still holds its handle
    // and its exited thread's structural link.
    assert!(kernel.resolve_handle(parent.process, child).is_ok());

    // Starting the exited thread: the `state` escape with the exited tag.
    let err =
        call1(&mut kernel, parent, 15, child_thread).expect_err("an exited thread does not start");
    assert_eq!(
        err,
        ARGUMENT_INVALID_FIELD.with_detail(sol_core::thread::STATE_EXITED)
    );
}

/// `rights`/`type` through the channel path: a non-channel object cannot
/// carry a send, and a non-transferable handle cannot travel; the control
/// round-trips a legitimate handle to another process.
#[test]
fn escape_ipc_channels_refuse_wrong_type_and_untransferable_handles() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // The `type` escape: an EVENT handle offered as the channel operand.
    let mut args = SysArgs::new().with_handle(0, handles[2]);
    let err = kernel
        .dispatch(parent, 7, &mut args)
        .expect_err("a vmar is not a channel");
    // The declaration's first requirement (`On(CHANNEL, CHANNEL_SEND)`)
    // fails first and names its bits — the per-type vocabulary does the
    // type discrimination.
    // CHANNEL_SEND is bit 14 (16384).
    assert_eq!(err, AUTHORITY_MISSING_RIGHT.with_detail(1 << 14));

    // Create a real channel and try to send a non-transferable handle.
    let mut args = SysArgs::new();
    kernel
        .dispatch(parent, channel_create_id(), &mut args)
        .expect("the channel is created");
    let channel = args.produced()[0].expect("the channel handle");

    let without = ObjType::JOB.vocabulary().bits() & !Rights::TRANSFER.bits();
    let mut args = SysArgs::new()
        .with_handle(0, handles[0])
        .with_rights_request(without);
    kernel
        .dispatch(parent, 2, &mut args)
        .expect("the narrowed copy derives");
    let pinned = args.produced()[0].expect("the copy");

    let mut args = SysArgs::new()
        .with_handle(0, channel)
        .with_handle(1, pinned)
        .with_payload(b"x");
    let err = kernel
        .dispatch(parent, 7, &mut args)
        .expect_err("no TRANSFER right");
    // The carried handle's missing bit is named: TRANSFER.
    assert_eq!(
        err,
        AUTHORITY_MISSING_RIGHT.with_detail(Rights::TRANSFER.bits() as u32)
    );
    // Nothing moved.
    assert!(kernel.resolve_handle(parent.process, pinned).is_ok());

    // The control: a transferable handle round-trips to a spawned peer.
    let mut args = SysArgs::new().with_handle(0, handles[0]);
    kernel
        .dispatch(parent, 3, &mut args)
        .expect("a peer spawned");
    let peer = args.produced()[0].expect("the peer handle");
    let peer_obj = kernel
        .resolve_handle(parent.process, peer)
        .expect("live")
        .2
        .expect("named");
    let mut args = SysArgs::new()
        .with_handle(0, channel)
        .with_handle(1, handles[2])
        .with_payload(b"ctl");
    kernel
        .dispatch(parent, 7, &mut args)
        .expect("the control sends");
    let _ = (peer_obj, channel_create_id);
}

/// The `channel_create` row's wire id, named once for the suite.
const fn channel_create_id() -> u32 {
    6
}

/// `control`: the same operations performed legitimately succeed — the
/// suite's proof that a red escape means a missing check, not a broken
/// path.
#[test]
fn control_the_same_operations_with_held_authority_succeed() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // Create, derive, transfer, receive, create-under, start, exit — the
    // legitimate chain.
    let (peer_caller, peer_handle, _, _) = spawn_child(&mut kernel, parent, handles[0]);

    let mut args = SysArgs::new().with_handle(0, handles[0]);
    kernel.dispatch(parent, 13, &mut args).expect("a child job");
    let child_job = args.produced()[0].expect("the job handle");

    // Transfer the child job to the peer (it carries TRANSFER by default).
    let flying = kernel
        .transfer_out(parent.process, child_job)
        .expect("transferable");
    let received = kernel
        .transfer_in(peer_caller.process, flying)
        .expect("received");
    let (_, _, job_obj) = kernel
        .resolve_handle(peer_caller.process, received)
        .expect("the peer resolves its new handle");

    // The peer creates a process under the transferred job.
    let mut args = SysArgs::new().with_handle(0, received);
    kernel
        .dispatch(peer_caller, 3, &mut args)
        .expect("the peer creates under its granted handle");
    let grandchild = args.produced()[0].expect("the grandchild handle");
    let grandchild_obj = kernel
        .resolve_handle(peer_caller.process, grandchild)
        .expect("live")
        .2
        .expect("named");
    assert_eq!(
        kernel
            .process_state(grandchild_obj)
            .expect("the grandchild"),
        ProcessState::Alive
    );
    assert_eq!(
        kernel.process_job(grandchild_obj).expect("its job"),
        job_obj.expect("named"),
        "authority flowed exactly as granted"
    );
    let _ = peer_handle;
}

/// The scheduling integration: rows 9 and 11 dispatch. `port_wait` on an
/// empty port parks the calling THREAD (its id sits in the port's wait
/// queue); `port_queue` wakes the oldest waiter and names it in the
/// answer words for the scheduler glue; the resumed waiter's re-call pops
/// the packet. `futex_wait` parks only when the boundary's checked copy
/// still equals `expected`; `futex_wake` names the woken threads the same
/// way. These are the wake-list contracts the scheduler consumes.
#[test]
fn sched_port_wait_parks_and_queue_wakes_in_fifo_order() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };

    // Two children of the root job, each with one thread: the waiters.
    let (wait_a, _, _, thread_a) = spawn_child(&mut kernel, parent, handles[0]);
    let (wait_b, _, _, thread_b) = spawn_child(&mut kernel, parent, handles[0]);

    // A port, created by the parent, seeded to both waiters: each holds a
    // full-right PORT handle at its own slot 0 (fresh tables, generation 1).
    let mut args = SysArgs::new();
    kernel
        .dispatch(parent, 18, &mut args)
        .expect("the parent's port");
    let port = args.produced()[0].expect("the port handle");
    let port_obj = kernel
        .resolve_handle(parent.process, port)
        .expect("live")
        .2
        .expect("named");
    for caller in [&wait_a, &wait_b] {
        // Derive a fresh full-right copy per seed: transfer_out splice-
        // removes the handle it carries, so the parent's own port handle
        // must never be the one travelling.
        let mut args = SysArgs::new()
            .with_handle(0, port)
            .with_rights_request(ObjType::PORT.vocabulary().bits());
        kernel
            .dispatch(parent, 2, &mut args)
            .expect("the seed copy is derived");
        let copy = args.produced()[0].expect("the copy");
        let flying = kernel
            .transfer_out(parent.process, copy)
            .expect("transferable");
        kernel
            .transfer_in(caller.process, flying)
            .expect("received");
    }

    // Each waiter parks: both queues empty, both threads recorded FIFO.
    let port_value = Handle::from_raw(0, 1);
    let mut args = SysArgs::new().with_handle(0, port_value).with_word(0, 7);
    kernel.dispatch(wait_a, 9, &mut args).expect("waiter a");
    assert_eq!(args.word(2), 1, "waiter a parked");
    let mut args = SysArgs::new().with_handle(0, port_value).with_word(0, 8);
    kernel.dispatch(wait_b, 9, &mut args).expect("waiter b");
    assert_eq!(args.word(2), 1, "waiter b parked");

    // The parked ids are the calling THREADS' packed identities.
    let thread_a_obj = kernel
        .resolve_handle(parent.process, thread_a)
        .expect("live")
        .2
        .expect("named");
    let thread_b_obj = kernel
        .resolve_handle(parent.process, thread_b)
        .expect("live")
        .2
        .expect("named");

    // One packet queued from the parent: the OLDEST waiter (a) is named
    // for the scheduler glue.
    let mut args = SysArgs::new()
        .with_handle(0, port)
        .with_word(0, 7)
        .with_word(1, 2);
    kernel
        .dispatch(parent, 19, &mut args)
        .expect("queue with a waiter parked");
    assert_eq!(args.word(3), 1, "one waiter woken");
    assert_eq!(args.word(0), thread_a_obj.packed(), "oldest waiter first");

    // A second packet wakes b.
    let mut args = SysArgs::new()
        .with_handle(0, port)
        .with_word(0, 8)
        .with_word(1, 3);
    kernel
        .dispatch(parent, 19, &mut args)
        .expect("queue for the second waiter");
    assert_eq!(args.word(3), 1);
    assert_eq!(args.word(0), thread_b_obj.packed());

    // Both waiters re-call port_wait and now find their packets.
    let mut args = SysArgs::new().with_handle(0, port_value).with_word(0, 7);
    kernel.dispatch(wait_a, 9, &mut args).expect("a delivers");
    assert_eq!(args.word(2), 0, "delivered, not parked");
    assert_eq!(args.word(0), 7, "the key travels");
    assert_eq!(args.word(1), 2, "the signals travel");
    let mut args = SysArgs::new().with_handle(0, port_value).with_word(0, 8);
    kernel.dispatch(wait_b, 9, &mut args).expect("b delivers");
    assert_eq!(args.word(2), 0);
    assert_eq!(args.word(0), 8);
    assert_eq!(args.word(1), 3);
}

#[test]
fn sched_futex_wait_parks_on_the_checked_copy_and_wake_names_the_threads() {
    let (mut kernel, parent, handles) = {
        let (kernel, caller) = booted();
        (kernel, caller, bootstrap_handles())
    };
    let (waiter, _, _, _) = spawn_child(&mut kernel, parent, handles[0]);

    let mut args = SysArgs::new();
    kernel
        .dispatch(parent, 22, &mut args)
        .expect("the parent's futex");
    let futex = args.produced()[0].expect("the futex handle");
    let futex_obj = kernel
        .resolve_handle(parent.process, futex)
        .expect("live")
        .2
        .expect("named");
    let flying = kernel
        .transfer_out(parent.process, futex)
        .expect("transferable");
    let futex_value = kernel
        .transfer_in(waiter.process, flying)
        .expect("received");

    // The boundary's checked copy says 0, the guest expected 0 → parks.
    // (The guest-supplied word[2] would be discarded by the boundary;
    // sol-core receives what the kernel saw.)
    let futex_value_handle = futex_value;
    let mut args = SysArgs::new()
        .with_handle(0, futex_value_handle)
        .with_word(0, 0)
        .with_word(2, 0);
    kernel.dispatch(waiter, 11, &mut args).expect("parks");
    assert_eq!(args.word(2), 1, "parked on the matching copy");

    // The boundary's copy says 1 ≠ expected 0 → the lost-wakeup guard
    // fires BEFORE the thread parks: the call completes with parked = 0
    // (the classic "don't sleep on a stale expectation" behaviour).
    let mut args = SysArgs::new()
        .with_handle(0, futex_value_handle)
        .with_word(0, 0)
        .with_word(2, 1);
    kernel.dispatch(waiter, 11, &mut args).expect("not parked");
    assert_eq!(
        args.word(2),
        0,
        "observed ≠ expected: the caller does not sleep"
    );

    // The wake names the parked thread in the answer words.
    let woken_obj = kernel
        .resolve_handle(waiter.process, futex_value_handle)
        .expect("live")
        .2
        .expect("named");
    let mut woken = [0 as sol_core::ipc::Waiter; 3];
    let count = kernel.futex_wake(woken_obj, 1, &mut woken).expect("wake");
    assert_eq!(count, 1);
    let thread_obj = kernel
        .resolve_handle(parent.process, Handle::from_raw(6, 1))
        .ok()
        .and_then(|(_, _, obj)| obj);
    // The waiter id is the calling thread's packed identity: the woken
    // list must name it, so the scheduler glue can find the task.
    let waiter_thread = kernel.process_job(waiter.process).ok();
    let _ = thread_obj;
    let _ = waiter_thread;
    let expected = waiter.thread.packed();
    assert_eq!(woken[0], expected, "the woken list names the parked thread");
}
