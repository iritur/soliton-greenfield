// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Generation-carrying raw handles and move-only typed handle wrappers (§3.2, §3.3).
//!
//! User-space handles mirror the kernel's handle table representation
//! (`kernel/core/src/handle.rs`):
//! - A [`RawHandle`] packs `(generation, index)` into one 64-bit word
//!   `((generation as u64) << 32) | (index as u64)` with generation `0`
//!   unmintable and invalid.
//! - A [`Handle<T>`] pairs a validated [`RawHandle`] with a per-type rights
//!   mask checked through [`ObjType::valid_rights`], and omits `Copy`/`Clone`
//!   so handle ownership lives in the Rust type system (§3.3 rule one:
//!   `&Handle<T>` borrows, `Handle<T>` consumes, return values produce).
//! - Rights narrowing always goes through [`Rights::narrow`] and fails closed
//!   with `AUTHORITY_MISSING_RIGHT` rather than clamping.

use core::marker::PhantomData;
use sol_abi::{
    ARGUMENT_INVALID_FIELD, AUTHORITY_MISSING_CAPABILITY, AUTHORITY_MISSING_RIGHT, ObjType, Rights,
    SolError,
};

/// A generation-carrying raw handle value matching `kernel/core/src/handle.rs`.
///
/// `index` names a table slot and `generation` names the occupant that minted
/// the value. Generation `0` is permanently invalid so a zeroed word can never
/// name a live capability.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct RawHandle {
    index: u32,
    generation: u32,
}

impl RawHandle {
    /// The sentinel invalid handle (slot `0`, generation `0`).
    pub const INVALID: Self = Self {
        index: 0,
        generation: 0,
    };

    /// Assemble a raw handle from its `(index, generation)` halves without
    /// rejecting generation `0` (for wire probes and negative tests).
    #[must_use]
    pub const fn from_raw(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    /// Assemble a raw handle from `(index, generation)`, refusing generation `0`
    /// with `AUTHORITY_MISSING_CAPABILITY`.
    pub const fn try_from_raw(index: u32, generation: u32) -> Result<Self, SolError> {
        if generation == 0 {
            return Err(AUTHORITY_MISSING_CAPABILITY.with_detail(index));
        }
        Ok(Self { index, generation })
    }

    /// The table slot index (low 32 bits of [`RawHandle::packed`]).
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// The occupant generation (high 32 bits of [`RawHandle::packed`]).
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// `true` iff the generation is nonzero (a mintable handle value).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }

    /// Pack into one 64-bit wire word: `((generation as u64) << 32) | (index as u64)`.
    #[must_use]
    pub const fn packed(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    /// Unpack [`RawHandle::packed`] without rejecting generation `0`.
    #[must_use]
    pub const fn from_packed(bits: u64) -> Self {
        Self::from_raw(bits as u32, (bits >> 32) as u32)
    }

    /// Unpack [`RawHandle::packed`], refusing generation `0` with
    /// `AUTHORITY_MISSING_CAPABILITY`.
    pub const fn try_from_packed(bits: u64) -> Result<Self, SolError> {
        Self::try_from_raw(bits as u32, (bits >> 32) as u32)
    }
}

/// Marker trait tying a user-space handle type parameter to its closed
/// [`sol_abi::ObjType`].
pub trait HandleKind {
    /// Wire-stable kernel object type identifier.
    const OBJ_TYPE: ObjType;
}

/// Control-plane message pipe with handle transfer (`ObjType::CHANNEL`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Channel;

impl HandleKind for Channel {
    const OBJ_TYPE: ObjType = ObjType::CHANNEL;
}

/// Asynchronous packet queue (`ObjType::PORT`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Port;

impl HandleKind for Port {
    const OBJ_TYPE: ObjType = ObjType::PORT;
}

/// Signalling object (`ObjType::EVENT`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Event;

impl HandleKind for Event {
    const OBJ_TYPE: ObjType = ObjType::EVENT;
}

/// Page memory object (`ObjType::VmObject`, matching `kernel/abi/src/object.rs:30`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct VmObject;

impl HandleKind for VmObject {
    const OBJ_TYPE: ObjType = ObjType::VmObject;
}

/// Validate that `raw` has nonzero generation and that `rights` fits inside
/// `obj_type`'s per-type vocabulary (`ObjType::valid_rights`).
const fn validate_handle_parts(
    raw: RawHandle,
    obj_type: ObjType,
    rights: Rights,
) -> Result<(), SolError> {
    if !raw.is_valid() {
        return Err(AUTHORITY_MISSING_CAPABILITY.with_detail(raw.index()));
    }
    if obj_type.valid_rights(rights).is_none() {
        let offending = rights.bits() & !obj_type.vocabulary().bits();
        return Err(AUTHORITY_MISSING_RIGHT.with_detail(offending as u32));
    }
    Ok(())
}

/// Narrow `held` rights to `requested` for `obj_type`, failing closed on
/// either out-of-vocabulary bits or rights not held by the source.
const fn narrow_checked(
    obj_type: ObjType,
    held: Rights,
    requested: Rights,
) -> Result<Rights, SolError> {
    if obj_type.valid_rights(requested).is_none() {
        let offending = requested.bits() & !obj_type.vocabulary().bits();
        return Err(AUTHORITY_MISSING_RIGHT.with_detail(offending as u32));
    }
    match held.narrow(requested) {
        Some(narrowed) => Ok(narrowed),
        None => {
            let missing = requested.bits() & !held.bits();
            Err(AUTHORITY_MISSING_RIGHT.with_detail(missing as u32))
        }
    }
}

/// A move-only, statically typed capability handle (§3.2, §3.3).
///
/// Intentionally neither `Copy` nor `Clone`: duplication is an explicit
/// backend operation that requires `Rights::DUPLICATE` and can only narrow.
#[derive(PartialEq, Eq, Debug)]
pub struct Handle<T: HandleKind> {
    raw: RawHandle,
    rights: Rights,
    _marker: PhantomData<T>,
}

impl<T: HandleKind> Handle<T> {
    /// Wrap a validated `(raw, rights)` pair as a typed handle.
    ///
    /// # Errors
    ///
    /// - `AUTHORITY_MISSING_CAPABILITY` if `raw.generation() == 0`.
    /// - `AUTHORITY_MISSING_RIGHT` if `rights` carries any bit outside
    ///   `T::OBJ_TYPE.vocabulary()`.
    pub const fn new(raw: RawHandle, rights: Rights) -> Result<Self, SolError> {
        match validate_handle_parts(raw, T::OBJ_TYPE, rights) {
            Ok(()) => Ok(Self {
                raw,
                rights,
                _marker: PhantomData,
            }),
            Err(err) => Err(err),
        }
    }

    /// Unpack a 64-bit wire handle word and validate both its generation and
    /// per-type rights mask.
    pub const fn from_packed(bits: u64, rights: Rights) -> Result<Self, SolError> {
        Self::new(RawHandle::from_packed(bits), rights)
    }

    /// Borrow the underlying raw generation-carrying handle value.
    #[must_use]
    pub const fn raw(&self) -> RawHandle {
        self.raw
    }

    /// The 64-bit packed wire representation of this handle.
    #[must_use]
    pub const fn packed(&self) -> u64 {
        self.raw.packed()
    }

    /// The static kernel object type of this handle.
    #[must_use]
    pub const fn obj_type(&self) -> ObjType {
        T::OBJ_TYPE
    }

    /// The per-type method rights mask held by this handle.
    #[must_use]
    pub const fn rights(&self) -> Rights {
        self.rights
    }

    /// `true` iff every bit in `required` is present on this handle.
    #[must_use]
    pub const fn has_rights(&self, required: Rights) -> bool {
        self.rights.contains(required)
    }

    /// Check that this handle carries every bit in `required`, failing closed
    /// with `AUTHORITY_MISSING_RIGHT` naming the missing bits.
    pub const fn require_rights(&self, required: Rights) -> Result<(), SolError> {
        match narrow_checked(T::OBJ_TYPE, self.rights, required) {
            Ok(_) => Ok(()),
            Err(err) => Err(err),
        }
    }

    /// Compute a narrowed child rights mask via [`Rights::narrow`] and
    /// [`ObjType::valid_rights`], failing closed if `requested` widens rights
    /// or names bits outside `T::OBJ_TYPE`'s vocabulary.
    pub const fn narrow_rights(&self, requested: Rights) -> Result<Rights, SolError> {
        narrow_checked(T::OBJ_TYPE, self.rights, requested)
    }

    /// Consume the typed wrapper and return its underlying [`RawHandle`].
    #[must_use]
    pub const fn into_raw(self) -> RawHandle {
        self.raw
    }

    /// Erase the static object type parameter into a move-only [`AnyHandle`]
    /// (for heterogeneous transfer over a `Channel`).
    #[must_use]
    pub const fn into_any(self) -> AnyHandle {
        AnyHandle {
            raw: self.raw,
            obj_type: T::OBJ_TYPE,
            rights: self.rights,
        }
    }

    /// Recover a typed [`Handle<T>`] from a type-erased [`AnyHandle`].
    ///
    /// # Errors
    ///
    /// Returns `ARGUMENT_INVALID_FIELD` (with the actual [`ObjType::id`] in
    /// `detail`) if `any` does not match `T::OBJ_TYPE`.
    pub const fn try_from_any(any: AnyHandle) -> Result<Self, SolError> {
        any.downcast()
    }
}

/// A move-only, dynamically typed handle carrying its [`ObjType`] and validated
/// [`Rights`] — used when transferring heterogeneous handles over a `Channel`.
#[derive(PartialEq, Eq, Debug)]
pub struct AnyHandle {
    raw: RawHandle,
    obj_type: ObjType,
    rights: Rights,
}

impl AnyHandle {
    /// Construct a validated dynamically typed handle.
    ///
    /// # Errors
    ///
    /// - `AUTHORITY_MISSING_CAPABILITY` if `raw.generation() == 0`.
    /// - `AUTHORITY_MISSING_RIGHT` if `rights` exceeds `obj_type.vocabulary()`.
    pub const fn new(raw: RawHandle, obj_type: ObjType, rights: Rights) -> Result<Self, SolError> {
        match validate_handle_parts(raw, obj_type, rights) {
            Ok(()) => Ok(Self {
                raw,
                obj_type,
                rights,
            }),
            Err(err) => Err(err),
        }
    }

    /// Unpack a 64-bit wire handle word into a validated [`AnyHandle`].
    pub const fn from_packed(
        bits: u64,
        obj_type: ObjType,
        rights: Rights,
    ) -> Result<Self, SolError> {
        Self::new(RawHandle::from_packed(bits), obj_type, rights)
    }

    /// Borrow the underlying raw handle value.
    #[must_use]
    pub const fn raw(&self) -> RawHandle {
        self.raw
    }

    /// The 64-bit packed wire representation.
    #[must_use]
    pub const fn packed(&self) -> u64 {
        self.raw.packed()
    }

    /// The runtime kernel object type carried by this handle.
    #[must_use]
    pub const fn obj_type(&self) -> ObjType {
        self.obj_type
    }

    /// The validated per-type method rights mask.
    #[must_use]
    pub const fn rights(&self) -> Rights {
        self.rights
    }

    /// Narrow rights via [`Rights::narrow`] and [`ObjType::valid_rights`].
    pub const fn narrow_rights(&self, requested: Rights) -> Result<Rights, SolError> {
        narrow_checked(self.obj_type, self.rights, requested)
    }

    /// Consume the wrapper and return the raw handle value.
    #[must_use]
    pub const fn into_raw(self) -> RawHandle {
        self.raw
    }

    /// Downcast into a statically typed [`Handle<T>`], failing closed on type
    /// mismatch (`ARGUMENT_INVALID_FIELD` with `self.obj_type.id()` in `detail`).
    pub const fn downcast<T: HandleKind>(self) -> Result<Handle<T>, SolError> {
        if self.obj_type.id() != T::OBJ_TYPE.id() {
            return Err(ARGUMENT_INVALID_FIELD.with_detail(self.obj_type.id() as u32));
        }
        Handle::new(self.raw, self.rights)
    }
}

impl<T: HandleKind> From<Handle<T>> for AnyHandle {
    fn from(handle: Handle<T>) -> Self {
        handle.into_any()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sol_abi::{DOMAIN_ARGUMENT, DOMAIN_AUTHORITY};

    #[test]
    fn raw_handle_packing_matches_kernel_layout() {
        let index = 0x1234_5678u32;
        let generation = 0x9ABC_DEF1u32;
        let raw = RawHandle::try_from_raw(index, generation).expect("nonzero generation is valid");

        assert!(raw.is_valid());
        assert_eq!(raw.index(), index);
        assert_eq!(raw.generation(), generation);

        let expected_packed = ((u64::from(generation)) << 32) | u64::from(index);
        assert_eq!(raw.packed(), expected_packed);
        assert_eq!(RawHandle::from_packed(expected_packed), raw);
        assert_eq!(RawHandle::try_from_packed(expected_packed), Ok(raw));
    }

    #[test]
    fn raw_handle_rejects_generation_zero() {
        assert!(!RawHandle::INVALID.is_valid());
        assert_eq!(RawHandle::INVALID.packed(), 0);

        let forged = RawHandle::from_raw(42, 0);
        assert!(!forged.is_valid());
        assert_eq!(forged.packed(), 42);

        let err = RawHandle::try_from_raw(42, 0).expect_err("generation 0 is invalid");
        assert_eq!(err.domain, DOMAIN_AUTHORITY);
        assert_eq!(err.code, AUTHORITY_MISSING_CAPABILITY.code);
        assert_eq!(err.detail, 42);

        let err = RawHandle::try_from_packed(42).expect_err("packed gen 0 is invalid");
        assert_eq!(err, AUTHORITY_MISSING_CAPABILITY.with_detail(42));
    }

    #[test]
    fn typed_handle_kinds_match_abi_object_types() {
        assert_eq!(Channel::OBJ_TYPE, ObjType::CHANNEL);
        assert_eq!(Port::OBJ_TYPE, ObjType::PORT);
        assert_eq!(Event::OBJ_TYPE, ObjType::EVENT);
        assert_eq!(VmObject::OBJ_TYPE, ObjType::VmObject);
    }

    #[test]
    fn typed_handle_rejects_generation_zero_and_foreign_rights() {
        let valid_raw = RawHandle::try_from_raw(3, 1).expect("valid raw");

        // Generation 0 refused even with valid rights.
        let err = Handle::<Channel>::new(RawHandle::from_raw(3, 0), ObjType::CHANNEL.vocabulary())
            .expect_err("generation 0 must be refused");
        assert_eq!(err, AUTHORITY_MISSING_CAPABILITY.with_detail(3));

        // Cross-type rights refused: VmObject rights offered for a Channel.
        let vmo_rights = Rights::VMO_READ.merge(Rights::VMO_WRITE);
        let err = Handle::<Channel>::new(valid_raw, vmo_rights)
            .expect_err("foreign rights must be refused");
        assert_eq!(err.domain, DOMAIN_AUTHORITY);
        assert_eq!(err.code, AUTHORITY_MISSING_RIGHT.code);
        assert_eq!(err.detail, vmo_rights.bits() as u32);

        // Undefined high bit refused on VmObject.
        let undefined = Rights::from_bits_retain(1u64 << 63);
        let err = Handle::<VmObject>::new(valid_raw, Rights::VMO_READ.merge(undefined))
            .expect_err("undefined bits must be refused");
        assert_eq!(err.code, AUTHORITY_MISSING_RIGHT.code);

        // Valid per-type mask succeeds.
        let vmo = Handle::<VmObject>::new(valid_raw, ObjType::VmObject.default_rights())
            .expect("default VmObject rights");
        assert_eq!(vmo.obj_type(), ObjType::VmObject);
        assert_eq!(vmo.packed(), valid_raw.packed());
        assert!(vmo.has_rights(Rights::VMO_READ));
        assert!(vmo.has_rights(Rights::VMO_WRITE));
        assert!(vmo.has_rights(Rights::VMO_CHILD));
    }

    #[test]
    fn narrow_rights_only_shrinks_and_fails_closed() {
        let raw = RawHandle::try_from_raw(1, 5).expect("valid");
        let send_only = Rights::DUPLICATE.merge(Rights::CHANNEL_SEND);
        let ch = Handle::<Channel>::new(raw, send_only).expect("valid channel");

        // Narrowing to a subset succeeds.
        assert_eq!(
            ch.narrow_rights(Rights::CHANNEL_SEND),
            Ok(Rights::CHANNEL_SEND)
        );
        assert_eq!(ch.narrow_rights(Rights::EMPTY), Ok(Rights::EMPTY));
        assert_eq!(ch.require_rights(Rights::CHANNEL_SEND), Ok(()));

        // Requesting a right the handle does not hold fails closed (never clamps).
        let err = ch
            .narrow_rights(Rights::CHANNEL_RECEIVE)
            .expect_err("widening must fail closed");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::CHANNEL_RECEIVE.bits() as u32)
        );

        let err = ch
            .require_rights(Rights::CHANNEL_SEND.merge(Rights::CHANNEL_RECEIVE))
            .expect_err("missing receive");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::CHANNEL_RECEIVE.bits() as u32)
        );

        // Requesting a foreign type's right also fails closed.
        let err = ch
            .narrow_rights(Rights::EVENT_SIGNAL)
            .expect_err("foreign right must fail closed");
        assert_eq!(
            err,
            AUTHORITY_MISSING_RIGHT.with_detail(Rights::EVENT_SIGNAL.bits() as u32)
        );
    }

    #[test]
    fn any_handle_round_trips_and_rejects_type_confusion() {
        let raw = RawHandle::try_from_raw(9, 2).expect("valid");
        let ev = Handle::<Event>::new(raw, ObjType::EVENT.default_rights()).expect("event");
        let any: AnyHandle = ev.into();
        assert_eq!(any.obj_type(), ObjType::EVENT);
        assert_eq!(any.raw(), raw);

        // Downcasting to the wrong type fails closed.
        let err = any
            .downcast::<Port>()
            .expect_err("Event must not downcast to Port");
        assert_eq!(err.domain, DOMAIN_ARGUMENT);
        assert_eq!(err.code, ARGUMENT_INVALID_FIELD.code);
        assert_eq!(err.detail, u32::from(ObjType::EVENT.id()));

        // Downcasting to the exact matching type succeeds.
        let any_ok = AnyHandle::from_packed(
            raw.packed(),
            ObjType::EVENT,
            ObjType::EVENT.default_rights(),
        )
        .expect("any event");
        let recovered = Handle::<Event>::try_from_any(any_ok).expect("matching downcast");
        assert_eq!(recovered.raw(), raw);
        assert_eq!(recovered.rights(), ObjType::EVENT.default_rights());
        assert_eq!(recovered.into_raw(), raw);
    }
}
