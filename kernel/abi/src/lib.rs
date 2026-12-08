// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Wire types and the syscall definition shared by the kernel and every component.
//!
//! Owns: object types, rights (a per-type mask of methods), 8-byte `Copy`
//! `SolError` (six closed domains + detail, cancellation as flag, generated
//! from `errors.toml` per ADR-026), 32-byte `DiagRecord` wire framing, the
//! compiled manifest record, and the `sol_syscall!` declaration from which the
//! dispatcher, the user-space wrappers and the reference table are generated.
//!
//! Must not: depend on any other crate, allocate, or contain behaviour — with
//! exactly one carve-out (architecture decision, wave m1-1): the SPSC ring
//! *wire* — header layout, cursors, epoch, doorbell flag, and the pure
//! per-access ordering discipline of ADR-004 / `17-architecture.md` §3.4 — is
//! shared contract and lives in [`wire`], so the kernel and every component
//! bind one definition of the protocol. Ring *policy* — drain loops, doorbell
//! wake integration, the emergency panic lane — stays out of this crate and
//! lands in sol-core (WP 1.3); if policy appears here, move it out (reversal
//! condition of the carve-out).
//! Status: M1 1.1 in progress — object types & rights, `DiagRecord` framing,
//! ring header/access discipline, `sol_syscall!`, `sol_err!`
//! (`docs/plan/21-roadmap.md`).

#![no_std]

#[cfg(test)]
extern crate std;

pub mod diag;
pub mod error;
pub mod error_gen;
pub mod manifest;
pub mod object;
pub mod reference;
pub mod syscall;
pub mod wire;

// Kani proof harnesses (`cargo kani -p sol-abi`, T4): the file contents are
// only compiled under `cfg(kani)`, which no normal or kernel build ever sets.
#[cfg(kani)]
#[path = "kani_proofs.rs"]
mod kani_proofs;

pub use error::{FLAG_CANCELLED, FLAG_PARTIAL, INTERNAL, MAX_WIRE_DOMAIN, SolError};
pub use error_gen::*;
pub use manifest::{
    Blake3Hasher, CompiledManifest, CompiledManifestHeader, HEADER_SIZE, IsolationProfile,
    MANIFEST_MAGIC, MANIFEST_VERSION, RestartPolicy, StringTable, StringTableIter, blake3_256,
    component_identity, manifest_identity_hash,
};
pub use object::{OBJ_TYPE_COUNT, ObjType, Rights};
pub use wire::{RING_MAGIC, RingHeader, RingLayout};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_constants_round_trip_and_respect_internal_domain() {
        for internal in [
            INTERNAL_INVARIANT_VIOLATED,
            INTERNAL_UNIMPLEMENTED,
            INTERNAL_CORRUPT_STATE,
        ] {
            assert!(internal.is_internal());
            assert_eq!(internal.domain, DOMAIN_INTERNAL);
            assert_eq!(internal.try_pack_wire(), None);
        }
        assert_eq!(INTERNAL_INVARIANT_VIOLATED.code, 1);

        let quota = RESOURCE_QUOTA_EXHAUSTED.with_detail(1024);
        assert!(!quota.is_internal());
        assert_eq!(quota.detail, 1024);
        assert_eq!(quota.try_pack_wire(), Some(quota.pack_wire()));
        assert_eq!(
            SolError::unpack_wire(quota.pack_wire()),
            Some((DOMAIN_RESOURCE, RESOURCE_QUOTA_EXHAUSTED.code))
        );

        let ver = PEER_VERSION_UNSUPPORTED.with_detail(2);
        assert_eq!(ver.try_pack_wire(), Some(ver.pack_wire()));
        assert_eq!(
            SolError::unpack_wire(ver.pack_wire()),
            Some((DOMAIN_PEER, PEER_VERSION_UNSUPPORTED.code))
        );
    }

    #[test]
    #[should_panic(expected = "domain must be in 1..=MAX_WIRE_DOMAIN")]
    fn pack_wire_refuses_generated_internal_invariant_violated() {
        let _ = INTERNAL_INVARIANT_VIOLATED.pack_wire();
    }

    #[test]
    #[should_panic(expected = "domain must be in 1..=MAX_WIRE_DOMAIN")]
    fn pack_wire_refuses_generated_internal_unimplemented() {
        let _ = INTERNAL_UNIMPLEMENTED.pack_wire();
    }

    #[test]
    #[should_panic(expected = "domain must be in 1..=MAX_WIRE_DOMAIN")]
    fn pack_wire_refuses_generated_internal_corrupt_state() {
        let _ = INTERNAL_CORRUPT_STATE.pack_wire();
    }
}
