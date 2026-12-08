// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Owned compiled-manifest loader/validator over `sol_abi::manifest`.
//!
//! `sol_abi::CompiledManifest<'a>` is the zero-copy borrowed view of a
//! compiled record; this module owns the bytes the view borrows, so a
//! component can hold one record for its whole life and hand out borrowed
//! views freely. Validation happens exactly once, at load: an
//! [`ManifestBuf`] that exists has already decoded cleanly, so later
//! [`ManifestBuf::decode`] calls are infallible. Nothing above the manifest
//! compiler ever sees TOML (architecture §4.1) — the bytes this loads come
//! from `tools/scripts/manifest_compile.py` (or, later, `soliton-forge`).

use std::path::Path;

use sol_abi::{ARGUMENT_INVALID_FIELD, CompiledManifest, SolError};

/// Canonical manifest identifier token, mirroring `kernel/abi/src/manifest.rs`
/// validation (`name`, table entries, `state_schema`): non-empty, no control
/// or whitespace characters, no path separators, no traversal segments.
///
/// Kept a private byte-for-byte twin instead of a re-export because the ABI
/// crate keeps its validator internal; `cargo xtask lint` and the golden
/// fixtures pin the two together.
pub(crate) fn is_valid_identifier(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && !s.contains("..")
        && !s
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '/' | '\\'))
}

/// An owned, validated compiled manifest record (`SOLM` wire format v1).
///
/// The record is the component's admission contract: identity, program,
/// isolation profile, capabilities, restart policy and the published
/// state-tree schema id. It is immutable once loaded — the identity hash binds
/// the bytes, and a mutated record is a different component.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ManifestBuf {
    bytes: Box<[u8]>,
}

impl ManifestBuf {
    /// Load and validate a compiled manifest from raw bytes.
    ///
    /// The full `sol_abi::CompiledManifest::decode` validation runs here
    /// (header framing, identity hash, field canonicality, ADR-021 program
    /// naming, `ADMISSION_NO_STATE_TREE` admission), so the load itself is the
    /// validator — fail closed, nothing half-valid ever constructs.
    ///
    /// # Errors
    ///
    /// Whatever `decode` refuses, mapped one-to-one onto the ADR-026 codes
    /// (`ARGUMENT_INVALID_FIELD`, `ADMISSION_NO_STATE_TREE`).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, SolError> {
        let buf = Self {
            bytes: bytes.into_boxed_slice(),
        };
        sol_abi::CompiledManifest::decode(&buf.bytes)?;
        Ok(buf)
    }

    /// Load and validate a compiled manifest from a file.
    ///
    /// # Errors
    ///
    /// `ARGUMENT_INVALID_FIELD` (`detail = 0`) when the path cannot be read —
    /// the argument names no record — or whatever `decode` refuses for bytes
    /// that do read.
    pub fn from_path(path: &Path) -> Result<Self, SolError> {
        let bytes = std::fs::read(path).map_err(|_| ARGUMENT_INVALID_FIELD.with_detail(0))?;
        Self::from_bytes(bytes)
    }

    /// The borrowed zero-copy view over the validated record.
    ///
    /// Infallible: the bytes were validated when this buffer was constructed
    /// and are immutable afterwards, so decoding can no longer fail.
    #[must_use]
    pub fn decode(&self) -> CompiledManifest<'_> {
        match CompiledManifest::decode(&self.bytes) {
            Ok(view) => view,
            // Unreachable by construction: see the type invariant above. The
            // fallback keeps the failure honest (fail closed) if the invariant
            // is ever broken.
            Err(_) => unreachable!("ManifestBuf validated its bytes at load"),
        }
    }

    /// The raw canonical record bytes (what an image builder embeds).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The pinned BLAKE3-256 identity hash of the record.
    #[must_use]
    pub fn identity(&self) -> [u8; 32] {
        *self.decode().identity_hash()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sol_abi::{
        ADMISSION_NO_STATE_TREE, ARGUMENT_INVALID_FIELD, CompiledManifestHeader, HEADER_SIZE,
        IsolationProfile, MANIFEST_MAGIC, MANIFEST_VERSION, RestartPolicy, manifest_identity_hash,
    };

    /// Encode a manifest record from fields (test fixture; the real compiler
    /// is `tools/scripts/manifest_compile.py`, exercised in `tests/`).
    fn encode(
        name: &str,
        program: &str,
        provides: &[&str],
        needs: &[&str],
        bind: &[&str],
        state_schema: &str,
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        let put = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        let table = |out: &mut Vec<u8>, items: &[&str]| {
            out.extend_from_slice(&(items.len() as u16).to_le_bytes());
            for item in items {
                put(out, item);
            }
        };
        put(&mut payload, name);
        put(&mut payload, program);
        table(&mut payload, provides);
        table(&mut payload, needs);
        table(&mut payload, bind);
        put(&mut payload, state_schema);

        let mut header = CompiledManifestHeader {
            magic: MANIFEST_MAGIC,
            version: MANIFEST_VERSION,
            isolation: IsolationProfile::Isolated.as_u8(),
            restart_policy: RestartPolicy::OnFault.as_u8(),
            max_restarts: 3,
            budget_window_ms: 60_000,
            backoff_ms: 100,
            _pad: [0; 4],
            memory_bytes: 1_048_576,
            threads: 1,
            payload_len: payload.len() as u32,
            identity_hash: [0; 32],
        };
        header.identity_hash = manifest_identity_hash(&header, &payload);
        let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn from_bytes_validates_and_decodes_infallibly() {
        let buf = ManifestBuf::from_bytes(encode(
            "hello",
            "soliton-hello",
            &["hello.greet"],
            &[],
            &[],
            "soliton.hello.v1",
        ))
        .expect("well-formed record");
        let m = buf.decode();
        assert_eq!(m.name(), "hello");
        assert_eq!(m.program(), "soliton-hello");
        assert_eq!(m.isolation(), IsolationProfile::Isolated);
        assert_eq!(m.restart_policy(), RestartPolicy::OnFault);
        assert_eq!(m.provides().get(0), Some("hello.greet"));
        assert!(m.needs().is_empty());
        assert_eq!(m.state_schema(), "soliton.hello.v1");
        assert_eq!(
            buf.as_bytes().len(),
            HEADER_SIZE + m.header().payload_len as usize
        );
        assert_eq!(buf.identity(), *m.identity_hash());
    }

    #[test]
    fn load_refuses_empty_state_schema_with_admission_no_state_tree() {
        // Mapped to ADR-026 `ADMISSION_NO_STATE_TREE` (kernel/abi/errors.toml):
        // a well-formed record that publishes no state tree is not admitted.
        let bytes = encode("hello", "soliton-hello", &[], &[], &[], "");
        assert_eq!(ManifestBuf::from_bytes(bytes), Err(ADMISSION_NO_STATE_TREE));
    }

    #[test]
    fn load_refuses_corrupt_bytes_with_argument_invalid_field() {
        // Mapped to ADR-026 `ARGUMENT_INVALID_FIELD` (kernel/abi/errors.toml):
        // flipped payload byte -> identity-hash mismatch -> detail 40, the
        // identity_hash field offset.
        let valid = encode("hello", "soliton-hello", &[], &[], &[], "soliton.hello.v1");
        let mut corrupt = valid.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0x01;
        assert_eq!(
            ManifestBuf::from_bytes(corrupt),
            Err(ARGUMENT_INVALID_FIELD.with_detail(40))
        );

        // A record cut below a full header fails framing at detail 0.
        let truncated = valid[..HEADER_SIZE - 1].to_vec();
        assert_eq!(
            ManifestBuf::from_bytes(truncated),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );

        // A header without its payload fails the payload_len check at its
        // field offset, 36.
        let header_only = valid[..HEADER_SIZE].to_vec();
        assert_eq!(
            ManifestBuf::from_bytes(header_only),
            Err(ARGUMENT_INVALID_FIELD.with_detail(36))
        );
    }

    #[test]
    fn from_path_refuses_an_unreadable_path() {
        let err = ManifestBuf::from_path(Path::new("/nonexistent/sol-component/none.solm"));
        assert_eq!(err, Err(ARGUMENT_INVALID_FIELD.with_detail(0)));
    }

    #[test]
    fn identifier_rules_mirror_the_abi_validator() {
        for good in ["hello", "soliton.hello.v1", "hello-greet_2"] {
            assert!(is_valid_identifier(good), "{good:?} must validate");
        }
        for bad in [
            "",
            ".",
            "..",
            "a..b",
            "has space",
            "tab\there",
            "new\nline",
            "nul\0byte",
            "slash/slash",
            "back\\slash",
        ] {
            assert!(!is_valid_identifier(bad), "{bad:?} must be refused");
        }
    }
}
