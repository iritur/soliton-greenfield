// SPDX-License-Identifier: Apache-2.0 OR MIT
//! The staged M1.5 "hello" component (temporary — see the staging note).
//!
//! **M1.5 staging note (temporary).** `docs/plan/21-roadmap.md` M1.5 exits
//! when "a 'hello' component starts from a manifest and publishes a state
//! tree". The component lives beside the SDK crate for now — with
//! `autobins = false` and an explicit `[[bin]]` in `Cargo.toml` — because the
//! root `Cargo.toml`/`Cargo.lock` are hook-protected and adding a crate for it
//! is not this gate's change. It moves to its own crate (or `apps/`) the
//! moment a crate addition no longer needs that gate; this module and
//! `src/bin/hello.rs` are the whole extent of the staging.
//!
//! The component's body is [`run`], a pure function of `(manifest, Env)` so
//! the same `(seed, commit)` pair reproduces the published state tree
//! byte-for-byte (invariant I6). The binary wrapper (`src/bin/hello.rs`) adds
//! only argument parsing and I/O around it.

use sol_abi::{ARGUMENT_INVALID_FIELD, CompiledManifest, SolError};
use sol_runtime::Env;

use crate::state::{FieldType, StateSchema, StateTree, StateValue};

/// The published state-tree schema id; must match the manifest's
/// `state_schema` exactly (a mismatch is an `ARGUMENT_INVALID_FIELD`).
pub const SCHEMA_ID: &str = "soliton.hello.v1";

/// The single endpoint this component provides (`provides[0]`).
pub const ENDPOINT_NAME: &str = "hello.greet";

/// The fixed greeting. A constant, not an `Env` draw: the greeting is data,
/// not an observation of the run.
pub const GREETING: &str = "Hello, Soliton!";

/// Declare hello's schema — written before its first instruction (F A27).
///
/// # Errors
///
/// Whatever [`StateSchema`] refuses (only an invalid id can fail here, and the
/// id is a checked constant).
pub fn schema() -> Result<StateSchema, SolError> {
    StateSchema::new(SCHEMA_ID)?
        .field("greeting", FieldType::Str(64))?
        .field("seed", FieldType::U64)?
        .field("boot_ns", FieldType::U64)?
        .field("boot_seq", FieldType::U64)
}

/// Hello's entry function: start from the compiled manifest, publish the state
/// tree.
///
/// Takes the borrowed manifest view and the injected `Env` directly so tests
/// call it without a backend, a place, or a process. Every observation goes
/// through `Env` (I6) — no ambient time, no ambient randomness.
///
/// # Errors
///
/// `ARGUMENT_INVALID_FIELD` when `manifest.state_schema()` is not
/// [`SCHEMA_ID`]; whatever the state tree refuses otherwise.
pub fn run(manifest: &CompiledManifest<'_>, env: &mut impl Env) -> Result<StateTree, SolError> {
    if manifest.state_schema() != SCHEMA_ID {
        return Err(ARGUMENT_INVALID_FIELD.with_detail(0));
    }
    let mut tree = StateTree::build(schema()?)?;
    tree.set("greeting", StateValue::Str(GREETING.to_owned()))?;
    tree.set("seed", StateValue::U64(env.seed()))?;
    tree.set("boot_ns", StateValue::U64(env.now_ns()))?;
    tree.set("boot_seq", StateValue::U64(env.next_seq()))?;
    tree.set_seq(env.next_seq());
    Ok(tree)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::ManifestBuf;
    use sol_abi::{IsolationProfile, MANIFEST_MAGIC, MANIFEST_VERSION, RestartPolicy};
    use sol_runtime::DeterministicEnv;

    /// Encode hello's record as the compiler would (fixture; the real
    /// compiler runs in `tests/`).
    fn hello_record(state_schema: &str) -> Vec<u8> {
        fn put(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        fn table(out: &mut Vec<u8>, items: &[&str]) {
            out.extend_from_slice(&(items.len() as u16).to_le_bytes());
            for item in items {
                put(out, item);
            }
        }
        let mut payload = Vec::new();
        put(&mut payload, "hello");
        put(&mut payload, "soliton-hello");
        table(&mut payload, &[ENDPOINT_NAME]);
        table(&mut payload, &[]);
        table(&mut payload, &[]);
        put(&mut payload, state_schema);

        let mut header = sol_abi::CompiledManifestHeader {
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
        header.identity_hash = sol_abi::manifest_identity_hash(&header, &payload);
        let mut out = Vec::with_capacity(sol_abi::HEADER_SIZE + payload.len());
        out.extend_from_slice(&header.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn run_publishes_the_same_tree_for_the_same_seed_and_commit() {
        let buf = ManifestBuf::from_bytes(hello_record(SCHEMA_ID)).expect("valid record");
        let manifest = buf.decode();

        let mut a = DeterministicEnv::new(0xA11CE, "126716f");
        let mut b = DeterministicEnv::new(0xA11CE, "126716f");
        let tree_a = run(&manifest, &mut a).expect("hello runs");
        let tree_b = run(&manifest, &mut b).expect("hello runs");
        assert_eq!(tree_a, tree_b, "(seed, commit) must reproduce the tree");

        let mut c = DeterministicEnv::new(0xB0B, "126716f");
        let tree_c = run(&manifest, &mut c).expect("hello runs");
        assert_ne!(tree_a, tree_c, "a different seed must diverge");
    }

    #[test]
    fn run_reads_env_only_and_publishes_every_declared_field() {
        let buf = ManifestBuf::from_bytes(hello_record(SCHEMA_ID)).expect("valid record");
        let manifest = buf.decode();
        let mut env = DeterministicEnv::new(42, "head");
        let tree = run(&manifest, &mut env).expect("hello runs");

        assert_eq!(tree.id(), SCHEMA_ID);
        assert_eq!(
            tree.seq(),
            1,
            "the published generation comes from next_seq"
        );
        assert_eq!(
            tree.get("greeting"),
            Some(&StateValue::Str(GREETING.to_owned()))
        );
        assert_eq!(tree.get("seed"), Some(&StateValue::U64(42)));
        assert_eq!(tree.get("boot_ns"), Some(&StateValue::U64(0)));
        assert_eq!(tree.get("boot_seq"), Some(&StateValue::U64(0)));
    }

    #[test]
    fn run_refuses_a_manifest_whose_schema_id_differs() {
        let buf =
            ManifestBuf::from_bytes(hello_record("soliton.imposter.v1")).expect("valid record");
        let manifest = buf.decode();
        let mut env = DeterministicEnv::new(42, "head");
        assert_eq!(
            run(&manifest, &mut env),
            Err(ARGUMENT_INVALID_FIELD.with_detail(0))
        );
    }
}
