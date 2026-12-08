// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Negative tests mapped onto the ADR-026 error catalogue
//! (`kernel/abi/errors.toml`). Each test names the code it pins; a regression
//! that turns a refusal into a success (or into the wrong domain) fails here
//! first.

use sol_abi::{
    ADMISSION_NO_STATE_TREE, ARGUMENT_INVALID_FIELD, CompiledManifestHeader, HEADER_SIZE,
    IsolationProfile, MANIFEST_MAGIC, MANIFEST_VERSION, ObjType, PEER_RESTARTED,
    PEER_VERSION_UNSUPPORTED, RestartPolicy, manifest_identity_hash,
};
use sol_component::manifest::ManifestBuf;
use sol_component::place::{Component, Endpoint, Place};
use sol_component::version::VersionRange;
use sol_runtime::{AnyHandle, Backend, DeterministicEnv, HostBackend};

/// Compile hello's `manifest.toml` with the real Python compiler into a unique
/// temp path; the record's bytes and the file-removal guard come back together.
fn compiled_hello_record() -> (Vec<u8>, TempFile) {
    let manifest_toml = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("manifest.toml");
    let out = std::env::temp_dir().join(format!(
        "sol-component-adr026-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, core::sync::atomic::Ordering::SeqCst)
    ));
    let status = std::process::Command::new("python3")
        .args(["-I"])
        .arg(tools_script("manifest_compile.py"))
        .args(["--compile"])
        .arg(&manifest_toml)
        .arg("--out")
        .arg(&out)
        .status()
        .expect("python3 must exist to compile manifests");
    assert!(
        status.success(),
        "manifest_compile.py failed for {manifest_toml:?}"
    );
    let bytes = std::fs::read(&out).expect("compiled record readable");
    (bytes, TempFile(out))
}

/// Removes its file on drop — compiler output never outlives the test.
struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The repo's `tools/scripts` directory, resolved from this crate's location.
fn tools_script(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/scripts")
        .join(name)
}

static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Encode a manifest record from fields (fixture form; mirrors the wire layout
/// in `kernel/abi/src/manifest.rs`).
fn encode(
    name: &str,
    program: &str,
    provides: &[&str],
    needs: &[&str],
    bind: &[&str],
    state_schema: &str,
) -> Vec<u8> {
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

/// `ADMISSION_NO_STATE_TREE` (errors.toml:59-62): a well-formed record whose
/// manifest declares no published state tree is not admitted.
#[test]
fn missing_state_tree_schema_is_not_admitted() {
    let no_schema = encode("hello", "soliton-hello", &[], &[], &[], "");
    assert_eq!(
        ManifestBuf::from_bytes(no_schema),
        Err(ADMISSION_NO_STATE_TREE),
        "empty state_schema -> ADMISSION_NO_STATE_TREE"
    );

    // Through the real compiler's manifest.toml: the schema id is present, so
    // the same loader admits it — the refusal is about the declared schema,
    // not about loading.
    let (bytes, _guard) = compiled_hello_record();
    let buf = ManifestBuf::from_bytes(bytes).expect("compiled hello record admits");
    assert_eq!(buf.decode().state_schema(), "soliton.hello.v1");
}

/// `PEER_VERSION_UNSUPPORTED` (errors.toml:98-101): peers negotiate a floor
/// and a ceiling; disjoint ranges refuse with the refusing side's highest
/// spoken version in `detail`.
#[test]
fn incompatible_version_ranges_refuse_with_the_peer_ceiling() {
    let ours = VersionRange::new(1, 2).expect("valid");
    let theirs = VersionRange::new(3, 4).expect("valid");
    assert_eq!(
        ours.negotiate(theirs),
        Err(PEER_VERSION_UNSUPPORTED.with_detail(4)),
        "disjoint floor/ceiling ranges -> PEER_VERSION_UNSUPPORTED"
    );
    // Overlapping ranges still agree, so the refusal is about
    // incompatibility, not negotiation itself.
    let overlapping = VersionRange::new(2, 5).expect("valid");
    assert!(ours.negotiate(overlapping).is_ok());
}

/// `ARGUMENT_INVALID_FIELD` (errors.toml:105-108): corrupt compiled manifest
/// bytes fail closed with the offending field's offset in `detail`.
#[test]
fn corrupt_compiled_manifest_bytes_refuse() {
    // Real compiler output, one payload byte flipped: the identity hash no
    // longer matches -> detail 40 (the identity_hash field offset).
    let (bytes, _guard) = compiled_hello_record();
    let mut corrupt = bytes;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x01;
    assert_eq!(
        ManifestBuf::from_bytes(corrupt),
        Err(ARGUMENT_INVALID_FIELD.with_detail(40)),
        "flipped payload byte -> identity mismatch -> ARGUMENT_INVALID_FIELD(40)"
    );

    // Synthetic record, truncated below a full header -> detail 0 (framing).
    let valid = encode("hello", "soliton-hello", &[], &[], &[], "soliton.hello.v1");
    assert_eq!(
        ManifestBuf::from_bytes(valid[..HEADER_SIZE - 1].to_vec()),
        Err(ARGUMENT_INVALID_FIELD.with_detail(0))
    );
    // Header without payload -> payload_len check at its offset, detail 36.
    assert_eq!(
        ManifestBuf::from_bytes(valid[..HEADER_SIZE].to_vec()),
        Err(ARGUMENT_INVALID_FIELD.with_detail(36))
    );

    // Flipped header field (max_restarts) also breaks the identity hash.
    let mut flipped_header = encode("hello", "soliton-hello", &[], &[], &[], "soliton.hello.v1");
    flipped_header[8] ^= 0x01;
    assert_eq!(
        ManifestBuf::from_bytes(flipped_header),
        Err(ARGUMENT_INVALID_FIELD.with_detail(40))
    );
}

/// `PEER_RESTARTED` (errors.toml:93-97): the place survives its occupant's
/// restart; a client whose handle expects the older epoch is refused with the
/// new occupant's epoch in `detail`, and a refreshed retry succeeds.
#[test]
fn place_survives_occupant_restart_and_bumped_epoch() {
    // Real compiled record: the place is identified by the manifest's
    // identity hash exactly as the admission tool computed it.
    let (bytes, _guard) = compiled_hello_record();
    let buf = ManifestBuf::from_bytes(bytes).expect("compiled record loads");
    let manifest = buf.decode();

    let backend = HostBackend::new();
    let mut env = DeterministicEnv::new(0xC0FFEE, "126716f");
    let mut place = Place::new(buf.identity(), &manifest);

    let mut component =
        Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new()).expect("spawn");
    let endpoint = component
        .publish_endpoint(&mut place, &backend, 0)
        .expect("publish hello.greet");
    assert_eq!(place.epoch(), 1);
    assert_eq!(endpoint.place(), place.manifest_hash());

    // The occupant leaves; the place (and the durable ticket) survive.
    component.declare_quiescence().expect("quiesce");
    component.retire(&mut place, &backend).expect("retire");
    assert_eq!(place.state(), sol_component::PlaceState::Empty);

    // A restart spawn occupies under a higher epoch; same place identity.
    let mut component2 = Component::bootstrap(&mut place, &backend, manifest, &mut env, Vec::new())
        .expect("restart");
    component2
        .publish_endpoint(&mut place, &backend, 0)
        .expect("publish again");
    assert_eq!(place.epoch(), 2);

    // The old ticket expects epoch 1 -> PEER_RESTARTED, detail = new epoch 2.
    let mut stale = Endpoint::with_observed_epoch(buf.identity(), 1);
    assert_eq!(
        place.connect(&backend, &mut stale),
        Err(PEER_RESTARTED.with_detail(2)),
        "stale epoch -> PEER_RESTARTED(new occupant epoch)"
    );
    // The ticket was refreshed: the retry connects; the place survived.
    assert!(
        place
            .connect(&backend, &mut stale)
            .expect("refreshed retry")
            .is_some()
    );
}

/// Sanity guard for the fixture helpers above: a `needs`-declaring record
/// refuses a bootstrap with the wrong grant count (`AUTHORITY_MISSING_CAPABILITY`
/// and `ARGUMENT_INVALID_FIELD` map their ordinals).
#[test]
fn bootstrap_grant_mismatch_fails_closed() {
    let valid = encode(
        "svc",
        "soliton-svc",
        &[],
        &["cap.a", "cap.b"],
        &[],
        "soliton.svc.v1",
    );
    let buf = ManifestBuf::from_bytes(valid).expect("valid record");
    let manifest = buf.decode();

    let backend = HostBackend::new();
    let mut env = DeterministicEnv::new(7, "test");
    let mut place = Place::new(buf.identity(), &manifest);

    let make_grant = || {
        let raw = backend.event_create().expect("event");
        AnyHandle::new(raw, ObjType::EVENT, ObjType::EVENT.default_rights()).expect("grant")
    };
    let one = vec![make_grant()];
    let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, one)
        .expect_err("needs is 2, grants is 1");
    assert_eq!(err, sol_abi::AUTHORITY_MISSING_CAPABILITY.with_detail(1));
    let three = vec![make_grant(), make_grant(), make_grant()];
    let err = Component::bootstrap(&mut place, &backend, manifest, &mut env, three)
        .expect_err("3 grants for 2 needs");
    assert_eq!(err, ARGUMENT_INVALID_FIELD.with_detail(2));
}
