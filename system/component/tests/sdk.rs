// SPDX-License-Identifier: Apache-2.0 OR MIT
//! SDK integration test: the real manifest compiler, the real loader, and the
//! staged `soliton-hello` binary.
//!
//! The Python compiler writes **only** to a unique path under
//! `std::env::temp_dir()` and every file is removed by the owning guard, so
//! the worktree stays clean — nothing lands in `target/`, nothing in the tree.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use sol_abi::{IsolationProfile, RestartPolicy};
use sol_component::manifest::ManifestBuf;
use sol_component::place::{Component, Endpoint, Place};
use sol_component::state::StateValue;
use sol_component::{PlaceState, VersionRange, hello};
use sol_runtime::{AnyHandle, DeterministicEnv, HostBackend};

static NEXT: AtomicU64 = AtomicU64::new(0);

/// The repo's `tools/scripts/manifest_compile.py`, resolved from this crate.
fn manifest_compile_py() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/scripts/manifest_compile.py")
}

/// A unique temp output path (process id + counter; no ambient time, no
/// ambient randomness — the uniqueness contract is the path namespace).
fn temp_out(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "sol-component-sdk-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst)
    ))
}

/// Removes its file on drop — the compiler's output never outlives the test.
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// One compiled hello record: the bytes, the unique temp path, and the guard
/// that removes it.
struct CompiledHello {
    bytes: Vec<u8>,
    path: PathBuf,
    _guard: TempFile,
}

/// Compile `system/component/manifest.toml` with the real Python compiler into
/// a unique path under `std::env::temp_dir()`.
fn compile_hello() -> CompiledHello {
    let manifest_toml = Path::new(env!("CARGO_MANIFEST_DIR")).join("manifest.toml");
    let out = temp_out("compile");
    let output = Command::new("python3")
        .arg("-I")
        .arg(manifest_compile_py())
        .arg("--compile")
        .arg(&manifest_toml)
        .arg("--out")
        .arg(&out)
        .output()
        .expect("python3 -I tools/scripts/manifest_compile.py runs");
    assert!(
        output.status.success(),
        "manifest_compile failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = std::fs::read(&out).expect("compiled record readable");
    CompiledHello {
        bytes,
        path: out.clone(),
        _guard: TempFile(out),
    }
}

/// The compiler, the loader and the borrowed view agree on every field of the
/// compiled hello record.
#[test]
fn compiled_manifest_loads_and_matches_its_source() {
    let hello = compile_hello();
    let buf = ManifestBuf::from_bytes(hello.bytes).expect("compiled record validates");
    let manifest = buf.decode();

    assert_eq!(manifest.name(), "hello");
    assert_eq!(manifest.program(), "soliton-hello");
    assert_eq!(manifest.isolation(), IsolationProfile::Isolated);
    assert_eq!(manifest.restart_policy(), RestartPolicy::OnFault);
    let header = manifest.header();
    assert_eq!(header.max_restarts, 3);
    assert_eq!(header.budget_window_ms, 60_000);
    assert_eq!(header.backoff_ms, 100);
    assert_eq!(manifest.provides().get(0), Some("hello.greet"));
    assert!(manifest.needs().is_empty());
    assert!(manifest.bind().is_empty());
    assert_eq!(manifest.state_schema(), "soliton.hello.v1");
}

/// The staged `soliton-hello` binary boots from the compiled manifest with
/// `--manifest/--seed/--commit` and reproduces its output for the same flags.
#[test]
fn soliton_hello_binary_boots_from_the_compiled_manifest() {
    let hello = compile_hello();
    let exe = env!("CARGO_BIN_EXE_soliton-hello");

    let run = || {
        Command::new(exe)
            .arg("--manifest")
            .arg(&hello.path)
            .arg("--seed")
            .arg("1")
            .arg("--commit")
            .arg("126716f")
            .output()
            .expect("soliton-hello runs")
    };
    let first = run();
    let second = run();

    assert!(
        first.status.success(),
        "soliton-hello exited {:?}: {}",
        first.status.code(),
        String::from_utf8_lossy(&first.stderr)
    );
    let stdout = String::from_utf8_lossy(&first.stdout);
    assert!(
        stdout.contains("hello.greet"),
        "endpoint in output: {stdout}"
    );
    assert!(
        stdout.contains("Hello, Soliton!"),
        "greeting in output: {stdout}"
    );
    assert!(
        stdout.contains("soliton.hello.v1"),
        "schema id in output: {stdout}"
    );
    assert!(
        stdout.contains("connected"),
        "client connect in output: {stdout}"
    );
    assert!(stdout.contains("retired"), "lifecycle completes: {stdout}");

    // (seed, commit) reproduces the run byte-for-byte (invariant I6).
    assert_eq!(
        first.stdout, second.stdout,
        "same --seed/--commit must reproduce the same output"
    );

    // A different seed diverges deterministically.
    let third = Command::new(exe)
        .arg("--manifest")
        .arg(&hello.path)
        .arg("--seed")
        .arg("2")
        .arg("--commit")
        .arg("126716f")
        .output()
        .expect("soliton-hello runs");
    assert_ne!(first.stdout, third.stdout, "a different seed must diverge");

    // Missing flags are a structured refusal (exit 1), not a silent default.
    let bad = Command::new(exe)
        .arg("--manifest")
        .arg(&hello.path)
        .output()
        .expect("runs");
    assert_eq!(bad.status.code(), Some(1));
}

/// The full SDK flow over the host backend, end to end: place, bootstrap,
/// publish endpoint + state tree, client connect, version negotiation,
/// quiesce, retire — all driven by `(seed, commit)`.
#[test]
fn hello_bootstraps_publishes_connects_and_retires() {
    let hello = compile_hello();
    let buf = ManifestBuf::from_bytes(hello.bytes).expect("compiled record");
    let manifest = buf.decode();

    let backend = HostBackend::new();
    let mut env = DeterministicEnv::new(0xFEED, "126716f");
    let mut place = Place::new(buf.identity(), &manifest);
    let grants: Vec<AnyHandle> = Vec::new();

    let mut component =
        Component::bootstrap(&mut place, &backend, manifest, &mut env, grants).expect("bootstrap");
    assert_eq!(place.epoch(), 1);
    assert_eq!(component.handles().grants().len(), 0);

    let endpoint = component
        .publish_endpoint(&mut place, &backend, 0)
        .expect("publish hello.greet");
    assert_eq!(component.endpoint_name(0), Some("hello.greet"));

    let tree = hello::run(&manifest, &mut env).expect("hello runs");
    component.publish_state(tree).expect("state published");
    let published = component.state().expect("tree present");
    assert_eq!(published.id(), "soliton.hello.v1");
    assert_eq!(
        published.get("greeting"),
        Some(&StateValue::Str("Hello, Soliton!".to_owned()))
    );

    // A client holding the durable ticket connects — and closes its own
    // connection when done.
    let mut ticket = Endpoint::new(*endpoint.place());
    let channel = place
        .connect(&backend, &mut ticket)
        .expect("connect")
        .expect("occupant live");
    channel.close(&backend).expect("client closes its channel");

    // Version negotiation with a peer one step ahead still agrees.
    let ours = VersionRange::new(1, 2).expect("range");
    let peer = VersionRange::new(1, 3).expect("range");
    let agreed = ours.negotiate(peer).expect("overlap");
    assert_eq!((agreed.floor(), agreed.ceiling()), (1, 2));

    component.declare_quiescence().expect("quiesce");
    component.retire(&mut place, &backend).expect("retire");
    assert_eq!(place.state(), PlaceState::Empty);
    assert_eq!(
        backend.live_handles(),
        0,
        "retirement closed every handle the SDK minted"
    );
}
