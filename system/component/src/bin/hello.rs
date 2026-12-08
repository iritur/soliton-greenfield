// SPDX-License-Identifier: Apache-2.0 OR MIT
//! `soliton-hello` — the staged M1.5 "hello" component binary.
//!
//! **M1.5 staging note (temporary).** See `src/hello.rs` for why this binary
//! lives inside the sol-component crate for now.
//!
//! The binary exercises the whole SDK on the host backend: load the compiled
//! manifest (`--manifest`, produced by `tools/scripts/manifest_compile.py`),
//! build the injected `Env` from `(--seed, --commit)`, bootstrap a component
//! on its place, publish its endpoint and state tree, connect a client,
//! negotiate the ABI version, then declare quiescence and retire. All run
//! observations go through `Env` (invariant I6): the same flags reproduce the
//! same output.
//!
//! ```text
//! python3 -I tools/scripts/manifest_compile.py \
//!     --compile system/component/manifest.toml --out /tmp/hello.solm
//! target/debug/soliton-hello --manifest /tmp/hello.solm --seed 1 --commit head
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use sol_abi::{ARGUMENT_INVALID_FIELD, SolError};
use sol_component::hello;
use sol_component::manifest::ManifestBuf;
use sol_component::place::{Component, Endpoint, Place};
use sol_component::state::StateValue;
use sol_component::version::VersionRange;
use sol_runtime::{AnyHandle, DeterministicEnv, HostBackend};

struct Args {
    manifest: PathBuf,
    seed: u64,
    commit: String,
}

/// Parse `--manifest <path> --seed <u64> --commit <str>`; anything else is a
/// usage error (exit 2), never a silent default.
fn parse_args() -> Result<Args, String> {
    let mut manifest = None;
    let mut seed = None;
    let mut commit = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--manifest" => manifest = Some(it.next().ok_or("--manifest needs a path")?),
            "--seed" => {
                let raw = it.next().ok_or("--seed needs a u64")?;
                seed = Some(
                    raw.parse::<u64>()
                        .map_err(|_| format!("--seed {raw} is not a u64"))?,
                );
            }
            "--commit" => commit = Some(it.next().ok_or("--commit needs a string")?),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(Args {
        manifest: PathBuf::from(manifest.ok_or("missing --manifest <path>")?),
        seed: seed.ok_or("missing --seed <u64>")?,
        commit: commit.ok_or("missing --commit <str>")?,
    })
}

/// Render one state value the way diagnostics read it (the test oracle reads
/// the same answer through `StateTree::snapshot`).
fn render(value: &StateValue) -> String {
    match value {
        StateValue::Bool(b) => b.to_string(),
        StateValue::U64(n) => n.to_string(),
        StateValue::I64(n) => n.to_string(),
        StateValue::Str(s) => format!("{s:?}"),
        StateValue::Bytes(b) => format!("{b:?}"),
    }
}

fn real_main() -> Result<(), SolError> {
    let args = parse_args().map_err(|usage| {
        eprintln!("usage: soliton-hello --manifest <compiled.solm> --seed <u64> --commit <str>");
        eprintln!("{usage}");
        // Argument parsing problems are ARGUMENT domain, detail 0.
        ARGUMENT_INVALID_FIELD.with_detail(0)
    })?;

    let buf = ManifestBuf::from_path(&args.manifest)?;
    let manifest = buf.decode();
    let mut env = DeterministicEnv::new(args.seed, args.commit);

    // The component body, deterministic: same (seed, commit) -> same tree.
    let tree = hello::run(&manifest, &mut env)?;

    println!(
        "soliton-hello: {} (program {}, isolation {:?}, epoch pending)",
        manifest.name(),
        manifest.program(),
        manifest.isolation(),
    );
    println!(
        "state tree {} @ seq {} ({} fields):",
        tree.id(),
        tree.seq(),
        tree.schema().fields().len()
    );
    for (name, value) in tree.snapshot() {
        println!("  {name} = {}", render(value));
    }

    // The full lifecycle on the host backend: place, bootstrap, publish,
    // connect, negotiate, quiesce, retire.
    let backend = HostBackend::new();
    let mut place = Place::new(buf.identity(), &manifest);
    let grants: Vec<AnyHandle> = Vec::new();
    let mut component = Component::bootstrap(&mut place, &backend, manifest, &mut env, grants)?;
    let epoch = component.epoch();
    let endpoint = component.publish_endpoint(&mut place, &backend, 0)?;
    component.publish_state(tree)?;

    // A client connects through the durable endpoint ticket and negotiates
    // the ABI version (floor/ceiling; nobody demands equality).
    let mut client = Endpoint::new(*endpoint.place());
    let connected = place.connect(&backend, &mut client)?;
    let agreed = VersionRange::new(1, 2)?.negotiate(VersionRange::new(1, 3)?)?;

    println!(
        "endpoint {} (provides[0]) published; client connect: {}",
        hello::ENDPOINT_NAME,
        if connected.is_some() {
            "connected"
        } else {
            "pending"
        },
    );
    println!(
        "version negotiated: [{}, {}]",
        agreed.floor(),
        agreed.ceiling()
    );

    component.declare_quiescence()?;
    component.retire(&mut place, &backend)?;
    println!("quiescent, retired; place alive (epoch {epoch})");
    Ok(())
}

fn main() -> ExitCode {
    match real_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            // ADR-026: the error is the structured 8-byte value; the detail
            // word travels with it.
            eprintln!(
                "soliton-hello: error domain={} code={} detail={}",
                err.domain, err.code, err.detail
            );
            ExitCode::FAILURE
        }
    }
}
