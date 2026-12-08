// SPDX-License-Identifier: Apache-2.0 OR MIT
//! A Linux pipe ping-pong for `perf stat` cycle counting.
//!
//! The parent spawns `pipe_pingpong --echo` as a child and exchanges one
//! 8-byte message per round trip through the child's piped stdin/stdout:
//! the parent writes, blocks on the reply read, and the child's echo
//! loop wakes to answer. Each round trip is two `write`/`read` syscalls
//! plus the kernel's pipe wakeup and context switch — the cheapest
//! kernel IPC primitive (a pipe writes into an existing page buffer; a
//! Unix socketpair would allocate an SKB per message and inflate the
//! baseline several-fold). That is the same shape as Soliton's IPC run
//! (one `port_queue` + one parked `port_wait` crossing the scheduler's
//! park/wake between two tasks), measured the same way: `perf stat -e
//! cycles` around the whole tree, cycles-per-round-trip = total ÷
//! iterations. Run under `taskset -c <cpu>` so both ends time-share one
//! core — Soliton's tasks share its single BSP the same way.
//!
//! Pure safe code: sol-bench forbids `unsafe` (workspace `-F
//! unsafe-code`), and pipes need none.

use std::hint::black_box;
use std::io::{Read, Write};
use std::process::{Command, ExitCode, Stdio};
use std::time::Instant;

/// The echo child: read one message, write it back, until stdin closes.
fn echo_loop() -> ExitCode {
    let mut buf = [0u8; 8];
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut sin = stdin.lock();
    let mut sout = stdout.lock();
    loop {
        match sin.read_exact(&mut buf) {
            Ok(()) => {}
            Err(_) => return ExitCode::SUCCESS, // parent closed the pipe: done
        }
        if sout.write_all(&buf).is_err() {
            return ExitCode::FAILURE;
        }
        // Stdout over a pipe is a LineWriter: 8 raw bytes carry no
        // newline and would sit in the buffer forever (the parent blocks
        // on the reply). Flush is one write syscall — the reply's cost.
        if sout.flush().is_err() {
            return ExitCode::FAILURE;
        }
        black_box(buf);
    }
}

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("--echo") {
        return echo_loop();
    }
    let iterations: u64 = match std::env::args().nth(1).and_then(|a| a.parse().ok()) {
        Some(n) if n > 0 => n,
        _ => {
            eprintln!("usage: pipe_pingpong <iterations>");
            return ExitCode::FAILURE;
        }
    };
    let self_exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("current_exe failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut child = match Command::new(self_exe)
        .arg("--echo")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("spawn failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let Some(mut sin) = child.stdin.take() else {
        eprintln!("child stdin missing");
        return ExitCode::FAILURE;
    };
    let Some(mut sout) = child.stdout.take() else {
        eprintln!("child stdout missing");
        return ExitCode::FAILURE;
    };
    let mut buf = [0u8; 8];
    let mut trips: Vec<u64> = Vec::with_capacity(iterations as usize);
    for i in 0..iterations {
        // One message out, one reply back: a full round trip, timed.
        let start = Instant::now();
        if sin.write_all(&(i as u64).to_ne_bytes()).is_err() {
            return ExitCode::FAILURE;
        }
        if sout.read_exact(&mut buf).is_err() {
            return ExitCode::FAILURE;
        }
        let elapsed = start.elapsed();
        black_box(buf);
        trips.push(elapsed.as_nanos() as u64);
    }
    drop(sin); // close the pipe: the echo child sees EOF and exits
    let _ = child.wait();
    println!("{iterations}");
    // The tail distribution (nearest-rank percentiles, ns): the
    // schbench-style wakeup-latency shape the scheduler gate compares.
    trips.sort_unstable();
    let pick = |q: f64| -> u64 {
        let idx = ((trips.len() as f64) * q).ceil() as usize;
        trips[(idx.clamp(1, trips.len()) - 1).min(trips.len() - 1)]
    };
    let total: u64 = trips.iter().sum();
    println!(
        "pipe tail ns: mean={} p50={} p90={} p99={} max={}",
        total / trips.len() as u64,
        pick(0.50),
        pick(0.90),
        pick(0.99),
        trips[trips.len() - 1],
    );
    ExitCode::SUCCESS
}
