// SPDX-License-Identifier: Apache-2.0 OR MIT
//! A tight Linux `getpid` loop for `perf stat` cycle counting.
//!
//! `perf stat -e cycles:u -- getpid_loop <iterations>` yields the total
//! cycles of the process; cycles-per-syscall = total ÷ iterations. The
//! loop body is two instructions of overhead around the syscall — the
//! same boundary crossing the Soliton bench guest makes through its
//! forged-handle refusal. Pure safe code: sol-bench forbids `unsafe`
//! (workspace `-F unsafe-code`), and a syscall needs none.

use std::hint::black_box;
use std::process::ExitCode;

fn main() -> ExitCode {
    let iterations: u64 = match std::env::args().nth(1).and_then(|a| a.parse().ok()) {
        Some(n) if n > 0 => n,
        _ => {
            eprintln!("usage: getpid_loop <iterations>");
            return ExitCode::FAILURE;
        }
    };
    for i in 0..iterations {
        black_box(std::process::id());
        black_box(i);
    }
    println!("{iterations}");
    ExitCode::SUCCESS
}
