#!/usr/bin/env -S python3 -I
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Soliton ↔ Linux IPC round-trip comparison (one command).

The second number of the efficiency-gate program (M1: IPC round trip
within 2× Linux — the roadmap's named budget). Both sides measure a
full ping-pong round trip in TSC cycles on the same machine, so the
TSC frequency cancels out of the ratio:

- Linux: `perf stat -e cycles` around a PIPE ping-pong
  (soliton-bench's pipe_pingpong spawns an echo child over piped
  stdin/stdout: write, block, wake, reply — two syscalls + pipe wakeup
  and context switch per round trip) → total cycles ÷ iterations. The
  cheapest kernel IPC primitive on purpose: a Unix socketpair allocates
  an SKB per message and would inflate the baseline several-fold.
- Soliton: the IPC run (script 12 of the guest wave) — two tasks over
  two crossed ports; the prober brackets each `port_queue` + parked
  `port_wait` round trip and prints its per-trip cycle distribution on
  serial. One round trip = two park/wake switches.

The Soliton run is the same automated boot the T3 gate uses. KVM is
required — TCG is emulation, ~10–100× off, and comparing against it
would be dishonest (loud refusal, per the missing-tool rule). Caveat
kept honest in the output: Soliton's tasks carry per-task page tables
(a CR3 load + TLB flush per switch — no PCID policy yet), Linux's
threads share one address space.

Usage:
  python3 -I tools/scripts/bench_ipc.py [--iterations 100000]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
HOST_ITERATIONS: Final = 100_000
# The boot prints the stats as separate serial lines, each prefixed by
# the harness's gutter.
IPC_HEADER: Final = "sched ipc round trip (cycles): n="
IPC_KEYS: Final = ("min", "p50", "p90", "p99", "max", "mean")


def parse_ipc(serial: str) -> dict[str, int] | None:
    """Extracts the IPC round-trip table from boot serial output, or None."""
    keys = iter(IPC_KEYS)
    stats: dict[str, int] = {}
    seen_header = False
    for line in serial.splitlines():
        stripped = line.strip().lstrip("|").strip()
        if not seen_header:
            if stripped.startswith(IPC_HEADER):
                seen_header = True
                stats["n"] = int(stripped[len(IPC_HEADER) :])
            continue
        key = next(keys)
        if not stripped.startswith(f"{key}="):
            return None
        stats[key] = int(stripped[len(key) + 1 :])
        if key == IPC_KEYS[-1]:
            return stats
    return None


def run(cmd: list[str], timeout_s: int | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, check=False, timeout=timeout_s)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


def perf_available() -> tuple[bool, str]:
    res = run(["perf", "--version"])
    if res.returncode != 0:
        return False, (
            "perf is not available (install: pacman -S perf, or the distro "
            "linux-tools package). It counts TSC cycles for the Linux side."
        )
    return True, ""


def kvm_available() -> tuple[bool, str]:
    if not Path("/dev/kvm").exists():
        return False, (
            "/dev/kvm does not exist — KVM acceleration is unavailable. "
            "Speed comparisons are dishonest under TCG emulation "
            "(~10–100× off); install the kvm module / enable VT-x or AMD-V."
        )
    return True, ""


def linux_cycles(iterations: int, cpu: int) -> tuple[bool, float | None, str]:
    """Mean TSC cycles per pipe round trip via `perf stat`.

    Both ends pin to ONE core (`taskset`): Soliton's two tasks
    time-share a single BSP core, so the honest baseline time-shares
    the parent and its echo child the same way — unpinned, scheduler
    migrations add thousands of cycles of noise per round trip.
    """
    bin_build = run(["cargo", "build", "--release", "-p", "soliton-bench", "--bin", "pipe_pingpong"])
    if bin_build.returncode != 0:
        return False, None, f"pipe_pingpong build failed: {bin_build.stderr.decode()[-300:]}"
    pin = ["taskset", "-c", str(cpu)] if shutil.which("taskset") else []
    if not pin:
        warn("taskset is not available (util-linux) — the threads run unpinned, "
             "and migrations will inflate the baseline")
    res = run(
        [
            *pin,
            "perf", "stat", "-e", "cycles", "-x", ",",
            "--", str(REPO_ROOT / "target/release/pipe_pingpong"), str(iterations),
        ]
    )
    if res.returncode != 0:
        return False, None, f"perf stat failed: {res.stderr.decode()[-300:]}"
    # -x, machine-readable line: `<count>,<unit>,cycles,...` — the unit
    # field is empty for cycles, so the event name sits at index 2.
    # Plain `cycles` (user+kernel): the kernel half of the wakeup path is
    # the very cycles being measured.
    for line in res.stderr.decode().splitlines():
        parts = line.split(",")
        if len(parts) >= 3 and parts[2] == "cycles":
            try:
                total = float(parts[0])
            except ValueError:
                continue
            return True, total / iterations, ""
    return False, None, "perf produced no cycles count (permissions? kernel.perf_event_paranoid)"


def soliton_stats() -> tuple[bool, dict[str, int] | None, str]:
    """Build the release image and boot the IPC run under KVM."""
    build = run(
        [
            sys.executable, "-I", "tools/scripts/build.py",
            "--profile", "minimal", "--images", "img", "--qemu-exit", "--release", "--yes",
        ],
        timeout_s=600,
    )
    if build.returncode != 0:
        return False, None, f"kernel build failed: {build.stderr.decode()[-300:]}"
    boot = run(
        [
            sys.executable, "-I", "tools/scripts/run.py",
            "--profile", "minimal", "--format", "img", "--smoke",
            "--accel", "kvm", "--expect", "M1 boots ok",
            "--expect", "sched ipc round trip (cycles)", "--timeout", "120",
        ],
        timeout_s=300,
    )
    serial = boot.stdout.decode(errors="replace")
    if "M1 boots ok" not in serial:
        tail = serial.strip().splitlines()[-4:]
        return False, None, " | ".join(line.strip() for line in tail)
    stats = parse_ipc(serial)
    if stats is None:
        return False, None, "the IPC table never reached serial"
    return True, stats, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--iterations", type=int, default=HOST_ITERATIONS,
        help=f"host ping-pong iteration count (default {HOST_ITERATIONS})",
    )
    parser.add_argument(
        "--cpu", type=int, default=0,
        help="core both ping-pong threads pin to (default 0)",
    )
    args = parser.parse_args()

    ok, reason = kvm_available()
    if not ok:
        warn(reason)
        return 2
    ok, reason = perf_available()
    if not ok:
        warn(reason)
        return 2

    print("== Linux (host, same machine, one core) ==")
    ok, per_trip, reason = linux_cycles(args.iterations, args.cpu)
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    print(f"pipe ping-pong (echo child): {per_trip:.0f} cycles/round trip (mean of {args.iterations})")

    print("== Soliton (minimal kernel, KVM guest) ==")
    ok, stats, reason = soliton_stats()
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    assert stats is not None
    print(
        f"port_queue + parked port_wait across two tasks: "
        f"min={stats['min']} p50={stats['p50']} p90={stats['p90']} "
        f"p99={stats['p99']} max={stats['max']} mean={stats['mean']} "
        f"cycles (n={stats['n']})"
    )

    print("== Comparison (cycles, same machine) ==")
    ratio = stats["mean"] / per_trip
    gate = 2.0  # M1: IPC round trip within 2× Linux
    print(f"Soliton mean / Linux mean = {ratio:.2f}× (M1 budget: within {gate:.0f}×)")
    print(
        "caveat: Soliton switches CR3 per task (no PCID policy yet — two "
        "TLB flushes per round trip); Linux's threads share one address space."
    )
    verdict = "WITHIN the M1 budget" if ratio <= gate else "OVER the M1 budget"
    print(f"{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
