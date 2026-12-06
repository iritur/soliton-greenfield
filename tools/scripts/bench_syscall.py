#!/usr/bin/env -S python3 -I
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Soliton ↔ Linux syscall round-trip comparison (one command).

The first number of the efficiency-gate program (M1: null handle
operation within 2× Linux). Both sides measure the cheapest complete
boundary crossing in TSC cycles on the same machine, so the TSC
frequency cancels out of the ratio:

- Linux: `perf stat -e cycles` around a tight `getpid` loop
  (soliton-bench's getpid_loop) → total cycles ÷ iterations.
- Soliton: the bench guest (script 11 of the guest wave) loops a
  forged-handle refusal through the real syscall/sysret entry and
  prints its per-call cycle distribution on serial.

The Soliton run is the same automated boot the T3 gate uses. KVM is
required — TCG is emulation, ~10–100× off, and comparing against it
would be dishonest (loud refusal, per the missing-tool rule).

Usage:
  python3 -I tools/scripts/bench_syscall.py [--samples 512] [--keep-image]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
HOST_ITERATIONS: Final = 200_000
# The boot prints the stats as separate serial lines (`  |   min=…` etc.),
# each prefixed by the harness's `  | ` gutter.
BENCH_HEADER: Final = "syscall bench (cycles): n="
BENCH_KEYS: Final = ("min", "p50", "p90", "p99", "max", "mean")


def parse_bench(serial: str) -> dict[str, int] | None:
    """Extracts the bench table from boot serial output, or None."""
    keys = iter(BENCH_KEYS)
    stats: dict[str, int] = {}
    seen_header = False
    for line in serial.splitlines():
        stripped = line.strip().lstrip("|").strip()
        if not seen_header:
            if stripped.startswith(BENCH_HEADER):
                seen_header = True
                stats["n"] = int(stripped[len(BENCH_HEADER) :])
            continue
        key = next(keys)
        if not stripped.startswith(f"{key}="):
            return None
        stats[key] = int(stripped[len(key) + 1 :])
        if key == BENCH_KEYS[-1]:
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


def linux_cycles(iterations: int) -> tuple[bool, float | None, str]:
    """Mean TSC cycles per getpid syscall via `perf stat`."""
    bin_build = run(["cargo", "build", "--release", "-p", "soliton-bench", "--bin", "getpid_loop"])
    if bin_build.returncode != 0:
        return False, None, f"getpid_loop build failed: {bin_build.stderr.decode()[-300:]}"
    res = run(
        [
            "perf", "stat", "-e", "cycles", "-x", ",",
            "--", str(REPO_ROOT / "target/release/getpid_loop"), str(iterations),
        ]
    )
    if res.returncode != 0:
        return False, None, f"perf stat failed: {res.stderr.decode()[-300:]}"
    # -x, machine-readable line: `<count>,,cycles,<unit>,...`
    # Plain `cycles` (user+kernel): `cycles:u` excludes the kernel half
    # of the syscall — the very cycles being measured.
    for line in res.stderr.decode().splitlines():
        parts = line.split(",")
        # -x, shape: `<count>,<unit>,cycles,...` — the unit field is empty
        # for cycles, so the event name sits at index 2.
        if len(parts) >= 3 and parts[2] == "cycles":
            try:
                total = float(parts[0])
            except ValueError:
                continue
            return True, total / iterations, ""
    return False, None, "perf produced no cycles count (permissions? kernel.perf_event_paranoid)"


def soliton_stats() -> tuple[bool, dict[str, int] | None, str]:
    """Build the release image and boot the bench guest under KVM."""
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
            "--expect", "syscall bench (cycles)", "--timeout", "120",
        ],
        timeout_s=300,
    )
    serial = boot.stdout.decode(errors="replace")
    if "M1 boots ok" not in serial:
        tail = serial.strip().splitlines()[-4:]
        return False, None, " | ".join(line.strip() for line in tail)
    stats = parse_bench(serial)
    if stats is None:
        return False, None, "the bench table never reached serial"
    return True, stats, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=512, help="guest sample count (default 512)")
    parser.add_argument(
        "--keep-image", action="store_true", help="reuse build/images without rebuilding"
    )
    args = parser.parse_args()
    if args.samples != 512:
        warn("--samples is fixed by the payload build (512); the flag is accepted but unused")

    ok, reason = kvm_available()
    if not ok:
        warn(reason)
        return 2
    ok, reason = perf_available()
    if not ok:
        warn(reason)
        return 2

    if not args.keep_image:
        pass  # soliton_stats() builds the release image itself.

    print("== Linux (host, same machine) ==")
    ok, per_call, reason = linux_cycles(HOST_ITERATIONS)
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    print(f"getpid raw syscall: {per_call:.0f} cycles/call (mean of {HOST_ITERATIONS})")

    print("== Soliton (minimal kernel, KVM guest) ==")
    ok, stats, reason = soliton_stats()
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    assert stats is not None
    print(
        f"refused handle_close through syscall/sysret: "
        f"min={stats['min']} p50={stats['p50']} p90={stats['p90']} "
        f"p99={stats['p99']} max={stats['max']} mean={stats['mean']} "
        f"cycles (n={stats['n']})"
    )

    print("== Comparison (cycles, same machine) ==")
    ratio = stats["mean"] / per_call
    gate = 2.0  # M1: null handle operation within 2× Linux
    print(f"Soliton mean / Linux mean = {ratio:.2f}× (M1 budget: within {gate:.0f}×)")
    verdict = "WITHIN the M1 budget" if ratio <= gate else "OVER the M1 budget"
    print(f"{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
