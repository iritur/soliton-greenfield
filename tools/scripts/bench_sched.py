#!/usr/bin/env -S python3 -I
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Soliton ↔ Linux scheduler tail-latency comparison (M1.4's exit gate).

schbench-style: both sides measure wakeup-to-run round-trip latencies
under a real ping-pong load and compare the TAIL (p99), not the mean.
Same machine, KVM only — TCG is emulation and dishonest (loud refusal).

- Linux: pipe_pingpong (echo child over piped stdin/stdout, one core)
  samples every round trip with CLOCK_MONOTONIC and prints ns
  percentiles; perf stat runs alongside for the TSC frequency.
- Soliton: the IPC run's serial table (cycle deltas per park/wake round
  trip across the two CPUs). Cycles convert to ns via the TSC frequency
  derived from the Linux run (perf cycles per trip ÷ the bin's mean ns).

Budget: scheduler p99 within 3× Linux (M1.4's exit criterion).

Usage:
  python3 -I tools/scripts/bench_sched.py [--iterations 100000] [--cpu 0]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
HOST_ITERATIONS: Final = 100_000
TAIL_HEADER: Final = "pipe tail ns:"
IPC_HEADER: Final = "sched ipc round trip (cycles): n="
IPC_KEYS: Final = ("min", "p50", "p90", "p99", "max", "mean")
TAIL_KEYS: Final = ("mean", "p50", "p90", "p99", "max")


def parse_kv_table(text: str, header: str, keys) -> dict[str, int] | None:
    """Finds `header` in the text and extracts every key=<int> pair from
    the header line plus the lines that follow — the Linux bin prints its
    tail on one line, the guest table uses one key per line."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lstrip("|").strip().startswith(header):
            start = i
            break
    if start is None:
        return None
    window = "\n".join(lines[start : start + 8])
    stats: dict[str, int] = {}
    for key in keys:
        m = re.search(rf"{key}=(\d+)", window)
        if m is None:
            return None
        stats[key] = int(m.group(1))
    return stats


def run(cmd: list[str], timeout_s: int | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, check=False, timeout=timeout_s)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr)


def kvm_available() -> tuple[bool, str]:
    if not Path("/dev/kvm").exists():
        return False, (
            "/dev/kvm does not exist — KVM acceleration is unavailable. "
            "Speed comparisons are dishonest under TCG emulation; "
            "install the kvm module / enable VT-x or AMD-V."
        )
    return True, ""


def linux_tail(iterations: int, cpu: int) -> tuple[bool, dict[str, int], float | None, str]:
    """The Linux side: ns percentiles from the bin + the TSC frequency
    (perf cycles per trip ÷ the bin's own mean ns per trip)."""
    bin_build = run(["cargo", "build", "--release", "-p", "soliton-bench", "--bin", "pipe_pingpong"])
    if bin_build.returncode != 0:
        return False, {}, None, f"pipe_pingpong build failed: {bin_build.stderr.decode()[-300:]}"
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
        return False, {}, None, f"perf stat failed: {res.stderr.decode()[-300:]}"
    tail = parse_kv_table(res.stdout.decode(), TAIL_HEADER, TAIL_KEYS)
    if tail is None:
        return False, {}, None, "the bin's tail line never appeared"
    total_cycles: float | None = None
    for line in res.stderr.decode().splitlines():
        parts = line.split(",")
        if len(parts) >= 3 and parts[2] == "cycles":
            try:
                total_cycles = float(parts[0])
            except ValueError:
                continue
    if total_cycles is None:
        return False, tail, None, "perf produced no cycles count (permissions? kernel.perf_event_paranoid)"
    mean_cycles = total_cycles / iterations
    freq = mean_cycles / tail["mean"] if tail["mean"] > 0 else None
    if freq is None:
        return False, tail, None, "no TSC frequency derivable"
    return True, tail, freq, ""


def soliton_cycles() -> tuple[bool, dict[str, int], str]:
    """Build the debug image, boot the wave, parse the IPC cycle table.

    The serial goes to a file: the harness's stdin is /dev/null, and
    QEMU's stdio serial mux quits on EOF."""
    build = run(
        [
            sys.executable, "-I", "tools/scripts/build.py",
            "--profile", "debug", "--images", "vvfat", "--qemu-exit", "--release", "--yes",
        ],
        timeout_s=600,
    )
    if build.returncode != 0:
        return False, {}, f"kernel build failed: {build.stderr.decode()[-300:]}"
    serial_path = "/tmp/soliton-bench-sched-serial.log"
    run(
        [
            sys.executable, "-I", "tools/scripts/run.py",
            "--profile", "debug", "--format", "vvfat",
            "--accel", "kvm", "--timeout", "120", "--display", "none",
            "--serial", f"file:{serial_path}",
        ],
        timeout_s=300,
    )
    try:
        serial = Path(serial_path).read_text(errors="replace")
    except OSError as e:
        return False, {}, f"serial log unreadable: {e!r}"
    if "M1 boots ok" not in serial:
        tail = serial.strip().splitlines()[-4:]
        return False, {}, " | ".join(line.strip() for line in tail)
    stats = parse_kv_table(serial, IPC_HEADER, IPC_KEYS)
    if stats is None:
        return False, {}, "the IPC cycle table never reached serial"
    return True, stats, ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=HOST_ITERATIONS)
    parser.add_argument("--cpu", type=int, default=0)
    args = parser.parse_args()

    ok, reason = kvm_available()
    if not ok:
        warn(reason)
        return 2

    print("== Linux (host, same machine, one core) ==")
    ok, ltail, freq, reason = linux_tail(args.iterations, args.cpu)
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    print(
        f"pipe ping-pong tail ns: mean={ltail['mean']} p50={ltail['p50']} "
        f"p90={ltail['p90']} p99={ltail['p99']} max={ltail['max']} "
        f"(TSC ≈ {freq:.1f} cycles/ns)"
    )

    print("== Soliton (debug kernel, KVM guest, two CPUs) ==")
    ok, scyc, reason = soliton_cycles()
    if not ok:
        print(f"FAILED: {reason}")
        return 1
    conv = {k: round(v / freq) for k, v in scyc.items()}
    print(
        f"park/wake round trip tail ns: mean={round(scyc['mean'] / freq)} "
        f"p50={conv['p50']} p90={conv['p90']} p99={conv['p99']} max={conv['max']} "
        f"(from cycles: p99={scyc['p99']})"
    )

    print("== Comparison (ns, same machine) ==")
    ratio = conv["p99"] / ltail["p99"] if ltail["p99"] else float("inf")
    gate = 3.0  # M1.4: schbench-style tail within 3× Linux
    print(f"Soliton p99 / Linux p99 = {ratio:.2f}× (M1.4 budget: within {gate:.0f}×)")
    verdict = "WITHIN the M1.4 budget" if ratio <= gate else "OVER the M1.4 budget"
    print(f"{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
