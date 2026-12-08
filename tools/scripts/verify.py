#!/usr/bin/env -S python3 -I
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""Authoritative Soliton verification runner & diff blast-radius classifier (ADR-024, ADR-025).

Single entry point for developers, AI agents, CI, and `.zcode/workflows/*.dwf.ts`:
  - Classifies `git diff --name-only <base>` per `docs/plan/22-dev-workflow.md` §4.
  - Executes T0 (<= 5 s), T1 (<= 30 s), T2 (1-3 min), or T3 (3-10 min) fail-fast.
  - Enforces `tools/no_skip.txt` so zero listed tests or policy checks can silently skip.

Usage:
  python3 -I tools/scripts/verify.py --tier 1
  python3 -I tools/scripts/verify.py --tier 2 --worktree ../soliton-wt/t1 --base main
  python3 -I tools/scripts/verify.py --classify --base main --json
  python3 -I tools/scripts/verify.py --selftest
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class DiffClassification(TypedDict):
    classes: list[str]
    touched_crates: list[str]
    needs_rust: bool
    needs_python: bool
    needs_kvm: bool
    security_review: bool
    min_tier: int


@dataclass
class CheckResult:
    name: str
    ok: bool
    elapsed_s: float
    detail: str


def resolve_worktree(raw: str | None) -> Path:
    if not raw:
        return REPO_ROOT
    cand = Path(raw).resolve(strict=True)
    parent = REPO_ROOT.parent.resolve()
    try:
        cand.relative_to(parent)
    except ValueError as exc:
        raise ValueError(f"worktree `{cand}` must live under `{parent}`") from exc
    if not (cand / "Cargo.toml").is_file():
        raise ValueError(f"`{cand}` is not a Soliton worktree (missing Cargo.toml)")
    return cand


def git_changed_paths(wt: Path, base: str) -> list[str]:
    revision = subprocess.run(
        ["/usr/bin/git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"],
        cwd=wt, shell=False, capture_output=True, text=True, check=True,
    ).stdout.strip()
    tracked = subprocess.run(
        ["/usr/bin/git", "diff", "--name-only", "--no-renames", "-z", revision, "--"],
        cwd=wt, shell=False, capture_output=True, text=True, check=True,
    ).stdout
    untracked = subprocess.run(
        ["/usr/bin/git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=wt, shell=False, capture_output=True, text=True, check=True,
    ).stdout
    return sorted({p for p in (tracked + untracked).split("\0") if p})


# Ring blast radius (roadmap 1.7): the SPSC wire protocol and its kernel-side
# policy earn the exhaustive instruments — loom enumerates interleavings of the
# real accessors, Miri checks Tree Borrows over the atomics, herd7 pins the
# abstracted C11 ordering litmus.
RING_LITMUS_PATHS: frozenset[str] = frozenset(
    {"kernel/abi/src/wire.rs", "kernel/core/src/ipc/ring.rs"}
)


def pinned_nightly(wt: Path) -> str:
    """The repo-pinned nightly from tools/toolchain-pins.toml ([rust] nightly)."""
    import tomllib

    pins = wt / "tools" / "toolchain-pins.toml"
    try:
        with pins.open("rb") as handle:
            return tomllib.load(handle)["rust"]["nightly"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "nightly-2026-11-30"


def miri_available(nightly: str) -> bool:
    """The pinned nightly carries the Miri component (matches xtask doctor)."""
    toolchains = Path.home() / ".rustup" / "toolchains"
    return any(
        (toolchain / "bin" / "cargo-miri").is_file()
        for toolchain in toolchains.glob(f"{nightly}-*")
    )


def needs_security_review(paths: list[str]) -> bool:
    boundaries = (
        "kernel/abi/", "kernel/arch/", "kernel/core/", "kernel/mem/",
        "system/runtime/", "system/component/", "system/drivers/",
        "system/services/boot/", "system/services/pkg/", "system/services/policy/",
        "system/services/storage/", "system/services/net/",
        ".github/workflows/", ".zcode/hooks/", ".zcode/workflows/", ".cargo/",
    )
    policy = {"Cargo.lock", "rust-toolchain.toml", "tools/deny.toml", "tools/toolchain-pins.toml",
              "tools/setup-platforms.toml", ".zcode/config.json", "tools/scripts/setup.py", "tools/scripts/image.py"}
    return any(p in policy or p.startswith(boundaries) or
               (p == "Cargo.toml" or p.endswith(("/Cargo.toml", "/manifest.toml"))) for p in paths)


def classify_diff(paths: list[str]) -> DiffClassification:
    classes: set[str] = set()
    touched_crates: set[str] = set()
    for p in paths:
        if p.startswith(("kernel/", "system/runtime/")):
            classes.add("kernel-abi")
        elif p.startswith("system/"):
            classes.add("system")
        elif p.startswith(("ui/", "apps/")):
            classes.add("ui")
        elif p in {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml"} or p.startswith(
            ("tools/xtask/", "tools/toolchain-pins.toml", "tools/deny.toml", "tools/no_skip.txt", ".zcode/", ".cargo/", ".github/")
        ):
            classes.add("policy-workspace")
        elif p.startswith("tools/scripts/") or p.endswith(".py"):
            classes.add("python-tooling")
        elif p.startswith("tools/"):
            classes.add("host-crate")
        elif p.startswith("docs/") or p.endswith(".md"):
            classes.add("docs-only")
        else:
            classes.add("policy-workspace")

        parts = p.split("/")
        if len(parts) >= 2 and parts[0] in {"kernel", "ui", "apps", "tools"}:
            if parts[1] not in {"profiles", "scripts"}:
                touched_crates.add(f"{parts[0]}/{parts[1]}")
        elif len(parts) >= 3 and parts[0] == "system" and parts[1] in {"drivers", "services"}:
            touched_crates.add(f"{parts[0]}/{parts[1]}/{parts[2]}")
        elif len(parts) >= 2 and parts[0] == "system":
            touched_crates.add(f"{parts[0]}/{parts[1]}")

    if not classes:
        classes.add("clean")

    docs_only = classes == {"docs-only"}
    needs_rust = not (classes <= {"docs-only", "python-tooling", "clean"})
    needs_kvm = bool(classes & {"kernel-abi", "system", "policy-workspace"})
    min_tier = 1 if docs_only else (3 if needs_kvm else 2)
    return {
        "classes": sorted(classes),
        "touched_crates": sorted(touched_crates),
        "needs_rust": needs_rust,
        "needs_python": bool(classes & {"python-tooling", "policy-workspace"}) or not docs_only,
        "needs_kvm": needs_kvm,
        "security_review": needs_security_review(paths),
        "min_tier": min_tier,
    }


def load_no_skip(wt: Path) -> list[str]:
    p = wt / "tools" / "no_skip.txt"
    if not p.is_file():
        return []
    entries: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            entries.append(line)
    return entries


CI_SCALAR_KEY_RE = re.compile(r"^\s*-?\s*(?:run|if|name)\s*:\s*(.+)$")


def check_ci_yaml_plain_scalars(wt: Path) -> list[str]:
    """Regression guard for the GitHub Actions `run:` plain-scalar `: ` YAML error.

    An unquoted YAML plain scalar may not contain `: ` (colon + space); GitHub rejects
    the whole workflow file ("Invalid workflow file"). Block (`>`/`|`) and quoted values
    are skipped.
    """
    problems: list[str] = []
    wf_dir = wt / ".github" / "workflows"
    if not wf_dir.is_dir():
        return problems
    for yml in sorted(wf_dir.glob("*.yml")):
        try:
            lines = yml.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for lineno, line in enumerate(lines, 1):
            m = CI_SCALAR_KEY_RE.match(line)
            if not m:
                continue
            val = m.group(1).strip()
            if val.startswith((">", "|", '"', "'", "[", "{")):
                continue
            if re.search(r":\s", val):
                problems.append(
                    f"{yml.relative_to(wt)}:{lineno}: plain YAML scalar contains ': ' — "
                    "quote the value or use a block scalar ('>-')"
                )
    return problems


def _bounded_run(
    cmd: list[str], *, cwd: Path, env: dict[str, str] | None, timeout_s: int
) -> subprocess.CompletedProcess[str]:
    """Run a child under a hard wall-clock bound and return rc=124 on expiry.

    A wedged child must become a NAMED red check inside the summary, not a
    job that sits in progress until GitHub's 6-hour default kills it (that
    exact zombie is why CI hung all of 2026-12-05)."""
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            env=env,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        tail = f"TIMEOUT after {timeout_s}s (host cwd={cwd.name}, cmd={' '.join(cmd[:3])}...)"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=124,
            stdout=_decode_text(exc.stdout),
            stderr=(f"{tail}\n" + _decode_text(exc.stderr)),
        )


def _decode_text(stream: object) -> str:
    """subprocess.TimeoutExpired hands back bytes/str depending on mode — normalize."""
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream or ""


def _run_py(
    wt: Path, rel_script: str, extra: list[str], timeout_s: int = 300
) -> subprocess.CompletedProcess[str]:
    script_path = (wt / rel_script).resolve(strict=True)
    script_path.relative_to(wt)
    return _bounded_run(
        ["/usr/bin/python3", "-I", str(script_path), *extra],
        cwd=wt,
        env=None,
        timeout_s=timeout_s,
    )


def _run_cargo(
    wt: Path, args: list[str], extra_env: dict[str, str] | None = None, timeout_s: int = 2400
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **extra_env} if extra_env else None
    return _bounded_run(["cargo", *args], cwd=wt, env=env, timeout_s=timeout_s)


def _summarize_boot_output(stdout: str) -> str:
    """Extract clean Soliton boot banner lines from QEMU/OVMF serial output."""
    picked: list[str] = []
    for raw in stdout.splitlines():
        for prefix in ("Soliton x86-64 kernel", "profile: ", "gop: ", "M0 ok"):
            idx = raw.find(prefix)
            if idx != -1:
                picked.append(raw[idx:].strip())
                break
    return " | ".join(picked) if picked else "booted"


def _run_t3_profile_boots(
    wt: Path,
    results: list[CheckResult],
) -> bool:
    """T3 gate: validate profiles, reject invalid profile, build & boot all 3 profiles under QEMU/OVMF."""
    t0 = time.monotonic()
    prof_res = _run_cargo(wt, ["xtask", "profile", "check"])
    ok = prof_res.returncode == 0
    tail = (prof_res.stderr or prof_res.stdout).strip().splitlines()[-3:]
    results.append(CheckResult("xtask profile check", ok, time.monotonic() - t0, " | ".join(tail)))
    if not ok:
        return False

    t0 = time.monotonic()
    bad_prof = _run_cargo(wt, ["xtask", "profile", "check", "nonexistent-profile"])
    bad_build = _run_cargo(wt, ["xtask", "build", "--profile", "nonexistent-profile"])
    neg_ok = bad_prof.returncode != 0 and bad_build.returncode != 0
    results.append(
        CheckResult(
            "profile invalid reject",
            neg_ok,
            time.monotonic() - t0,
            f"profile_rc={bad_prof.returncode} build_rc={bad_build.returncode}",
        )
    )
    if not neg_ok:
        return False

    profiles: tuple[tuple[str, int, bool], ...] = (
        ("minimal", 1, False),
        ("desktop", 2, True),
        # The debug profile IS the eight-core gate (M1.2's exit criterion):
        # the full guest wave runs while seven APs hold their own timers.
        ("debug", 8, True),
    )
    with tempfile.TemporaryDirectory(prefix="soliton-t3-") as td:
        td_p = Path(td)
        for prof, cpus, iommu in profiles:
            elf = td_p / f"soliton-{prof}.elf"
            t0 = time.monotonic()
            b_res = _run_cargo(
                wt,
                ["xtask", "build", "--profile", prof, "--qemu-exit", "--release", "--out", str(elf)],
            )
            b_ok = b_res.returncode == 0 and elf.is_file()
            b_lines = [ln.strip() for ln in b_res.stdout.splitlines() if ln.strip().startswith(("size ", "built:"))]
            b_detail = " | ".join(b_lines) if b_lines else " | ".join((b_res.stderr or b_res.stdout).strip().splitlines()[-3:])
            results.append(CheckResult(f"build kernel ({prof})", b_ok, time.monotonic() - t0, b_detail))
            if not b_ok:
                return False

            t0 = time.monotonic()
            iv_res = _run_py(
                wt,
                "tools/scripts/image.py",
                ["--format", "vvfat", "--kernel", str(elf), "--profile", prof, "--out-dir", str(td_p)],
            )
            vv_dir = td_p / f"soliton-{prof}-vvfat"
            iv_ok = iv_res.returncode == 0 and vv_dir.is_dir()
            iv_tail = (iv_res.stderr or iv_res.stdout).strip().splitlines()[-2:]
            results.append(CheckResult(f"image vvfat ({prof})", iv_ok, time.monotonic() - t0, " | ".join(iv_tail)))
            if not iv_ok:
                return False

            vm_args = [
                "--vvfat",
                str(vv_dir),
                "--cpus",
                str(cpus),
                "--ram-mib",
                "512",
                "--timeout",
                "60",
                "--expect",
                "Soliton x86-64 kernel",
                "--expect",
                f"profile: {prof} |",
                "--expect",
                "gop: ",
                "--expect",
                "M0 ok",
                "--expect",
                f"arch: smp ok ({cpus} cpus",
                "--expect",
                "M1 abi ok",
                "--expect",
                "M1 core ok",
                "--expect",
                "M1 boots ok",
                "--expect",
                "escape 0 forge: refused ok",
                "--expect",
                "escape 1 unowned: refused ok",
                "--expect",
                "escape 2 stale: refused ok",
                "--expect",
                "escape 3 beyond: refused ok",
                "--expect",
                "escape 4 rights_missing: refused ok",
                "--expect",
                "escape 5 type_confusion: refused ok",
                "--expect",
                "escape 6 transfer: refused ok",
                "--expect",
                "escape 7 quota: refused ok",
                "--expect",
                "escape 8 state: refused ok",
                "--expect",
                "escape 9 control: refused ok",
                "--expect",
                "syscall bench (cycles): n=",
                "--expect",
                "escape 13 unmap: refused ok",
                "--expect",
                "sched ipc pingpong: ok (a round trip is two park/wake switches)",
                "--expect-not",
                "gop: unavailable",
            ]
            if iommu:
                vm_args.append("--iommu")
            t0 = time.monotonic()
            vm_res = _run_py(wt, "tools/scripts/vm.py", vm_args, timeout_s=600)
            vm_ok = vm_res.returncode == 0
            vm_detail = (
                _summarize_boot_output(vm_res.stdout)
                if vm_ok
                else " | ".join((vm_res.stderr or vm_res.stdout).strip().splitlines()[-3:])
            )
            results.append(CheckResult(f"boot vvfat ({prof})", vm_ok, time.monotonic() - t0, vm_detail))
            if not vm_ok:
                return False

            if prof == "minimal":
                t0 = time.monotonic()
                ig_res = _run_py(
                    wt,
                    "tools/scripts/image.py",
                    ["--format", "img", "--kernel", str(elf), "--profile", "minimal", "--out-dir", str(td_p)],
                )
                gpt_img = td_p / "soliton-minimal.img"
                ig_ok = ig_res.returncode == 0 and gpt_img.is_file()
                ig_tail = (ig_res.stderr or ig_res.stdout).strip().splitlines()[-2:]
                results.append(CheckResult("image gpt (minimal)", ig_ok, time.monotonic() - t0, " | ".join(ig_tail)))
                if not ig_ok:
                    return False

                t0 = time.monotonic()
                bg_res = _run_py(
                    wt,
                    "tools/scripts/vm.py",
                    [
                        "--image",
                        str(gpt_img),
                        "--cpus",
                        "1",
                        "--ram-mib",
                        "512",
                        "--timeout",
                        "30",
                        "--expect",
                        "Soliton x86-64 kernel",
                        "--expect",
                        "profile: minimal |",
                        "--expect",
                        "gop: ",
                        "--expect",
                        "M0 ok",
                        "--expect",
                        "M1 abi ok",
                        "--expect",
                        "M1 boots ok",
                        "--expect-not",
                        "gop: unavailable",
                    ],
                    timeout_s=600,
                )
                bg_ok = bg_res.returncode == 0
                bg_detail = (
                    _summarize_boot_output(bg_res.stdout)
                    if bg_ok
                    else " | ".join((bg_res.stderr or bg_res.stdout).strip().splitlines()[-3:])
                )
                results.append(CheckResult("boot gpt (minimal)", bg_ok, time.monotonic() - t0, bg_detail))
                if not bg_ok:
                    return False

    return True


def _has_cargo_plugin(name: str) -> bool:
    """`cargo <sub>` finds plugins in $CARGO_HOME/bin even when it is off PATH —
    probe both so a binstall/cargo-installed gate tool is not reported missing."""
    if shutil.which(name):
        return True
    cargo_home = os.environ.get("CARGO_HOME") or str(Path.home() / ".cargo")
    return (Path(cargo_home) / "bin" / name).is_file()


def _run_deep_instruments(
    wt: Path, results: list[CheckResult], record, include_kani: bool
) -> bool:
    """loom + Miri + herd7 (and Kani at T4) over sol-abi; False only on a RED
    instrument. Missing tools become loud skip entries (owner rule), never
    silent passes."""
    t0 = time.monotonic()
    if not record(
        "loom litmus",
        _run_cargo(wt, ["test", "-p", "sol-abi", "--features", "loom", "--", "litmus"], timeout_s=3600),
        t0,
    ):
        return False

    nightly = pinned_nightly(wt)
    if miri_available(nightly):
        t0 = time.monotonic()
        if not record(
            "miri sol-abi",
            _run_cargo(
                wt,
                [f"+{nightly}", "miri", "test", "-p", "sol-abi"],
                extra_env={"CARGO_TARGET_DIR": "target/nightly"},
                timeout_s=3600,
            ),
            t0,
        ):
            return False
    else:
        results.append(
            CheckResult(
                name="miri sol-abi",
                ok=True,
                elapsed_s=0.0,
                detail=f"SKIPPED: Miri missing for {nightly} — rustup component add miri "
                f"--toolchain {nightly} (or python3 -I tools/scripts/setup.py --profile m1)",
            )
        )

    t0 = time.monotonic()
    herd = _run_py(wt, "tools/scripts/litmus.py", [])
    if herd.returncode == 2:
        tail = (herd.stderr or herd.stdout).strip().splitlines()[-1:]
        results.append(
            CheckResult(
                name="herd7 litmus",
                ok=True,
                elapsed_s=time.monotonic() - t0,
                detail=f"SKIPPED: {' '.join(tail)}",
            )
        )
    elif not record("herd7 litmus", herd, t0):
        return False

    if include_kani:
        if _has_cargo_plugin("cargo-kani"):
            t0 = time.monotonic()
            if not record("kani proofs", _run_cargo(wt, ["kani", "-p", "sol-abi"]), t0):
                return False
        else:
            results.append(
                CheckResult(
                    name="kani proofs",
                    ok=True,
                    elapsed_s=0.0,
                    detail="SKIPPED: cargo-kani missing — cargo install kani-verifier@0.68.0 "
                    "--locked && cargo kani setup (or python3 -I tools/scripts/setup.py --profile m1)",
                )
            )
    return True


def run_tier(
    wt: Path, tier: int, base: str, crate_filter: str | None, changed: list[str]
) -> tuple[bool, list[CheckResult], list[str]]:
    results: list[CheckResult] = []
    executed_ids: set[str] = set()

    def record(name: str, proc: subprocess.CompletedProcess[str], t0: float, policy_id: str | None = None) -> bool:
        ok = proc.returncode == 0
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        results.append(CheckResult(name=name, ok=ok, elapsed_s=time.monotonic() - t0, detail=" | ".join(tail)))
        if ok and policy_id:
            executed_ids.add(policy_id)
        return ok

    if tier >= 1:
        policy_scripts = [
            ("lint_no_shell", "tools/scripts/lint_no_shell.py", ["--selftest"], "policy:lint_no_shell"),
            ("guard_edits", ".zcode/hooks/guard_edits.py", ["--selftest"], "policy:guard_edits"),
            ("guard_bash", ".zcode/hooks/guard_bash.py", ["--selftest"], "policy:guard_bash"),
            ("guard_post_bash", ".zcode/hooks/guard_post_bash.py", ["--selftest"], "policy:guard_post_bash"),
            ("guard_stop", ".zcode/hooks/guard_stop.py", ["--selftest"], "policy:guard_stop"),
            ("memory_index", ".zcode/memories/gen_index.py", ["--check"], "policy:memory_index_fresh"),
            ("lock_selftest", "tools/scripts/lock.py", ["--selftest"], None),
            ("vm_selftest", "tools/scripts/vm.py", ["--selftest"], None),
            ("image_selftest", "tools/scripts/image.py", ["--selftest"], None),
            ("tui_selftest", "tools/scripts/tui/selftest.py", ["--selftest"], None),
            ("build_selftest", "tools/scripts/build.py", ["--selftest"], None),
            ("run_selftest", "tools/scripts/run.py", ["--selftest"], None),
            ("test_selftest", "tools/scripts/test.py", ["--selftest"], None),
        ]
        if tier >= 2:
            # Preserve the `policy:setup_dev_selftest` ID to stay aligned with hook-protected `tools/no_skip.txt`.
            policy_scripts.append(("setup", "tools/scripts/setup.py", ["--selftest"], "policy:setup_dev_selftest"))
            policy_scripts.append(("bench_selftest", "tools/scripts/bench.py", ["--selftest"], None))
            # The manifest compiler is the one tool that ever sees TOML (§4.1);
            # its vectors pin the wire format, and --check-all refuses any
            # workspace manifest that stopped compiling.
            policy_scripts.append(("manifest_compile_selftest", "tools/scripts/manifest_compile.py", ["--selftest"], None))
            policy_scripts.append(("manifest_compile_check_all", "tools/scripts/manifest_compile.py", ["--check-all"], None))
            policy_scripts.append(("ci_yaml", "__ci_yaml__", [], "policy:ci_yaml_plain_scalars"))
        for label, rel, extra, pid in policy_scripts:
            t0 = time.monotonic()
            if rel == "__ci_yaml__":
                problems = check_ci_yaml_plain_scalars(wt)
                elapsed = time.monotonic() - t0
                ok = not problems
                results.append(
                    CheckResult(
                        name=label,
                        ok=ok,
                        elapsed_s=elapsed,
                        detail="; ".join(problems) if problems else "no plain-scalar ': ' in .github/workflows",
                    )
                )
                if ok and pid:
                    executed_ids.add(pid)
                if not ok:
                    return False, results, []
                continue
            if not record(label, _run_py(wt, rel, extra), t0, pid):
                return False, results, []

    if tier >= 1 and shutil.which("ruff"):
        t0 = time.monotonic()
        r = subprocess.run(
            ["ruff", "check", "tools/scripts", ".zcode/hooks", ".zcode/memories"],
            cwd=wt,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        if not record("ruff check", r, t0):
            return False, results, []

    if tier == 0:
        t0 = time.monotonic()
        args = ["check", "-p", crate_filter] if crate_filter else ["check", "--workspace"]
        if not record("cargo check", _run_cargo(wt, args), t0):
            return False, results, []
    else:
        t0 = time.monotonic()
        if not record("cargo fmt --check", _run_cargo(wt, ["fmt", "--all", "--check"], timeout_s=300), t0):
            return False, results, []

        t0 = time.monotonic()
        if not record("clippy xtask", _run_cargo(wt, ["clippy", "-p", "soliton-xtask", "--all-targets", "--", "-D", "warnings"], timeout_s=1200), t0):
            return False, results, []

        # The kernel crates carry the unsafe surface; xtask-only clippy once
        # let an 11-diagnostic host-target dead-code block land green.
        t0 = time.monotonic()
        if not record("clippy kernel", _run_cargo(wt, ["clippy", "-p", "sol-arch", "-p", "sol-core", "-p", "sol-abi", "--all-targets", "--", "-D", "warnings"], timeout_s=1200), t0):
            return False, results, []

        # The runtime/component boundary consumes the compiled manifest record
        # (sol-abi::manifest); their lints gate the consumer side of the wire ABI.
        t0 = time.monotonic()
        if not record("clippy runtime/component", _run_cargo(wt, ["clippy", "-p", "sol-runtime", "-p", "sol-component", "--all-targets", "--", "-D", "warnings"], timeout_s=1200), t0):
            return False, results, []

        t0 = time.monotonic()
        if not record("xtask selftest", _run_cargo(wt, ["xtask", "selftest"], timeout_s=600), t0):
            return False, results, []

        t0 = time.monotonic()
        t_res = _run_cargo(wt, ["test", "--workspace"], timeout_s=2700)
        if not record("cargo test --workspace", t_res, t0):
            return False, results, []
        for m in re.finditer(r"^test\s+(\S+)\s+\.\.\.\s+ok$", t_res.stdout, re.MULTILINE):
            executed_ids.add(f"xtask:{m.group(1)}")

        t0 = time.monotonic()
        if not record("cargo check --workspace", _run_cargo(wt, ["check", "--workspace"], timeout_s=1200), t0):
            return False, results, []

        # hakari feature-unification gate (ADR-024): the generated stub must match
        # the graph, and every member dep line must be managed. Missing tool is a
        # loud skip with instructions (owner rule 2026-12-04), never a silent pass.
        if _has_cargo_plugin("cargo-hakari"):
            t0 = time.monotonic()
            ok = record("hakari verify", _run_cargo(wt, ["hakari", "verify"], timeout_s=300), t0)
            if ok:
                ok = record("hakari dep lines", _run_cargo(wt, ["hakari", "manage-deps", "-n"], timeout_s=300), t0)
            if not ok:
                return False, results, []
        else:
            results.append(
                CheckResult(
                    name="hakari verify",
                    ok=True,
                    elapsed_s=0.0,
                    detail="SKIPPED: cargo-hakari missing — install: cargo install "
                    "cargo-hakari@0.9.39 --locked (or python3 -I tools/scripts/setup.py --profile m0)",
                )
            )

        if tier >= 2 and shutil.which("cargo-deny") and (wt / "tools" / "deny.toml").is_file():
            t0 = time.monotonic()
            r = _run_cargo(wt, ["deny", "--config", "tools/deny.toml", "check", "bans", "licenses", "sources"], timeout_s=600)
            if not record("cargo deny", r, t0):
                return False, results, []

        # Ring blast radius (tier table: "blast-radius-scoped herd7 <2 s / loom /
        # Miri"): a missing instrument is a loud skip with instructions (owner
        # rule 2026-12-04), never a silent pass.
        if (
            tier >= 2
            and not RING_LITMUS_PATHS.isdisjoint(changed)
            and not _run_deep_instruments(wt, results, record, include_kani=False)
        ):
            return False, results, []

    missing_no_skip: list[str] = []
    if tier >= 2:
        for req in load_no_skip(wt):
            if req not in executed_ids:
                missing_no_skip.append(req)
        if missing_no_skip:
            results.append(
                CheckResult(
                    name="no_skip.txt",
                    ok=False,
                    elapsed_s=0.0,
                    detail=f"skipped/missing required checks: {', '.join(missing_no_skip)}",
                )
            )
            return False, results, missing_no_skip
        results.append(CheckResult(name="no_skip.txt", ok=True, elapsed_s=0.0, detail=f"{len(load_no_skip(wt))} required entries verified"))

    if tier >= 3 and not _run_t3_profile_boots(wt, results):
        return False, results, missing_no_skip

    # T4 deep instruments (tier table): the full instrument set on the merged
    # tree — Kani's universal proofs join the loom/Miri/herd7 set, which run
    # regardless of blast radius at this tier.
    if tier >= 4 and not _run_deep_instruments(wt, results, record, include_kani=True):
        return False, results, missing_no_skip

    return all(r.ok for r in results), results, missing_no_skip


def run_selftest() -> int:
    c_docs = classify_diff(["docs/plan/18-decisions.md"])
    assert c_docs["classes"] == ["docs-only"] and c_docs["needs_rust"] is False and c_docs["needs_kvm"] is False
    c_kern = classify_diff(["kernel/core/src/lib.rs"])
    assert "kernel-abi" in c_kern["classes"] and c_kern["needs_kvm"] is True and c_kern["min_tier"] == 3
    c_py = classify_diff(["tools/scripts/verify.py"])
    assert "python-tooling" in c_py["classes"] and c_py["needs_rust"] is False
    c_pol = classify_diff([".zcode/config.json"])
    assert "policy-workspace" in c_pol["classes"] and c_pol["needs_kvm"] is True
    assert len(load_no_skip(REPO_ROOT)) >= 10, "expected M0 entries in tools/no_skip.txt"
    # Security-routing regression: boundaries and policy files flag; docs do not.
    assert needs_security_review(["kernel/core/src/ring.rs", "docs/notes.md"]) is True
    assert needs_security_review(["docs/plan/18-decisions.md", "README.md"]) is False
    assert needs_security_review([".github/workflows/ci.yml"]) is True
    assert needs_security_review(["system/drivers/nvme/Cargo.toml"]) is True
    # Regression: a plain-scalar `run:` containing `: ` must be flagged.
    with tempfile.TemporaryDirectory(prefix="soliton-verify-ci-") as td:
        td_p = Path(td)
        wf = td_p / ".github" / "workflows"
        wf.mkdir(parents=True)
        bad_line = '        run: python3 -I -c "print(\'A: B\')"'
        (wf / "bad.yml").write_text("jobs:\n  x:\n" + bad_line + "\n", encoding="utf-8")
        (wf / "good.yml").write_text(
            "jobs:\n  x:\n    steps:\n      - run: >-\n        python3 -I -c \"print('A: B')\"\n",
            encoding="utf-8",
        )
        problems = check_ci_yaml_plain_scalars(td_p)
        assert any("bad.yml" in p for p in problems), f"expected bad.yml flagged, got {problems}"
        assert not any("good.yml" in p for p in problems), f"good.yml wrongly flagged: {problems}"
    summary = _summarize_boot_output(
        "\x1b[2JSoliton x86-64 kernel (M0.4)\nprofile: minimal | features: rings\ngop: 1280x800 @ 32bpp\nM0 ok\n"
    )
    assert "profile: minimal" in summary and "gop: 1280x800 @ 32bpp" in summary and "M0 ok" in summary
    print(
        "verify selftest: OK (4 blast-radius classes + no_skip.txt loader + ci_yaml guard + security routing + boot parser)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Soliton T0-T3 verification driver & diff classifier.")
    parser.add_argument("--tier", type=int, choices=[0, 1, 2, 3, 4], default=2)
    parser.add_argument("--base", default="main")
    parser.add_argument("--worktree", default=None)
    parser.add_argument("--crate", default=None)
    parser.add_argument("--classify", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()

    wt = resolve_worktree(args.worktree)
    changed = git_changed_paths(wt, args.base)
    classification = classify_diff(changed)

    # Breadcrumbs: if this interpreter ever wedges outside a bounded child, the
    # stack lands in the CI job log every 10 min instead of a silent 6-hour hang.
    faulthandler.dump_traceback_later(600, repeat=True)

    if args.classify:
        payload = {"worktree": str(wt), "base": args.base, "changed": changed, **classification}
        print(json.dumps(payload, indent=2) if args.json else payload)
        return 0

    ok, results, missing = run_tier(wt, args.tier, args.base, args.crate, changed)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "tier": args.tier,
                    "worktree": str(wt),
                    "classification": classification,
                    "missing_no_skip": missing,
                    "results": [
                        {"name": r.name, "ok": r.ok, "elapsed_s": round(r.elapsed_s, 3), "detail": r.detail}
                        for r in results
                    ],
                },
                indent=2,
            )
        )
    else:
        total_s = sum(r.elapsed_s for r in results)
        print(f"Soliton verify T{args.tier} ({wt.name}) — classes={classification['classes']}")
        for r in results:
            tag = " OK " if r.ok else "FAIL"
            # A red check's detail IS the diagnostic — truncating it to table width
            # once cost a CI debugging round (the assert values never reached the log).
            limit = 90 if r.ok else 600
            print(f"  [{tag}] {r.name:<24} {r.elapsed_s:5.2f}s  {r.detail[:limit]}")
        print(f"Summary: {'PASS' if ok else 'FAIL'} ({len(results)} checks, {total_s:.2f}s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
