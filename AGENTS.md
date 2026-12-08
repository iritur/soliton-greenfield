# AGENTS.md — the one page an agent reads before touching anything

If it grows past what fits on a screen, something in it has stopped being a convention and
become a document — move it to `docs/`.

## Status

Research and plan are complete (`docs/`). Code is stubs that state what each crate will own.
Read, in this order: `README.md`, `docs/README.md`, `docs/plan/17-architecture.md`.

## Commands

```
cargo metadata --no-deps                              # the workspace parses
python3 -I tools/scripts/verify.py --tier 2           # authoritative T2 gate (lint, hooks, fmt, clippy, xtask, tests, no_skip)
python3 -I tools/scripts/build.py                     # build kernel/images (presets, TUI or flags)
python3 -I tools/scripts/run.py                       # boot an image in QEMU/KVM (or --smoke boot check)
python3 -I tools/scripts/test.py                      # test what a change touches (blast radius)
python3 -I tools/scripts/bench.py --suite footprint   # suites + regression report vs baselines
python3 -I tools/scripts/setup.py                     # interactive env setup (--profile build|dev|m0|m1|full / --check / --kvm / --tune-sysctl)
cargo xtask doctor                                    # host readiness audit against ADR-024 (tools/toolchain-pins.toml)
cargo xtask lint --selftest                           # unsafe allow-list, zero-#![feature], layer graph, per-CPU, ADRs
```

## Architecture

`kernel/` is the frame — the only code permitted to use `unsafe`. `system/` is the runtime,
the drivers and the services. `ui/` is the framework, the compositor and the shell.
`apps/` are applications. `tools/` build, simulate and measure. `docs/` hold the research,
the plan and the decisions.

## Conventions

- **Unsafe.** Forbidden workspace-wide. Exactly `kernel/arch`, `kernel/core` and `kernel/mem`
  opt in, by *not* inheriting `workspace.lints`. Every `unsafe` block carries a `// SAFETY:`
  comment. Nothing is loaded into the kernel after boot.
- **Layering.** kernel → system → ui → apps; tools apart. Nothing imports upward.
- **Components.** One crate and one manifest. Isolation is declared — `frame`, `fused`,
  `isolated`, `sandboxed` — never inferred. A place survives its occupant; restart is a new
  spawn. A driver declares the devices it binds.
- **Rings.** No lock in shared memory. Copy the entry out, then validate. Indices, never
  pointers. An epoch in the header. Ring the doorbell only when `NEED_WAKEUP` is set.
- **Kernel state is per-CPU.** A word two cores share names its ordering at the access.
- **Determinism.** Kernel and system code observes time, randomness and ordering only through
  `Env`; `(seed, commit)` reproduces a run. The UI layer is exempt where floats affect
  neither ordering, identity nor persisted bytes.
- **Efficiency is measured.** Linux on the same machine, default and feature-matched, is the
  baseline of every budget. Multicore tail latency and data-path throughput gate merges.
- **Numbers need claims.** No number reaches `docs/` without a baseline, a workload and a
  one-command reproduction. A count may gate anywhere; a time only on the named machine.
- **Decisions need a reversal condition** (`docs/plan/18-decisions.md`).
- **Comments say why**, with the reversal condition where one exists — not the mechanics.
- **Config languages** (ADR-022). Machine-facing files — kernel profiles, component
  manifests, package recipes/metadata, tool config — are TOML. KDL is for human-edited UI
  configuration (shell, keybindings, window rules) only; JSON is generated interchange;
  no YAML in Soliton formats (narrow carve-out only for GitHub CI and ZCode `.zcode/` headers).
- **Dev scripting** (ADR-025). **Zero shell scripts (`*.sh`, `shell=True`, `os.system`)**
  anywhere. Python 3 (`python3 -I`, stdlib-first + PEP 723/`uv`, `tools/scripts/`) owns all
  dev scripting (QEMU/QMP, GDB, images, hooks, CI, stats, HIL); no `asyncio` in sync hooks.
  Thin Rust (`tools/xtask` ≤ ~3k LOC) owns Cargo profiles, manifest compile, AST lints, ELF
  `size`; Rust `tools/sim` & `tools/bench` own hot loops.
- **Verification tiers** (ADR-024, `docs/plan/22-dev-workflow.md`). Iterate in **T0** (≤ 5 s),
  commit on **T1** (≤ 30 s), hand off on **T2** (1–3 min, blast-radius-scoped + `gungraun`),
  land only on merged **T3** (3–10 min, 3 profiles + `no_skip.txt`).
- **Errors & diagnostics** (ADR-026). Wire/kernel errors are 8-byte `Copy` `SolError`
  (6 closed domains, cancellation as flag, generated from `kernel/abi/errors.toml`); logs and
  spans use lockless per-CPU binary `sol-diag` rings (`.sol_diag` ELF section, zero alloc /
  zero format on hot paths) → FXT journal in `soliton-logs`.
- **Packaging** (ADR-023). Signed `.solpkg`/`.solidx`/`.solgen` (Ed25519 + BLAKE3 + FastCDC +
  Seekable-Zstd), `resolvo`, zero-blit `Pager` generations, TOML `soliton-forge` recipes.
- **One purpose per crate & naming** (ADR-021). A directory stays under about twelve entries;
  the root gains a file only when no directory can honestly hold it. Library crates use
  `sol-*`; all runnable binaries (services, `soliton-driver-*`, shell, apps, tools, `[[bin]]`
  targets, and manifest `program` fields) use `soliton-*`, enforced by `cargo xtask lint`.

## ZCode harness (`.zcode/`)

- **Roles:** `.zcode/agents/soliton-*.md` (17 roles: planner, architect, implementer, fixer,
  reviewer, confirmer, tester, gatekeeper, researcher, memory-writer, skill-tester,
  skill-evaluator, devops, committer, security-reviewer, documenter, blogger). Specialists are
  dispatched only for their focused task — never added to every run.
- **Skills:** `.zcode/skills/soliton-{build-run,testing,decisions,adr,studio,memory,kernel-abi,devops,committer,security-review,documentation,blog-plan,blog-write}/`.
- **Workflows:** `.zcode/workflows/soliton-{gated-change,studio,bench}.dwf.ts`. Gated-change
  args: `specialist` (devops/documenter persona for focused infra/docs tasks),
  `commit_handoff` (committer lands the verified pending unit once), and `blog_handoff`
  (default on: after a green gate soliton-blogger journals the unit when it is a large or
  logically complete block of code or a soliton subsystem — a new entry, a milestones/phases
  update, or an explicit no-op for small units). Studio auto-routes blog tasks (hosted at
  repository root `/` on orphan branch `gh-pages` via `../soliton-wt/gh-pages` for GitHub Pages) to
  the blogger, other docs-only tasks to the documenter and infra-only tasks to DevOps from
  `writeScope`, routes trust-boundary diffs to the security reviewer, and ends with
  soliton-blogger journaling the merged delivery — same agent count, better persona.
- **Hooks:** `.zcode/config.json` runs shell-free `"type": "process"` Python hooks
  (`guard_{edits,bash,post_bash,stop}.py`) — zero `.sh`, tests-hold, policy/harness pins, worktree & release-gate.
- **Memories & evals:** grep `.zcode/memories/INDEX.md` before changing a subsystem; run
  `.zcode/evals/` after editing any skill.

## Workspaces, commits and VMs (binding owner rules)

- **One git worktree per task:** AI tasks run in `../soliton-wt/<task-id>` on branch
  `zcode/task/<task-id>` so parallel agent sessions never collide; `main` stays clean.
- **Commit tested logical units:** commit every tested, logically complete change inside the
  worktree (`type(scope): summary` + why + checks run). Never push without owner approval.
- **VM split:** **QEMU/KVM** (`OVMF` + QMP + `flock`) runs *all* automated and AI-driven
  tests; **VMware Workstation/Player** (UEFI `.vmdk`/`.iso`, GOP framebuffer, `e1000e`,
  AHCI/NVMe, PS/2+USB HID) is reserved for the owner's personal human-detected tests.

## How work reaches this repository

intent → spec → plan → diff → review → claim (`docs/plan/18-decisions.md`, ADR-020), and
then — when the claim is a large or logically complete block of code or a subsystem — the
journal (orphan branch `gh-pages` at `/`, soliton-blogger via the workflow `blog_handoff`). A one-line fix does
not need the ceremony. An agent may propose a change; it may not approve or merge one.

## Common mistakes

Added when the same mistake happens twice. Each line is a scar.

- *(none yet)*
