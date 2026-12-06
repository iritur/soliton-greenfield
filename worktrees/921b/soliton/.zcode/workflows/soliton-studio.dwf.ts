/* zcode-workflow
description: "Multi-task Soliton development studio workflow: plans a disjoint
  task DAG with explicit dependencies, reviews the plan with fresh eyes,
  executes tasks wave-by-wave in isolated worktrees (../soliton-wt/<id>) with
  full verify.py T2 gates + review + per-finding confirmation + bounded fixes
  with independent post-fix verification (docs-only tasks go to the documenter,
  infra-only tasks to DevOps, security-boundary diffs get the security
  reviewer), integrates onto a fresh non-colliding merge worktree and re-gates
  the merged tree at its blast-radius tier (T2/T3), records durable memories
  when lessons emerge, and publishes a primary report."
whenToUse: Non-trivial or multi-task Soliton feature/milestone delivery where
  parallel isolated worktrees, dependency waves, and a merged-tree re-gate are
  required. For one bounded task use soliton-gated-change.
args:
  request:
    type: string
    description: Overall feature or milestone request to plan and deliver
    required: true
  repo:
    type: string
    description: Path to the Soliton checkout tasks branch from (relative to the
      session workspace, or absolute)
    default: ../soliton
  confirm_plan:
    type: boolean
    description: Pause at a hole after independent plan review before creating worktrees
    default: false
  base:
    type: string
    description: Base git ref
    default: main
*/
// Scope: current-project — Soliton multi-task studio workflow (ADR-020, ADR-024, ADR-025).

interface TaskSpec {
  /** Short file-safe id matching ^[a-z0-9][a-z0-9._-]{0,30}$ for ../soliton-wt/<id>. */
  id: string;
  /** One-line task title. */
  title: string;
  /** Task ids that must finish READY before this task begins (empty for wave 1). */
  deps: string[];
  /** Explicit disjoint path prefixes this task may edit. */
  writeScope: string[];
  /** Acceptance criteria and tests required. */
  criteria: string;
}

interface StudioPlan {
  /** 2-3 sentence architectural summary. */
  summary: string;
  /** Disjoint tasks forming an acyclic DAG (1-6 tasks). */
  tasks: TaskSpec[];
}

interface PlanCritique {
  approved: boolean;
  /** Concrete risks, overlapping scopes, missing deps, or missing tests. */
  issues: string[];
}

interface Finding {
  where: string;
  what: string;
  evidence: string;
  severity: "low" | "medium" | "high";
}

interface TaskReview {
  approved: boolean;
  summary: string;
  findings: Finding[];
}

interface Confirmation {
  holds: boolean;
  preexisting: boolean;
  reason: string;
}

interface TaskOutcome {
  id: string;
  worktree: string;
  branch: string;
  verdict: "READY" | "NOT_READY" | "BLOCKED" | "NEEDS_REDESIGN";
  summary: string;
  commits: string[];
  trapNote: string;
}

interface MergedGate {
  verdict: "READY" | "NOT_READY" | "BLOCKED";
  conclusion: string;
  verified: string[];
  notCovered: string[];
}

artifact.board("tasks", {
  title: "Studio task board",
  key: "id",
  status: "status",
  columns: ["planned", "implementing", "reviewing", "ready", "blocked"],
  cardTitle: "title",
  detail: [{ field: "detail", label: "Note" }],
});

const requestText = String(args.request).trim();
const baseRef = String(args.base ?? "main").trim();
const repoRoot = String(args.repo ?? "../soliton").trim();
const pauseForPlan = Boolean(args.confirm_plan ?? false);

function sanitizeId(raw: string, fallbackIdx: number): string {
  const clean = raw
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 30);
  return clean.length > 0 ? clean : `task-${fallbackIdx}`;
}

function buildWaves(tasks: TaskSpec[]): TaskSpec[][] {
  const byId = new Map<string, TaskSpec>();
  for (const t of tasks) {
    if (byId.has(t.id)) {
      throw new Error(`Duplicate task id in plan: ${t.id}`);
    }
    byId.set(t.id, t);
  }
  const done = new Set<string>();
  const remaining = [...tasks];
  const waves: TaskSpec[][] = [];
  for (let w = 0; w < 6 && remaining.length > 0; w += 1) {
    const wave = remaining.filter((t) => t.deps.every((d) => done.has(d)));
    if (wave.length === 0) {
      throw new Error(`Task DAG has a cycle or unknown dependency among: ${remaining.map((t) => t.id).join(", ")}`);
    }
    waves.push(wave);
    for (const t of wave) {
      done.add(t.id);
    }
    for (let i = remaining.length - 1; i >= 0; i -= 1) {
      if (done.has(remaining[i].id)) {
        remaining.splice(i, 1);
      }
    }
  }
  if (remaining.length > 0) {
    throw new Error(`Task DAG exceeded maximum wave depth (6).`);
  }
  return waves;
}

function withinWriteScope(changedFiles: string[], scopes: string[]): string[] {
  if (scopes.length === 0) return [];
  const outOfScope: string[] = [];
  for (const f of changedFiles) {
    const ok = scopes.some((s) => {
      const norm = s.replace(/\/+$/, "");
      return f === norm || f.startsWith(`${norm}/`);
    });
    if (!ok) outOfScope.push(f);
  }
  return outOfScope;
}

function fileInScope(f: string, scopes: string[]): boolean {
  return scopes.some((s) => {
    const norm = s.replace(/\/+$/, "");
    return f === norm || f.startsWith(`${norm}/`);
  });
}

const SECURITY_BOUNDARIES = [
  "kernel/abi/", "kernel/arch/", "kernel/core/", "kernel/mem/",
  "system/runtime/", "system/component/", "system/drivers/",
  "system/services/boot/", "system/services/pkg/", "system/services/policy/",
  "system/services/storage/", "system/services/net/",
  ".github/workflows/", ".zcode/hooks/", ".zcode/workflows/", ".cargo/",
];
const SECURITY_POLICY_FILES = [
  "Cargo.lock", "rust-toolchain.toml", "tools/deny.toml", "tools/toolchain-pins.toml",
  "tools/setup-platforms.toml", ".zcode/config.json", "tools/scripts/setup.py", "tools/scripts/image.py",
];

function needsSecurity(paths: string[]): boolean {
  return paths.some(
    (p) =>
      SECURITY_POLICY_FILES.includes(p) ||
      p === "Cargo.toml" ||
      p.endsWith("/Cargo.toml") ||
      p.endsWith("/manifest.toml") ||
      SECURITY_BOUNDARIES.some((b) => p.startsWith(b)),
  );
}

// Pick the implementation persona from the planned write scope: docs-only tasks go to the
// documenter, infrastructure-only tasks to DevOps, everything else to the implementer.
// Mixed scopes stay with the implementer so no task ever runs two implementers.
function implPersonaFor(t: TaskSpec): { name: string; file: string; extra: string } {
  const infraPrefixes = [".github/", "tools/scripts/", "tools/xtask/", ".cargo/", "tools/toolchain-pins.toml", "tools/deny.toml", "tools/no_skip.txt"];
  if (t.writeScope.length > 0 && t.writeScope.every((s) => s.replace(/\/+$/, "") === "docs" || s.replace(/\/+$/, "").startsWith("docs/") || s.endsWith(".md"))) {
    return { name: `Documenter-${t.id}`, file: "soliton-documenter.md", extra: " Label unverified behavior as planned and keep edits to the assigned docs scope." };
  }
  if (t.writeScope.length > 0 && t.writeScope.every((s) => infraPrefixes.some((i) => fileInScope(s, [i])))) {
    return { name: `DevOps-${t.id}`, file: "soliton-devops.md", extra: " Reuse the workflow's verification evidence and keep VM automation in QEMU/KVM." };
  }
  return { name: `Implementer-${t.id}`, file: "soliton-implementer.md", extra: "" };
}

phase("Plan disjoint task DAG and review with fresh eyes");
const planner = agent("Planner", {
  system:
    "Follow .zcode/agents/soliton-planner.md strictly. Decompose into disjoint write scopes and explicit `deps` " +
    "so parallel worktrees never conflict. Escalate plainly if requirements are ambiguous.",
});
let plan = await planner.ask<StudioPlan>(
  `Create a bounded DAG plan (1-6 tasks, explicit disjoint writeScope and deps) for:\n${requestText}\nBase ref: ${baseRef}.`,
);

const planReviewer = agent("Independent plan reviewer", {
  system:
    "Read-only plan critique. Read the referenced files, check for overlapping write scopes, missing deps, " +
    "ADR violations, or missing test criteria. Ask what would break this plan.",
});
for (let r = 1; r <= 2; r += 1) {
  const critique = await planReviewer.ask<PlanCritique>(
    `Critique this Soliton plan (read-only, pass ${r}):\n${JSON.stringify(plan, null, 2)}`,
  );
  if (critique.approved || critique.issues.length === 0) break;
  plan = await planner.ask<StudioPlan>(
    `Address these plan review issues and return the revised disjoint DAG plan:\n${JSON.stringify(critique.issues)}`,
  );
}

// Normalize IDs deterministically before optional approval or card emission.
plan = {
  summary: plan.summary,
  tasks: plan.tasks.map((t, i) => ({ ...t, id: sanitizeId(t.id, i + 1) })),
};

if (pauseForPlan) {
  plan = await hole<StudioPlan>(
    "Approve or revise studio plan",
    `Proposed ${plan.tasks.length} task(s):\n${JSON.stringify(plan, null, 2)}`,
  );
}

const waves = buildWaves(plan.tasks);
for (const t of plan.tasks) {
  report({ id: t.id, title: t.title, status: "planned", detail: t.writeScope.join(", ") }, "tasks");
}

phase("Execute dependency waves in isolated worktrees");
const outcomeById = new Map<string, TaskOutcome>();
const allOutcomes: TaskOutcome[] = [];

for (const wave of waves) {
  const waveOutcomes = await Promise.all(
    wave.map(async (t): Promise<TaskOutcome> => {
      const wt = `../soliton-wt/${t.id}`;
      const branch = `zcode/task/${t.id}`;
      const blockedDep = t.deps.find((d) => outcomeById.get(d)?.verdict !== "READY");
      if (blockedDep !== undefined) {
        report({ id: t.id, title: t.title, status: "blocked", detail: `dependency ${blockedDep} not READY` }, "tasks");
        return {
          id: t.id,
          worktree: wt,
          branch,
          verdict: "BLOCKED",
          summary: `Blocked by predecessor ${blockedDep}`,
          commits: [],
          trapNote: "",
        };
      }

      report({ id: t.id, title: t.title, status: "implementing", detail: wt }, "tasks");
      const add = await world.run("git", ["-C", repoRoot, "worktree", "add", "-b", branch, wt, baseRef]);
      if (add.exitCode !== 0) {
        report({ id: t.id, title: t.title, status: "blocked", detail: "worktree/branch already exists" }, "tasks");
        return { id: t.id, worktree: wt, branch, verdict: "BLOCKED", summary: add.stderr.slice(0, 400), commits: [], trapNote: "" };
      }

      // Integrate READY predecessor branches into this task's worktree before implementing.
      for (const depId of t.deps) {
        const depBranch = `zcode/task/${depId}`;
        const m = await world.run("git", ["-C", wt, "merge", "--no-ff", "-m", `merge(${t.id}): integrate ${depId}`, depBranch]);
        if (m.exitCode !== 0) {
          await world.run("git", ["-C", wt, "merge", "--abort"]);
          report({ id: t.id, title: t.title, status: "blocked", detail: `merge conflict with ${depId}` }, "tasks");
          return { id: t.id, worktree: wt, branch, verdict: "BLOCKED", summary: `Merge conflict integrating ${depId}`, commits: [], trapNote: "" };
        }
      }

      // Capture post-dependency-merge HEAD so writeScope, commit log, and review measure only this task's own changes.
      const taskBaseRes = await world.run("git", ["-C", wt, "rev-parse", "HEAD"]);
      const taskBase = taskBaseRes.stdout.trim() || baseRef;

      const persona = implPersonaFor(t);
      const implAgent = agent(persona.name, {
        system:
          `Follow .zcode/agents/${persona.file} strictly. Edit ONLY assigned writeScope inside your ` +
          "worktree, run T0/T1, commit every tested logical unit, never push. Escalate plainly if blocked." +
          persona.extra,
      });
      await implAgent.ask(
        `Worktree: ${wt} (branch ${branch}).\nTask: ${t.title}\nWrite scope: ${t.writeScope.join(", ")}\n` +
          `Acceptance criteria:\n${t.criteria}\nCommit every tested logical unit.`,
      );

      const fixer = agent(`Fixer-${t.id}`, {
        system: "Follow .zcode/agents/soliton-fixer.md strictly. Minimal fixes in your worktree, commit each fix.",
      });
      let t2Green = false;
      for (let round = 1; round <= 2; round += 1) {
        const v = await world.run(
          "python3",
          ["-I", `${wt}/tools/scripts/verify.py`, "--tier", "2", "--worktree", wt, "--base", baseRef],
          { timeoutMs: 360_000, output: { tail: 16_384 } },
        );
        if (v.exitCode === 0) {
          t2Green = true;
          break;
        }
        await fixer.ask(`Worktree ${wt} failed T2 verification:\n${(v.stdout + "\n" + v.stderr).slice(-5000)}\nFix and commit.`);
      }
      if (!t2Green) {
        const re = await world.run(
          "python3",
          ["-I", `${wt}/tools/scripts/verify.py`, "--tier", "2", "--worktree", wt, "--base", baseRef],
          { timeoutMs: 360_000, output: { tail: 16_384 } },
        );
        t2Green = re.exitCode === 0;
      }

      const diffNames = await world.run("git", ["-C", wt, "diff", "--name-only", `${taskBase}..HEAD`]);
      const touched = diffNames.stdout.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
      const outOfScope = withinWriteScope(touched, t.writeScope);

      report({ id: t.id, title: t.title, status: "reviewing", detail: `T2=${t2Green ? "pass" : "fail"}` }, "tasks");
      // Route the single review slot to the security persona only when this task's OWN diff
      // touches a trust boundary, so predecessor-merged files never trigger a second dispatch.
      const ownFiles = touched.filter((f) => fileInScope(f, t.writeScope));
      const securityNeeded = needsSecurity(ownFiles);
      const rev = agent(securityNeeded ? `Security reviewer-${t.id}` : `Reviewer-${t.id}`, {
        system: securityNeeded
          ? "Follow .zcode/agents/soliton-security-reviewer.md strictly. Read-only: do not edit files. " +
            "Cover the normal review criteria AND the changed trust boundary, reusing the green T2 evidence."
          : "Follow .zcode/agents/soliton-reviewer.md strictly. Read-only: do not edit files.",
      });
      const revOut = await rev.ask<TaskReview>(
        `Review ${wt} against ${taskBase} (repo base ${baseRef}). T2 green=${t2Green}. Out-of-scope files=${JSON.stringify(outOfScope)}.` +
          `${securityNeeded ? " Security focus: capability checks, unsafe invariants, input validation, dependency/release trust." : ""}`,
      );

      const confirmedOpen: Finding[] = [];
      for (let fi = 0; fi < revOut.findings.length; fi += 1) {
        const f = revOut.findings[fi];
        const conf = agent(`Verifier-${t.id}-${fi + 1}`, {
          system: "Follow .zcode/agents/soliton-confirmer.md strictly. Read-only.",
        });
        const c = await conf.ask<Confirmation>(`Worktree: ${wt}, base: ${taskBase}.\nVerify: ${JSON.stringify(f)}`);
        if (c.holds && !c.preexisting && f.severity !== "low") {
          confirmedOpen.push(f);
        }
      }

      let remainingOpen: Finding[] = [...confirmedOpen];
      if (confirmedOpen.length > 0) {
        await fixer.ask(`Worktree ${wt}: fix confirmed review findings and commit:\n${JSON.stringify(confirmedOpen)}`);
        const postFix = await world.run(
          "python3",
          ["-I", `${wt}/tools/scripts/verify.py`, "--tier", "2", "--worktree", wt, "--base", baseRef],
          { timeoutMs: 360_000, output: { tail: 16_384 } },
        );
        t2Green = postFix.exitCode === 0;
        if (t2Green) {
          // Independently verify each confirmed finding was actually resolved after the fix commits.
          const postChecks = await Promise.all(
            confirmedOpen.map(async (f, fi): Promise<Finding | null> => {
              const reconf = agent(`FixVerifier-${t.id}-${fi + 1}`, {
                system: "Follow .zcode/agents/soliton-confirmer.md strictly. Read-only: verify whether the defect STILL holds after the fix.",
              });
              const r = await reconf.ask<Confirmation>(
                `Worktree: ${wt}, base: ${taskBase}.\nDoes this defect STILL hold after the fix? ${JSON.stringify(f)}`,
              );
              return r.holds ? f : null;
            }),
          );
          remainingOpen = postChecks.filter((item): item is Finding => item !== null);
        }
      }

      // Re-check writeScope after any fixer commits so fixes cannot stray out of scope either.
      const finalDiff = await world.run("git", ["-C", wt, "diff", "--name-only", `${taskBase}..HEAD`]);
      const finalTouched = finalDiff.stdout.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
      const finalOutOfScope = withinWriteScope(finalTouched, t.writeScope);

      const cleanRes = await world.run("git", ["-C", wt, "status", "--short"]);
      const logRes = await world.run("git", ["-C", wt, "log", `${taskBase}..HEAD`, "--oneline"]);
      const commits = logRes.stdout.split("\n").map((s) => s.trim()).filter((s) => s.length > 0);
      const isClean = cleanRes.stdout.trim().length === 0;
      const reviewCleared =
        remainingOpen.length === 0 && (revOut.approved || confirmedOpen.length > 0 || revOut.findings.length === 0);
      const ok = t2Green && isClean && finalOutOfScope.length === 0 && commits.length > 0 && reviewCleared;
      const verdict: TaskOutcome["verdict"] = ok ? "READY" : "NOT_READY";
      report(
        { id: t.id, title: t.title, status: ok ? "ready" : "blocked", detail: revOut.summary.slice(0, 80) },
        "tasks",
      );
      return {
        id: t.id,
        worktree: wt,
        branch,
        verdict,
        summary:
          confirmedOpen.length > 0 && remainingOpen.length === 0
            ? `Resolved ${confirmedOpen.length} confirmed finding(s) and passed post-fix verification. Initial review: ${revOut.summary}`
            : revOut.summary,
        commits,
        trapNote: finalOutOfScope.length > 0 ? `Out-of-scope edits: ${finalOutOfScope.join(", ")}` : "",
      };
    }),
  );

  for (const o of waveOutcomes) {
    outcomeById.set(o.id, o);
    allOutcomes.push(o);
  }
}

phase("Re-gate merged integration worktree");
// Join barrier: merged integration requires every wave outcome to be settled.
const readyTasks = allOutcomes.filter((o) => o.verdict === "READY");
const mergeSlug =
  readyTasks
    .map((t) => t.id)
    .join("-")
    .slice(0, 32)
    .replace(/-+$/, "") || "studio";
const mergeWt = `../soliton-wt/merge-${mergeSlug}`;
const mergeBranch = `zcode/merge/${mergeSlug}`;
let mergedOk = false;
let mergeNotes = "No READY tasks to integrate.";

if (readyTasks.length > 0) {
  const mk = await world.run("git", ["-C", repoRoot, "worktree", "add", "-b", mergeBranch, mergeWt, baseRef]);
  if (mk.exitCode === 0) {
    let cleanMerge = true;
    for (const rt of readyTasks) {
      const m = await world.run("git", ["-C", mergeWt, "merge", "--no-ff", "-m", `merge(${rt.id}): integrate ${rt.branch}`, rt.branch]);
      if (m.exitCode !== 0) {
        await world.run("git", ["-C", mergeWt, "merge", "--abort"]);
        cleanMerge = false;
        mergeNotes = `Merge conflict integrating ${rt.branch}: ${m.stderr.slice(0, 800)}`;
        break;
      }
    }
    if (cleanMerge) {
      const cls = await world.run(
        "python3",
        ["-I", `${mergeWt}/tools/scripts/verify.py`, "--classify", "--json", "--worktree", mergeWt, "--base", baseRef],
        { timeoutMs: 60_000, output: { tail: 8_192 } },
      );
      let requiredTier = "2";
      try {
        const parsed = JSON.parse(cls.stdout) as { min_tier?: number };
        if (typeof parsed.min_tier === "number" && parsed.min_tier >= 3) {
          requiredTier = "3";
        }
      } catch {
        requiredTier = "2";
      }
      const mv = await world.run(
        "python3",
        ["-I", `${mergeWt}/tools/scripts/verify.py`, "--tier", requiredTier, "--worktree", mergeWt, "--base", baseRef],
        { timeoutMs: 600_000, output: { tail: 16_384 } },
      );
      mergedOk = mv.exitCode === 0;
      mergeNotes = `merged ${readyTasks.length} branch(es) into ${mergeWt}: verify.py T${requiredTier} exit=${mv.exitCode}`;
    }
  } else {
    mergeNotes = `Refused to clobber existing integration worktree ${mergeWt}: ${mk.stderr.slice(0, 400)}`;
  }
}

const gatekeeper = agent("Studio gatekeeper", {
  system: "Follow .zcode/agents/soliton-gatekeeper.md strictly. Read-only. Never waive regressions.",
});
const finalGate = await gatekeeper.ask<MergedGate>(
  `Task outcomes:\n${JSON.stringify(allOutcomes, null, 2)}\n` +
    `Merged integration gate: ok=${mergedOk} (${mergeNotes}).\nIssue final verdict.`,
);
const enforcedVerdict: MergedGate["verdict"] =
  finalGate.verdict === "READY" && !(mergedOk && readyTasks.length === allOutcomes.length && allOutcomes.length > 0)
    ? "NOT_READY"
    : finalGate.verdict;

phase("Record durable lessons if any emerged");
const traps = allOutcomes.map((o) => o.trapNote).filter((s) => s.length > 0);
const memWriter = agent("Memory writer", {
  system: "Follow .zcode/agents/soliton-memory-writer.md strictly. Write ONLY durable non-obvious traps; skip if none.",
});
await memWriter.ask(
  `Studio delivery verdict=${enforcedVerdict}. Summary: ${plan.summary}.\n` +
    `Observed traps/notes: ${traps.length > 0 ? traps.join("; ") : "none"}.\n` +
    `If any durable non-obvious lesson exists, record it and regenerate INDEX.md; otherwise confirm no record needed.`,
);

await artifact.markdown(
  "report",
  [
    `# Soliton Studio Delivery Report (${enforcedVerdict})`,
    "",
    `- **Run ID:** \`${run.id}\``,
    `- **Integration worktree:** \`${mergeWt}\` (\`${mergeBranch}\`)`,
    `- **Summary:** ${plan.summary}`,
    "",
    `## Task Outcomes`,
    ...allOutcomes.map((o) => `- **${o.id}** (\`${o.branch}\`): **${o.verdict}** — ${o.summary} (${o.commits.length} commit(s))`),
    "",
    `## Merged Tree Gate`,
    mergeNotes,
    "",
    `## Conclusion`,
    finalGate.conclusion,
  ].join("\n"),
  {
    title: "Soliton Studio Report",
    description: `${enforcedVerdict}: ${readyTasks.length}/${allOutcomes.length} tasks ready`,
    primary: true,
  },
);

return {
  conclusion: finalGate.conclusion,
  verdict: enforcedVerdict,
  integrationWorktree: mergeWt,
  tasks: allOutcomes,
  verified: finalGate.verified,
  notCovered: finalGate.notCovered,
};
