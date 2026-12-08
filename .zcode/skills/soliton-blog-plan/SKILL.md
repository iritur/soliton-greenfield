---
name: soliton-blog-plan
description: Plan professor-to-student, sequential (posledovatelen), original Soliton OS tutorial blog posts — source audit, paragraph-by-paragraph clarity planning, mandatory 6-question pedagogy, slow toy-to-real ramp, diagram/gloss specs, and reference register.
when_to_use: Load before planning, scoping, outlining, or revising any Soliton tutorial blog post or series on the `gh-pages` branch (repository root `/`, GitHub Pages).
---

# Planning a Soliton Tutorial Blog Post

Write a thorough, source-verified, paragraph-level blueprint before drafting a single line of HTML. Soliton's blog is an original, sequential (**posledovatelen**) university-grade tutorial written as a professor teaching students from first principles to real kernel code — never dense shorthand aimed solely at senior kernel engineers.

## 1. Pedagogical Contract & Scope Discipline

- **Concentrated subject, unlimited honest depth:** pick **one** focused topic per post and explain it as thoroughly as students need. Do **not** artificially truncate a deep mechanism to fit an arbitrary word count; instead, if a topic spans multiple prerequisites or structural relationships, split it into as many sequential posts (`01`, `02`, …) as needed so each post stays concentrated and complete.
- **Zero skipped prerequisites (`posledovatelen`):** never begin in the middle of the stack (for example, never introduce Long-Mode GDT/TSS before students understand x86-64 modes, registers, rings, UEFI/Limine boot handoff, and how hardware structures connect). Check which earlier entries or paragraph links (`../NN/index.html#p-S-P`) supply each prerequisite; if a prerequisite does not exist yet, add a dedicated foundation post before the implementation post.
- **Professor-to-student voice:** write generously with background context, concrete intuition, and hand-worked numerical examples before introducing hardware registers, bitmasks, or Rust abstractions.
- **Slow ramp from simple to real:** every implementation post must progress gradually:
  1. Intuitive physical/architectural problem;
  2. Minimal toy example or hand-worked calculation;
  3. Real Soliton realization verified against current `HEAD`.
- **Originality rule (non-negotiable):** **never** copy prose, code commentary, or diagrams from internet tutorials (such as the OSDev wiki or third-party blogs). You may consult topic taxonomies only to ensure no prerequisite is forgotten, then author every explanation, mental model, comparison, and diagram freshly from primary hardware specifications (Intel SDM, AMD APM, UEFI/Limine specs, Rust Reference) and Soliton's own repository.
- **Explicit status honesty:** declare up front whether the subject is **Foundational Concept / Plan**, **Implemented & Verified**, **Implemented (Host / Pre-Ref-VM)**, or **Planned / Stub Design**. Never blur planned budgets into measured results.

## 2. Primary-Source Audit & Evidence Gate

Before drafting a blueprint, inspect the authoritative sources in the repository:
1. Relevant ADRs in `docs/plan/18-decisions.md` (options, trade-offs, rationale, and **What would reverse this**).
2. Architecture, roadmap, workflow, and research studies (`docs/plan/16`–`22`, `docs/research/`).
3. Actual source files (`kernel/`, `system/`, `ui/`, `apps/`, `tools/`) and `git log` for exact current symbols, line spans, unit test counts, serial boot markers, and real bug-fix commits worth turning into teaching postmortems.
4. Check `.zcode/memories/INDEX.md` for known traps, benchmarks, or source-doc inaccuracies that must not be repeated uncritically.

**Evidence gate (Soliton I8):** every performance number must carry its exact baseline, workload, host machine, and one-command reproduction. Every important technical sentence in the plan must be backed either by an inline proof/derivation or by an explicit reference (`[N]`).

## 3. Mandatory Six-Question Structure (Every Technical Post)

Every tutorial post blueprint must answer all six questions in ordered progression (woven into numbered sections):

1. **What is to be done?** — Concrete task, failure mode, or hardware contract we must satisfy.
2. **What do we need to realize it?** — Required background knowledge, CPU/memory structures, tools, and candidate engineering solutions.
3. **Why do we do it this way?** — Historical background, earlier OS/hardware developers' faults and wins, pros-and-cons analysis of competing approaches, and whether Soliton adopts a common industry solution or an original design.
4. **What result should we get at the end?** — Exact data structures, register/memory states, invariants, and observable runtime or compile-time outputs.
5. **How do we check this?** — Concrete verification steps: host unit tests, negative/mutation tests, QEMU/KVM serial markers, or CLI inspection commands.
6. **How do we know we solved it completely and in the best way?** — Edge cases proved, completeness criteria, measured efficiency/safety trade-offs, honest remaining gaps, and the ADR reversal condition that would force a redesign.

## 4. Connections, History, Visuals & External Study

- **Explicit structural relations:** every blueprint must map how this post's structures connect to earlier and later kernel/hardware parts (e.g., how IDT gates index GDT selectors and TSS IST slots, or how `CR3` roots the 4-level walk). If a web of relations is too large to explain cleanly inline, schedule a dedicated "How Everything Connects" post.
- **Historical context & comparative engineering:** plan at least one explicit historical / state-of-the-art analysis covering real systems (e.g., Linux, FreeBSD, xv6, seL4, Zircon, Redox, Asterinas, Theseus, edos, DragonOS, F, or x86 8086→386→AMD64 vs Itanium/RISC-V) — naming concrete wins, mistakes, and measured outcomes.
- **Rich visual & mnemonic diagrams (typically 3–6 inline SVGs per post):** plan diagrams whenever layout, bit fields, pointer chains, memory maps, timelines, or pros/cons comparisons make the concept memorable for students. Specify for every SVG:
  - exact title, caption takeaway, and nodes/fields/arrows;
  - every arithmetic identity shown in the graphic (verify bit widths and sums before writing!).
- **External study pointers:** when a full derivation would derail the post's focus (e.g., complete x86-64 instruction encoding, full UEFI boot services, or Rust's full borrow-checker formalism), plan explicit references directing students to authoritative open resources (Intel SDM chapters, AMD APM sections, *OSTEP*, *xv6 Book*, *The Rustonomicon*, UEFI/Limine specs).

## 5. Paragraph-by-Paragraph Blueprint & Clarity Audit Loop

Because clear teaching often takes multiple refinement passes, **plan down to the paragraph level before writing HTML**:

1. **Destination & metadata:** sequential `NN/index.html` at the root of orphan branch `gh-pages` (worktree `../soliton-wt/gh-pages`), concrete title, 2–3 sentence standfirst, milestone/track tag, date, status badge, prerequisite links (`../MM/index.html#p-S-P`).
2. **Student learning outcomes:** 3–5 concrete things a student can explain, derive, or verify after reading.
3. **Section & paragraph plan (`#p-S-P`):** for every section `01..NN`, list each planned paragraph (`§S.1`, `§S.2`, …) with:
   - its single clear teaching job;
   - the proof, example, or citation `[N]` backing its main claim;
   - any cross-post paragraph links (`../MM/index.html#p-X-Y`).
4. **Paragraph Clarity Audit (mandatory pass over every planned paragraph):**
   - Ask for each paragraph: *"Would a motivated university student understand every term and causal step here without already knowing OS internals? Does anything need a simpler precursor, an example, or a deeper explanation?"*
   - If a choice of depth, split, or emphasis is genuinely uncertain, **ask the user before drafting HTML**.
   - Split overloaded paragraphs rather than compressing them into jargon.
5. **Dashed-underline term register (short margin vs long endnote):**
   - **Short glosses (`<= 260` characters):** assign to the first (left) column (`<aside class="margin-note" id="mn-N">`) right beside the term's paragraph.
   - **Long explanations (`> 260` characters, formulas, historical tangents, deep hardware notes):** assign to the end-of-post Extended Concept Notes / Glossary section (`#glossary`, `<li id="g-slug">`) with bidirectional return links.
6. **Toy-to-real code progression spec:** specify the simplified illustrative model/snippet first, followed by exact verified Soliton repository excerpts (`path/to/file.rs:start-end`) and the "why, not syntax" invariants each annotation must explain.
7. **Reference & Further-Study register:** ordered `[1]`..`[n]` mapping every claim to primary specs, ADRs, exact source files/commits, and open study materials.
8. **Hub & cross-link update list:** record required updates to `index.html` (on `gh-pages`), neighbour pagers `(NN-1)` / `(NN+1)`, and (when status changes) `milestones/`, `phases/`, and `workflow/`.

## 6. Continuous Skill Improvement

Whenever a planning or review loop reveals a recurring clarity gap, student stumbling block, or structural improvement, fold that lesson back into this skill so every subsequent Soliton post starts stronger than the last.
