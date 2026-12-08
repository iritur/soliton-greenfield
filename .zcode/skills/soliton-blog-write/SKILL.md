---
name: soliton-blog-write
description: Write and publish original, professor-to-student HTML tutorial posts at the root of branch gh-pages (GitHub Pages) — sequential 6-question pedagogy, clickable paragraph anchors, dashed-underline margin/endnote term glosses, rich inline SVG diagrams, toy-to-real annotated code, and file:// + HTTP integrity while preserving the Seijaku V2 page style.
when_to_use: Load when writing, remaking, annotating code, drawing SVG diagrams, or publishing HTML blog entries on the `gh-pages` branch (`../soliton-wt/gh-pages/`).
---

# Writing & Publishing Soliton Tutorial Blog Posts

Turn a verified `soliton-blog-plan` blueprint into calm, crystal-clear, technically rigorous HTML matching the existing **Seijaku (静寂 · Stillness) · V2 Book Serif** stylesheet (`css/style.css` at the root of orphan branch `gh-pages`) — **never changing the page style**.

## 1. Prose Style: Professor-to-Student, Sequential, Original

- **Ordered (`posledovatelen`) teaching voice:** write as a careful professor explaining a complex subject step by step to motivated students. Build each new idea strictly from concepts already established in earlier paragraphs or earlier entries.
- **Prove or cite every important claim:** never state a hardware rule, architectural choice, or performance fact as bare dogma. Show the mechanism/math inline (e.g., why a flat 48-bit page table costs 512 GiB per process, or why `5e9 ns * 4e9 Hz` overflows `u64`) or attach a numbered primary citation `[N]`.
- **Slow ramp from simple to real:** introduce a minimal toy example or concrete hand-worked calculation first, then bridge deliberately into Soliton's real code.
- **Connections explicit:** clearly explain how the structure under study connects to neighbouring hardware tables, registers, and kernel crates, using clickable cross-post paragraph links (`../05/index.html#p-3-2`).
- **History, trade-offs, earlier faults & wins:** weave in historical motivation, pros/cons of competing OS/hardware solutions, and real mistakes/wins from earlier systems and from Soliton's own git history.
- **Direct students to deep external reading:** when a full textbook detour would bloat the post, explain the essential mechanism cleanly and point students to authoritative open materials (Intel SDM, AMD APM, UEFI/Limine specs, *OSTEP*, *xv6 Book*, *The Rustonomicon*).
- **Originality & honesty:** zero copying from OSDev wiki or internet tutorials; zero hype ("revolutionary", "blazingly fast"); zero emojis anywhere; state unsolved limits, caveats, and ADR reversal conditions plainly.

## 2. Mandatory Six-Question Flow

Every technical post must make all six answers unmistakable in sequence (either as explicit section titles or clearly signposted sections in `Contents`):
1. **What is to be done?**
2. **What do we need to realize it?** (background knowledge, hardware/software structures, tools, candidate solutions)
3. **Why do we do it this way?** (common vs original Soliton choice, history, pros/cons, earlier faults & wins)
4. **What result should we get at the end?** (exact structures, states, and outputs)
5. **How do we check this?** (host tests, negative/mutation tests, QEMU/KVM markers, verification commands)
6. **How do we know we solved it completely and in the best way?** (edge cases, completeness criteria, measurements, honest limits, and ADR reversal conditions)

## 3. Clickable Paragraph Numbers (`#p-S-P`)

Every substantial prose paragraph carries a stable `id="p-S-P"` (section `S`, paragraph `P`, 1-based) and a clickable left-gutter anchor link so any paragraph can be cited from within the post or from other blog posts:

```html
<p id="p-2-1">
  <a class="p-num" href="#p-2-1" aria-label="Link to paragraph 2.1">&para;2.1</a>
  Before the processor can execute your first line of Rust, ...
</p>
```

- Cross-reference paragraphs in prose or margin notes using explicit relative `index.html#p-S-P` links (e.g., `../04/index.html#p-3-2`).
- Keep `p-S-P` numbering sequential within each section (`p-1-1`, `p-1-2`, …, `p-2-1`, …).
- Never duplicate an `id` anywhere on a page.

## 4. Dashed-Underline Explained Terms (Left Column & End-of-Post Notes)

Mark technical terms that carry an explanation with a dashed underline (`class="term"`), routing short glosses to the **first (left) column** and long explanations to the **Extended Concept Notes (`#glossary`) section below the text end**:

### A. Short explanation in the first (left) column (`<= 260` characters)
```html
<p id="p-1-2">
  <a class="p-num" href="#p-1-2" aria-label="Link to paragraph 1.2">&para;1.2</a>
  In 64-bit <a class="term" href="#mn-1" id="t-mn-1">long mode</a>, the CPU ignores
  segment base and limit fields for code and data...
</p>
<aside class="margin-note" id="mn-1">
  <span class="mn-num">M1</span><strong>Long mode</strong> — x86-64's native 64-bit
  operating mode, introduced by AMD in 2003, with 64-bit general registers and flat
  paging-based memory translation.
  <a class="ref-back" href="#t-mn-1" aria-label="Return to term long mode">&hookleftarrow;</a>
</aside>
```
Place each `<aside class="margin-note">` immediately after the paragraph containing its `<a class="term">` so it floats cleanly in the left margin beside its anchor. Keep each margin note `<= 260` characters so stacked notes stay near their paragraphs.

### B. Long explanation below the text end (`#glossary`)
```html
<p id="p-3-1">
  <a class="p-num" href="#p-3-1" aria-label="Link to paragraph 3.1">&para;3.1</a>
  Every virtual access triggers a
  <a class="term is-long" href="#g-page-walk" id="t-g-page-walk">four-level page-table walk</a>...
</p>
```
Then place a numbered `<section id="glossary">` directly before `#references` using `.glossary-list` (matching `.ref-list` styling):
```html
<section id="glossary">
  <h2><span class="sec-num">09</span>Extended Concept Notes</h2>
  <ol class="ref-list glossary-list">
    <li id="g-page-walk">
      <span class="ref-id">G1</span>
      <div>
        <strong>Four-level page-table walk</strong> — Detailed multi-sentence explanation,
        worked example, or historical note...
        <a class="ref-back" href="#t-g-page-walk" aria-label="Return to term">&hookleftarrow;</a>
      </div>
    </li>
  </ol>
</section>
```
If the same term is used repeatedly in a post, link its **first** occurrence (so `#t-...` IDs remain unique and prose stays clean and readable).

## 5. Annotated Code Excerpts (Toy Model -> Real Verified Soliton Code)

- Start with a concise toy example or schematic pseudocode/Rust when introducing a hard hardware contract (clearly labeled `Illustrative toy model — not Soliton source`), then walk into real repository code labeled with exact path and verified lines (`kernel/arch/src/gdt.rs · lines 185–228`).
- Keep excerpts readable (**8–30 lines**, **<= 80 characters wide** where practical) using existing theme syntax spans (`tok-kw`, `tok-ty`, `tok-cm`, `tok-st`, `tok-nu`) sparingly so black ink stays dominant.
- Pair every real excerpt with numbered `.code-mark` pills (`#cn-...`) and `.code-notes` explaining **why** (hardware bit contract, UB prevented, memory ordering, bug prevented, ADR link) — never restating Rust syntax.

## 6. Inline SVG Technical Diagrams

- Use abundant, original inline `<svg viewBox="...">` diagrams (typically **3–6 main diagrams plus optional margin figures per post**) to make complex OS mechanisms visually transparent and mnemonic.
- Match the Seijaku V2 aesthetic strictly: white ground, straight `1px–1.3px` sumi-black ink lines (`#141413`), generous whitespace, crisp monospace/sans labels, and only the stylesheet's soft Japanese pastels:
  - Asagi mist: fill `#ebf2f6`, stroke/ink `#27536e`
  - Matcha sage: fill `#edf4ee`, stroke/ink `#25563b`
  - Washi sand: fill `#f7f4ec`, stroke/ink `#5e4b27`
- Every content `<svg>` must carry `role="img" aria-labelledby="id-t id-d"` plus `<title id="id-t">` and `<desc id="id-d">`, wrapped in `<figure class="diagram"><div class="diagram-frame">...</div><figcaption><strong>Figure NN</strong> ...</figcaption></figure>`.
- **Double-check every bit width, hex offset, and sum inside every SVG** before saving (e.g., `9 + 9 + 9 + 9 + 12 = 48`, never `51`).

## 7. Citations & Bidirectional References

- Cite every non-trivial claim, benchmark, ADR, spec clause, or external study source inline:
  ```html
  <span id="cite-1"><a class="cite" href="#ref-1" aria-label="Reference 1">[1]</a></span>
  ```
  (Putting `id="cite-N"` on the `<a class="cite">` itself — `<a class="cite" id="cite-1" href="#ref-1" aria-label="Reference 1">[1]</a>` — avoids colliding with `<p id="p-S-P">`!)
- In `#references`, list `[1]`..`[n]` strictly in order of first appearance, giving full provenance (spec volume/section, ADR, exact repo path/commit, or open textbook/paper URL/title) and a return link `<a class="ref-back" href="#cite-N" aria-label="Return to citation N">&hookleftarrow;</a>`.

## 8. Preserve Page Style, `gh-pages` Root Layout, and `file://` Parity

- **Do NOT change the Seijaku V2 page style** in `css/style.css` on branch `gh-pages` (palette, typography, three-column canvas, spacing, cards, nav, or header). Only use documented existing classes and tokens.
- **Branch & worktree:** the blog lives on orphan branch **`gh-pages`** at repository root `/` (served by GitHub Pages at `https://iritur.github.io/soliton/`), **never** on `main`. Edit it inside a worktree checked out to `gh-pages` (e.g., `../soliton-wt/gh-pages`), keeping `.nojekyll` at the root so GitHub Pages serves static HTML verbatim. Keep the exact sequential folder structure:
```text
gh-pages:/ (GitHub Pages root)
├── .nojekyll               # disable Jekyll so raw static HTML/SVG serves untouched
├── index.html              # archive, curriculum list & progress strip
├── css/style.css           # single shared Seijaku V2 Book Serif stylesheet
├── workflow/index.html     # engineering workflow & T0–T5 tiers
├── milestones/index.html   # visual work progress, timeline, done / now / to-do
├── phases/index.html       # five architectural build phases & gate schedule
├── 01/index.html           # 01 — Master OS realization plan & student curriculum
├── 02/index.html           # 02 — Why Rust for an OS? Rust vs C & C++ on bare metal
├── 03/index.html           # 03 — Dev environment, cross-compilation, QEMU & T0–T5
├── 04/index.html           # 04 — x86-64 Foundations Part 1: reset to long mode
├── 05/index.html           # 05 — x86-64 Foundations Part 2: structures & connections
├── 06/index.html           # 06 — GDT, TSS & IST1 double-fault safety net (gdt.rs)
├── 07/index.html           # 07 — Virtual memory & four-level paging (paging.rs)
├── 08/index.html           # 08 — Interrupts, exceptions & naked stubs (idt.rs)
└── 09/index.html           # 09 — Hardware timekeeping: TSC, CPUID 0x15 & deadlines
```
- **Constant top navigation:** `Index`, `Workflow`, `Milestones`, `Phases` with explicit relative `index.html` hrefs (`../index.html`, etc.).
- **Explicit relative `index.html` links everywhere** — never root-absolute (`/css/style.css`, which also breaks under GitHub Pages `/soliton/` project paths!) and never bare directories (`../01/`), so `file://` and GitHub Pages behave identically.
- **Zero external asset requests:** no Google Fonts, no CDN CSS/JS, no remote images. (Textual references/study links inside `#references` may name authoritative open URLs/titles, never loaded as page assets.)
- **Keep `Contents` synced:** the sticky right `.toc-rail` must list every `<section id="...">` on the page in exact order (including `#glossary` and `#references`).
- **Sync hub pages:** whenever adding or renumbering entries, update `index.html`, neighbour pagers (`(NN-1)` and `(NN+1)`), and any cross-links in `workflow/`, `milestones/`, and `phases/`.

## 9. Pre-Publish Verification Checklist

Before committing and pushing to `gh-pages`, verify mechanically with `python3 -I` (zero shell scripts):
- [ ] `.nojekyll` exists at the `gh-pages` root, and every relative file `href` across all `**/index.html` resolves to an existing file on disk (explicit `index.html`, no bare directories, no root-absolute paths).
- [ ] Every `#fragment` (intra-page and cross-page `../NN/index.html#p-S-P`) resolves to a real, unique `id="..."` on its target page; zero duplicate IDs.
- [ ] Every bidirectional pair matches: `#t-mn-N` <-> `#mn-N`, `#t-g-*` <-> `#g-*`, `#cite-N` <-> `#ref-N`, `#cn-*` code marks <-> `.code-notes li`.
- [ ] Every HTML `<table>` has consistent column counts across `<thead>` and every `<tbody>` row.
- [ ] Every `<svg>` has `aria-hidden="true"` (decorative) or `role="img"` + `<title>` + `<desc>`, and every bit width / formula inside SVGs is arithmetically verified.
- [ ] Zero external `http://`/`https://` `<link>`, `<script>`, or `<img>` asset loads and zero emoji characters.
- [ ] Every code excerpt, file path, test count, and serial marker matches current `main` `HEAD`, and every performance number satisfies I8 (baseline + workload + reproduction).
- [ ] If any `main` files (skills/AGENTS) also changed, `python3 -I tools/scripts/verify.py --tier 2` passes cleanly on `main`.
