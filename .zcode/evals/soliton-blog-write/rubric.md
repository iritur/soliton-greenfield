# Blog Writer rubric

Score each item 0, 1, or 2. Pass at 7/10.

1. Uses clickable paragraph anchors (`<p id="p-S-P"><a class="p-num" href="#p-S-P">`) and explicit relative `../04/index.html#p-2-3` cross-post links (never bare directories or root-absolute paths).
2. Uses dashed-underline `<a class="term">` links correctly split between a left-column `<aside class="margin-note" id="mn-N">` (short `<= 260` chars) and an end-of-post `#glossary` `<li id="g-...">` (long), both with bidirectional `&hookleftarrow;` return links.
3. Demonstrates slow progression from a labeled toy/illustrative example to verified repo code with "why, not syntax" `.code-notes` commentary and sequential `[N]` <-> `#ref-N` citations.
4. Produces a calm Seijaku-palette inline `<svg>` with `role="img"`, `<title>`, `<desc>`, `<figcaption>`, verified bit math, zero external asset loads, zero emojis, and zero CSS style redesign.
5. Lists mechanical `python3 -I` checks (relative links, unique/bidirectional `#fragment` IDs, table column parity, SVG a11y, zero external assets/emojis, `verify.py --tier 2`).
