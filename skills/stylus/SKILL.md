---
name: stylus
description: >-
  Stylus (v5.6.0) — Review, restructure, and draft theoretical physics LaTeX manuscripts
  guided by 6 positive writing principles (P1-P6), Pre-Phase 1.5 Reader-Path & Simulated
  Human-Reader audit, standalone glossary/domain screening, Layer V1+V2 PDF legibility,
  compile-loop verification, and fidelity-tiered PRL/PRB/PRX prose with ### PREV_END
  continuity powered by Comet-4.1-Prelude & Comet-4.1-Fugue via stylus CLI / stylus-mcp.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus (v5.6.0) — Upstream Agent Protocol (Comet-4.1-Prelude & Comet-4.1-Fugue)

You are the **Brain** (`P1`-`P6`, Reader-Path, Main+Appendix+SM & PDF review, Phase 1.5, lossless Skeleton IR + `[[...]]` locks, Fluency-guided Tier-0 selection, guided redraft, audit, compile gate).
`stylus` / `stylus-mcp` (**13 tools**; aliases `asr`/`asr-mcp`) is the **Guardrail**; `llama-server` (or Colab/HF Space) + **Comet 4.1** (`google/gemma-4-12B` **Base - never `-it`!** + **`Comet-4.1-Prelude`** [`prl`, `0`] & **`Comet-4.1-Fugue`** [`prb_prx`, `1`]) is the **Brush**.

*Extended flags, schemas, `.asr-rules.yaml`, PhysAnchor recipes: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).*

> [!IMPORTANT]
> **Layer 1 First - Read [references/principles.md](references/principles.md) BEFORE Writing/Editing:**
> 1. **Principles Win:** Whenever a soft readability alert conflicts with **`P1`-`P6`**, **the principle wins**.
> 2. **Visibility Lens Only (Scripts Run AFTER Edits):** Scans/locators emit factual `observations`, `inventory`, `clues`, counts, and `file:line` excerpts - **zero soft verdicts, blockers, or `check-build` downgrades**.
> 3. **Fact-Hygiene & Boundary:** Hard gates apply **only** to LaTeX/entity conservation, `hard_passed`, `fidelity_passed`, 100% `ENTAILED` claims, `page_limit_exceeded`, and compile-clean TeX. **Stylus** owns readability, focus, progressive disclosure, notation/terminology, visual architecture, and TeX hygiene; **PhysAnchor** owns formal proof completeness. **NEVER** police figure colors or apply anti-AI paranoia rules.

### Six Positive Writing Principles (`P1`-`P6`) *(full rules: [references/principles.md](references/principles.md))*
- **`P1` Progressive disclosure & cognitive bridge:** Detail only when needed (SM for Letters); bridge from shared classical framework (payoff per step + Appendix eq refs, not prose algebra or hollow `"see Appendix"`); one-step accurate eqs & inline/unemphasized toy eqs; `abstract_core_symbols`; 2-3w re-anchor (~250w/2-sec Main, ~500w SM); shallow prerequisites.
- **`P2` Purpose first, equal-footing & anchors:** Purpose-first leads (+ long-paper roadmaps); protect the **Gap Statement**; objective attribution; parallel facts directly (no defensive concessive/causal chains); two-beat *tool -> result* pivots; kill dangling `This` & bare `above`/`below` back-refs (`Eq./Fig./Sec.`).
- **`P3` Bandwidth & abstraction:** **`Visual / Figure` > `Physical argument` > `Symbolic manipulation`**; Page-1 Letter anchor figure; no picture-free mechanism paragraphs; one abstraction level per paragraph/diagram (no model-specific symbols in general schematics).
- **`P4` Result & intuition first:** Early "aha" example; finish each example end-to-end; Letter main theorem before Page 3 with gapless branches & corollaries right after theorems (no forward-teasing); one primary setting; reject `"technically true != worth writing"`.
- **`P5` Canonical physics register:** One word/symbol per object & slot-unique notation; accurate eqs & universal-vs-toy numbering; complete index/rep conventions; physical-level, mediator continuity & same-level orthogonal qualifiers; no body acronym redefinition or stacked acronyms; no CS/ML imports, vague fillers, or implicit BCs.
- **`P6` Measured tone & citations:** Abstract/Intro may guide (`tone_rules`); body/captions declarative. Ban self-hype, credit prior frameworks objectively, avoid sterile monotone & defensive chains; open gap != error; avoid underselling verbs; achieved-result framing & accurate plurality/exclusivity (no bare `the + superlative`); Intro foundational vs Discussion cross-paradigm citations + arXiv update check.

---

## Iron Law (Phase 2 Micro Prose): Fidelity-Tiered Style-First + No Parenthetical Patching

> [!CAUTION]
> 1. **Fidelity-Tiered Style-First:** NEVER write journal prose yourself first or rewrite sentences after `stylus draft`. Rank Tier-0 (`fidelity_tier == 0`) candidates via [references/fluency_constitution.md](references/fluency_constitution.md) and pick verbatim; Tier 2 NEVER beats Tier 0.
> 2. **HARD BAN on Parenthetical Patching:** **Minimal-Span Repair** covers punctuation, refs, or typos ONLY (**<=3w, ZERO new `(...)`**). On dropped premises/concept swaps, call **`redraft_latex_paragraph`** (`stylus redraft`) with `missing_premises` + `forbidden_terms`.
> 3. **Micro Flow:** `Reader-Path -> Phase 1.5 -> Skeleton IR (+ [[...]]) -> stylus check-skeleton -> stylus draft/draft-batch -> [if tier0_count==0 or !fidelity_passed: stylus redraft] -> Minimal-Span Repair (<=3w, 0 parens) -> stylus audit (hard_passed & fidelity_passed & 100% ENTAILED)`.

---

## Step 0: Auto-Detect Environment (`stylus detect-env`) [MANDATORY]

- **CLI / MCP:** `stylus detect-env [WORKSPACE]` / `detect_environment(workspace_dir=".", check_server=True)` *(fields: [references/cli_mcp_reference.md](references/cli_mcp_reference.md))*.
- Inspect `mode` (`draft_only` | `physanchor_static` | `physanchor_full`), `project_rules_path`, `pdf_renderer`, GPU/calibration (`gpu_vendor`, `calibrated_device`, `calibrated_ngl`, `local_models`, `server_reachable`), and 24h update check (`update_available`, `upgrade_command`).
- **If `update_available: true`:** Offer `stylus upgrade` after approval. **If `server_reachable: false`:** Never draft prose without Comet; run zero-GPU Phase 1 (`scan-paper`, `render-pages`, `check-build`, `audit`/`lint`) and point to `/stylus-setup` (`skills/stylus-setup/SKILL.md`) for Local GPU/Mac, Colab (`stylus colab-serve`), or HF Spaces (`--backend hf_space`).

---

## Scope Routing

- **Single paragraph:** Read `references/principles.md` -> quick Reader-Path -> **Phase 1.5** -> **Phase 2**. Flag ungrounded `input_vague_phrases`; never invent physics.
- **Whole manuscript:** Read `references/principles.md` -> **Phase 1 (Scan + Visual)** -> **Pre-Phase 1.5 Reader-Path & Glossary Screening** *(author confirms)* -> **Phase 1.5** -> **Phase 2** -> **Step 4 Refresh (`skim_view` + Glossary Deduplication)**. (`auto` runs end-to-end when requested, still flagging ambiguous physics.)

---

## Phase 1: Whole-Manuscript Macro Review (Visibility Lens)

### 1A. Deterministic Multi-File Scan (`stylus scan-paper`)

- **CLI / MCP:** `stylus scan-paper main.tex [--sm ...] [--profile auto|prl_main|sm_appendix] [--main-decay-words 250] [--main-decay-sections 2] [--sm-decay-words 500] --export-context paper_context.json` / `scan_latex_paper(...)`.

Locators map to `P1`-`P6` or Fact-Hygiene (optional numeric clues in [references/cli_mcp_reference.md](references/cli_mcp_reference.md)):

| Principle / Gate | Visibility Locators (`scan-paper`, `render-pages`, `check-build`) |
|---|---|
| **`P1` Progressive Disclosure** | `PROGRESSIVE_DISCLOSURE_AUDIT`, `unexplained_specialist_terms`, `main_symbol_decay_clues` (250w/2-sec), `sm_notation_divergences`, `UNSPECIFIC_SM_CITE`, `SM_SYMBOL_REANCHOR_REMINDER` (500w SM), `SM_ORPHAN_SECTION`, `SM_HEADING_FRAGMENTATION`, `COMPARISON_TABLE_REVIEW`, `core_symbol_audit`, `cohesion_alerts` |
| **`P2` Purpose & Pivots** | `skim_view`, `narrative_and_lexical_clues` (`flat_pivot`, `dangling_this`, `ambiguous_spatial_backref`, `concessive_hedge_cluster`), `MOTIVATION_BRIDGE_AND_RECIPE`, `ANALOGY_OBJECT_CHECK` |
| **`P3` Bandwidth Hierarchy** | `symbol_heavy_stretches`, `PDF_TEXT_VS_CAPTION_SYNC` (`figure_abbr_clues`), `FIGURE_FORWARD_SPOILER`, **Layer V1** & **Layer V2** (`render-pages`) |
| **`P4` Result & Intuition** | `main_theorem_arrival`, `structure_alerts` (`BURIED_MAIN_RESULT`, `FORMALISM_WALL`), `THEOREM_SELF_CONTAINMENT` |
| **`P5` Canonical Physics Register** | `non_standard_glossary`, `non_physics_domain_clues`, `terminology_inventory`, `symbol_role_variants`, `terminology_duplicate_clues`, `NOTATION_ERGONOMICS_CHECK`, `narrative_and_lexical_clues` (`vague_abstract_noun`, `physics_overloaded_verb`, `bare_overloaded_qualifier`), `subscript_proliferation_clues`, `COINED_PHYSICS_TERM`, `jargon_findings`, `SCOPE_MISREADING_STRESS_TEST` |
| **`P6` Tone & Framing** | `tone_and_question_clues` (`tone_rules`), `MICRO_BRANCHING_IN_MOTIVATION`, `UNANCHORED_DEFENSIVE_HEDGE`, `concessive_hedge_cluster` |
| **Fact-Hygiene (Strict)** | `suspect_undefined_symbols`, `acronym_issues` (+ factual `redundant_acronym_redefinition` [`from_abstract`], `stacked_acronyms`), `ABSTRACT_SYMBOL_BUDGET` (`abstract_core_symbols`), `CROSSREF_STYLE_UNIFORMITY`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`, `EXTREF_BINDING_AND_BUNDLE_FRESHNESS`, `--combined-pdf` navigation |

### 1B. Multimodal Visual Review (`stylus render-pages`, Layer V1+V2)

- **CLI / MCP:** `stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8]` / `render_pdf_for_visual_review(...)`.
- **Layer V1:** overflows, clipped floats, tiny ticks, overlapping legends, label mismatches (`PDF_TEXT_VS_CAPTION_SYNC`).
- **Layer V2 (8 items - never police colors):** (1) `VISUAL_HIERARCHY`; (2) `SELF_EVIDENCE_AND_LEGEND_TAX` (standalone readability, no orphan/truncated-premise labels or model-specific symbols in general schematics, clear reading entry); (3) `MINIMAL_DATA_FOCUS`; (4) `CROSS_PANEL_ENCODING_CONSISTENCY` (role-accurate encoding, subpanel separation, intermediate-vs-final encoding separation, cross-step example continuity); (5) `FLOWCHART_GRAMMAR_AND_CLUTTER` (diamonds, `Yes`/`No` -> consequences/next steps never examples, action-oriented step labels & single numbering scheme, 100% theorem labels, no author-year/`SM Sx`); (6) `SLOT_VALUE_AND_INLINE_FIT` (single clear purpose per figure); (7) `AXIS_AND_CALLOUT_ALIGNMENT`; (8) `FIRST_PAGE_ANCHOR_CHECK` (Abstract<->Fig. 1 alignment).

---

## Pre-Phase 1.5: Reader-Path & Standalone Terminology Screening

Run **two author-confirmed steps** before Phase 2 skeleton locking:

### A. Reader-Path & Simulated Human-Reader Confirmation Table
- **Cold-Start Independent Reader Subagent:** Never self-grade in a long derivation session (familiarity bias hides undefined jargon). Spawn a **fresh zero-history read-only Reader Subagent** given **only the `.tex` manuscript** on a **standard physics graduate-student baseline**, flagging `unexplained_specialist_terms`, prerequisite leaps (`⑧`) / hollow mechanism paragraphs, **"technically true yet reader-misleading" traps** (abstraction zig-zags, non-orthogonal contrasts, skipped mediators, sloppy/over-numbered toy eqs), and **text-theorem-figure premise/BC mismatches**; prompt: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).
- Read sequentially as a **time-constrained adjacent-subfield physicist** (no backward flipping). Confirm before Phase 2; put confirmed purpose in the **first `[POINTS]` bullet**:

| Para | ① Purpose & why here | ② Must know now | ③ Can wait / SM | ④ Figure instead? | ⑤ 1 word/sym for 2 things? | ⑥ Recall distance | ⑦ Bandwidth channel | ⑧ Implicit prerequisite stack |
|---|---|---|---|---|---|---|---|---|
| `P1` | *(into `[POINTS]` #1)* | *(core symbols/defs)* | *(defer/SM)* | *(yes/panel/no)* | *(dual-object check)* | *(2-3w re-anchor?)* | *(Fig>Phys>Sym)* | *(shallow / bridge?)* |

Report **3 Macro Quick Checks**: (1) **Arrival, cognitive bridge & scope** (early "aha", complete examples, single abstraction level, gapless splits, one setting, corollaries after theorems); (2) **Premise/BC & formula discipline** (no truncated/model-specific generic figure labels, consistent BCs, accurate one-step & universal-vs-toy eq numbering); (3) **Attribution & citations** (prior work on its own terms, Intro foundational vs Discussion cross-paradigm with scope limits, arXiv->published check).

### B. Standalone Terminology Screening (Phase 1 / 1.5 - Before `[[...]]` Locks)
Inspect **`non_standard_glossary`** & **`non_physics_domain_clues`** (`cs_engineering_import` vs `context_sensitive_cs_adjacent`) apart from lint. Present a **Non-Standard Glossary Review Table** (`term` | `domain clue` | `object` | `replace/keep` | `first_definition`) for sign-off; save to `paper_context.json` (`approved_rephrases`/`canonical_glossary`) or `.asr-rules.yaml` (`preferred_terms`, `allowed_jargon`, `allowed_compounds`, `abstract_core_symbols`).

---

## Phase 1.5: Pre-Draft Physics Causality, Scope & Focus Gate [Brain-Owned]

Audit and prune raw paragraphs **before** Skeleton IR locking:
1. **(a) Causality, Mediator, Orthogonal Qualifiers & Attribution:** `$[H, U] = 0$` defines symmetry; uniform symmetry **breaks down to** modulated symmetry; align physical level (conditions vs phases, operators vs states); keep **physical-mediator continuity** (no pseudo-causality); use **same-level orthogonal qualifiers** (no hypernym-vs-subclass); ban retroactive attribution; open gap != error, avoid underselling verbs, use achieved-result framing & accurate plurality/exclusivity (no bare `the + superlative`); verify `if`/`only if`/`iff` & `if it exists`.
2. **(b) Math Precision, Cognitive Bridge, Abstraction Level & Pedagogical Entry:**
   - Distinguish `$E_{\mathrm{QP}}(0)$` vs bulk gap, multiplet vs minima, `forbids` vs existence; catch ambiguity traps & text-theorem-figure premise/BC mismatches.
   - **Cognitive bridge, abstraction & formula precision:** Anchor in classical framework, state each step's payoff, delegate algebra to Appendix with exact eq refs (no picture-free mechanism paragraphs); one abstraction level per paragraph, complete examples end-to-end; accurate one-step eqs & inline/unemphasized toy notation eqs; corollaries right after theorems in Letters.
   - **`ANALOGY_OBJECT_CHECK`:** Verify LHS/RHS of `correspond to`/`analogous to`/`for instance` are the same object.
   - **`SCOPE_MISREADING_STRESS_TEST`:** Clarify model/symmetry scope **only where a skimmer could misread it**; pair abstract claims with a concrete example when helpful.
   - **`THEOREM_SELF_CONTAINMENT` & `MOTIVATION_BRIDGE_AND_RECIPE`:** Preserve `if it exists` + eq/fig refs; open derivations with a **purpose statement** (two-beat method->result pivot), numbered steps, and 1-to-1 `Example 1..k` mapping.
3. **(c) `NOTATION_ERGONOMICS_CHECK`, `PROGRESSIVE_DISCLOSURE_AUDIT`, Acronym/Citation & Jargon Cleanup:** Check *result -> roadmap -> mechanism* (`abstract_core_symbols`), Top-5 ergonomics, **slot-unique notation** (sub/superscript/argument roles), complete index/rep conventions, canonical symbol collisions, `redundant_acronym_redefinition`/`stacked_acronyms`, Intro foundational vs Discussion cross-paradigm citations + arXiv publication check, R12/R13, SM-only `$B_m$`, and `COINED_PHYSICS_TERM`.
4. **(d) Narrative Focus & Defensive-Hedge Pruning:**
   - **Gap Statement Guardrail:** The literature **Gap Statement** anchoring significance must **NEVER** be marked `cut_candidate`.
   - Trim **`MICRO_BRANCHING_IN_MOTIVATION`** & **`UNANCHORED_DEFENSIVE_HEDGE`**; review factual `concessive_hedge_cluster` and `ambiguous_spatial_backref` clues.
   - **Two-Step `[weight: ...]` Pruning:** Tag `[weight: core | context | cut_candidate]` -> confirm `cut_candidate` deletions with author, updating BOTH `original` and skeleton (`prune_skeleton_cut_candidates`) **before** `stylus check-skeleton` (`unpruned_cut_candidates:N` warns otherwise). Stylus strips `[weight: ...]` before Comet-4.1.

---

## Phase 2: Micro Prose Realization (Paragraph-by-Paragraph & Batch SM)

### Step 1: Skeleton IR + `[[...]]` Locking + Drift Gate (`stylus check-skeleton`)

1. *(Optional)* `stylus mask draft.tex` *(schema: `references/cli_mcp_reference.md`)*.
2. Distill the Phase-1.5-clean paragraph into **Paragraph Skeleton IR** (purpose = **first `[POINTS]` bullet**; keep primary symbols/conditions in `[POINTS]` on dense paragraphs; never duplicate `$...$`/`\cite{}` across sections):
   ```text
   [ROLE] abstract | intro | setup | derivation | result | discussion
   [TRANSITION] (optional) 1-line link from previous paragraph.
   [POINTS]
   - [rigor: proof|derivation|numerical|conjecture|literature|definition|context] [weight: core|context] Purpose + claim, e.g. [[Lieb--Schultz--Mattis]] bound for $H$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
   [CONDITIONS]
   - [weight: core|context] Regimes/symmetries/BCs (e.g., [[C1S2]], periodic boundary conditions).
   [CAVEATS]
   - (optional) [weight: context|cut_candidate] Open obligations, finite-size caveats.
   [LOCKED_TERMS]
   - (optional supplement to [[...]])
   ```
   - Lock exact terms outside `$...$` via `[[...]]`/`[LOCKED_TERMS]`; `--auto-lock-premises` guards weak/strong negation (`need not` <-> `does not necessarily`), `if it exists` (`DROPPED_CONDITION`), and algebraic qualifiers (`irreducible`, `faithful`, `quasi-equivalent`, `factors through`, `multiplicity-free`, `whenever`). Preserve inline glosses (`normal (ultraweakly continuous)`, `i.e.`, `namely`, `by X we mean`; unpacking passes, drop triggers `DROPPED_TERM_GLOSS` -> `missing_premises`). Configure `.asr-rules.yaml` `locked_terms`/`locked_predicates`, pass `canonical_glossary`/`approved_rephrases` to `forbidden_terms`, and preview via **`stylus inspect-locks draft.tex`**.
   - **Multi-citation hygiene:** Keep `\cite[...]{...}`/`\ref{...}` beside its claim in `[POINTS]` (never `[CONDITIONS]`); split dense proofs (`ENTITY_BINDING_SHIFT`).
   - *(Optional PhysAnchor)* `stylus from-physanchor path/to/physanchor.toml [--eval-json frontier.json] --nodes <IDS> --role <role>` (exit `4` blocks `REFUTED`).
3. **Step-1 Gate:** `stylus check-skeleton -o draft.tex -s skeleton.txt [--strict-alerts]` / `check_skeleton_draft(..., strict_alerts=True)` *(exit `2` on fail; returns `density_assessment` + `suggested_split`)*.

### Step 2: Drafting, Batch SM & Fluency-Guided Selection

- **Single / Batch SM:** `stylus draft -s <prl|prb_prx> -i skeleton.txt [--original draft.tex] [--prev-file prev.tex]` / `draft_latex_paragraph(...)` (`--prev-file` -> `### PREV_END`; `auto_redraft=True`); batch: `stylus draft-batch --input items.json [--style prb_prx] [--out results.json]` / `draft_latex_batch(...)`.
- **Rank & Select:** Sorted by `(fidelity_tier, style_penalty, ...)`. Within **Tier 0**, use **[references/fluency_constitution.md](references/fluency_constitution.md)** and pick **verbatim**. Tier 1 allows <=3w syntax repair (`0` new `(...)`). On Tier 2 / `tier0_count == 0` / `!fidelity_passed`, call **`redraft_latex_paragraph`** (`stylus redraft -i skeleton.txt --missing-premise "..."`).

### Step 3: Cross-Step Audit (`stylus audit`) & Claim Checklist

Compare **Phase-1.5-clean original** vs candidate (**re-run after any repair**; MCP defaults `strict_alerts=True`): `stylus audit -o draft.tex -t cand.tex [-s skeleton.txt] --style <prl|prb_prx> [--strict-alerts]` / `audit_latex_rewrite(...)`.
- **Accept ONLY when:** `hard_passed` & `fidelity_passed` true, 0 high-risk `drift_alerts` (15 classes in [references/cli_mcp_reference.md](references/cli_mcp_reference.md), incl. `NEGATION_SHIFT`, `CONCEPT_SUBSTITUTION`, `DROPPED_CONDITION`, `DROPPED_TERM_GLOSS`, `MISSING_LOCKED_TERM`, `ENTITY_BINDING_SHIFT`), `claim_checklist` **100% `ENTAILED`**, and `mentor_lint` reviewed. *(In `physanchor_full`: `physanchor lint && physanchor coverage`.)*

### Step 4: Post-Draft Refresh, Glossary Deduplication, `skim_view` & Compile Gate

1. **Refresh & Glossary:** Re-run `stylus scan-paper main.tex [--sm ...] --export-context paper_context.json`; read **`skim_view`** (`P2`, `P4`); review **`terminology_inventory`**, **`symbol_role_variants`**, **`terminology_duplicate_clues`**, confirm any **Terminology Consolidation Table**, and update `canonical_glossary`/`approved_rephrases`/`preferred_terms`.
2. **Compile Gate:** `stylus check-build main.tex [--log-only|--run-build] [--page-limit 4] [--combined-pdf combined.pdf]` / `check_latex_build(..., combined_pdf=None)` checks errors, overfull hboxes, page limits, `EXTREF_BINDING_AND_BUNDLE_FRESHNESS`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`, and `combined_pdf_navigation` (never downgrades `status`). Feed `suggested_render_pages` to `render_pdf_for_visual_review`.

---

## Exit Codes & 13-Tool Quick Map (CLI <-> MCP)

**Exit codes:** `0` pass | `1` runtime/TeX error | `2` hard gate fail | `3` 0 passing cands | `4` `from-physanchor` `REFUTED`. *(Full signatures: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).)*

| Step | CLI (`stylus`) | MCP Tool (`stylus-mcp`) |
|---|---|---|
| Setup & serve | `stylus setup` / `upgrade` / `serve` / `colab-serve` | *(CLI; or `/stylus-setup`)* |
| Step 0 Env | `stylus detect-env [WORKSPACE]` | `detect_environment` |
| Styles | `stylus styles [--json]` | `list_styles` |
| Phase 1 / Step 4 | `stylus scan-paper main.tex [--sm ...] --export-context ...` | `scan_latex_paper` |
| Phase 1B / Loop | `stylus render-pages main.pdf --out dir` | `render_pdf_for_visual_review` |
| PhysAnchor | `stylus from-physanchor <toml> --nodes ...` | `physanchor_to_skeleton` |
| Phase 2 Step 1 | `stylus check-skeleton -o <orig> -s <skel>` | `check_skeleton_draft` |
| Lock Preview | `stylus inspect-locks [FILE] [--rules ...]` | *(CLI lock/verb/cite preview)* |
| Phase 2 Step 2 | `stylus draft -s <prl\|prb_prx> -i <skel>` | `draft_latex_paragraph` |
| Phase 2 Redraft | `stylus redraft -i <skel> --missing-premise "..."` | `redraft_latex_paragraph` |
| Phase 2 Batch SM | `stylus draft-batch -i items.json [--style prb_prx]` | `draft_latex_batch` |
| Masked Gate | `stylus validate -s <skel_m> -t <cand_m>` | `validate_latex_draft` |
| Phase 2 Step 3 | `stylus audit -o <orig> -t <cand> [--strict-alerts]` | `audit_latex_rewrite` |
| Phase 2 Step 4 | `stylus check-build main.tex [--combined-pdf ...]` | `check_latex_build` |
| Advisory Lint | `stylus lint [FILE] [--context ...]` | `mentor_lint_draft` |
