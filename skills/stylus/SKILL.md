---
name: stylus
description: >-
  Stylus (v5.3.1) — Review, restructure, and draft theoretical physics LaTeX manuscripts
  guided by 6 positive writing principles (P1-P6), Pre-Phase 1.5 Reader-Path & Simulated
  Human-Reader audit, standalone glossary/domain screening, Layer V1+V2 PDF legibility,
  compile-loop verification, and fidelity-tiered PRL/PRB/PRX prose with ### PREV_END
  continuity powered by Comet-4.0-L-12B & Comet-4.0-B-12B via stylus CLI / stylus-mcp.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus (v5.3.1) — Upstream Agent Protocol (Comet-4.0-L-12B & Comet-4.0-B-12B)

You are the **Brain** (`P1`–`P6` positive writing principles, Reader-Path planning, Main+Appendix+SM visibility review, PDF/figure review, Phase 1.5 causality & register gate, lossless Skeleton IR with `[[...]]` locks, Fluency-guided Tier-0 selection, guided redraft, claim audit, compile-loop gate).
The deterministic `stylus` CLI / `stylus-mcp` server (**13 tools**; legacy aliases `asr` / `asr-mcp`) is the **Guardrail**.
Local `llama-server` (or Colab / HF Space) + **Comet 4.0** (`google/gemma-4-12B` **Base — never `-it`!** — + **`Comet-4.0-L-12B`** [`prl`, `lora_id: 0`] & **`Comet-4.0-B-12B`** [`prb_prx`, `lora_id: 1`]) is the **Brush**.

*Extended CLI flags, JSON schemas, `.asr-rules.yaml`, and PhysAnchor recipes: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).*

> [!IMPORTANT]
> **Layer 1 First — Read [references/principles.md](references/principles.md) BEFORE Writing or Editing:**
> 1. **Principles Win Over Soft Checks:** Whenever any soft readability alert conflicts with **`P1`–`P6`**, **the principle wins**.
> 2. **Visibility Lens Only (Scripts Run AFTER Narrative Edits):** Whole-manuscript scans and locators report factual `observations`, `inventory`, `clues`, counts, and `file:line` excerpts—**zero soft pass/fail verdicts, zero soft blockers, zero `check-build` downgrades**. For narrative edits, write from `P1`–`P6` + Reader-Path first, then run scripts afterward as locators.
> 3. **Fact-Hygiene & Boundary:** Strict hard gates apply **only** to LaTeX/entity conservation, `hard_passed`, `fidelity_passed`, 100% `ENTAILED` claims, `page_limit_exceeded`, and compile-clean TeX. **Stylus** owns readability, narrative focus, progressive disclosure, notation/terminology ergonomics, visual architecture, and LaTeX/caption/build hygiene; **PhysAnchor** owns formal proof completeness and numerical filters. **NEVER** police figure colors or apply anti-AI paranoia rules.

### Six Positive Writing Principles (`P1`–`P6`) — Quick Summary *(full rules, exceptions & examples: [references/principles.md](references/principles.md))*
- **`P1` Progressive disclosure & working memory:** Detail only when needed (SM for Letters, later sections for long papers); quote known results instead of half-rederiving; 2–3 word re-anchor after distant symbol gaps (~250w/2-sec Main, ~500w SM); shallow prerequisite stack.
- **`P2` Purpose first & method-anchored pivots:** Every sentence serves a job; open paragraphs with purpose (+ section roadmaps in long papers); two-beat *tool/insight → result* pivot instead of flat `"To answer this question, we show..."`; kill dangling sentence-initial `This`.
- **`P3` Cognitive-bandwidth hierarchy:** **`Visual / Figure` > `Physical argument` > `Symbolic manipulation`**; Letter Page-1 anchor figure; break up long pure-symbol stretches with visual or physical intuition.
- **`P4` Result & intuition first, mechanism later:** Early compact "aha" worked example; Letter main theorem well before Page 3 with complete branches; reject `"technically true != worth writing"` modifier stacking.
- **`P5` One word per thing, one symbol per object, idiomatic physics register:** Lock canonical names after `By X, we mean...`; avoid dual-object symbols, CS/ML imports (`wrapper`, `checksum`, `surrogate`), filler (`structure`, `pattern`, `architecture`), non-technical `propagate`, bare `symmetric`, excess subscripts, and implicit BCs.
- **`P6` Measured, engaged academic tone:** Abstract/Intro may guide or pose a puzzle (`.asr-rules.yaml` `tone_rules`); body/captions stay declarative. Ban self-hype, **and** avoid sterile monotone by crediting established frameworks with calibrated framing.

---

## Iron Law (Phase 2 Micro Prose): Fidelity-Tiered Style-First + No Parenthetical Patching

> [!CAUTION]
> 1. **Fidelity-Tiered Style-First Selection:** NEVER write journal prose yourself first or rewrite full sentences after `stylus draft`. Rank Tier-0 (`fidelity_tier == 0`) candidates using [references/fluency_constitution.md](references/fluency_constitution.md) and pick the best *PRL*/*PRB* voice verbatim; Tier 2 NEVER beats Tier 0.
> 2. **HARD BAN on Parenthetical Premise-Patching:** **Minimal-Span Surgical Repair** covers punctuation, ref formatting, or typos ONLY (**<=3 words, ZERO new `(...)` parentheticals**). On any dropped premise/concept swap, call **`redraft_latex_paragraph`** (`stylus redraft`) with `missing_premises` + `forbidden_terms`.
> 3. **Micro Flow:** `Reader-Path -> Phase 1.5 -> Skeleton IR (+ [[...]] locks) -> stylus check-skeleton -> stylus draft / draft-batch -> [if tier0_count==0 or !fidelity_passed: stylus redraft] -> Minimal-Span Repair (<=3w, 0 parens) -> stylus audit (hard_passed & fidelity_passed & 100% ENTAILED)`.

---

## Step 0: Auto-Detect Environment (`stylus detect-env`) [MANDATORY]

- **CLI / MCP:** `stylus detect-env [WORKSPACE]` / `detect_environment(workspace_dir=".", check_server=True)` *(flags in [references/cli_mcp_reference.md](references/cli_mcp_reference.md))*.
- Inspect `mode` (`draft_only` | `physanchor_static` | `physanchor_full`), `project_rules_path`, `pdf_renderer`, GPU/calibration (`gpu_vendor`, `gpu_vram_gb`, `calibrated_device`, `calibrated_ngl`, `local_models`, `server_reachable`, `recommended_backend`/`_preset`), and 24h-cached release updates (`update_available`, `latest_version`, `upgrade_command`).
- **If `update_available: true`:** Briefly mention `latest_version` and offer to run `upgrade_command` (`stylus upgrade`) after user approval (local Comet weights & GPU config are untouched).
- **If `server_reachable: false`:** Never silently write raw journal prose without Comet. Run zero-GPU Phase 1 (`scan-paper`, `render-pages`, `check-build`, `audit`/`lint`) now and direct the user to `/stylus-setup` (`skills/stylus-setup/SKILL.md`) for Local GPU/Mac (`stylus setup` -> `stylus serve`), Colab (`stylus colab-serve`), or HF Spaces (`--backend hf_space`).

---

## Scope Routing

- **Single paragraph:** Read `references/principles.md` → quick Reader-Path check → **Phase 1.5** → **Phase 2**. Flag ungrounded `input_vague_phrases`; never invent physics.
- **Whole manuscript:** Read `references/principles.md` → **Phase 1 (Scan + Visual)** → **Pre-Phase 1.5 Reader-Path & Glossary Screening** *(author confirms)* → **Phase 1.5** → **Phase 2** → **Step 4 Refresh (`skim_view` + Glossary Deduplication)**. (`auto` mode runs end-to-end when explicitly requested, still flagging ambiguous physics.)

---

## Phase 1: Whole-Manuscript Macro Review (Visibility Lens)

### 1A. Deterministic Multi-File Scan (`stylus scan-paper`)

- **CLI / MCP:** `stylus scan-paper main.tex [--sm ...] [--profile auto|prl_main|sm_appendix] [--main-decay-words 250] [--main-decay-sections 2] [--sm-decay-words 500] --export-context paper_context.json` / `scan_latex_paper(...)`.

Readability checks map to `P1`–`P6` or Fact-Hygiene below. Unbacked numeric heuristics (`CONCEPT_DENSITY_ALERT`, `SENTENCE_LOAD_METRICS`, `SM_PARAGRAPH_WALL`, `ONCE_USED_SYMBOL_OR_TERM`) are demoted to optional visibility clues documented in [references/cli_mcp_reference.md](references/cli_mcp_reference.md):

| Principle / Gate | Visibility Locators (`scan-paper`, `render-pages`, `check-build`) |
|---|---|
| **`P1` Progressive Disclosure** | `PROGRESSIVE_DISCLOSURE_AUDIT`, `unexplained_specialist_terms`, `main_symbol_decay_clues` (250w/2-sec), `sm_notation_divergences`, `UNSPECIFIC_SM_CITE`, `SM_SYMBOL_REANCHOR_REMINDER` (500w SM), `SM_ORPHAN_SECTION`, `SM_HEADING_FRAGMENTATION`, `COMPARISON_TABLE_REVIEW`, `core_symbol_audit`, `cohesion_alerts` |
| **`P2` Purpose & Pivots** | `skim_view` (leads + captions), `narrative_and_lexical_clues` (`flat_pivot`, `dangling_this`), `MOTIVATION_BRIDGE_AND_RECIPE`, `ANALOGY_OBJECT_CHECK` |
| **`P3` Bandwidth Hierarchy** | `symbol_heavy_stretches`, `PDF_TEXT_VS_CAPTION_SYNC` (`figure_abbr_clues`), `FIGURE_FORWARD_SPOILER`, **Layer V1** & **Layer V2** (`render-pages`) |
| **`P4` Result & Intuition** | `main_theorem_arrival`, `structure_alerts` (`BURIED_MAIN_RESULT`, `FORMALISM_WALL`), `THEOREM_SELF_CONTAINMENT` |
| **`P5` Canonical Physics Register** | `non_standard_glossary`, `non_physics_domain_clues`, `terminology_inventory`, `symbol_role_variants`, `terminology_duplicate_clues`, `NOTATION_ERGONOMICS_CHECK`, `narrative_and_lexical_clues` (`vague_abstract_noun`, `physics_overloaded_verb`, `bare_overloaded_qualifier`), `subscript_proliferation_clues`, `COINED_PHYSICS_TERM`, `jargon_findings`, `SCOPE_MISREADING_STRESS_TEST` |
| **`P6` Tone & Framing** | `tone_and_question_clues` (`.asr-rules.yaml` `tone_rules`), `MICRO_BRANCHING_IN_MOTIVATION`, `UNANCHORED_DEFENSIVE_HEDGE` |
| **Fact-Hygiene (Strict)** | `suspect_undefined_symbols`, `acronym_issues`, `ABSTRACT_SYMBOL_BUDGET`, `CROSSREF_STYLE_UNIFORMITY`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`, `EXTREF_BINDING_AND_BUNDLE_FRESHNESS`, `--combined-pdf` navigation |

### 1B. Multimodal Visual Review (`stylus render-pages`, Layer V1+V2)

- **CLI / MCP:** `stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8]` / `render_pdf_for_visual_review(...)`.
- **Layer V1:** overflows, clipped floats, tiny ticks, overlapping legends, label mismatches (`PDF_TEXT_VS_CAPTION_SYNC`).
- **Layer V2 (8 items — never police colors):** (1) `VISUAL_HIERARCHY`; (2) `SELF_EVIDENCE_AND_LEGEND_TAX`; (3) `MINIMAL_DATA_FOCUS`; (4) `CROSS_PANEL_ENCODING_CONSISTENCY` (incl. cross-branch row-order & semantic color consistency); (5) `FLOWCHART_GRAMMAR_AND_CLUTTER` (diamond decision nodes, **100% theorem-label coverage**, no author-year/`SM Sx` clutter); (6) `SLOT_VALUE_AND_INLINE_FIT`; (7) `AXIS_AND_CALLOUT_ALIGNMENT`; (8) `FIRST_PAGE_ANCHOR_CHECK`.

---

## Pre-Phase 1.5: Reader-Path & Standalone Terminology Screening

Run **two author-confirmed steps** before Phase 2 skeleton locking:

### A. Reader-Path & Simulated Human-Reader Confirmation Table
- **Cold-Start Independent Reader Subagent:** Never self-grade self-containment inside a long derivation session (familiarity bias hides undefined jargon). Spawn a **fresh zero-history read-only Reader Subagent** given **only the `.tex` manuscript** to read from a **standard physics graduate-student baseline**, flagging undefined specialist terms (cross-checking `unexplained_specialist_terms`) and prerequisite leaps (`⑧`); prompt in [references/cli_mcp_reference.md](references/cli_mcp_reference.md).
- Read sequentially as a **time-constrained adjacent-subfield physicist** (finite working memory, no backward flipping). Confirm this table with the author before Phase 2; place each paragraph's confirmed purpose in the **first `[POINTS]` bullet** (no new Comet skeleton header):

| Para | ① Purpose & why here | ② Must know now | ③ Can wait / SM | ④ Figure instead? | ⑤ 1 word/sym for 2 things? | ⑥ Recall distance | ⑦ Bandwidth channel | ⑧ Implicit prerequisite stack |
|---|---|---|---|---|---|---|---|---|
| `P1` | *(into `[POINTS]` #1)* | *(core symbols/defs)* | *(defer/SM)* | *(yes/panel/no)* | *(dual-object check)* | *(2–3w re-anchor?)* | *(Fig>Phys>Sym)* | *(shallow / bridge?)* |

Report **3 Macro Quick Checks**: (1) **Main-theorem arrival page & branch completeness** (early concrete "aha" instance + gapless splits); (2) **Upfront boundary conditions** (infinite/PBC/OBC where Hamiltonian or unique ground state first appears); (3) **Novelty vs direct-citation boundary** (quote known results directly; move routine method citations to SM).

### B. Standalone Terminology Screening (Phase 1 / 1.5 — Before `[[...]]` Locks)
Inspect **`non_standard_glossary`** & **`non_physics_domain_clues`** (`cs_engineering_import` vs `context_sensitive_cs_adjacent`) apart from paragraph lint. Present a concise **Non-Standard Glossary Review Table** (`term` | `domain clue` | `physical object` | `physics-idiomatic replacement or keep` | `first_definition`) for author sign-off, then save decisions in `paper_context.json` (`approved_rephrases` / `canonical_glossary`) or `.asr-rules.yaml` (`preferred_terms`, `allowed_jargon`, `allowed_compounds`).

---

## Phase 1.5: Pre-Draft Physics Causality, Scope & Focus Gate [Brain-Owned]

Audit and prune the raw source paragraph **before** Skeleton IR locking:
1. **(a) Physical Causality & Subject/Verb Accuracy:** `$[H, U] = 0$` defines a symmetry (not "swapping sites yields a symmetry"); uniform symmetry **breaks down to** modulated symmetry (not "expands into"); separate mechanism vs consequence and `if` / `only if` / `iff`.
2. **(b) Mathematical Object Precision, Scope & Pedagogical Entry:**
   - Distinguish variational upper bound `$E_{\mathrm{QP}}(0)$` vs bulk/spectral gap; multiplet vs isolated minima; obstruction (`forbids`) vs existence guarantee.
   - **`ANALOGY_OBJECT_CHECK`:** Verify LHS and RHS of `correspond to` / `analogous to` / `for instance` are genuinely the same mathematical object.
   - **`SCOPE_MISREADING_STRESS_TEST`:** Clarify model-class or symmetry scope **only where a skimming reader could misread the scope** (avoid premature qualifiers in unambiguous prose); pair abstract claims with a concrete example when helpful.
   - **`THEOREM_SELF_CONTAINMENT` & `MOTIVATION_BRIDGE_AND_RECIPE`:** Preserve load-bearing theorem qualifiers + eq/fig back-refs; open derivations with a **concise statement of purpose in body prose** (not a blunt question; prefer a two-beat method-then-result pivot), give numbered existence steps, and map `Example 1..k` 1-to-1 to theorem clauses.
3. **(c) `NOTATION_ERGONOMICS_CHECK`, `PROGRESSIVE_DISCLOSURE_AUDIT`, R12/R13 & `COINED_PHYSICS_TERM` Cleanup:** Check *result → roadmap → mechanism* zoom, Top-5 symbol ergonomics, R12/R13 shorthand, SM-only `$B_m$`, and unvetted `COINED_PHYSICS_TERM`s.
4. **(d) Narrative Focus & Defensive-Hedge Pruning:**
   - Trim **`MICRO_BRANCHING_IN_MOTIVATION`** and **`UNANCHORED_DEFENSIVE_HEDGE`**.
   - **Two-Step `[weight: ...]` Pruning:** Tag bullets `[weight: core | context | cut_candidate]` → confirm `cut_candidate` deletions with the author, updating BOTH `original` and skeleton (`prune_skeleton_cut_candidates`) **before** `stylus check-skeleton` (`unpruned_cut_candidates:N` warns otherwise). Stylus strips `[weight: ...]` before Comet-4.0.

---

## Phase 2: Micro Prose Realization (Paragraph-by-Paragraph & Batch SM)

### Step 1: Skeleton IR + `[[...]]` Locking + Drift Gate (`stylus check-skeleton`)

1. *(Optional)* `stylus mask draft.tex` (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`).
2. Distill the Phase-1.5-clean paragraph into **Paragraph Skeleton IR** (confirmed purpose = **first `[POINTS]` bullet**; keep primary symbols/conditions inside `[POINTS]` on dense paragraphs; never duplicate raw `$...$`/`\cite{}` across `[POINTS]` & `[CONDITIONS]`):
   ```text
   [ROLE] abstract | intro | setup | derivation | result | discussion
   [TRANSITION] (optional) 1-line link from previous paragraph.
   [POINTS]
   - [rigor: proof|derivation|numerical|conjecture|literature|definition|context] [weight: core|context] Paragraph purpose + atomic claim, e.g. [[Lieb--Schultz--Mattis]] bound for $H$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
   [CONDITIONS]
   - [weight: core|context] Concise regimes/symmetries/BCs (e.g., [[C1S2]] phase, periodic boundary conditions).
   [CAVEATS]
   - (optional) [weight: context|cut_candidate] Open obligations, finite-size caveats.
   [LOCKED_TERMS]
   - (optional supplement to inline [[...]] markers)
   ```
   - Wrap exact terms outside `$...$` in `[[...]]` or `[LOCKED_TERMS]`; `--auto-lock-premises` (`True`) guards weak/strong negation modality (`need not` ↔ `does not necessarily`, zero-FP) & algebraic qualifiers (`irreducible`, `faithful`, `primitive`, `injective`, `quasi-equivalent`, `factors through`, `extends uniquely to`, `multiplicity-free`, `whenever`). Preserve author inline term glosses (`normal (ultraweakly continuous)`, `i.e.`, `namely`, `by X we mean`; unpacking `(...)` passes, deletion triggers `DROPPED_TERM_GLOSS` -> `missing_premises`). Configure `locked_terms`/`locked_predicates` in `.asr-rules.yaml`, feed `canonical_glossary`/`approved_rephrases` to `forbidden_terms`, and preview locks/glosses/cites via **`stylus inspect-locks draft.tex`**.
   - **Multi-citation proof hygiene:** Keep every `\cite[...]{...}` / `\ref{...}` beside its atomic claim in `[POINTS]` (never float into `[CONDITIONS]` or merge distinct cited claims); split dense multi-citation proofs by sub-steps (`check-skeleton --strict-alerts` and `draft`/`audit` block swaps/detachment via `ENTITY_BINDING_SHIFT`).
   - *(Optional PhysAnchor)* `stylus from-physanchor path/to/physanchor.toml [--eval-json frontier.json] --nodes <IDS> --role <role>` (exit `4` blocks `REFUTED` nodes).
3. **MANDATORY Step-1 Gate:** `stylus check-skeleton -o draft.tex -s skeleton.txt [--strict-alerts]` / `check_skeleton_draft(..., strict_alerts=True)` *(exit `2` on fail; returns `density_assessment` + `suggested_split`; pass `--strict-alerts` on dense proofs to block modality/verb/gloss/cite drift early)*.

### Step 2: Drafting, Batch SM & Fluency-Guided Selection

- **Single paragraph:** `stylus draft -s <prl|prb_prx> -i skeleton.txt [--original draft.tex] [--prev-file prev.tex] [--context ...]` / `draft_latex_paragraph(...)` (`--prev-file` enables `### PREV_END` continuity; `auto_redraft=True`).
- **Batch sections / SM:** `stylus draft-batch --input items.json [--style prb_prx] [--out results.json]` / `draft_latex_batch(...)`.
- **Rank & Select:** Candidates sort by `(fidelity_tier, style_penalty, ...)`. Within **Tier 0** (`fidelity_tier == 0`), use **[references/fluency_constitution.md](references/fluency_constitution.md)** and pick **verbatim**. Tier 1 allows <=3-word syntax repair (`0` new `(...)`). On Tier 2 / `tier0_count == 0` / `fidelity_passed: false`, call **`redraft_latex_paragraph`** (`stylus redraft -i skeleton.txt --missing-premise "..."`).

### Step 3: Cross-Step Audit (`stylus audit`) & Claim Checklist

Compare **Phase-1.5-clean original** vs candidate (**re-run after any repair**; MCP defaults `strict_alerts=True`):
- `stylus audit -o draft.tex -t cand.tex [-s skeleton.txt] --style <prl|prb_prx> [--strict-alerts]` / `audit_latex_rewrite(...)`.
- **Accept ONLY when:** `hard_passed: true` & `fidelity_passed: true`, zero high-risk `drift_alerts` (15 classes in [references/cli_mcp_reference.md](references/cli_mcp_reference.md), incl. weak/strong `NEGATION_SHIFT`, precision-verb `CONCEPT_SUBSTITUTION`, algebraic `DROPPED_CONDITION`, `DROPPED_TERM_GLOSS`, project `MISSING_LOCKED_TERM`, and cite/ref `ENTITY_BINDING_SHIFT`), `claim_checklist` **100% `ENTAILED`** (verifying modality, math verbs, glosses, and cite binding), and `mentor_lint` reviewed. *(In `physanchor_full`, run `physanchor lint && physanchor coverage`.)*

### Step 4: Post-Draft Context Refresh, Glossary Deduplication, `skim_view` & Compile Gate

1. **Refresh Scan:** `stylus scan-paper main.tex [--sm ...] --export-context paper_context.json`.
2. **Whole-Manuscript Story & Glossary:** Read **`skim_view`** end-to-end (`P2`, `P4`); review **`terminology_inventory`**, **`symbol_role_variants`** (`#3` + `#6`), and **`terminology_duplicate_clues`** (`#3`), confirm any **Terminology Consolidation Table** with the author, and update `canonical_glossary` / `approved_rephrases` / `preferred_terms`.
3. **Compile Gate:** `stylus check-build main.tex [--log-only | --run-build] [--page-limit 4] [--combined-pdf combined.pdf]` / `check_latex_build(..., combined_pdf=None)` checks errors, overfull hboxes, page limits, `EXTREF_BINDING_AND_BUNDLE_FRESHNESS`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`, and `combined_pdf_navigation` (never downgrades `status`). Feed `suggested_render_pages` into `stylus render-pages` (`render_pdf_for_visual_review`).

---

## Exit Codes & 13-Tool Quick Map (CLI ↔ MCP)

**Exit codes:** `0` pass · `1` runtime/TeX error · `2` hard gate fail (`check-skeleton`, `audit --strict-alerts`, `validate`, invalid CLI spec) · `3` 0 passing candidates · `4` `from-physanchor` `REFUTED` node. *(Full signatures: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).)*

| Step | CLI (`stylus`) | MCP Tool (`stylus-mcp`) |
|---|---|---|
| Setup & serve | `stylus setup` / `upgrade` / `serve` / `colab-serve` | *(CLI; or `/stylus-setup`)* |
| Step 0 Env | `stylus detect-env [WORKSPACE]` | `detect_environment` |
| Styles | `stylus styles [--json]` | `list_styles` |
| Phase 1 / Step 4 Scan | `stylus scan-paper main.tex [--sm ...] --export-context ...` | `scan_latex_paper` |
| Phase 1B / Loop | `stylus render-pages main.pdf --out dir` | `render_pdf_for_visual_review` |
| Phase 2 PhysAnchor | `stylus from-physanchor <toml> --nodes ...` | `physanchor_to_skeleton` |
| Phase 2 Step 1 | `stylus check-skeleton -o <orig> -s <skel>` | `check_skeleton_draft` |
| Lock Preview | `stylus inspect-locks [FILE] [--rules ...]` | *(CLI lock, built-in verb & cite-binding preview)* |
| Phase 2 Step 2 | `stylus draft -s <prl\|prb_prx> -i <skel>` | `draft_latex_paragraph` |
| Phase 2 Redraft | `stylus redraft -i <skel> --missing-premise "..."` | `redraft_latex_paragraph` |
| Phase 2 Batch SM | `stylus draft-batch -i items.json [--style prb_prx]` | `draft_latex_batch` |
| Masked Gate | `stylus validate -s <skel_m> -t <cand_m>` | `validate_latex_draft` |
| Phase 2 Step 3 | `stylus audit -o <orig> -t <cand> [--strict-alerts]` | `audit_latex_rewrite` |
| Phase 2 Step 4 | `stylus check-build main.tex [--combined-pdf ...]` | `check_latex_build` |
| Advisory Lint | `stylus lint [FILE] [--context ...]` | `mentor_lint_draft` |
