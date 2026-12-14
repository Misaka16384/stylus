---
name: stylus
description: >-
  Stylus (v5.1.0) — Review, restructure, and draft theoretical physics LaTeX manuscripts
  (Main+Appendix+SM notation/jargon/shorthand review, Phase 1.5 physics causality & register
  gate, figure/PDF readability, compile-loop verification, and fidelity-tiered PRL/PRB/PRX
  journal prose with ### PREV_END continuity, guided redraft & batch drafting powered by
  Comet-4.0-L-12B & Comet-4.0-B-12B) via Stylus CLI (`stylus` / `asr`) and 13-tool MCP server (`stylus-mcp` / `asr-mcp`).
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus (v5.1.0) — Upstream Agent Protocol (Comet-4.0-L-12B & Comet-4.0-B-12B)

You are the **Brain** (environment detection, Main+Appendix+SM Layer A/B/C macro review, multimodal PDF/figure review, **Phase 1.5 pre-draft physics causality & register gate**, lossless Skeleton IR with `[[...]]` locks, Fidelity-Tiered Style-First selection, guided premise-preserving redraft, claim-by-claim auditing, and compile-loop verification).
The deterministic `stylus` CLI / `stylus-mcp` server (**13 tools**; legacy aliases `asr` / `asr-mcp` work identically) is the **Guardrail**.
Local `llama-server` (or Colab CLI / HF Space) + **Comet 4.0** (`google/gemma-4-12B` **Base — never `-it`!** — + **`Comet-4.0-L-12B`** [`prl`, `lora_id: 0`] & **`Comet-4.0-B-12B`** [`prb_prx`, `lora_id: 1`]) is the **Brush**.

*Full flags, JSON fields, multi-adapter YAML, `.asr-rules.yaml`, and PhysAnchor recipes: [references/cli_mcp_reference.md](references/cli_mcp_reference.md).*

> [!IMPORTANT]
> **Golden Principle — Scientific Readability & Stylus × PhysAnchor Boundary:**
> Every edit MUST improve precision, clarity, notation findability, or visual/typesetting legibility for a working physicist.
> - **Boundary:** **Stylus** owns readability, narrative focus, cognitive load, notation findability, visual architecture, and LaTeX/caption/build sync. **PhysAnchor** owns formal proof completeness, numerical plot/data filters, and mathematical equivalence behind prose analogies.
> - **NEVER** police figure color palettes or apply anti-AI paranoia rules; `.asr-rules.yaml` & `physanchor.toml` are optional.

## Iron Law (Phase 2 Micro Prose): Fidelity-Tiered Style-First + HARD BAN on Parenthetical Patching

> [!CAUTION]
> **The 12B Comet Brush's irreplaceable value is authentic theoretical physics journal voice** (*PRL*/*PRB* cadence, concise transitions, physics idiom).
> 1. **Fidelity-Tiered Style-First Selection:** NEVER write polished journal prose yourself first, and NEVER rewrite full sentences after `stylus draft`. Pick the strongest voice **strictly from Tier-0 zero-drift candidates** (`fidelity_tier == 0`); a smoother drifting candidate (Tier 2) NEVER beats a zero-drift Tier-0 candidate.
> 2. **HARD BAN on Parenthetical Premise-Patching:** **Minimal-Span Surgical Repair** is strictly limited to punctuation, ref formatting, or tiny typos (**≤3 words, ZERO new `(...)` parentheticals**). NEVER stuff a dropped premise, condition, quantifier, or caveat into manually added `(...)`! Whenever an audit or diff check catches a dropped premise/condition/quantifier/concept swap, you **MUST** call **`redraft_latex_paragraph`** (`stylus redraft`) with `missing_premises` + `forbidden_terms` (回炉重排) so Comet natively re-flows the paragraph with missing premises inlined into `[POINTS]`.
> 3. **Micro Flow:** `Phase 1.5 Causality/Register Fix -> Skeleton IR (+ [[...]] locks) -> stylus check-skeleton -> stylus draft / stylus draft-batch -> [if tier0_count==0 or fidelity_passed==False: stylus redraft] -> Minimal-Span Repair (≤3 words, 0 new parens) -> stylus audit (hard_passed & fidelity_passed & 100% ENTAILED)`.

---

## Step 0: Auto-Detect Environment (`stylus detect-env`) [MANDATORY]

- **CLI:** `stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]`
- **MCP:** `detect_environment(workspace_dir=".", check_server=True)`

Inspect `mode` (`draft_only` | `physanchor_static` | `physanchor_full`), `project_rules_path`, `pdf_renderer`, hardware/calibration fields (`gpu_vendor`, `gpu_vram_gb`, `calibrated_device`, `calibrated_ngl`, `local_models`, `server_reachable`, `recommended_backend`, `recommended_preset`). Native plugin installs (Antigravity, Claude Code, Codex) auto-detect as `managed_by_native_plugin`.

### Unreachable-Server Triage (`server_reachable: false`)

Do **NOT** silently fall back to writing raw journal prose without Comet:
1. **Zero-GPU Immediate Value:** Phase 1 review (`scan-paper`, `render-pages`, `check-build`) + deterministic `audit`/`lint` need 0 GPU and run right now.
2. **Recommend Phase-2 Compute Path** (or direct to `/stylus-setup` in `skills/stylus-setup/SKILL.md`):
   - **Local GPU (`>= 8 GB` CUDA/Vulkan) / Apple Silicon (`>= 16 GB`):** `stylus setup` (calibrates discrete GPU & safe `ngl=38` on 8 GB Windows GPUs) then **`stylus serve`** from any workspace.
   - **Colab CLI:** `stylus colab-serve start --gpu T4` → `stylus colab-serve tunnel [--transport auto|ssh|exec_bridge]` → `stylus colab-serve stop` (`0.00 CU/hr`).
   - **HF Spaces ZeroGPU:** `--backend hf_space --base-url https://<user>-<space>.hf.space` (local masking keeps equations as `<MATH_k>` before HTTP).

---

## Scope Routing (Dual-Mode)

- **Single paragraph:** Skip Phase 1 → run **Phase 1.5** → **Phase 2**. Flag ungrounded `input_vague_phrases` for the author; never invent physical meaning.
- **Whole manuscript:** Run **Phase 1 (Layers A+B+C + Visual Review)** → **Phase 1.5** → **Phase 2**:
  - **Default Two-Phase Mode:** Present a concise **Macro Action Plan** (Layers A/B/C + Phase 1.5 causality/jargon fixes + concrete rephrases) for author approval before editing and entering Phase 2.
  - **`auto` Mode** *(only when explicitly requested)*: Run end-to-end without a midpoint pause, still flagging genuinely ambiguous physics.

---

## Phase 1: Whole-Manuscript Macro Review (Layers A + B + C)

### 1A. Deterministic Multi-File Scan (`stylus scan-paper`)

- **CLI:** `stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] [--profile auto|prl_main|sm_appendix] --export-context paper_context.json [--json | --no-json]`
- **MCP:** `scan_latex_paper(main_tex, sm_tex=..., rules_path=..., export_context="paper_context.json", profile="auto")`

Review all three layers (details in [references/cli_mcp_reference.md](references/cli_mcp_reference.md)):
1. **Layer A — Main + Appendix + SM:** scans all regions uniformly:
   - Fix `suspect_undefined_symbols`, `acronym_issues`, `ONCE_USED_SYMBOL_OR_TERM` (1x main-prose symbols/modifiers), `ABSTRACT_SYMBOL_BUDGET` (PRL abstract allowlist), and `.asr-rules.yaml` hits.
   - **`jargon_findings` (5 categories):** `unpackable_compound`, `vague_metaphor` *(record concrete rephrases in `paper_context.json` `"approved_rephrases"`)*, `non_academic_jargon` *(R12: `benchmark`, `pipeline`, `protocol`, `certif*`, `harness`, `ablation`, `ledger`)*, `internal_shorthand` *(R13: `Ew`, `E3`, `top4`, `run1`)*, and **`coined_physics_term` (`COINED_PHYSICS_TERM`)** *(verify `\emph{...}`/`` ``...'' ``/repeated two-word labels against standard literature)*.
   - **`sm_notation_divergences`:** subscripted symbols occurring ≥3 times in SM with 0 in Main.
2. **Layer B (Narrative, 3-Track Load & Dual-Mode `prl_main`/`sm_appendix`):** check `structure_alerts`, `CONCEPT_DENSITY_ALERT` *(3-track: cumulative novel + active crowding + pure-English `prose_cognitive_load`, with actionable H3 `remediation`)*, `SENTENCE_LOAD_METRICS` *(>40w PRL / >55w SM; ≥2 parens/sent)*, `CORE_SYMBOL_ANCHOR_AUDIT` / `BURIED_CORE_SYMBOL`, `INTER_PARAGRAPH_COHESION_CHECK` *(`defined_then_dropped`, `unintroduced_outlook_detail`, `fragmented_concept`)*, `UNSPECIFIC_SM_CITE`, and SM alerts (`SM_PARAGRAPH_WALL`, `SM_SYMBOL_REANCHOR_REMINDER`, `SM_ORPHAN_SECTION`).
3. **Layer C (Figures & `PDF_TEXT_VS_CAPTION_SYNC`):** check missing `\includegraphics`, non-self-contained captions, inconsistent sublabels, and PyMuPDF **`PDF_TEXT_VS_CAPTION_SYNC`** (stale PDF terms e.g. `OLD`, caption `Step N` / `L=` mismatches, legend-tax terms).

### 1B. Multimodal Visual Review (`stylus render-pages`, Layer V1+V2) & 1C. Macro Plan

- **CLI / MCP:** `stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8]` / `render_pdf_for_visual_review(pdf_path, out_dir, pages=..., dpi=150, extract_text=True)`.
- **Layer V1 (Typesetting):** overflows, clipped floats, tiny ticks, overlapping legends, label mismatches.
- **Layer V2 (Visual Architecture):** (1) `VISUAL_HIERARCHY` (top-3 core objects/mechanisms occupy main visual boxes, not arrow footnotes); (2) `SELF_EVIDENCE_AND_LEGEND_TAX` (schematics self-evident without auxiliary key jargon like `ringed bead`); (3) `MINIMAL_DATA_FOCUS` (no flat near-zero noise crowding main curves); (4) `CROSS_PANEL_ENCODING_CONSISTENCY` (open/filled markers & line styles keep identical meaning across panels).
- Update `paper_context.json` (`approved_rephrases`, `banned_phrases`, `known_acronyms`, `defined_symbols`) and apply confirmed macro `.tex` edits before Phase 1.5.

---

## Phase 1.5: Pre-Draft Physics Causality, Scope & Focus Gate [Brain-Owned, BEFORE Skeleton Locking]

Before locking any paragraph into Phase 2 zero-drift conservation, the **Brain MUST audit and prune the raw source paragraph** along four axes (otherwise Phase 2 locks upstream flaws and bloat!):
1. **(a) Physical Causality & Subject/Verb Accuracy:** `$H$ commutes with $U$` defines a symmetry (NOT "swapping sites yields a symmetry"); uniform symmetry **breaks down to** modulated symmetry (NOT "expands into"); separate mechanism vs consequence and `if` / `only if` / `iff`.
2. **(b) Mathematical Object Precision, `ANALOGY_OBJECT_CHECK` & `SCOPE_MISREADING_STRESS_TEST`:**
   - Distinguish variational upper bound `$E_{\mathrm{QP}}(0)$` vs exact bulk/spectral gap; multiplet/manifold vs isolated minima; obstruction (`forbids`) vs existence guarantee.
   - **`ANALOGY_OBJECT_CHECK`:** For any `correspond to` / `analogous to` / `for instance` prose bridge, verify LHS and RHS are genuinely the same mathematical object (never equate distinct objects by a count coincidence).
   - **`SCOPE_MISREADING_STRESS_TEST`:** On every core definition/setup/theorem, ask as a skimming PRL referee: *"Could this be misread as a narrower Hamiltonian/finite-ring claim?"* Clarify the full symmetry/model class scope and pair abstract claims with 1 concrete or counter-stereotype example.
3. **(c) R12/R13 Jargon & `COINED_PHYSICS_TERM` Cleanup:** Clean R12 (`non_academic_jargon`), R13 (`internal_shorthand`), SM-only `$B_m$`, and newly coined physics labels (`COINED_PHYSICS_TERM` — use standard literature names); record deprecated phrases in `paper_context.json` / `.asr-rules.yaml`.
4. **(d) Narrative Focus & Defensive-Hedge Pruning:**
   - Flag & trim **`MICRO_BRANCHING_IN_MOTIVATION`** (non-load-bearing `extend or replace` / `either ... or ...` hedges in motivation/abstract) and **`UNANCHORED_DEFENSIVE_HEDGE`** (isolated `distinct from` / `Unlike ...` reviewer-warding clauses without a citation/section anchor).
   - **Two-Step `[weight: ...]` Pruning Workflow:** Tag bullets `[weight: core | context | cut_candidate]` during Brain triage → confirm `cut_candidate` deletions with the author, updating BOTH `original` and skeleton (`prune_skeleton_cut_candidates`) **before** `stylus check-skeleton` (unpruned `cut_candidate` warns `unpruned_cut_candidates:N`). Stylus strips all `[weight: ...]` tags before Comet-4.0.

Use the Phase-1.5-clean, pruned paragraph as the authoritative `original` input for Phase 2.

---

## Phase 2: Micro Prose Realization (Paragraph-by-Paragraph & Batch SM)

Draft **one paragraph at a time** (~100–250 words), or batch multi-paragraph sections / SM via `draft_latex_batch` (`stylus draft-batch`). Prefer `stylus-mcp` tools when connected.

### Step 1: Skeleton IR + `[[...]]` Locking + Drift Gate (`stylus check-skeleton`)

1. *(Optional)* `stylus mask draft.tex` to inspect exact placeholders (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`).
2. Distill the Phase-1.5-clean paragraph into lossless **Paragraph Skeleton IR**:
   ```text
   [ROLE] abstract | intro | setup | derivation | result | discussion
   [TRANSITION] (optional) 1-line link from previous paragraph.
   [POINTS]
   - [rigor: proof|derivation|numerical|conjecture|literature|definition|context] [weight: core|context] Atomic claim with role-anchored LaTeX & locks, e.g. [[Lieb--Schultz--Mattis]] bound for Hamiltonian $H$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
   [CONDITIONS]
   - [weight: core|context] Concise regimes/symmetries/limits (e.g., [[C1S2]] phase, finite [[coherence]] length).
   [CAVEATS]
   - (optional) [weight: context|cut_candidate] Open obligations, finite-size caveats, unproved assumptions.
   [LOCKED_TERMS]
   - (optional supplement to inline [[...]] markers)
   ```
   - **Transparent `[[...]]` & Auto-Premise Locking:** Wrap proper nouns/precision qualifiers **outside** `$...$` in `[[...]]` or `[LOCKED_TERMS]`. Stylus strips `[[...]]` before the Brush, canonically restores spelling/dashes, and hard-enforces them (`MISSING_LOCKED_TERM`). With `--auto-lock-premises` (default `True`), mandatory premises present in the skeleton (`multiplicity-free`, `variational`, `upper bound`, `single-quasiparticle`, `whenever`, etc.) auto-lock.
   - **Skeleton Rules:** Honest `[rigor: ...]` tags; keep primary symbols & load-bearing conditions inside `[POINTS]` on math-dense paragraphs; never duplicate raw `$...$`/`\cite{}`/`\eqref{}` across `[POINTS]` and `[CONDITIONS]`.
   - *(Optional PhysAnchor)* `stylus from-physanchor path/to/physanchor.toml [--eval-json frontier.json] --nodes <IDS> --role <role>` (exit `4` blocks `REFUTED` nodes).
3. **MANDATORY Step-1 Gate (exit `2` on fail; returns `density_assessment` `keep|prune_cut_candidates|split_paragraph` + `suggested_split`):**
   - **CLI / MCP:** `stylus check-skeleton -o draft.tex -s skeleton.txt [--profile ...] [--strict-density] [--context ...]` / `check_skeleton_draft(..., profile="prl_main", strict_density=False)`.

### Step 2: Fidelity-Tiered Drafting (`stylus draft`), Batch SM (`stylus draft-batch`) & Guided Redraft (`stylus redraft`)

- **Single paragraph (`auto_redraft=True`, `auto_lock_premises=True` by default):**
  - **CLI:** `stylus draft -s <prl|prb_prx> -i skeleton.txt [--original draft.tex] [--prev-paragraph "..." | --prev-file prev.tex] [--must-preserve "..."] [--forbidden-term "..."] [--max-words N] [--adaptive-waves] [--auto-redraft/--no-auto-redraft] [--mix prb_prx:2,prl:2] [--locked-term "..."] [--context paper_context.json] [--rules .asr-rules.yaml]`
  - **MCP:** `draft_latex_paragraph(skeleton, style="prl", n=4, seed=42, original=None, prev_paragraph=None, must_preserve=None, forbidden_terms=None, max_words=None, adaptive_waves=False, auto_redraft=True, auto_lock_premises=True, context_path=..., rules_path=..., selection_mode="style_first", mix=None, locked_terms=None, top_k=None)`
  - Providing `context_path` or `rules_path` automatically populates `forbidden_terms` from `banned_phrases` and `approved_rephrases` keys. Passing `prev_paragraph` / `--prev-file` activates Comet 4.0's native `### PREV_END` continuity (inert `<EXPR>`/`<CITE>`/`<REF>`/`<TERM>`/`<NUM>` tags prevent cross-paragraph entity pollution).
- **Multi-paragraph sections / SM on 8 GB GPUs (`adaptive_waves=True` default):**
  - **CLI:** `stylus draft-batch --input items.json [--style prb_prx] [--n 4] [--concurrency 2] [--adaptive-waves] [--auto-redraft] [--out results.json] [--context ...] [--rules ...]`
  - **MCP:** `draft_latex_batch(items, style="prb_prx", n=4, seed=42, concurrency=None, adaptive_waves=True, wave_size=2, auto_redraft=True, context_path=None, rules_path=None)`
  - Uses bounded concurrency (`min(parallel_slots, 2)`), dynamic `n_predict` token caps, optional per-item `prev_paragraph`, 1-wave routing for short bridge paragraphs, and `2 -> 4` adaptive early-stop (~40–60% faster on 8 GB single GPUs).

**Selection, Guided Redraft (回炉重排) & Repair Rules:**
1. **Fidelity-Tiered Ranking `(fidelity_tier, style_penalty, ...)`:**
   - **Tier 0 (`fidelity_tier == 0`):** zero missing placeholders/locked terms, `high_drift_count == 0`, zero forbidden terms, zero `prev_bleed_overlap` / `inert_prev_token_leak`, zero syntax issues. Pick the best authentic physics voice **strictly from Tier 0** and preserve its rhythm verbatim.
   - **Tier 1 (`fidelity_tier == 1`):** syntax-only repair (`dmath_as_ref`, `bare_ref_parens`), zero drift/drops → apply ≤3-word syntax repair only.
   - **Tier 2 (`fidelity_tier == 2`, `needs_redraft: true`):** missing placeholder/premise/locked term, high drift, forbidden term, or `prev_bleed_overlap` / `inert_prev_token_leak` → **NEVER patch with `(...)`!**
2. **Guided Premise-Preserving Redraft (`stylus redraft` / `redraft_latex_paragraph`):**
   - Whenever `tier0_count == 0`, `needs_redraft: true`, or `audit` flags `fidelity_passed: false` / non-empty `missing_premises`:
     - **CLI:** `stylus redraft -i skeleton.txt --missing-premise "$N \mid L$" --missing-premise "multiplicity-free" [--original draft.tex] [--prev-file prev.tex] [--forbidden-term "bulk gap"] [--locked-term "..."] [--max-words N] [-s prl] [-n 4] [--seed 1042]`
     - **MCP:** `redraft_latex_paragraph(skeleton, missing_premises=[...], style="prl", original=..., prev_paragraph=..., forbidden_terms=[...], locked_terms=..., max_words=..., n=4, seed=1042, mix=None, top_k=None, context_path=..., rules_path=...)`
   - Inlines `missing_premises` directly into `[POINTS]` (zero OOD tokens) and re-flows natively through Comet.
3. **Minimal-Span Surgical Repair (STRICT LIMIT):** Punctuation, ref wrappers, or typos ONLY (**≤3 words, ZERO new `(...)` parentheticals**).

### Step 3: Cross-Step Audit (`stylus audit`) & Claim Checklist

Compare the **Phase-1.5-clean original** against the candidate (**always re-run after any repair**; MCP defaults to `strict_alerts=True`):
- **CLI:** `stylus audit -o draft.tex -t cand.tex [-s skeleton.txt] --style <prl|prb_prx> [--locked-term "..."] [--context ...] [--rules ...] [--physanchor ...] [--strict-alerts]`
- **MCP:** `audit_latex_rewrite(original, candidate, skeleton=..., style="prl", physanchor_toml=..., known_acronyms=..., context_path=..., rules_path=..., locked_terms=..., strict_alerts=True)`

Verify all four gates:
1. **`hard_passed: true` & `fidelity_passed: true`** (`high_alert_count == 0`, `missing_locked_terms: []`, `missing_premises: []`).
2. **`drift_alerts` (13 classes; 9 high-risk hard-blockers):** `NEGATION_SHIFT`, `QUANTIFIER_SHIFT`, `DROPPED_CONDITION`, `CERTAINTY_INFLATION` *(negation-aware)*, `SIGN_OR_BOUND_SHIFT`, `MISSING_LOCKED_TERM`, **`MISSING_MATH_QUALIFIER`** *(`$\tau$-invariant`)*, **`CONCEPT_SUBSTITUTION`** *(bound → gap; multiplet → minima)*, **`ENTITY_BINDING_SHIFT`** *(cross-sentence swap)*; plus medium `MISSING_TERMS`, `DEPRECATED_TERM_RETAINED`, **`PAREN_PATCH_REGRESSION`**, and **`DENSITY_REGRESSION`** *(with `density_comparison`)*.
3. **`claim_checklist` (`S1..Sk` + `P1..Pm`):** classify every item; accept **ONLY** at **100% `ENTAILED`**.
4. **Advisory `mentor_lint`:** review readability (including R12/R13) + `.asr-rules.yaml`.

If `fidelity_passed: false` or `missing_premises` is non-empty, run `redraft_latex_paragraph` (`stylus redraft`) once; if still failing, flag for manual human drafting. *(In `physanchor_full` mode, run `physanchor lint` & `physanchor coverage`.)*

### Step 4: Context Refresh & Compile-Loop Gate (`stylus check-build`)

1. Refresh `paper_context.json` via `stylus scan-paper main.tex [--sm ...] --export-context paper_context.json`.
2. **CLI / MCP:** `stylus check-build main.tex [--log-only | --run-build] [--page-limit 4]` / `check_latex_build(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120)` — checks build errors, overfull hboxes, page limits, and `EXTREF_BINDING_AND_BUNDLE_FRESHNESS` (`\declareexternalref` vs partner `.aux`, stale `submission/*_arxiv.tex`).
3. Feed non-empty `suggested_render_pages` directly into `stylus render-pages` (`render_pdf_for_visual_review`).

---

## Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Passed (`check-build` returns `0` on `ok` / `warnings`) |
| `1` | Unmask / input / config / server / PDF renderer error, or `check-build` `failed` / `log_missing` / `engine_missing` |
| `2` | Hard gate failed (`check-skeleton`, `audit`, `validate`), invalid CLI range/spec, or high alert with `audit --strict-alerts` |
| `3` | `draft` / `redraft` / `rewrite` produced `0` passing candidates |
| `4` | `from-physanchor` blocked a `REFUTED` node (override only with `--allow-refuted`) |

---

## 13-Tool Quick Map (CLI ↔ MCP)

*(Full signatures & flags: [references/cli_mcp_reference.md](references/cli_mcp_reference.md). Legacy aliases `asr` / `asr-mcp` work identically.)*

| Step | CLI (`stylus`) | MCP Tool (`stylus-mcp`) |
|---|---|---|
| Setup & serving | `stylus setup` / `stylus serve` / `stylus colab-serve` | *(CLI helpers; or `/stylus-setup`)* |
| Step 0 Env | `stylus detect-env [WORKSPACE]` | `detect_environment` |
| Styles | `stylus styles [--json]` | `list_styles` |
| Phase 1A Scan | `stylus scan-paper main.tex [--sm ...] --export-context ...` | `scan_latex_paper` |
| Phase 1B / Loop | `stylus render-pages main.pdf --out dir [--pages ...]` | `render_pdf_for_visual_review` |
| Phase 2 PhysAnchor | `stylus from-physanchor <toml> --nodes ...` | `physanchor_to_skeleton` |
| Phase 2 Step 1 | `stylus check-skeleton -o <orig> -s <skel> [--context ...]` | `check_skeleton_draft` |
| Phase 2 Step 2 | `stylus draft -s <prl\|prb_prx> -i <skel> [--original <orig>] [--adaptive-waves]` | `draft_latex_paragraph` |
| Phase 2 Redraft | `stylus redraft -i <skel> --missing-premise "..." [--forbidden-term "..."]` | `redraft_latex_paragraph` |
| Phase 2 Batch SM | `stylus draft-batch -i items.json [--style prb_prx] [--adaptive-waves]` | `draft_latex_batch` |
| Masked Gate | `stylus validate -s <skel_m> -t <cand_m>` | `validate_latex_draft` |
| Phase 2 Step 3 | `stylus audit -o <orig> -t <cand> [-s <skel>] [--context ...] [--strict-alerts]` | `audit_latex_rewrite` |
| Phase 2 Step 4 | `stylus check-build main.tex [--log-only\|--run-build] [--page-limit 4]` | `check_latex_build` |
| Advisory Lint | `stylus lint [FILE] [--context ...] [--rules ...]` | `mentor_lint_draft` |
