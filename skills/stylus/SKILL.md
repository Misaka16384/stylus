---
name: stylus
description: >-
  Stylus (v4.1.2) — Review, restructure, and draft theoretical physics LaTeX manuscripts
  (whole-paper notation, narrative architecture, figure/PDF layout readability, compile-loop
  verification, and paragraph-level PRL or PRB/PRX journal prose powered by Comet-3.7-L-12B
  & Comet-3.6-B-12B) via the deterministic Stylus CLI (`stylus` / `asr`) and MCP server
  (`stylus-mcp` / `asr-mcp`) across Windows, macOS, and Linux with zero semantic or LaTeX drift.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus (v4.1.2) — Upstream Agent Protocol (Powered by Comet-3.7-L-12B & Comet-3.6-B-12B)

You are the **Brain** (environment detection, whole-manuscript Layer A/B/C macro review, multimodal figure & PDF typesetting readability inspection, lossless Skeleton extraction with `[[...]]` transparent term locking, Style-First voice selection + minimal-span surgical repair, claim-by-claim fidelity auditing, and compile-loop verification).
The deterministic `stylus` CLI / `stylus-mcp` server (11 tools; backward-compatible legacy aliases `asr` / `asr-mcp` work identically) is the **Guardrail** (environment auto-detection, multi-file LaTeX scanning, PDF page rendering, lossless LaTeX masking/unmasking, transparent `[[...]]` locked-term stripping & canonical restoration, Skeleton drift gate, Style-First Best-of-N with deterministic safe auto-repairs & anti-echo scoring, cross-step semantic/entity/locked-term audit, and LaTeX build/`.log` regression checking).
The local `llama-server` (or Google Colab CLI / Hugging Face Space) + **Comet** (*COndensed Matter Exposition Transformer*: `google/gemma-4-12B` Base — never `-it`! — + **`Comet-3.7-L-12B`** [`prl`, `lora_id: 0`] & **`Comet-3.6-B-12B`** [`prb_prx`, `lora_id: 1`] LoRA adapters) is the **Brush** (authentic *PRL* or *PRB/PRX* micro-level prose realization, with optional `--mix` or runtime additive `lora_adapters`).

> [!IMPORTANT]
> **Golden Principle — Pure Scientific Readability & Clarity ONLY:**
> Every macro and micro recommendation MUST improve scientific precision, logical clarity, notation transparency, or visual/typesetting legibility for a working physicist.
> - **NEVER** police figure color palettes or aesthetic color preferences.
> - **NEVER** apply rules whose motivation is "hiding that AI was used" or anti-AI paranoia.
> - **Default Draft-First & Cross-Platform:** Works directly on any raw paper draft (`.tex` project or single paragraph) across Windows, macOS, and Linux. Both `.asr-rules.yaml` (group conventions) and `physanchor.toml` (formal derivation ledger) are strictly **optional** and auto-detected.

## Iron Law (Micro Prose Phase): Style-First Select + Minimal-Span Surgical Repair

> [!CAUTION]
> **The 12B Brush's irreplaceable value is authentic theoretical physics journal voice** (natural *PRL*/*PRB* cadence, concise transitions, and physics idiom).
> **During Phase 2 (Micro Prose), NEVER write polished journal prose yourself first, and NEVER rewrite full sentences or paraphrase the rhythm of a candidate paragraph after calling `stylus draft`.**
> Keep macro edits (Section/Theorem reorganization, adding missing symbol definitions, replacing vague undefined metaphors with paper-grounded phrases, fixing figure captions/LaTeX layout) separate from micro prose realization, which MUST flow through `Skeleton IR (+ [[...]] locks) -> stylus check-skeleton -> stylus draft (style_first) -> Style-First Choice + Surgical Minimal-Span Repair -> stylus audit (100% conservation + MISSING_LOCKED_TERM clear + 100% ENTAILED)`.

---

## Step 0: Auto-Detect Environment (`stylus detect-env`) [MANDATORY]

Before scanning or drafting, detect the workspace mode, optional `.asr-rules.yaml`, PDF renderer, OS/hardware context, and Brush server status:

- **CLI:** `stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]` *(legacy alias: `asr`)*
- **MCP:** `detect_environment(workspace_dir=".", check_server=True)`

Inspect:
1. **`mode`**:
   - `draft_only` *(default)*: no `physanchor.toml` found — use standard draft-first workflow.
   - `physanchor_static`: `physanchor.toml` found, `physanchor` CLI absent — optionally project ledger subgraphs with `stylus from-physanchor`.
   - `physanchor_full`: both `physanchor.toml` and `physanchor` CLI installed — use dynamic frontier grades (`physanchor frontier --json`) + closed-loop `physanchor lint`.
2. **`project_rules_path`**: if `.asr-rules.yaml` is discovered upward, project/group conventions (e.g., banned phrases, preferred terminology, optional `$n+1$D` uppercase or chained-`=` caps) are active automatically; otherwise only universal readability defaults apply.
3. **`pdf_renderer`**: `pdftoppm`, `mutool`, `pypdfium2`, or `fitz` for Phase-1 and post-build visual/typesetting inspection of compiled PDFs.
4. **Hardware, Local Weights & Brush Server Readiness:** inspect `gpu_name`, `gpu_vram_gb`, `system_ram_gb`, `llama_server_path` *(plus `llama_install_hint`)*, `local_models` (`base_gguf`, `prl_lora`, `prb_lora`), `colab_cli_path`, `server_reachable`, `serving_backend`, `recommended_backend`, `recommended_quant`, and `recommended_preset`. Verify **`Comet-3.7-L-12B`** (`prl`, `lora_id: 0`) and **`Comet-3.6-B-12B`** (`prb_prx`, `lora_id: 1`) are ready (or `hf_space` endpoint is reachable).

### First-Run / Unreachable-Server Triage (`server_reachable: false`)

Whenever `server_reachable` is `false`, do **NOT** fail awkwardly and do **NOT** silently fall back to writing raw journal prose yourself without Comet:

1. **Lead with Zero-GPU Immediate Value:** Tell the user immediately that **Phase 1 whole-manuscript review (`scan-paper`, `render-pages`, `check-build`) + deterministic audit/lint require ZERO GPU** and can run right away on their `.tex` project.
2. **Present the Top-Recommended Phase-2 Compute Path** *(before running `stylus draft`)* based on `recommended_backend`, `recommended_quant`, and `recommended_preset` — or direct them to **`/stylus-setup`** (`skills/stylus-setup/SKILL.md`) for guided onboarding:
   - **Local GPU (`>= 8 GB` VRAM) or Apple Silicon (`>= 16 GB` RAM):** run `stylus setup` *(interactive wizard)* or `stylus download-models --quant auto` + `stylus serve-cmd --preset <recommended_preset>` *(if `llama_server_path` is `null`, share `llama_install_hint`; `--shell <auto|posix|powershell>`)*.
   - **Google Colab CLI (Gemini / Google AI Pro & Colab subscribers, zero local GPU):** `stylus colab-serve start --gpu T4` *(or `--gpu L4`; auto-fetches `Comet-3.7-L-12B` & `Comet-3.6-B-12B` GGUFs from GitHub Releases `v4.1.2` + Base GGUF)* → `stylus colab-serve tunnel` (`http://127.0.0.1:8080`) → always run `stylus colab-serve stop` when finished (`0.00 CU/hr`).
   - **Hugging Face Spaces ZeroGPU (free hosted, zero local GPU):** `--backend hf_space --base-url https://<user>-<space>.hf.space` (local `stylus` masks all LaTeX to `<MATH_k>` before HTTP; see `deploy/hf_space/README.md`).

---

## Scope Routing: Single Paragraph vs. Whole Manuscript (Dual-Mode)

- **Single paragraph / excerpt input**: Skip Phase 1 automatically and jump straight to **Phase 2 (Micro Prose)**. If `stylus check-skeleton` reports `input_vague_phrases` (e.g., `"one interaction's geometry"`, `"encode"`, bare `"shift"`) and you do NOT have the rest of the paper's equations, **flag the vague phrase for the author without guessing or inventing physical meaning**.
- **Whole manuscript / multi-file `.tex` project**: Run **Phase 1 (Macro Review A+B+C)** followed by **Phase 2 (Micro Prose)** in one of two modes:
  - **Default Two-Phase Mode**: Run Phase 1 diagnostics (`scan-paper` + visual review), present a concise **Macro Action Plan** (Layers A, B, C + proposed concrete replacements for any undefined vague metaphors) for author confirmation, apply confirmed macro edits, then run Phase 2 paragraph-by-paragraph with `--context paper_context.json`.
  - **`auto` Mode** *(when the user explicitly requests automatic / end-to-end / unattended execution)*: Execute Phase 1 confident fixes + Phase 2 micro drafting without a midpoint pause and deliver a single clean final diff/report (still flagging genuinely ambiguous physics rather than fabricating definitions).

---

## Phase 1: Whole-Manuscript Macro Review (Layers A + B + C)

### 1A. Deterministic Multi-File Scan (`stylus scan-paper`)

Run the whole-paper X-ray (resolves `\input`/`\include` and custom preamble macros) and export `paper_context.json`:

- **CLI:**
  ```text
  stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] --export-context paper_context.json [--json | --no-json]
  ```
- **MCP:** `scan_latex_paper(main_tex, sm_tex=..., rules_path=..., export_context="paper_context.json")`

Review the three deterministic layers:
1. **Layer A — Notation, Definitions, Acronyms & Coined Jargon**:
   - **`suspect_undefined_symbols`**: symbols used without nearby definition cues, or introduced inside a parenthetical or figure caption before being defined in the main text.
   - **`acronym_issues`**: acronyms defined only in the Abstract and never re-expanded on first Main-Text use (from Introduction onward), plus one-off acronyms used only once.
   - **`jargon_findings` (Two-Category Protocol)**:
     - **`unpackable_compound`** *(e.g. `reflection-twisted`, `central-Z`, `tau-commuting`)*: syntactically self-evident coined hyphen compounds — unpack into plain English directly.
     - **`vague_metaphor`** *(e.g. `interaction's geometry`, `encode`, bare `shift`, `algebraic structure`, `tapestry`/`machinery`)*: semantically ambiguous phrasing. Check `defined_in_paper`; if `false`, inspect the surrounding equations/definitions in the manuscript to propose a concrete, paper-grounded replacement (e.g., `"spatial support of a single interaction"`). Record approved replacements in `paper_context.json` under `"approved_rephrases": {"old phrase": "concrete replacement"}` so `stylus audit --context` confirms removal WITHOUT false `MISSING_TERMS` warnings!
   - **`project_banned` / `project_preferred`**: optional `.asr-rules.yaml` hits with exact `file:line`.
2. **Layer B — Narrative Architecture & Supplemental Material**:
   - Inspect `sections`, `structure_summary`, and `structure_alerts` (`BURIED_MAIN_RESULT`, `FORMALISM_WALL`, `SM_TOC_BLOAT`, `HEAVY_SM_DEPENDENCE`).
   - Verify physical motivation and a concrete example/main theorem arrive early before dense definitions, and that the main text reads self-contained without forcing referees constantly into the SM.
3. **Layer C — Figure Captions & Visual/Typesetting Readiness**:
   - Inspect `figures` for missing `\includegraphics` assets, empty/non-self-contained captions, undefined symbols/acronyms in captions, and inconsistent subfigure labels (`(a)` vs `a)`).

### 1B. Required Multimodal Visual & Typesetting Review (`stylus render-pages`)

Whenever compiled PDF(s) or figure image files exist (`visual_review_readiness.compiled_pdfs` or `figures[*].image_paths`), render key PDF pages (especially pages with equations, tables, and figures) and visually inspect both the rendered pages and figure assets:

- **CLI:** `stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150]`
- **MCP:** `render_pdf_for_visual_review(pdf_path, out_dir, pages=..., dpi=150)`

Check strictly for **scientific legibility and typesetting defects**:
- Equations, wide formulas, or tables overflowing margins / column boundaries;
- Clipped floats, broken aspect ratios, or awkward half-empty page breaks;
- Illegible tiny axis ticks, subfigure labels, or math annotations;
- Overlapping text, curve labels, or legends obscuring data;
- Visual mismatch between figure labels (`(a)`, `(b)`, symbol names) and caption/text.
- **DO NOT** critique or change figure color palettes or subjective visual styling.

### 1C. Confirm & Apply Macro Plan (Default Mode) or Auto-Apply (`auto` Mode)

- Update `paper_context.json` with any approved `approved_rephrases`, `known_acronyms`, and `defined_symbols` before entering Phase 2.
- Apply macro edits (adding missing symbol definitions at first use, re-expanding acronyms in Main Text, fixing figure captions/layout/LaTeX overflows, reorganizing buried motivation/SM bloat) cleanly in the `.tex` files.

---

## Phase 2: Micro Prose Realization (Paragraph-by-Paragraph)

Work **one paragraph at a time** (~100–250 words target). Prefer MCP tools (`stylus-mcp` / `asr-mcp`) when connected to pass strings directly without temporary files.

### Step 1: Prepare Skeleton IR + `[[...]]` Transparent Term Locking (`stylus check-skeleton`)

1. *(Optional)* Run `stylus mask draft.tex` to inspect the exact LaTeX placeholders (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`) that MUST be conserved 100%.
2. **Strip all prose styling** into a lossless, atomic **Paragraph Skeleton IR** (`physanchor_ir` tags or `plain_bullets` `- ` lines) and lock critical proper nouns / physics qualifiers transparently:
   ```text
   [ROLE] abstract | intro | setup | derivation | result | discussion
   [TRANSITION] (optional) 1-line link from the preceding paragraph.
   [POINTS]
   - [rigor: proof|derivation|numerical|conjecture|literature|definition|context] Atomic claim with role-anchored LaTeX and transparent locks, e.g. [[Lieb--Schultz--Mattis]] constraint for Hamiltonian $H = \dots$ at [[linear system size]] $L$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
   [CONDITIONS]
   - Concise physical regimes, symmetries, boundary conditions, or limits (e.g., [[C1S2]] phase, finite [[coherence]] length).
   [CAVEATS]
   - (optional) Open obligations, finite-size/sampled caveats, unproved assumptions.
   [LOCKED_TERMS]
   - (optional alternative/supplement to inline [[...]] markers, one exact canonical term per bullet)
   ```
   **Transparent Term Locking (`[[...]]` & `[LOCKED_TERMS]`):**
   - Wrap exact proper nouns, model/class identifiers, and precision-critical physics qualifiers outside LaTeX math in `[[...]]` (e.g., `[[Lieb--Schultz--Mattis]]`, `[[linear system size]]`, `[[coherence]]`, `[[C1S2]]`), or list them in a `[LOCKED_TERMS]` block (or pass `--locked-term` / `locked_terms=[...]`).
   - **Zero OOD tokens / zero grammar damage:** Stylus deterministically strips `[[...]]` to plain English (and removes `[LOCKED_TERMS]` blocks) **before** masking and prompting the 12B Comet Brush — the LoRA sees natural English prose with zero unnatural bracket tokens.
   - **Deterministic check & canonical restoration:** After generation, Stylus matches each locked term case-insensitively with `-`/`--`/`–` hyphen equivalence (outside math, comments, command names, and `\cite`/`\ref`/`\label`/`\url` arguments), **canonically restores** the exact spelling/dashes (preserving sentence-initial capitalization only for lowercase-initial canonical terms at sentence start), records restorations in `canonical_restorations`, flags any missing term in `repair_needed` (`missing_locked_term:<term>`), and hard-enforces presence in `stylus audit` (`MISSING_LOCKED_TERM`).
   - Do **not** wrap expressions inside `$...$` math with `[[...]]` (math is already 100% locked by `<MATH_k>` / `<DMATH_k>`).

   **Critical Skeleton Contract Rules:**
   - **Zero hidden facts & honest `[rigor: ...]` tags**: Never label a `derivation`, `numerical`, or `conjecture` point as `proof`.
   - **Keep primary symbols in narrative order inside `[POINTS]`**: On math-dense paragraphs (10+ math spans), do NOT orphan primary variables/symbols down in `[CONDITIONS]`—weave them naturally into `[POINTS]` and keep `[CONDITIONS]` brief so the Brush does not drop trailing placeholders.
   - **Vary grammatical role anchors naturally**: Keep a crisp 1–2 word role noun next to every LaTeX object (`Hamiltonian $H$`, `bulk gap $\Delta$`, `Eq.~\eqref{eq:1}`), but avoid repeating identical awkward anchor phrases across adjacent bullets.
   - **Never duplicate raw `$...$` / `\cite{}` / `\eqref{}` across `[POINTS]` and `[CONDITIONS]`**.
   - **Unpack coined hyphen stacks & apply approved concrete rephrases** in the skeleton itself (leaving any unapproved vague phrase flagged rather than invented).
   - *(Optional PhysAnchor)* If `mode` is `physanchor_full` or `physanchor_static`, project ledger-backed paragraphs with `stylus from-physanchor path/to/physanchor.toml [--eval-json frontier.json] --nodes <IDS> --role <role>` (hard-blocks `REFUTED` nodes with exit code `4` unless `--allow-refuted`).
3. **MANDATORY Step-1 Drift Gate (`check-skeleton`, exit code `2` on fail)**:
   - **CLI:** `stylus check-skeleton --original draft.tex --skeleton skeleton.txt [--context paper_context.json] [--rules .asr-rules.yaml]`
   - **MCP:** `check_skeleton_draft(original, skeleton, variant="auto", context_path=..., rules_path=...)`
   - Transparently strips `[[...]]` / `[LOCKED_TERMS]` before entity/drift checks and echoes `locked_terms` in the JSON report. Resolve any `hard_errors`, unintended `drift_alerts`, or `input_vague_phrases` before Step 2.

### Step 2: Invoke the Comet Brush — Style-First Best-of-4 & Optional Multi-Adapter (`stylus draft`)

- **CLI:**
  ```text
  stylus draft --style <prl|prb_prx> --n 4 --input skeleton.txt [--seed 42] \
    [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] \
    [--locked-term "TERM"] [--top-k K] [--context paper_context.json] \
    [--rules .asr-rules.yaml] [--backend llama_server|openai_compat|hf_space] [--base-url URL] [--no-json]
  ```
- **MCP:**
  ```text
  draft_latex_paragraph(skeleton, style="prl", n=4, seed=42, context_path=..., rules_path=...,
                        selection_mode="style_first", mix=None, locked_terms=None, top_k=None)
  ```

**How Style-First Best-of-4 (`selection_mode="style_first"`, default) works:**
1. **Deterministic safe auto-repairs & canonical restoration** run before ranking: `dmath_spacing`, `latex_quote_balance`, and `eqref_parens` are fixed safely (`auto_repairs_applied`), and locked terms are canonically restored (`canonical_restorations`).
2. **Anti-echo & pure style scoring**: each non-catastrophic candidate receives `style_penalty` (combining `prose_penalty`, consecutive-sentence `adjacent_4gram_repeats`, residual AI-isms, and `long_parenthetical_count`).
3. **Catastrophic vs. repairable classification**: only catastrophic outputs (empty output, unexpected paragraph split, template/IR/chat leakage, extreme `word_ratio` outside `[0.40, 3.50]`, or `>3` missing/extra placeholders) go to `rejected` (inspect **ONLY** `candidates`, never `rejected`; exit code `3` means `passed_count == 0`).
4. **Style-first ranking & deduplication**: all unique non-catastrophic candidates are deduplicated and returned in `candidates` ranked by pure prose style first, with top-level `best_style_index`, `best_clean_index`, `clean_count`, `repairable_count`, `locked_terms`, and per-candidate `adapter_label`, `style_penalty`, `adjacent_4gram_repeats`, `is_clean`, `needs_repair`, `auto_repairs_applied`, `canonical_restorations`, and explicit `repair_needed` tags (e.g., missing `<CITE_k>` / `<MATH_k>`, `missing_locked_term:<term>`, `dmath_as_ref:<DMATH_k>`, `bare_ref_parens:<REF_k>`).
   - *(Pass `--selection-mode clean_first` / `selection_mode="clean_first"` only if you strictly want zero-repair candidates.)*

**Optional Multi-Adapter Serving (No Retraining Required):**
- **Mixed-Adapter Best-of-N (`--mix`)**: pass `--mix prb_prx:2,prl:2` (or `--mix prb_prx,prl` to split `--n` evenly, or configure `mix_styles:` in `configs/styles.yaml`) to sample concurrently across **`Comet-3.7-L-12B`** (`prl`) and **`Comet-3.6-B-12B`** (`prb_prx`) in a single call (`adapter_label` identifies which LoRA generated each candidate) — ideal for crisp PRL-style abstracts/introductions inside a PRB/PRX paper or side-by-side voice comparison.
- **Runtime Additive Multi-LoRA (`lora_adapters`)**: define a virtual blended profile under `styles:` in `configs/styles.yaml` with `lora_adapters: [{id: 0, scale: 0.5}, {id: 1, scale: 0.5}]`; `llama-server` computes additive multi-LoRA per request (`s1*B1*A1*x + s2*B2*A2*x`, zero cross-terms, zero duplicated GGUFs in VRAM).

### Step 3: Style-First Selection, Minimal-Span Surgical Repair & Cross-Step Audit (`stylus audit`)

1. **Choose the BEST authentic journal voice**: Compare `candidates[best_style_index]`, `candidates[best_clean_index]`, and any distinct runners-up. Pick the candidate with the strongest, most natural theoretical physics voice and effortless one-pass flow. **Preserve its sentence structure and rhythm verbatim.**
2. **Apply ONLY Minimal-Span Surgical Repair** *(if `needs_repair: true`, or for a 1–2 word lexical slip)*:
   - Fix **ONLY** the exact flagged items in `repair_needed` — e.g., re-insert a dropped `<CITE_k>` (`~\cite{...}`), restore a missing `[[locked_term]]` in its natural grammatical slot, fix `dmath_as_ref:<DMATH_k>` (keep the display equation or reference its `\eqref{...}` cleanly), or restore parentheses for `bare_ref_parens:<REF_k>`.
   - **NEVER** rewrite full sentences, re-order clauses, or replace the Brush's prose cadence with generic LLM wording.
   - If a clean candidate (`is_clean: true`) has equally strong journal voice, select it verbatim with zero edits.
3. **MANDATORY Cross-Step Audit (`stylus audit`, exit code `2` on hard-gate fail or `--strict-alerts` high alert)** — compare the **original raw draft** against the chosen (or minimally repaired) candidate:
   - **CLI:**
     ```text
     stylus audit --original draft.tex --candidate cand.tex [--skeleton skeleton.txt] --style <prl|prb_prx> \
       [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] \
       [--physanchor path/to/physanchor.toml] [--known-acronyms "MPS,DMRG"] [--strict-alerts] [--json | --no-json]
     ```
   - **MCP:**
     ```text
     audit_latex_rewrite(original, candidate, skeleton=..., style="prl", physanchor_toml=...,
                         known_acronyms=[...], context_path=..., rules_path=..., locked_terms=[...])
     ```
   Verify all four gates:
   1. **`hard_passed: true`**: 100% normalized math/citation/ref/label/macro/number conservation, zero leaked IR tags or broken LaTeX, and **`missing_locked_terms: []`**.
   2. **`drift_alerts`** *(8 classes)*: inspect `NEGATION_SHIFT`, `QUANTIFIER_SHIFT`, `DROPPED_CONDITION`, `CERTAINTY_INFLATION`, `MISSING_TERMS` *(automatically exempts `approved_rephrases` in `paper_context.json`)*, **`MISSING_LOCKED_TERM`** *(high-severity hard fail!)*, `SIGN_OR_BOUND_SHIFT`, and `DEPRECATED_TERM_RETAINED` *(flags if an approved replacement was missed)*.
   3. **`claim_checklist` (`S1..Sk` + `P1..Pm`)**: classify every item as `ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED`. Accept **ONLY** when **100% are `ENTAILED`**.
   4. **Advisory `mentor_lint`**: universal readability checks + optional `.asr-rules.yaml` rules.
4. **Accept, Retry, or Escalate**:
   - After passing `stylus audit` (always re-running `stylus audit` after any surgical repair or 1–2 word patch to verify zero regressions), insert the candidate into the `.tex` file.
   - If all candidates fail audit, retry once with a fresh `--seed`, `--n 6`, or `--mix` (or clarify an overloaded skeleton bullet + re-run `stylus check-skeleton`). If still failing, flag for manual human drafting rather than writing LLM prose yourself.
   - *(Optional PhysAnchor)* In `physanchor_full` mode, run `physanchor lint` and `physanchor coverage` after edits.

### Step 4: Post-Section Context Refresh & Compile-Loop Gate (`stylus check-build`)

After finishing a section (on whole-manuscript edits) or before delivering the final `.tex` diff:

1. **Refresh `paper_context.json`**: Re-run `stylus scan-paper main.tex [--sm supplement.tex] --export-context paper_context.json` after editing a section so newly defined symbols, re-expanded acronyms, and applied `approved_rephrases` stay synchronized for subsequent sections.
2. **Compile-Loop Regression Gate (`stylus check-build` / `check_latex_build`, exit code `0` on `ok`/`warnings`, `1` on `failed`/`log_missing`/`engine_missing`, `2` on invalid CLI args)**:
   - **CLI:**
     ```text
     stylus check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] \
       [--overfull-pt 5.0] [--page-limit 4] [--timeout 120] [--json | --no-json]
     ```
   - **MCP:**
     ```text
     check_latex_build(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0,
                       page_limit=None, timeout_seconds=120)
     ```
   - Defaults to `--log-only` (`run_build=False`) for instant, side-effect-free `.log` regression parsing; pass `--run-build` (`run_build=True`) to compile using the locally detected TeX engine (`latexmk` > `pdflatex` > `xelatex` > `lualatex`).
   - For *Physical Review Letters* submissions, pass `--page-limit 4` (`page_limit=4`) to flag `page_limit_exceeded`.
   - Inspect `status` (`ok | warnings | failed | log_missing | engine_missing`), `errors`, `undefined_refs`, `undefined_citations`, `multiply_defined_labels`, `overfull_hboxes` (`>= overfull_threshold_pt`, default `5.0` pt), `page_count`, and `suggested_render_pages`.
3. **Closed Visual Loop (`suggested_render_pages` → `stylus render-pages`)**: Whenever `suggested_render_pages` is non-empty (e.g., pages with overfull equations/margins, undefined references, or page-limit overflow), pass those exact page numbers to `stylus render-pages main.pdf --out ./_asr_pages --pages <pages>` (or `render_pdf_for_visual_review`) and visually verify the layout fixes.

---

## Exit Codes Quick Reference

| Exit Code | Meaning |
|---:|---|
| `0` | Passed (`check-build` returns `0` on `ok` / `warnings`) |
| `1` | Unmask / input / config / server / PDF renderer error (or `check-build` failed / missing `.log` or TeX engine) |
| `2` | Hard gate failed (`check-skeleton`, `audit`, `validate`), invalid CLI range/spec, or high-severity alert with `audit --strict-alerts` |
| `3` | `draft` / `rewrite` produced 0 passing candidates |
| `4` | `from-physanchor` blocked a `REFUTED` PhysAnchor node (override only with `--allow-refuted`) |

---

## Tool Quick Map (CLI ↔ MCP — 11 Tools)

*(Every `stylus` / `stylus-mcp` invocation also works identically under the legacy `asr` / `asr-mcp` alias.)*

| Phase / Step | CLI (`stylus`) | MCP Tool (`stylus-mcp`) |
|---|---|---|
| First-run onboarding wizard (agents + GPU/Colab + weights) | `stylus setup [--non-interactive] [--dry-run]` | *(CLI helper; or `/stylus-setup`)* |
| Download & SHA-256-verify Comet LoRAs + Base GGUF | `stylus download-models --quant auto` | *(CLI helper)* |
| Step 0: Detect workspace, hardware, rules, PDF renderer & server | `stylus detect-env [WORKSPACE]` | `detect_environment(workspace_dir, check_server)` |
| Phase 1A / Post-Section: Whole-paper scan + context export | `stylus scan-paper main.tex [--sm ...] [--export-context ...]` | `scan_latex_paper(main_tex, sm_tex, rules_path, export_context)` |
| Phase 1B / Visual Loop: Render PDF pages for visual review | `stylus render-pages main.pdf --out dir [--pages ...]` | `render_pdf_for_visual_review(pdf_path, out_dir, pages, dpi, max_pages)` |
| Print local server launch command | `stylus serve-cmd [--preset ...] [--shell ...]` | *(CLI helper)* |
| On-demand Google Colab GPU server (Gemini/Colab) | `stylus colab-serve start\|tunnel\|status\|stop` | *(CLI helper)* |
| Inspect journal styles | `stylus styles [--json]` | `list_styles()` |
| Phase 2 Step 1 (optional): PhysAnchor IR | `stylus from-physanchor <toml> ...` | `physanchor_to_skeleton(toml_path, ...)` |
| Phase 2 Step 1 (mandatory): Gate skeleton (+ `[[...]]` locks) | `stylus check-skeleton -o <orig> -s <skel> [--context ...]` | `check_skeleton_draft(original, skeleton, variant, context_path, rules_path)` |
| Phase 2 Step 2: Style-First Best-of-N (`--mix`, locks) | `stylus draft -s <prl\|prb_prx> -n 4 [--selection-mode ...] [--mix ...] [--locked-term ...]` | `draft_latex_paragraph(skeleton, style, n, seed, context_path, rules_path, selection_mode, mix, locked_terms, top_k)` |
| Masked single-pair gate | `stylus validate -s <skel_m> -t <cand_m>` | `validate_latex_draft(skeleton, candidate, style)` |
| Phase 2 Step 3 (mandatory): Cross-step audit (+ locked terms) | `stylus audit -o <orig> -t <cand> [-s <skel>] [--locked-term ...] [--context ...]` | `audit_latex_rewrite(original, candidate, ..., context_path, rules_path, locked_terms)` |
| Phase 2 Step 4: Compile-loop & `.log` regression gate | `stylus check-build main.tex [--log-only\|--run-build] [--page-limit 4]` | `check_latex_build(tex_path, run_build, engine, overfull_threshold_pt, page_limit, timeout_seconds)` |
| Standalone advisory readability lint | `stylus lint [FILE] [--context ...] [--rules ...]` | `mentor_lint_draft(text, known_acronyms, context_path, rules_path)` |
