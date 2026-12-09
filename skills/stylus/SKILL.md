---
name: stylus
description: >-
  Stylus (v4.2.0) — Review, restructure, and draft theoretical physics LaTeX manuscripts
  (whole-paper notation, narrative architecture, figure/PDF layout readability, compile-loop
  verification, and paragraph-level PRL or PRB/PRX journal prose powered by Comet-3.7-L-12B
  & Comet-3.6-B-12B) via the deterministic Stylus CLI (`stylus` / `asr`) and MCP server
  (`stylus-mcp` / `asr-mcp`) across Windows, macOS, and Linux with zero semantic or LaTeX drift.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus (v4.2.0) — Upstream Agent Protocol (Comet-3.7-L-12B & Comet-3.6-B-12B)

You are the **Brain** (environment detection, whole-manuscript Layer A/B/C macro review, multimodal figure & PDF typesetting inspection, lossless Skeleton IR extraction with `[[...]]` transparent term locking, Style-First voice selection + minimal-span surgical repair, claim-by-claim fidelity auditing, and compile-loop verification).
The deterministic `stylus` CLI / `stylus-mcp` server (11 tools; legacy aliases `asr` / `asr-mcp` work identically) is the **Guardrail**.
The local `llama-server` (or Google Colab CLI / HF Space) + **Comet** (`google/gemma-4-12B` **Base — never `-it`!** — + **`Comet-3.7-L-12B`** [`prl`, `lora_id: 0`] & **`Comet-3.6-B-12B`** [`prb_prx`, `lora_id: 1`]) is the **Brush**.

*Extended flags, JSON field checklists, multi-adapter YAML, `.asr-rules.yaml`, and PhysAnchor recipes live in [references/cli_mcp_reference.md](references/cli_mcp_reference.md).*

> [!IMPORTANT]
> **Golden Principle — Pure Scientific Readability & Clarity ONLY:**
> Every macro and micro edit MUST improve scientific precision, logical clarity, notation transparency, or visual/typesetting legibility for a working physicist.
> - **NEVER** police figure color palettes or subjective visual styling.
> - **NEVER** apply rules motivated by "hiding AI use" or anti-AI paranoia.
> - **Default Draft-First & Cross-Platform:** Works directly on any `.tex` project or single paragraph across Windows, macOS, and Linux. Both `.asr-rules.yaml` and `physanchor.toml` are strictly **optional** and auto-detected.

## Iron Law (Phase 2 Micro Prose): Style-First Select + Minimal-Span Surgical Repair

> [!CAUTION]
> **The 12B Comet Brush's irreplaceable value is authentic theoretical physics journal voice** (*PRL*/*PRB* cadence, concise transitions, physics idiom).
> **During Phase 2, NEVER write polished journal prose yourself first, and NEVER rewrite full sentences or paraphrase a candidate's rhythm after `stylus draft`.**
> Separate macro edits (section order, missing symbol definitions, concrete paper-grounded replacements for vague metaphors, figure/layout fixes) from micro prose, which MUST flow through:
> `Skeleton IR (+ [[...]] locks) -> stylus check-skeleton -> stylus draft (style_first) -> Style-First Choice + Minimal-Span Repair -> stylus audit (100% conservation + MISSING_LOCKED_TERM clear + 100% ENTAILED)`.

---

## Step 0: Auto-Detect Environment (`stylus detect-env`) [MANDATORY]

Run before scanning or drafting:
- **CLI:** `stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]`
- **MCP:** `detect_environment(workspace_dir=".", check_server=True)`

Inspect:
1. **`mode`**: `draft_only` *(default)*, `physanchor_static` (`physanchor.toml` present, CLI absent), or `physanchor_full` (both present — enables dynamic `physanchor frontier --json` & `physanchor lint`).
2. **`project_rules_path`** (optional `.asr-rules.yaml` discovered upward) and **`pdf_renderer`** (`pdftoppm`, `mutool`, `pypdfium2`, `fitz`).
3. **Hardware, Persistent Config & Brush Readiness:** `os_name`, `arch`, `gpu_name`, `gpu_vendor` (`nvidia` CUDA / `amd`·`intel` Vulkan / `apple` Metal), `gpu_vram_gb`, `system_ram_gb`, `llama_server_path` (`llama_install_hint`), `llama_devices`, `user_config_path`, `calibrated_device`, `calibrated_ngl`, `local_models` (`base_gguf`, `prl_lora`, `prb_lora` — checked cross-workspace via persistent config), `colab_cli_path`, `phase1_ready`, `server_reachable`, `serving_backend`, `recommended_backend`, `recommended_quant`, `recommended_preset`.
4. **Native Plugin Awareness:** When guiding `stylus setup` / `stylus install-agent`, native plugin installs (Antigravity, Claude Code, Codex) are auto-detected as `managed_by_native_plugin`, skipping duplicate loose skill/MCP files unless `--force` is passed.

### First-Run / Unreachable-Server Triage (`server_reachable: false`)

Do **NOT** fail awkwardly and do **NOT** silently fall back to writing raw journal prose without Comet:
1. **Lead with Zero-GPU Immediate Value:** Tell the user **Phase 1 whole-manuscript review (`scan-paper`, `render-pages`, `check-build`) + deterministic audit/lint need ZERO GPU** and can run right now.
2. **Present the Top-Recommended Phase-2 Compute Path** using `recommended_backend`, `gpu_vendor`, `recommended_quant`, and `recommended_preset` (or direct them to **`/stylus-setup`** in `skills/stylus-setup/SKILL.md`):
   - **Local GPU (`>= 8 GB` VRAM, NVIDIA CUDA or AMD/Intel Vulkan) or Apple Silicon (`>= 16 GB` RAM):** run `stylus setup` (active `--list-devices` + `llama-bench` calibration pins `--device Vulkan0`/`CUDA0` & safe `ngl=38` on 8 GB Windows GPUs to avoid WDDM swap cliff, saving persistent config) then **`stylus serve`** from any workspace *(or `stylus serve-cmd --preset <recommended_preset> [--device ...] [--n-gpu-layers ...]`; share `llama_install_hint` if `llama_server_path` is `null`)*.
   - **Google Colab CLI (zero local GPU, Gemini/Colab subscribers):** `stylus colab-serve start --gpu T4` *(or `L4`; `colab new` + `colab exec`, defaults to fast datacenter `v4.1.2` Comet LoRAs)* → `stylus colab-serve tunnel [--transport auto|ssh|exec_bridge]` *(auto loopback `exec_bridge` fallback on SSH HTTP 403)* → always run `stylus colab-serve stop` when done (`0.00 CU/hr`).
   - **Hugging Face Spaces ZeroGPU (free hosted, zero local GPU):** `--backend hf_space --base-url https://<user>-<space>.hf.space` (local masking keeps equations as `<MATH_k>` before HTTP; see `deploy/hf_space/README.md`).

---

## Scope Routing (Dual-Mode)

- **Single paragraph / excerpt:** Skip Phase 1 and start at **Phase 2**. If `check-skeleton` reports `input_vague_phrases` and you lack the rest of the paper's equations, **flag them for the author — never guess or invent physical meaning**.
- **Whole manuscript / multi-file `.tex`:** Run **Phase 1 (Layers A+B+C + Visual Review)**, then **Phase 2**:
  - **Default Two-Phase Mode:** Present a concise **Macro Action Plan** (Layers A/B/C + concrete rephrases for undefined vague metaphors) for author confirmation before applying edits and starting Phase 2.
  - **`auto` Mode** *(only when user explicitly requests unattended / end-to-end execution)*: Apply confident Phase 1 fixes + Phase 2 drafting without a midpoint pause and deliver one clean diff/report (still flagging genuinely ambiguous physics).

---

## Phase 1: Whole-Manuscript Macro Review (Layers A + B + C)

### 1A. Deterministic Multi-File Scan (`stylus scan-paper`)

- **CLI:** `stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] --export-context paper_context.json [--json | --no-json]`
- **MCP:** `scan_latex_paper(main_tex, sm_tex=..., rules_path=..., export_context="paper_context.json")`

Review all three layers (full checklists in [references/cli_mcp_reference.md](references/cli_mcp_reference.md)):
1. **Layer A (Notation, Acronyms & Jargon):** fix `suspect_undefined_symbols` (first use in parenthetical/caption before main text), `acronym_issues` (Abstract-only acronyms not re-expanded on first Main-Text use, one-off acronyms), optional `.asr-rules.yaml` hits (`project_banned`/`project_preferred`), and `jargon_findings`:
   - `unpackable_compound` *(e.g. `reflection-twisted`)*: unpack directly into plain English.
   - `vague_metaphor` *(e.g. `interaction's geometry`, `encode`, bare `shift`)*: when `defined_in_paper: false`, inspect surrounding equations to propose a paper-grounded replacement and record approved pairs in `paper_context.json` under `"approved_rephrases"` so `audit --context` skips false `MISSING_TERMS` warnings.
2. **Layer B (Narrative & SM):** check `sections`, `structure_summary`, and `structure_alerts` (`BURIED_MAIN_RESULT`, `FORMALISM_WALL`, `SM_TOC_BLOAT`, `HEAVY_SM_DEPENDENCE`); ensure early physical motivation/concrete results and a self-contained main text.
3. **Layer C (Figures & Captions):** check `figures` for missing `\includegraphics`, non-self-contained captions, undefined caption symbols/acronyms, and inconsistent subfigure labels (`(a)` vs `a)`).

### 1B. Multimodal Visual & Typesetting Review (`stylus render-pages`)

Whenever `visual_review_readiness.compiled_pdfs` or figure image assets exist, render key pages (equations, tables, figures) and inspect visually:
- **CLI:** `stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150]`
- **MCP:** `render_pdf_for_visual_review(pdf_path, out_dir, pages=..., dpi=150)`

Flag **only scientific legibility & typesetting defects**: margin/column overflows, clipped floats, broken aspect ratios or awkward half-empty breaks, tiny illegible ticks/labels, overlapping legends/curves, or figure-vs-caption label mismatches. **Never** critique color palettes.

### 1C. Confirm & Apply Macro Plan

Update `paper_context.json` (`approved_rephrases`, `known_acronyms`, `defined_symbols`) and apply confirmed macro `.tex` edits before entering Phase 2.

---

## Phase 2: Micro Prose Realization (Paragraph-by-Paragraph)

Draft **one paragraph at a time** (~100–250 words). Prefer `stylus-mcp` tools when connected to avoid temp files.

### Step 1: Skeleton IR + `[[...]]` Locking + Drift Gate (`stylus check-skeleton`)

1. *(Optional)* Run `stylus mask draft.tex` to inspect exact placeholders (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`).
2. Distill the raw paragraph into lossless **Paragraph Skeleton IR** (`physanchor_ir` or `plain_bullets`):
   ```text
   [ROLE] abstract | intro | setup | derivation | result | discussion
   [TRANSITION] (optional) 1-line link from previous paragraph.
   [POINTS]
   - [rigor: proof|derivation|numerical|conjecture|literature|definition|context] Atomic claim with role-anchored LaTeX & locks, e.g. [[Lieb--Schultz--Mattis]] bound for Hamiltonian $H$, Eq.~\eqref{eq:1}, Ref.~\cite{wen1990}.
   [CONDITIONS]
   - Concise regimes/symmetries/limits (e.g., [[C1S2]] phase, finite [[coherence]] length).
   [CAVEATS]
   - (optional) Open obligations, finite-size caveats, unproved assumptions.
   [LOCKED_TERMS]
   - (optional supplement to inline [[...]] markers)
   ```
   - **Transparent `[[...]]` Term Locking:** Wrap exact proper nouns and precision physics qualifiers **outside** `$...$` math (never inside `$...$`) in `[[...]]`, `[LOCKED_TERMS]`, or `--locked-term`. Stylus strips `[[...]]` to plain English before the 12B Brush (zero OOD tokens), canonically restores spelling/dashes post-generation (`canonical_restorations`), flags drops in `repair_needed` (`missing_locked_term:<term>`), and hard-enforces them in `audit` (`MISSING_LOCKED_TERM`).
   - **Skeleton Rules:** Honest `[rigor: ...]` tags (never inflate to `proof`); keep primary symbols inside `[POINTS]` on math-dense paragraphs (10+ math spans) rather than orphaning them in `[CONDITIONS]`; vary concise 1–2 word role nouns naturally; never duplicate raw `$...$`/`\cite{}`/`\eqref{}` across `[POINTS]` and `[CONDITIONS]`; unpack coined compounds and apply approved rephrases in the skeleton.
   - *(Optional PhysAnchor)* Project ledger nodes via `stylus from-physanchor path/to/physanchor.toml [--eval-json frontier.json] --nodes <IDS> --role <role>` (exit `4` blocks `REFUTED` nodes unless `--allow-refuted`).
3. **MANDATORY Step-1 Gate (exit `2` on fail):**
   - **CLI:** `stylus check-skeleton --original draft.tex --skeleton skeleton.txt [--context paper_context.json] [--rules .asr-rules.yaml]`
   - **MCP:** `check_skeleton_draft(original, skeleton, variant="auto", context_path=..., rules_path=...)`
   - Resolve any `hard_errors`, unintended `drift_alerts`, or `input_vague_phrases` before Step 2.

### Step 2: Style-First Best-of-4 (`stylus draft`) + Minimal-Span Surgical Repair

- **CLI:** `stylus draft --style <prl|prb_prx> --n 4 --input skeleton.txt [--seed 42] [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] [--locked-term "TERM"] [--top-k K] [--context paper_context.json] [--rules .asr-rules.yaml] [--backend llama_server|openai_compat|hf_space] [--base-url URL]`
- **MCP:** `draft_latex_paragraph(skeleton, style="prl", n=4, seed=42, context_path=..., rules_path=..., selection_mode="style_first", mix=None, locked_terms=None, top_k=None)`

**Selection & Surgical Repair Rules:**
1. Under default `selection_mode="style_first"`, Stylus runs safe auto-repairs (`dmath_spacing`, `latex_quote_balance`, `eqref_parens`) + canonical locked-term restoration, ranks deduplicated non-catastrophic `candidates` by pure `style_penalty` (anti-echo + readability), and isolates catastrophic failures in `rejected` (**inspect ONLY `candidates`, never `rejected`**; exit `3` if 0 pass).
2. Optional `--mix prb_prx:2,prl:2` samples both Comet adapters concurrently (`adapter_label` tags each candidate); see [references/cli_mcp_reference.md](references/cli_mcp_reference.md) for runtime additive `lora_adapters`.
3. **Style-First Select:** Compare `candidates[best_style_index]`, `candidates[best_clean_index]`, and distinct runners-up. Pick the strongest authentic physics journal voice and **preserve its sentence structure and rhythm verbatim**. (Prefer a clean `is_clean: true` candidate verbatim if voice quality is equal.)
4. **Minimal-Span Surgical Repair ONLY:** If `needs_repair: true`, fix **strictly** the flagged `repair_needed` items (e.g., restore dropped `<CITE_k>`/`<MATH_k>`, `missing_locked_term:<term>`, `dmath_as_ref:<DMATH_k>`, `bare_ref_parens:<REF_k>`). **NEVER** rewrite sentences or swap the Brush's cadence for generic LLM prose.

### Step 3: Cross-Step Audit (`stylus audit --context`) & Claim Checklist

Compare the **original raw draft** against the chosen/minimally repaired candidate (**always re-run after any repair**; exit `2` on hard fail or `--strict-alerts`):
- **CLI:** `stylus audit --original draft.tex --candidate cand.tex [--skeleton skeleton.txt] --style <prl|prb_prx> [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] [--physanchor path/to/physanchor.toml] [--strict-alerts]`
- **MCP:** `audit_latex_rewrite(original, candidate, skeleton=..., style="prl", physanchor_toml=..., known_acronyms=..., context_path=..., rules_path=..., locked_terms=...)`

Verify all four gates:
1. **`hard_passed: true`**: 100% normalized math/citation/ref/label/macro/number conservation, valid LaTeX, zero leaked IR tags, and `missing_locked_terms: []`.
2. **`drift_alerts` (8 classes):** check `NEGATION_SHIFT`, `QUANTIFIER_SHIFT`, `DROPPED_CONDITION`, `CERTAINTY_INFLATION`, `MISSING_TERMS` *(exempts `approved_rephrases`)*, **`MISSING_LOCKED_TERM`** *(hard fail)*, `SIGN_OR_BOUND_SHIFT`, `DEPRECATED_TERM_RETAINED`.
3. **`claim_checklist` (`S1..Sk` + `P1..Pm`):** classify every item as `ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED`. Accept **ONLY** at **100% `ENTAILED`**.
4. **Advisory `mentor_lint`:** review universal readability + optional `.asr-rules.yaml` suggestions.

If all candidates fail audit, retry once with a new `--seed`, `--n 6`, or `--mix` (or clarify an overloaded skeleton bullet + re-run `check-skeleton`). If still failing, flag for manual human drafting rather than writing LLM prose yourself. *(In `physanchor_full` mode, run `physanchor lint` & `physanchor coverage` after edits.)*

### Step 4: Post-Section Context Refresh & Compile-Loop Gate (`stylus check-build`)

After finishing a section or before delivering final `.tex` edits:
1. **Refresh `paper_context.json`:** Re-run `stylus scan-paper main.tex [--sm supplement.tex] --export-context paper_context.json` so updated symbols/acronyms/rephrases stay synced.
2. **Compile-Loop Gate (`stylus check-build` / `check_latex_build`):**
   - **CLI:** `stylus check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] [--overfull-pt 5.0] [--page-limit 4] [--timeout 120]`
   - **MCP:** `check_latex_build(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120)`
   - Defaults to `--log-only` (`run_build=False`); pass `--run-build` to compile locally and `--page-limit 4` for *PRL*. Inspect `status` (`ok | warnings | failed | log_missing | engine_missing`), `errors`, `undefined_refs`, `undefined_citations`, `multiply_defined_labels`, `overfull_hboxes`, `page_count`, and `suggested_render_pages`.
3. **Closed Visual Loop:** Whenever `suggested_render_pages` is non-empty, pass those exact pages to `stylus render-pages main.pdf --out ./_asr_pages --pages <pages>` (`render_pdf_for_visual_review`) and visually verify fixes.

---

## Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Passed (`check-build` returns `0` on `ok` / `warnings`) |
| `1` | Unmask / input / config / server / PDF renderer error, or `check-build` `failed` / `log_missing` / `engine_missing` |
| `2` | Hard gate failed (`check-skeleton`, `audit`, `validate`), invalid CLI range/spec, or high alert with `audit --strict-alerts` |
| `3` | `draft` / `rewrite` produced `0` passing candidates |
| `4` | `from-physanchor` blocked a `REFUTED` node (override only with `--allow-refuted`) |

---

## 11-Tool Quick Map (CLI ↔ MCP)

*(Full signatures & flags: [references/cli_mcp_reference.md](references/cli_mcp_reference.md). Legacy aliases `asr` / `asr-mcp` work identically.)*

| Step | CLI (`stylus`) | MCP Tool (`stylus-mcp`) |
|---|---|---|
| Setup & weights | `stylus setup` / `stylus download-models --quant auto` | *(CLI helpers; or `/stylus-setup`)* |
| Serving | `stylus serve` / `stylus serve-cmd` / `stylus colab-serve start\|tunnel\|stop` | *(CLI helpers)* |
| Step 0 Env | `stylus detect-env [WORKSPACE]` | `detect_environment` |
| Styles | `stylus styles [--json]` | `list_styles` |
| Phase 1A Scan | `stylus scan-paper main.tex [--sm ...] --export-context ...` | `scan_latex_paper` |
| Phase 1B / Loop | `stylus render-pages main.pdf --out dir [--pages ...]` | `render_pdf_for_visual_review` |
| Phase 2 PhysAnchor | `stylus from-physanchor <toml> --nodes ...` | `physanchor_to_skeleton` |
| Phase 2 Step 1 | `stylus check-skeleton -o <orig> -s <skel> [--context ...]` | `check_skeleton_draft` |
| Phase 2 Step 2 | `stylus draft -s <prl\|prb_prx> -n 4 [--mix ...] [--locked-term ...]` | `draft_latex_paragraph` |
| Masked Gate | `stylus validate -s <skel_m> -t <cand_m>` | `validate_latex_draft` |
| Phase 2 Step 3 | `stylus audit -o <orig> -t <cand> [-s <skel>] [--context ...]` | `audit_latex_rewrite` |
| Phase 2 Step 4 | `stylus check-build main.tex [--log-only\|--run-build] [--page-limit 4]` | `check_latex_build` |
| Advisory Lint | `stylus lint [FILE] [--context ...] [--rules ...]` | `mentor_lint_draft` |
