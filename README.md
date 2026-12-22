# Stylus

> **Whole-Manuscript LaTeX Readability Reviewer & Fidelity-Tiered Style-First Drafting Engine for Theoretical Physics**
> Powered by **Comet 4.1** (*COndensed Matter Exposition Transformer*) — **`Comet-4.1-Prelude`** (PRL) & **`Comet-4.1-Fugue`** (PRB/PRX)

[![Release](https://img.shields.io/badge/release-v5.6.0-blue)](https://github.com/Misaka16384/stylus/releases/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.11-blue)](#installation--agent-plugin-setup)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#local-serving-quickstart-llama-server-multi-lora)

**Stylus** (`stylus` / `stylus-mcp`, with backward-compatible legacy aliases `asr` / `asr-mcp`) is a cross-platform, agent-callable scientific writing and readability toolchain built around a **Brain — Guardrail — Brush** architecture.

> **Core Philosophy — Positive Principles First, Visibility Lens Only & Pure Scientific Readability:**
> Every macro and micro recommendation aims strictly at scientific precision, logical clarity, notation transparency, and typesetting legibility for a working physicist — **zero color policing, zero anti-AI paranoia**. Stylus puts **6 positive writing principles (`P1`–`P6` in [`skills/stylus/references/principles.md`](skills/stylus/references/principles.md))** and a **Pre-Phase 1.5 Reader-Path & Simulated Human-Reader check** ahead of deterministic scripts: whenever a soft readability alert conflicts with `P1`–`P6`, **the principle wins**. All deterministic whole-manuscript audits (`PROGRESSIVE_DISCLOSURE_AUDIT`, `NOTATION_ERGONOMICS_AUDIT`, `FIGURE_FORWARD_SPOILER`, `CROSSREF_STYLE_UNIFORMITY`, `SM_HEADING_FRAGMENTATION`, `COMPARISON_TABLE_REVIEW`, `PLACEHOLDER_AND_DANGLING_PROSE_REF`, `terminology_inventory`, `symbol_role_variants`, `terminology_duplicate_clues`, `non_standard_glossary`, `non_physics_domain_clues`, `redundant_acronym_redefinition`, `stacked_acronyms`, `skim_view`, `reader_path_clues` [incl. `ambiguous_spatial_backref`, `concessive_hedge_cluster`], and `check-build --combined-pdf`) operate strictly as a post-edit **visibility lens** reporting factual `observations`, `inventory`, `clues`, counts, and `file:line` excerpts — **never** emitting soft pass/fail verdicts or downgrading clean `check-build` statuses. Works **Draft-First** out of the box on any `.tex` project or single paragraph; both `.asr-rules.yaml` (group conventions) and `PhysAnchor` (formal derivation ledger) are strictly optional and auto-detected when present.

---

## 30-Second Quickstart (First-Time Setup)

### Step 1 — Install as a Native Plugin (Recommended — 1 Command)

| Coding Agent | 1-Command Native Plugin Install (Skill + 13-Tool MCP) |
|---|---|
| **Google Antigravity** | `agy plugin install https://github.com/Misaka16384/stylus` |
| **Claude Code** | `claude plugin marketplace add Misaka16384/stylus && claude plugin install stylus@stylus-plugins` |
| **OpenAI Codex** | `codex plugin marketplace add Misaka16384/stylus` |
| **Gemini CLI** | `gemini extensions install https://github.com/Misaka16384/stylus` |
| **Cursor, GitHub Copilot, Windsurf, OpenCode & Any Agent** | `uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus install-agent --agent auto --with-mcp` *(or `npx skills add Misaka16384/stylus`)* |

After installing the plugin (reload/restart the Antigravity App once so **Stylus** appears under **Customizations -> Installed**), simply open your agent chat and run:
- **`/stylus-setup`** — guided first-run hardware probe, GPU calibration, and Comet 4.1 model download; or
- **`/stylus`** — immediate zero-GPU Phase 1 whole-manuscript LaTeX review.

> [!IMPORTANT]
> **Installing via an AI Coding Agent / Subagent?** Follow these 4 rules so you always install the latest plugin release (not old cached code or the weights-only tag):
> 1. **Prefer the host agent's native plugin command above** (e.g., in Antigravity run `agy plugin install https://github.com/Misaka16384/stylus`) rather than running interactive `stylus setup` (which prompts on stdin and writes loose `skills/` + `mcp_config.json` files unless `--native-plugin` is passed).
> 2. **Always install Stylus CODE from `main` or the latest release (`v5.6.0`) — NEVER `git checkout v5.0.0`!** GitHub Release `v5.5.0` hosts the **Comet 4.1 (`Prelude` & `Fugue`) weights archive** (`v5.0.0` is the legacy Comet 4.0 weights archive).
> 3. **Bypass stale `uv` caches on upgrades:** run `stylus upgrade` (or `uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus upgrade` / `uv tool install --force --reinstall "git+https://github.com/Misaka16384/stylus.git"`).
> 4. **Verify version before finishing:** confirm `agy plugin list` reports `stylus (enabled, 5.6.0)` and/or `stylus --version` reports `Stylus 5.6.0`.

### Step 2 — Pick your Compute Path

| Your Hardware / Setup | How to Run | What You Get |
|---|---|---|
| **No GPU right now (Phase 1 Only)** | Ready immediately — run `/stylus` or `stylus scan-paper main.tex` | Whole-manuscript scan (Main + Appendix + SM), notation/acronym/jargon audit, figure legibility & `check-build` need **0 GPU**. |
| **Local GPU (`>= 8 GB` NVIDIA CUDA or AMD/Intel Vulkan) or Apple Silicon Mac (`>= 16 GB`)** | `/stylus-setup` or `stylus setup` *(or `stylus download-models --quant auto` + `stylus serve`)* | Auto-detects discrete GPUs (`--device Vulkan0`/`CUDA0`), runs fast `llama-bench` micro-calibration (safe `--n-gpu-layers`, e.g. `36` on 8 GB Windows GPUs), downloads & SHA-256-verifies Comet 4.0 LoRAs + Base GGUF, and saves persistent config for 1-command **`stylus serve`** from any workspace. |
| **No local GPU + Google AI Pro / Colab** | `stylus colab-serve start --gpu T4` → `stylus colab-serve tunnel` | Works on `google-colab-cli` `0.7.5` & `0.8.1+` (`colab new` + `colab exec`), defaults to fast datacenter download of Comet 4.1 LoRAs (hosted on the `v5.5.0` weights archive), and auto-falls back to a private loopback **`exec_bridge`** forwarder if SSH returns HTTP 403; stop with `stylus colab-serve stop` (`0.00 CU/hr`). |
| **No local GPU + Free Hosted** | Hugging Face Spaces ZeroGPU ([`deploy/hf_space/README.md`](deploy/hf_space/README.md)) | Local masking keeps equations private as `<MATH_k>` (`stylus draft --backend hf_space --base-url ...`). |

**Alternative — Interactive Terminal Setup Wizard (Windows / macOS / Linux):**

```bash
uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus setup
# Scripted non-interactive mode (automatically uses `agy`/`claude`/`codex` native plugin CLI when present):
uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus setup --non-interactive --native-plugin --backend phase1_only
```

Probes installed agents & native plugin CLIs (offering 1-command native plugin installation when `agy` / `claude` / `codex` is on `PATH`, and respecting existing native plugins via `managed_by_native_plugin`), detects GPU/VRAM (**NVIDIA CUDA**, **AMD/Intel Vulkan** via Windows DXGI / `vulkaninfo` / Linux DRM, or **Apple Silicon** unified memory) & `llama-server` / Colab CLI, runs active `llama-server --list-devices` + 10–15s `llama-bench` micro-calibration (pinning discrete `--device Vulkan0`/`CUDA0` and safe `--n-gpu-layers`, e.g. `36` on 8 GB Windows GPUs), optionally downloads & SHA-256-verifies **`Comet-4.1-Prelude`** + **`Comet-4.1-Fugue`** + **`google/gemma-4-12B` Base** GGUF, and saves persistent config so **`stylus serve`** works in 1 command from any paper workspace.

---

## Architecture: Brain — Guardrail — Brush

1. **Upstream Agent (Brain)** — Orchestrates first-run hardware triage via [`skills/stylus-setup/SKILL.md`](skills/stylus-setup/SKILL.md) (`/stylus-setup`) and end-to-end manuscript review via [`skills/stylus/SKILL.md`](skills/stylus/SKILL.md) (`/stylus`, grounded in [`skills/stylus/references/principles.md`](skills/stylus/references/principles.md), [`skills/stylus/references/fluency_constitution.md`](skills/stylus/references/fluency_constitution.md), and [`skills/stylus/references/cli_mcp_reference.md`](skills/stylus/references/cli_mcp_reference.md)):
   - Runs `stylus detect-env`; reads `P1`–`P6` before editing; executes **Phase 1 Macro Review** (`scan-paper` across Main + Appendix + SM + multimodal typesetting/figure legibility review via `render-pages` — **zero GPU required**), **Pre-Phase 1.5 Reader-Path, Simulated Human-Reader & Non-Standard Glossary Screening** (author confirms before locking terms), and **Phase 1.5 Physics Causality & Academic Register Gate**.
   - Runs **Phase 2 Micro Prose** paragraph-by-paragraph or in SM batches (`draft-batch`): distills raw drafts into a lossless Paragraph Skeleton IR with transparent `[[...]]` + auto-extracted modality/premise/gloss locks (`stylus inspect-locks`), selects the strongest authentic journal voice under **Fidelity-Tiered Style-First Best-of-4** guided by `fluency_constitution.md` + **Guided Premise-Preserving Redraft (`stylus redraft`)** (with a hard ban on manual `(...)` parenthetical patching), passes optional preceding-paragraph context via Comet 4.0's native `### PREV_END` continuity protocol, verifies 100% `ENTAILED` claim fidelity against the deterministic 15-alert audit checklist, refreshes `skim_view` + glossary deduplication (`terminology_inventory`, `symbol_role_variants`, `terminology_duplicate_clues`, `unexplained_specialist_terms`), and closes the compile loop via `stylus check-build` → `stylus render-pages`.
2. **Deterministic Guardrail Layer (`stylus` CLI + `stylus-mcp` server, 13 tools)** — Zero LLM guesswork on structure, math, or citations:
   - **Auto-Environment, Hardware & Persistent Config Detection (`stylus detect-env`)**: detects workspace mode (`draft_only`, `physanchor_static`, `physanchor_full`), `.asr-rules.yaml`, PDF renderers (`pdftoppm` / `mutool` / `pypdfium2` / `fitz`), OS/architecture, GPU vendor & VRAM (**NVIDIA CUDA** via `nvidia-smi`, **AMD/Intel Vulkan** discrete GPUs via Windows DXGI / `vulkaninfo` / Linux DRM sysfs, or **Apple Silicon** Metal RAM), `llama-server` & `--list-devices` enumeration (`llama_devices`), persistent user/plugin config (`user_config_path`, `calibrated_device`, `calibrated_ngl`, cross-workspace `local_models` resolution), recommended backend/quant/preset, and live `llama-server`, Google Colab CLI, or Hugging Face Spaces endpoints.
   - **Multi-File Whole-Manuscript Scanner (`stylus scan-paper --profile auto|prl_main|sm_appendix`)**: recursively resolves `\input`/`\include` + custom preamble macros uniformly across Main Text, Appendix, and Supplemental Material (`--sm`) for **Layer A** (symbol first-use definitions, `ONCE_USED_SYMBOL_OR_TERM`, `ABSTRACT_SYMBOL_BUDGET` honoring `.asr-rules.yaml` `abstract_core_symbols`, main-text acronym reset independent of Abstract plus factual `redundant_acronym_redefinition` [`from_abstract`] & `stacked_acronyms` clues, 5-category jargon triage including R12/R13 and `COINED_PHYSICS_TERM`, Main↔SM notation divergence checks, `NOTATION_ERGONOMICS_AUDIT`, optional `.asr-rules.yaml`), **Layer B** (section/`\letterhead`/run-in `\emph{...}---` tree, `PROGRESSIVE_DISCLOSURE_AUDIT` across Abstract/Intro-closing/Method, `CONCEPT_DENSITY_ALERT` with configurable Main `250w`/`2`-section and SM `500w` decay windows, `SENTENCE_LOAD_METRICS`, `CORE_SYMBOL_ANCHOR_AUDIT`, `INTER_PARAGRAPH_COHESION_CHECK`, `CROSSREF_STYLE_UNIFORMITY`, dual-mode `UNSPECIFIC_SM_CITE` & SM readability rules, `SM_HEADING_FRAGMENTATION`, `COMPARISON_TABLE_REVIEW`, and `PLACEHOLDER_AND_DANGLING_PROSE_REF`), **Layer C** (figure captions, missing assets, subfigure consistency, PyMuPDF `PDF_TEXT_VS_CAPTION_SYNC` incl. `FIGURE_AMBIGUOUS_OR_INFORMAL_ABBR`, and `FIGURE_FORWARD_SPOILER`), and **Layer D** (`terminology_inventory`, bidirectional `symbol_role_variants`, `terminology_duplicate_clues`, `non_standard_glossary`, two-tier `non_physics_domain_clues`, `skim_view`, `unexplained_specialist_terms`, and `reader_path_clues` incl. `ambiguous_spatial_backref` & `concessive_hedge_cluster`), exporting `paper_context.json`.
   - **PDF Page Renderer (`stylus render-pages`)**: renders compiled PDF pages to PNGs with optional PyMuPDF text extraction (`--extract-text`) and **Layer V1 + 8-item Layer V2** visual architecture review protocol (`VISUAL_HIERARCHY`, `SELF_EVIDENCE_AND_LEGEND_TAX` [standalone readability, no orphan/truncated-premise labels or model-specific symbols in general schematics, clear reading entry point], `MINIMAL_DATA_FOCUS`, `CROSS_PANEL_ENCODING_CONSISTENCY` [role-accurate visual encoding, clear subpanel separation, intermediate-vs-final encoding separation, cross-step example continuity], `FLOWCHART_GRAMMAR_AND_CLUTTER` [diamonds, `Yes`/`No` branches to consequences/next steps never examples, action-oriented step labels & single numbering hierarchy, 100% theorem labels], `SLOT_VALUE_AND_INLINE_FIT` [single clear purpose per figure], `AXIS_AND_CALLOUT_ALIGNMENT`, `FIRST_PAGE_ANCHOR_CHECK` [Abstract ↔ Fig. 1 visual-abstraction alignment]; zero color policing).
   - **Lossless LaTeX/Markdown Masker (`stylus mask` / `unmask`)**: brace-balanced placeholders (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`) shared identically between training preprocessing and inference (UTF-8 and LF/CRLF safe).
   - **Transparent Term & Auto-Premise Locking (`[[...]]` / `[LOCKED_TERMS]` / `--auto-lock-premises`)**: locks exact proper nouns and precision physics qualifiers (e.g., `[[Lieb--Schultz--Mattis]]`, `multiplicity-free`, `variational`, `upper bound`, `whenever`), strips markers to plain English *before* the 12B Brush (zero OOD tokens), canonically restores exact spelling/hyphens post-generation (`canonical_restorations`), and hard-enforces presence via `MISSING_LOCKED_TERM` in `stylus audit`.
   - **Step-1 Skeleton Gate (`stylus check-skeleton`)**: blocks Original → Skeleton drift (100% entity conservation, transparent `[[...]]` extraction, Phase 1.5 `(b)/(d)` structural flags & `[weight: core|context|cut_candidate]` two-step pruning support, drift alerts, input vague-phrase surfacing).
   - **Fidelity-Tiered Style-First Drafting, Guided Redraft & 8 GB Batch SM (`stylus draft` / `redraft` / `draft-batch`)**: ranks candidates strictly by `(fidelity_tier, style_penalty, ...)` so Tier-0 zero-drift candidates always beat smoother drifting Tier-2 candidates; enforces `1.50×` long-parenthetical penalty, deterministic 5-gram `prev_bleed_overlap` + `inert_prev_token_leak` Tier-2 guards for Comet 4.0's native `### PREV_END` continuity (`--prev-paragraph` / `--prev-file`), automatic or explicit guided redraft (`stylus redraft --missing-premise ... --forbidden-term ...`), dynamic `n_predict` + adaptive `2 → 4` waves + bounded-concurrency `stylus draft-batch`, Mixed-Adapter Best-of-N (`--mix prb_prx:2,prl:2`), and `llama-server` runtime additive multi-LoRA (`lora_adapters`).
   - **Context-Aware Cross-Step Audit (`stylus audit --context`)**: order-independent LaTeX/BibTeX/ref/label/macro/number conservation, **15 deterministic drift alerts (10 high-severity fidelity blockers)** (`NEGATION_SHIFT` incl. weak-vs-strong modality, `QUANTIFIER_SHIFT`, `DROPPED_CONDITION` incl. algebraic/operator qualifiers and `if it exists` conditional-existence conservation, `DROPPED_TERM_GLOSS` author inline explanation conservation, negation-aware `CERTAINTY_INFLATION`, `SIGN_OR_BOUND_SHIFT`, `MISSING_LOCKED_TERM` incl. `.asr-rules.yaml` `locked_terms`/`locked_predicates`, `MISSING_MATH_QUALIFIER`, `CONCEPT_SUBSTITUTION` incl. precision math/physics verbs, `ENTITY_BINDING_SHIFT` incl. cross-sentence & intra-sentence citation/ref binding, plus `PAREN_PATCH_REGRESSION`, `DENSITY_REGRESSION`, `INERT_PREV_TOKEN_LEAK`, `MISSING_TERMS`, `DEPRECATED_TERM_RETAINED`), `fidelity_passed` + actionable `missing_premises` output, advisory readability + `.asr-rules.yaml` lint, optional `physanchor lint`, and structured sentence/bullet `claim_checklist`.
   - **Compile-Loop LaTeX Regression Checker (`stylus check-build`)**: deterministic `.log` parser (`--log-only` default) and optional local compiler (`--run-build` via `latexmk`/`pdflatex`/`xelatex`/`lualatex`) catching TeX errors, undefined refs/citations, multiply-defined labels, overfull `\hbox` (`>=5` pt default), journal page limits (`--page-limit 4` for PRL), `EXTREF_BINDING_AND_BUNDLE_FRESHNESS` (`\declareexternalref` vs partner `.aux`, stale `submission/*_arxiv.tex`), `hygiene_observations` (`PLACEHOLDER_AND_DANGLING_PROSE_REF`), and optional `--combined-pdf` navigation X-ray (`combined_pdf_navigation`: bookmarks + `LINK_GOTO` integrity without degrading build `status`), emitting `suggested_render_pages` for targeted `stylus render-pages` verification.
3. **Small Local or Cloud Model (Brush — Comet 4.1)** — 1 shared **`google/gemma-4-12B` Base** model (Apache-2.0, **never `-it`**) + lightweight `r=16` f16 GGUF LoRA adapters (**`Comet-4.1-Prelude`** & **`Comet-4.1-Fugue`**) configured in [`configs/styles.yaml`](configs/styles.yaml).

---

## Installation & Agent Plugin Setup

Works identically on **Windows, macOS (Apple Silicon / Intel), and Linux** with Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/). Stylus ships native plugin manifests, two Open Agent Skills ([`skills/stylus/SKILL.md`](skills/stylus/SKILL.md) for review/drafting and [`skills/stylus-setup/SKILL.md`](skills/stylus-setup/SKILL.md) for guided first-run onboarding), a 13-tool MCP server (`stylus-mcp`), a standalone CLI (`stylus`), an interactive setup wizard (`stylus setup`), and a built-in zero-Node cross-platform agent installer (`stylus install-agent`).

### 1. One-Command Native Agent Plugins (Skills + 13-Tool MCP Server)

#### Google Antigravity *(App, CLI, IDE — native `.antigravity-plugin/plugin.json` + `mcp_config.json` + `skills/`)*

```bash
agy plugin install https://github.com/Misaka16384/stylus
```

*(Bundles the `/stylus` and `/stylus-setup` skills plus the `stylus` MCP server automatically; also supports `/plugin install` or copying into `.agents/plugins/` / `~/.gemini/config/plugins/`. After `agy plugin install`, reload or restart the Antigravity App once for Stylus to appear in Customizations -> Installed — skills & MCP tools already work immediately in new turns.)*

#### Claude Code *(CLI, VS Code, Desktop, Cowork — native `.claude-plugin/plugin.json` + `.claude-plugin/marketplace.json` + `.mcp.json` + `skills/`)*

```bash
claude plugin marketplace add Misaka16384/stylus && claude plugin install stylus@stylus-plugins
```

*(Or inside Claude Code chat: `/plugin marketplace add Misaka16384/stylus` → `/plugin install stylus@stylus-plugins`.)*

#### OpenAI Codex *(Codex CLI, IDE Extension, ChatGPT Desktop — native `plugin.json` with `onboardingSkill` + `mcp.json` + `.agents/plugins/marketplace.json` + `skills/`)*

```bash
codex plugin marketplace add Misaka16384/stylus
```

*(Or Codex CLI skill + MCP one-liner: `npx skills add Misaka16384/stylus -a codex && codex mcp add stylus -- uvx --from "stylus-asr[mcp] @ git+https://github.com/Misaka16384/stylus.git" stylus-mcp`)*

#### Gemini CLI *(native `gemini-extension.json` + `skills/`)*

```bash
gemini extensions install https://github.com/Misaka16384/stylus
```

#### Cursor, GitHub Copilot, Windsurf, OpenCode, Cline, Roo Code & Any Other Agent

Choose either zero-clone one-command installer:

1. **Via Open Agent Skills (`npx skills`, Node.js):**

   ```bash
   npx skills add Misaka16384/stylus            # interactive / all detected agents (Cursor, Copilot, Windsurf, OpenCode, etc.)
   npx skills add Misaka16384/stylus -a cursor  # target a specific agent
   ```

2. **Via Built-In Python Setup Wizard or Agent Installer (zero Node.js, cross-platform Windows / macOS / Linux):**

   ```bash
   # Guided first-time setup wizard (agents + native plugin option + GPU/Colab check + active calibration + optional model download):
   uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus setup

   # Direct Skill (`/stylus` + `/stylus-setup`) + MCP installation:
   uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus install-agent --agent auto --with-mcp
   # Or target specific agents: --agent claude,antigravity,codex,cursor,copilot,windsurf,opencode,generic,all
   ```

### 2. Python CLI (`stylus` & legacy alias `asr`)

Install (or force-upgrade) globally as a `uv` tool from `main` (works from any manuscript directory out of the box):

```bash
uv tool install --force --reinstall "git+https://github.com/Misaka16384/stylus.git"
stylus --version   # Stylus 5.6.0 (Comet-4.1-Prelude / Comet-4.1-Fugue)
stylus --help

# One-command cross-platform & multi-agent upgrade (CLI + uvx cache + native plugins + loose skills; preserves Comet weights & GPU config):
stylus upgrade --check    # check GitHub Releases without modifying anything
stylus upgrade --dry-run  # preview every planned upgrade step
stylus upgrade            # upgrade everything detected on this machine
```

Or clone the repository (recommended if you want local `models/`, custom `configs/styles.yaml`, or tests):

```bash
git clone https://github.com/Misaka16384/stylus.git
cd stylus
uv sync

# With MCP stdio server (`stylus-mcp` / `asr-mcp`):
uv sync --extra mcp

# With dev/test dependencies:
uv sync --dev
```

*(Inside a cloned repo, prefix commands with `uv run stylus ...` or activate `.venv`. Every `stylus` command also works identically as `asr`.)*

### 3. Manual MCP Server Config (`stylus-mcp`, 13 Tools)

Stylus ships a thin, zero-duplicated-logic MCP stdio server (`stylus-mcp`, backward-compatible alias `asr-mcp`) supporting both **`mcp 2.x` (`MCPServer`)** and **`mcp 1.x` (`FastMCP`)** — passing strings directly with zero temp files.

Zero-clone MCP JSON config (paste into **Claude Code, Cursor, Antigravity, Codex, Windsurf**, or any MCP client):

```json
{
  "mcpServers": {
    "stylus": {
      "command": "uvx",
      "args": [
        "--from",
        "stylus-asr[mcp] @ git+https://github.com/Misaka16384/stylus.git",
        "stylus-mcp"
      ]
    }
  }
}
```

- **Local git checkout:** use `"command": "uv"` and `"args": ["run", "--directory", "/path/to/stylus", "stylus-mcp"]` *(on Windows, use forward slashes like `C:/path/to/stylus` or escaped backslashes)*.
- **Global tool install (`uv tool install --with mcp git+https://github.com/Misaka16384/stylus.git`):** use `"command": "stylus-mcp"` and `"args": []` (pass `["--config", "/path/to/styles.yaml"]` or set `STYLUS_CONFIG` / `ASR_CONFIG` for custom configs).
- Legacy `"asr-mcp"` works identically.

### 4. Antigravity Install & Windows Troubleshooting

1. **One-Command Safe Upgrade (`stylus upgrade`) & Windows Lock Prevention:** Run **`stylus upgrade`** (works across Windows, macOS, and Linux for Antigravity, Claude Code, Gemini CLI, Codex, Cursor, Copilot, Windsurf, OpenCode, and `uv tool`/`uvx` — local Comet weights & `config.json` are preserved; `detect-env` also runs a 24h-cached, offline-safe update check that can be muted with `STYLUS_NO_UPDATE_CHECK=1`). On Windows, `stylus upgrade` updates clean Git-backed plugin checkouts in-place (`git merge --ff-only`) to avoid `stylus-mcp.exe` folder locks, and falls back to the safe disable sequence below if needed:
   ```powershell
   agy plugin disable stylus
   # Wait ~2s for stylus-mcp to exit (or close Antigravity), then:
   agy plugin uninstall stylus
   agy plugin install https://github.com/Misaka16384/stylus
   ```
2. **Antigravity App Sidebar Cache Note:** After `agy plugin install`, reload or restart the Antigravity App once for Stylus to appear in **Customizations -> Installed** (skills & MCP tools already work immediately in new turns).
3. **Transient Windows `rename ... Access is denied` during `agy plugin install`:** Windows Defender / antivirus scanners or IDE file watchers can briefly lock the freshly extracted plugin directory during atomic rename. Simply **re-run `agy plugin install https://github.com/Misaka16384/stylus` once** — it succeeds cleanly on retry.
4. **Windows Git behind a corporate or custom-CA HTTPS proxy (`schannel: SEC_E_UNTRUSTED_ROOT`):** Git for Windows defaults to `schannel`, which can reject custom proxy certificates during `agy plugin install` or `uvx --from git+...`. Switch Git to OpenSSL for the current shell without modifying global git config:
   - **PowerShell:**
     ```powershell
     $env:GIT_CONFIG_COUNT = "1"
     $env:GIT_CONFIG_KEY_0 = "http.sslBackend"
     $env:GIT_CONFIG_VALUE_0 = "openssl"
     ```
   - **Git Bash / POSIX:**
     ```bash
     export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.sslBackend GIT_CONFIG_VALUE_0=openssl
     ```
5. **Expected 3 multi-ecosystem warnings under `agy plugin validate --strict`:** Stylus intentionally ships `.mcp.json` (Claude Code / Cursor), `mcp.json` (OpenAI Codex / portable), and root `plugin.json` (OpenAI Codex / portable) alongside `.antigravity-plugin/plugin.json` and `mcp_config.json`. Under `agy plugin validate --strict`, those 3 sibling manifests trigger expected multi-ecosystem warnings; standard `agy plugin validate` exits `0` with zero errors, and both `SKILL.md` bodies are strictly `< 24 KB` (zero silent truncation).

---

## Comet 4.1 Model Weights (Weights Archive on `v5.5.0`)

> **Code vs. Weights Versioning:** Always install Stylus **code/plugin** from `main` or the [latest release (`v5.6.0`)](https://github.com/Misaka16384/stylus/releases/latest). Release `v5.5.0` hosts the **Comet 4.1 (`Prelude` & `Fugue`)** LoRA `.gguf` binaries (`v5.0.0` remains archived for legacy Comet 4.0 weights).

**Comet 4.1** (*COndensed Matter Exposition Transformer*) consists of lightweight `r=16` `f16` GGUF LoRA adapters trained on **`google/gemma-4-12B` Base** (**Apache-2.0 — Base ONLY, never `-it`!**) via 100% Pure On-Policy DPO+RPO with Stylus v5.4.0 deterministic verifiable rewards, Dimension-0 premise-fidelity RLAIF, prose-cadence alignment, and native `### PREV_END` continuity, verified across **399 / 399 full-coverage double-blind A/B items** against Comet 4.0 (**255–132–12 / 65.89%**, two-sided $p < 10^{-9}$, semantic drift cut **`-50.9%`**, **0 new polarity flips**, **0.00% 5-gram `prev_bleed`** across all 6 splits):

| Model | Style Key (`lora_id`) | Target Journal | Release Asset (`configs/styles.yaml` default) | Size | Blind Eval (`no_prev` / `with_prev` / `stress`) | Double-Blind A/B vs. Comet 4.0 (`399/399`) |
|---|---|---|---|---:|---|---|
| **`Comet-4.1-Prelude`** | `prl` (`0`) | *Physical Review Letters* (Short Letter) | [`comet-4.1-prelude-f16.gguf`](https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-prelude-f16.gguf) (`models/loras/comet-4.1-prelude-f16.gguf`) | **125.1 MB** | `no_prev`: **Hard@1 100.0%** (`320/320` cands), **T0@1 70.0%** · `with_prev`: **Hard@4 98.4%**, `inert_leak -61%` · **0.00% 5-gram `prev_bleed` & 0.00% AI-isms** across all 3 splits | **129–68–5 (65.48%, $p = 0.00002$)** · Strong Wins **47–20 (70.1%)** · Drift **12 vs 32 (`-62.5%`)**, **0 `dropped_condition` / 0 `symbol_swap` / 0 `cite_ref_swap`** |
| **`Comet-4.1-Fugue`** | `prb_prx` (`1`) | *Physical Review B / X* (Article / SM / Dense Proofs) | [`comet-4.1-fugue-f16.gguf`](https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-fugue-f16.gguf) (`models/loras/comet-4.1-fugue-f16.gguf`) | **125.1 MB** | `no_prev`: **Hard@4 98.8%**, **T0@4 75.0%** · `with_prev`: **T0@4 70.2%**, `inert_leak -68%` · `stress`: `inert_leak -75%`, **0.00% 5-gram `prev_bleed`** across all 3 splits | **126–64–7 (66.32%, $p = 0.00001$)** · Strong Wins **36–16 (69.2%)** · Drift **15 vs 23 (`-34.8%`)**, `dropped_condition` **3 vs 8** |

**SHA-256 Checksums** ([`SHA256SUMS.txt`](https://github.com/Misaka16384/stylus/releases/download/v5.5.0/SHA256SUMS.txt)):

```text
3bc6727ba1c83d7b8b692484ec65a217d0bc8fefc2897fe78cc680aa964062d9  comet-4.1-prelude-f16.gguf
2091670f024f72249e70de2499cb8fcb51f793580b2736e16bd144f3cc912c07  comet-4.1-fugue-f16.gguf
```

### Historical Baseline Benchmark (`Comet 4.0` vs. `Comet 3.x` & Frontier Thinking Models)

Evaluated identically across all 4 Stylus `blind_eval` APS physics splits (`PRL` & `PRB/PRX`, `no_prev` & `with_prev`; `N = 279` paragraphs × `n = 4` = `1,116` drafts per model):

![Comet 4.0 Benchmark Table](assets/comet_4_0_benchmark_table.png)

### Download & Verify Comet 4.1 LoRA Weights

**Option 0 (Recommended — Built-In Cross-Platform Downloader, Windows / macOS / Linux):**

```bash
# Auto-selects Base quant (IQ4_XS / Q4_K_M), downloads & SHA-256-verifies both Comet 4.1 LoRAs + google/gemma-4-12B Base to models/base.gguf
stylus download-models --quant auto
# Preview planned downloads without touching disk:
stylus download-models --quant auto --dry-run
```

*(Also available interactively inside `stylus setup`.)*

**Option A — One-command via GitHub CLI (`gh`):**

```bash
mkdir -p models/loras
gh release download v5.5.0 -R Misaka16384/stylus -D models/loras
(cd models/loras && sha256sum -c SHA256SUMS.txt)   # macOS: shasum -a 256 -c SHA256SUMS.txt
```

**Option B — Direct `curl -fL` (macOS / Linux):**

```bash
mkdir -p models/loras
curl -fL -o models/loras/comet-4.1-prelude-f16.gguf \
  https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-prelude-f16.gguf
curl -fL -o models/loras/comet-4.1-fugue-f16.gguf \
  https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-fugue-f16.gguf
curl -fL -o models/loras/SHA256SUMS.txt \
  https://github.com/Misaka16384/stylus/releases/download/v5.5.0/SHA256SUMS.txt
(cd models/loras && sha256sum -c SHA256SUMS.txt)
```

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force models\loras | Out-Null
Invoke-WebRequest -Uri https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-prelude-f16.gguf -OutFile models\loras\comet-4.1-prelude-f16.gguf
Invoke-WebRequest -Uri https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-fugue-f16.gguf -OutFile models\loras\comet-4.1-fugue-f16.gguf
Get-FileHash models\loras\comet-4.1-prelude-f16.gguf, models\loras\comet-4.1-fugue-f16.gguf -Algorithm SHA256
```

### Download the Base Model (`google/gemma-4-12B` Base GGUF)

> **CRITICAL — Base Checkpoint ONLY:** Always use **`google/gemma-4-12B` Base** (Apache-2.0, ungated) — **NEVER** `gemma-4-12B-it`! Comet LoRAs are trained strictly on the Base model's completion distribution; loading an instruction-tuned (`-it`) checkpoint degrades prose fidelity and placeholder conservation.

`stylus download-models --quant auto` automatically fetches the right quantized **`google/gemma-4-12B` Base** GGUF directly to `models/base.gguf` (no symlinks required on Windows). To download manually (e.g., from `Xylolabs/gemma-4-12B-GGUF`), place or symlink it at `models/base.gguf` *(or pass `--model <path>` to `stylus serve-cmd`)*:

```bash
mkdir -p models
# 12–24 GB+ VRAM or 24 GB+ Apple Silicon Mac (6.87 GiB):
curl -fL -o models/gemma-4-12B-Q4_K_M.gguf \
  https://huggingface.co/Xylolabs/gemma-4-12B-GGUF/resolve/main/gemma-4-12B-Q4_K_M.gguf
ln -sf gemma-4-12B-Q4_K_M.gguf models/base.gguf

# 8 GB discrete GPU or 16 GB Apple Silicon Mac (6.18 GiB):
# curl -fL -o models/gemma-4-12B-IQ4_XS.gguf \
#   https://huggingface.co/Xylolabs/gemma-4-12B-GGUF/resolve/main/gemma-4-12B-IQ4_XS.gguf
# ln -sf gemma-4-12B-IQ4_XS.gguf models/base.gguf
```

### Zero-Local-GPU Quickstart (`stylus colab-serve`)

No local GPU and don't want to download 7 GB locally? If you have a **Google AI Pro / Ultra (Gemini)** or **Google Colab** subscription, **`stylus colab-serve start`** (compatible with both **`google-colab-cli` `0.7.5` and `0.8.1+`** via `colab new` + `colab exec`) automatically fetches **`google/gemma-4-12B` Base** *and* both **`Comet-4.1-Prelude`** / **`Comet-4.1-Fugue`** GGUFs directly from GitHub Releases `v5.5.0` on Colab's datacenter link and forwards it privately to `http://127.0.0.1:8080` (automatically falling back to a private loopback **`exec_bridge`** HTTP forwarder if `colab ssh --proxy-mode` returns HTTP 403):

```bash
uv tool install --with keyrings.alt google-colab-cli
colab login
stylus colab-serve start --gpu T4 --no-json   # defaults to fast datacenter download of Comet 4.1 (v5.5.0) GGUFs
stylus colab-serve tunnel                     # run in a second terminal (--transport auto|ssh|exec_bridge)
# ... draft normally with `stylus draft` or `stylus-mcp` ...
stylus colab-serve stop --no-json             # stop immediately when done (0.00 CU/hr!)
```

---

## Local Serving Quickstart (`llama-server` Multi-LoRA)

Ollama `>= 0.34.1` removed Modelfile `ADAPTER` support. Run **`llama-server` (`llama.cpp >= 1.1`)** to serve **1 shared Base GGUF + multiple hot-swapped Comet LoRA adapters** with concurrent Best-of-N batching.

### Persistent User/Plugin Config + 1-Command `stylus serve`

Running **`stylus setup`** once automatically calibrates and persists your local serving profile:

1. **Active Device Enumeration & Fast Micro-Calibration:** Probes `llama-server --list-devices` to pin the discrete GPU (`--device Vulkan0` / `CUDA0`) on dual-GPU laptops (avoiding slow integrated iGPUs), then runs a fast **10–15s `llama-bench` micro-calibration** to pick a safe `--n-gpu-layers` (e.g., **`36`** on 8 GB Windows GPUs with 2 × 125 MiB LoRAs + 2-slot `q8_0` KV to avoid the **7.6× WDDM shared-memory swap cliff**!).
2. **Cross-Workspace Persistence:** Saves your absolute model/LoRA paths and calibrated profile to persistent user/plugin config (resolution order: `$STYLUS_CONFIG_DIR/config.json` → Antigravity/Codex `$PLUGIN_DATA/config.json` → `~/.gemini/antigravity/plugin_data/stylus/config.json` → `%APPDATA%\stylus\config.json` on Windows or `~/.config/stylus/config.json` on macOS/Linux).
3. **1-Command Launch From Any Paper Directory:** Open any `.tex` manuscript workspace and run **`stylus serve`** — it automatically loads your persisted absolute model paths, calibrated `--device`, and `--n-gpu-layers`!

```bash
# Launch llama-server immediately from any paper workspace using your calibrated persistent config:
stylus serve
# Preview the resolved command without spawning, or override calibrated settings on the fly:
stylus serve --dry-run
stylus serve --device Vulkan0 --n-gpu-layers 36 --port 8080
```

### Critical `llama.cpp >= 1.1` Rules

1. **Base checkpoint ONLY:** Always load `google/gemma-4-12B` Base GGUF — **never** `gemma-4-12B-it`.
2. **Comma-separated multi-LoRA:** Pass all adapters in a **single** `--lora` flag separated by commas:
   `--lora models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf`
   *(Repeating `--lora` twice drops the first adapter! In Windows PowerShell, wrap the comma-separated list in double quotes `"..."` so `,` is not parsed as PowerShell's array operator.)*
3. **Context per slot:** `--ctx-size` is split across `--parallel` slots. Always keep `ctx_size / parallel >= 1024` (e.g., `--ctx-size 4096 --parallel 4` or `--ctx-size 2048 --parallel 2`) with `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`.
4. **Dual-GPU & 8 GB Windows WDDM safety:** Pin your discrete GPU via `--device Vulkan0` / `CUDA0` on dual-GPU laptops and keep `--n-gpu-layers 36` (or your `stylus setup` calibrated value) on 8 GB Windows GPUs so desktop VRAM + 2 × 125 MiB LoRAs never spill across the 7.6× WDDM shared-memory cliff.

### Hardware & Quantization Matrix

| Platform / Hardware Tier | Recommended Base Model (`google/gemma-4-12B`) | Preset / Backend | Key Flags | Memory & Verified Benchmark |
|---|---|---|---|---|
| **8 GB Discrete GPU** *(Windows/Linux: NVIDIA CUDA, AMD RDNA / Intel Vulkan)* | `gemma-4-12B-IQ4_XS.gguf` (6.18 GiB) | `--preset 8gb` | `--n-gpu-layers 36 --ctx-size 2048 --parallel 2` *(+ `--device Vulkan0`/`CUDA0` on dual-GPU laptops)* | Safe pre-cliff default avoiding Windows 7.6× WDDM swap cliff with 2 LoRAs + 2-slot `q8_0` KV (verified **64/64 (100.0%)** pass; headless Linux 8 GB can use `99`) |
| **8 GB Discrete GPU — Tight Desktop Fallback** *(if OS desktop uses >1 GB VRAM)* | `gemma-4-12B-Q3_K_M.gguf` (5.67 GiB) | `--preset 8gb` | `--n-gpu-layers 36 --ctx-size 2048 --parallel 2` | Verified **6,786 MiB** VRAM, **98.4%** cand pass / **100%** Pass@4 |
| **16 GB Apple Silicon Mac** *(M1/M2/M3/M4, Metal unified memory)* | `gemma-4-12B-IQ4_XS.gguf` (6.18 GiB) | `--preset apple-16gb` | `--n-gpu-layers 99 --ctx-size 2048 --parallel 2` | ~7.3 GB unified memory (headroom for macOS + editor) |
| **12–24 GB+ Discrete GPU** *(Windows/Linux: CUDA / Vulkan / ROCm)* **or 24 GB+ Apple Silicon Mac** *(Metal)* | `gemma-4-12B-Q4_K_M.gguf` (6.87 GiB) | `--preset 12gb` *(or `default`)* | `--n-gpu-layers 99 --ctx-size 4096 --parallel 4` | Verified **8,376 MiB** VRAM, **64/64 (100.0%)** pass, ~10–13 s per Best-of-4 |
| **CPU-Only Fallback** *(Windows / macOS / Linux, 16+ GB RAM)* | `gemma-4-12B-IQ4_XS.gguf` or `Q4_K_M.gguf` | `--preset cpu` | `--n-gpu-layers 0 --ctx-size 2048 --parallel 1` | Works without a GPU (slower; consider `--n 2`) |
| **Cloud — On-Demand Google Colab** *(T4 16 GB / L4 24 GB)* | `gemma-4-12B-Q4_K_M.gguf` | `stylus colab-serve` | `colab new` + `colab exec`; datacenter `v5.5.0` LoRAs; auto SSH / loopback `exec_bridge` `:18080` → `:8080` | Fast ~7 s binary boot, zero local GPU or downloads |
| **Cloud — Hugging Face Spaces (ZeroGPU)** *(no local GPU required)* | `google/gemma-4-12B` Base (bf16 PEFT) | `--backend hf_space` ([`deploy/hf_space/`](deploy/hf_space/)) | Local masking before HTTP; optional `HF_TOKEN` | Space only sees `<MATH_k>` placeholders |

### Install & Launch `llama-server`

- **macOS (Apple Silicon / Metal):** `brew install llama.cpp` *(Metal enabled automatically)*.
- **Windows:** `winget install ggml.llamacpp` or download the official prebuilt `llama.cpp` CUDA/Vulkan GitHub Release `.zip` and add it to `PATH`.
- **Linux:** Download the official prebuilt `llama.cpp` GitHub Release tarball (`cuda` for NVIDIA, `vulkan` for AMD/Intel GPUs — no ROCm needed, or CPU) and add to `PATH`, or build with CMake (`-DGGML_CUDA=ON`, `-DGGML_VULKAN=ON`, or `-DGGML_HIP=ON`).

Launch directly with **`stylus serve`** (reads your calibrated persistent config) or print the exact launch command for any preset/device/shell via **`stylus serve-cmd`** (`--shell auto` selects PowerShell on Windows and POSIX on macOS/Linux):

```bash
stylus serve                                     # 1-command launcher from any workspace (uses calibrated config!)
stylus serve-cmd                                 # print resolved command (uses calibrated config or default preset)
stylus serve-cmd --preset 8gb                    # 8 GB discrete GPU (--n-gpu-layers 36, ctx=2048, parallel=2)
stylus serve-cmd --preset apple-16gb             # 16 GB Apple Silicon Mac (ctx=2048, parallel=2)
stylus serve-cmd --preset 12gb                   # 12–24 GB+ GPU or 24 GB+ Mac (ctx=4096, parallel=4)
stylus serve-cmd --preset cpu                    # CPU-only fallback (--n-gpu-layers 0, parallel=1)

# Pin discrete GPU device, layer count, shell, or base GGUF path explicitly:
stylus serve-cmd --preset 8gb --device Vulkan0 --n-gpu-layers 36 --shell powershell --model models/gemma-4-12B-IQ4_XS.gguf
```

**Direct Copy-Paste — macOS (Metal) / Linux (CUDA or Vulkan), 8 GB GPU or 16 GB Mac:**

```bash
llama-server \
  --model models/base.gguf \
  --n-gpu-layers 99 \
  --ctx-size 2048 \
  --parallel 2 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --lora-init-without-apply \
  --lora models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf \
  --host 127.0.0.1 \
  --port 8080
```

**Direct Copy-Paste — Windows PowerShell (CUDA / Vulkan), 8 GB GPU (safe pre-cliff default):**

```powershell
llama-server `
  --model models/base.gguf `
  --device Vulkan0 `
  --n-gpu-layers 36 `
  --ctx-size 2048 `
  --parallel 2 `
  --flash-attn on `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --lora-init-without-apply `
  --lora "models/loras/comet-4.1-prelude-f16.gguf,models/loras/comet-4.1-fugue-f16.gguf" `
  --host 127.0.0.1 `
  --port 8080
```

*(Omit or adjust `--device` for single-GPU / CUDA machines; for 12–24 GB+ GPUs or 24 GB+ Apple Silicon Macs with `Q4_K_M`, use `--n-gpu-layers 99 --ctx-size 4096 --parallel 4`; for CPU-only, use `--n-gpu-layers 0 --ctx-size 2048 --parallel 1`.)*

Verify OS, workspace detection, persistent config, and server readiness:

```bash
stylus detect-env --no-json
```

Confirm `server: http://127.0.0.1:8080 (reachable, 2 LoRA(s))` *(or `(reachable, hf_space)` when configured for HF Spaces)* before drafting.

---

## Cloud Serving Options (Zero Local GPU)

### Cloud Option A: Google Colab CLI (`stylus colab-serve`)

Backed by [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) for **Google AI Pro / Ultra (Gemini)** and **Colab** subscribers across Windows, macOS, and Linux:

- **Works across `google-colab-cli` `0.7.5` and `0.8.1+`:** Allocates/reuses runtimes via `colab new` and runs bootstrap/health probes via `colab exec` (zero `colab start` or unsupported `colab ssh -- <cmd>` errors, and `stdin=DEVNULL` prevents OAuth stdin hangs).
- **Fast datacenter LoRA download by default:** Always downloads SHA-256-verified official `v5.5.0` Comet 4.1 LoRAs directly onto Colab in ~2s instead of slow ~250 MB local uploads (local files are uploaded only when explicitly passed via `--prl-lora` / `--prb-lora`; custom `--prl-url` / `--prb-url` also supported).
- **Automatic SSH + Private Loopback `exec_bridge` Tunnel:** `stylus colab-serve tunnel --transport auto|ssh|exec_bridge` probes OpenSSH `ProxyCommand` (`colab ssh --proxy-mode`) and automatically falls back to a private loopback **`exec_bridge`** HTTP forwarder (`http://127.0.0.1:8080` → Colab `127.0.0.1:18080`) whenever `colab ssh --proxy-mode` returns HTTP 403!
- **Fast ~7 s boot & SM auto-tuning:** Fetches official prebuilt `llama.cpp` Ubuntu CUDA binaries + `gemma-4-12B-Q4_K_M.gguf` on Colab's datacenter link; automatically uses `--flash-attn off` on Turing T4 (SM 7.5) and `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` on L4/A100/G4 (SM `>= 8.0`).

```bash
# 1. One-time install & Google/Gemini login
uv tool install --with keyrings.alt google-colab-cli
colab login

# 2. Boot multi-LoRA llama-server on Colab T4 (~1.3 CU/hr) or L4 (~2.7 CU/hr)
stylus colab-serve start --gpu T4 --no-json   # or --gpu L4

# 3. Open private loopback tunnel (second terminal; auto-selects SSH or exec_bridge fallback on HTTP 403)
stylus colab-serve tunnel [--transport auto|ssh|exec_bridge]

# 4. Draft normally — zero config changes!
stylus detect-env --no-json
stylus draft --style prl --n 4 --input skeleton.txt

# 5. Check CU burn rate / health anytime, and STOP immediately when done (0.00 CU/hr!)
stylus colab-serve status --no-json
stylus colab-serve stop --no-json
```

*(Manual Colab VM script also available at [`scripts/colab_serve_llama.sh`](scripts/colab_serve_llama.sh).)*

### Cloud Option B: Hugging Face Spaces (ZeroGPU)

Deploy Stylus's standalone Gradio 5 + ZeroGPU Space from [`deploy/hf_space/`](deploy/hf_space/) — runs **`google/gemma-4-12B` Base** in `bf16` on 48 GB+ ZeroGPU *(optional `ASR_LOAD_IN_4BIT=1` is for dedicated CUDA Spaces only)* with hot-swapped **`Comet-4.1-Prelude`** (`prl`) and **`Comet-4.1-Fugue`** (`prb_prx`) PEFT LoRAs.

- **Privacy-First Architecture:** `stylus draft --backend hf_space` runs deterministic LaTeX masking **locally BEFORE any HTTP request leaves your machine** — the cloud Space only ever sees opaque placeholders (`<MATH_k>`, `<DMATH_k>`, `<CITE_k>`, `<REF_k>`, `<NUM_k>`). Hard-gate validation, lossless unmasking, and `stylus audit` stay 100% local. Uses pure `httpx` (zero `gradio_client` dependency).
- Follow [`deploy/hf_space/README.md`](deploy/hf_space/README.md) to deploy the Space, then draft locally:

```bash
# Optional: set HF_TOKEN for Private Spaces or HF PRO 8x daily ZeroGPU quota
# (PowerShell: $env:HF_TOKEN = "hf_...")
export HF_TOKEN="hf_..."

stylus draft --backend hf_space --base-url https://<user>-<space>.hf.space --style prl --n 4 --input skeleton.txt
```

To use HF Spaces with `stylus-mcp` and `stylus detect-env`, set `serving.backend: hf_space` and `serving.base_url: "https://<user>-<space>.hf.space"` in a custom `styles.yaml` (passed via `stylus-mcp --config` or `STYLUS_CONFIG` / `ASR_CONFIG`).

---

## CLI Quickstart

All CLI commands normalize UTF-8 and LF/CRLF line endings automatically across Windows, macOS, and Linux. Every `stylus` command works identically under the backward-compatible `asr` alias.

```bash
# Version, organized help panels, first-time wizard, model downloader, serving, workspace/hardware check & agent installer
stylus --version
stylus --help
stylus setup [--non-interactive] [--agent auto|...] [--backend auto|local|colab|hf_space|phase1_only] \
  [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--with-mcp | --no-mcp] [--native-plugin | --no-native-plugin] \
  [--download | --no-download] [--force] [--dry-run] [--json]
stylus download-models [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--dry-run] [--json]
stylus serve [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 36] [--model PATH] [--port 8080] [--dry-run]
stylus serve-cmd [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 36] [--shell auto|posix|powershell] [--model PATH]
stylus colab-serve start|tunnel|status|cmd|stop [--gpu T4|L4] [--transport auto|ssh|exec_bridge] [--no-json]
stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]
stylus styles [--json]
stylus install-agent [--agent auto|claude|antigravity|codex|cursor|copilot|windsurf|opencode|generic|all] \
  [--scope user|project] [--workspace DIR] [--with-mcp | --no-mcp] [--force] [--dry-run] [--json | --no-json]
```

### Phase 1 — Whole-Manuscript Macro Review (Layers A + B + C, Main + Appendix + SM)

```bash
# Multi-file LaTeX scan (+ optional Supplemental Material, dual-mode profile, decay windows & .asr-rules.yaml) and paper_context.json export
stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] [--profile auto|prl_main|sm_appendix] \
  [--main-decay-words 250] [--main-decay-sections 2] [--sm-decay-words 500] --export-context paper_context.json [--json | --no-json]

# Render compiled PDF pages to PNGs (+ PyMuPDF text extraction & Layer V2 checklist) for multimodal layout & figure readability review
stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--extract-text | --no-extract-text] [--json | --no-json]
```

> **Optional Group / Project Rulebook (`.asr-rules.yaml`):** Copy [`configs/rules/group_rules.example.yaml`](configs/rules/group_rules.example.yaml) to `.asr-rules.yaml` in your manuscript directory (or a parent folder) to add optional group-specific conventions (`banned_phrases`, `preferred_terms`, `canonical_glossary`, `known_acronyms`, `known_symbols`, `abstract_core_symbols`, `allowed_compounds`, `allowed_jargon`, `tone_rules`, `symbol_decay`, `locked_terms`, `locked_predicates`, `notation_rules.uppercase_dimension_d`, `notation_rules.max_chained_equalities`). Without `.asr-rules.yaml`, only universal scientific readability defaults apply.

### Phase 2 — Fidelity-Tiered Drafting, `### PREV_END` Continuity, Guided Redraft, Batch SM & Audit

```bash
# Deterministic LaTeX mask / lossless unmask (omit file or pass '-' for stdin)
stylus mask paragraph.tex
stylus mask paragraph.tex | stylus unmask

# Step 1 Gate: verify Original Draft -> Skeleton IR entity conservation, [[...]] term locks, drift alerts & vague phrases (exit 2 on fail)
stylus check-skeleton --original draft.tex --skeleton skeleton.txt \
  [--context paper_context.json] [--rules .asr-rules.yaml] [--variant auto|physanchor_ir|plain_bullets]

# Step 2 Brush: Fidelity-Tiered Style-First Best-of-4 drafting (alias: `stylus rewrite`; exit 3 if 0 non-catastrophic candidates)
#   Supports inline `[[term]]` / `[LOCKED_TERMS]`, `--auto-lock-premises`, `--prev-paragraph`/`--prev-file` (Comet 4.0 ### PREV_END),
#   `--must-preserve`, `--forbidden-term`, `--adaptive-waves`, `--auto-redraft`, and Mixed-Adapter Best-of-N (`--mix prb_prx:2,prl:2`)
stylus draft --style prl --n 4 --input skeleton.txt [--original draft.tex] \
  [--prev-paragraph "..." | --prev-file prev.tex] [--seed 42] \
  [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] \
  [--locked-term "TERM"] [--must-preserve "PREMISE"] [--forbidden-term "TERM"] [--max-words N] \
  [--adaptive-waves] [--auto-redraft/--no-auto-redraft] [--top-k K] \
  [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--backend llama_server|openai_compat|hf_space] [--base-url URL] [--json | --no-json]

# Guided Premise-Preserving Redraft (folds missing premises into [POINTS] instead of manual `(...)` patches):
stylus redraft --input skeleton.txt --missing-premise '$N \mid L$' --missing-premise 'multiplicity-free' \
  [--original draft.tex] [--prev-file prev.tex] [--forbidden-term "bulk gap"] \
  --style prl --n 4 --seed 1042

# Bounded-Concurrency Batch Drafting for Multi-Paragraph Sections / SM on 8 GB GPUs:
stylus draft-batch --input items.json --style prb_prx --n 4 --concurrency 2 --adaptive-waves --out batch_results.json

# Step 3 Cross-Step Audit: Original <-> Candidate conservation, 15 drift alerts (10 high-risk fidelity blockers, incl. `if it exists` & `DROPPED_TERM_GLOSS`), fidelity_passed, missing_premises & claim_checklist
# Simplest form (direct Original <-> Candidate):
stylus audit --original draft.tex --candidate cand.tex --style prl [--context paper_context.json] [--no-json]

# Full form (with skeleton, locked terms, paper context, rules, optional PhysAnchor, strict high-alert exit 2):
stylus audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --style prl \
  [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--physanchor path/to/physanchor.toml] [--known-acronyms "MPS,DMRG"] [--strict-alerts] [--json | --no-json]

# Standalone masked hard-gate check (exit 2 on fail) & advisory universal readability + `.asr-rules.yaml` lint
stylus validate --source skeleton_masked.txt --candidate cand_masked.txt --style prl
stylus lint cand.tex [--masked] [--context paper_context.json] [--rules .asr-rules.yaml] [--known-acronyms "MPS,DMRG"] [--profile auto|prl_main|sm_appendix] [--role abstract|intro|setup|derivation|result|discussion] [--abstract | --no-abstract]
```

### Compile-Loop Gate & Post-Section Refresh (`stylus check-build`)

```bash
# Refresh paper_context.json after editing a section so symbol/acronym state stays synchronized
stylus scan-paper main.tex [--sm supplement.tex] --export-context paper_context.json

# Fast `.log` regression check (`--log-only`, default) or full local compile (`--run-build`) with PRL 4-page limit & optional combined PDF navigation X-ray
stylus check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] \
  [--overfull-pt 5.0] [--page-limit 4] [--timeout 120] [--combined-pdf combined.pdf] [--json | --no-json]

# Visually inspect any flagged pages reported in `suggested_render_pages`:
stylus render-pages main.pdf --out ./_asr_pages --pages <suggested_render_pages>
```

### Optional PhysAnchor Integration (Zero Dependency Unless Present)

```bash
# Inspect ledger nodes
stylus from-physanchor path/to/physanchor.toml --list-nodes

# (When physanchor CLI is installed) Export dynamic grades + REFUTED status, then project Skeleton IR
physanchor frontier --manifest path/to/physanchor.toml --json > frontier.json
stylus from-physanchor path/to/physanchor.toml --eval-json frontier.json --nodes C-1,S-2 --role derivation

# Audit with optional closed-loop physanchor lint (gracefully skipped if physanchor CLI is absent)
stylus audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --physanchor path/to/physanchor.toml
```

### Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | Passed (`check-build` returns `0` on `ok` / `warnings`) |
| `1` | Unmask / input / config / server / PDF renderer error (or `check-build` failed / missing `.log` or TeX engine) |
| `2` | Hard gate failed (`check-skeleton`, `audit`, `validate`), invalid CLI range/spec, or high-severity alert with `audit --strict-alerts` |
| `3` | `draft` / `redraft` / `rewrite` produced 0 passing candidates |
| `4` | `from-physanchor` blocked a `REFUTED` PhysAnchor node (override only with `--allow-refuted`) |

### Corpus & Training Utilities

```bash
stylus harvest --recipe configs/corpus_recipe.yaml --work-dir .
stylus export-aiize data/human_masked.jsonl data/01_to_aiize
stylus gate-aiized data/02_aiized_raw/pairs.jsonl data/03_sft_ready
```

---

## MCP Server Setup & 13-Tool Reference (`stylus-mcp`)

Run directly via stdio (also available under the legacy `asr-mcp` alias):

```bash
stylus-mcp [--config path/to/styles.yaml]   # or set STYLUS_CONFIG / ASR_CONFIG=/path/to/styles.yaml
```

### Registered MCP Tools (13)

| Tool | Signature | Purpose |
|---|---|---|
| `detect_environment` | `(workspace_dir=".", check_server=True)` | Detect workspace mode, `.asr-rules.yaml`, PDF renderer, OS/backend context & server health/LoRAs |
| `list_styles` | `()` | List configured journal styles (`prl`, `prb_prx`) and `lora_id` metadata |
| `scan_latex_paper` | `(main_tex, sm_tex=None, rules_path=None, export_context=None, profile="auto", main_symbol_decay_words=None, main_symbol_decay_sections=None, sm_symbol_decay_words=None)` | Whole-manuscript multi-file Layer A+B+C+D visibility scan across Main + Appendix + SM (incl. glossary deduplication & CS/domain screening, `redundant_acronym_redefinition`, `stacked_acronyms`, `skim_view`, `reader_path_clues` [incl. `ambiguous_spatial_backref`, `concessive_hedge_cluster`], configurable symbol decay, progressive disclosure, notation ergonomics, figure forward spoilers, crossref uniformity, SM structure/comparison tables, placeholders, cognitive density, `PDF_TEXT_VS_CAPTION_SYNC`) + `paper_context.json` export |
| `render_pdf_for_visual_review` | `(pdf_path, out_dir, pages=None, dpi=150, max_pages=20, extract_text=True)` | Render compiled PDF pages to PNGs with PyMuPDF text extraction and Layer V1 + 8-item Layer V2 visual architecture review protocol (action-oriented step labels, intermediate-vs-final encoding separation, cross-step example continuity, Abstract↔Fig. 1 alignment; zero color policing) |
| `check_latex_build` | `(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120, combined_pdf=None)` | Compile-loop & `.log` regression check (TeX errors, undefined refs/citations, overfull `\hbox`, page limits, external-ref binding & submission bundle freshness, hygiene observations, optional `combined_pdf` bookmark/link X-ray, `suggested_render_pages`) |
| `physanchor_to_skeleton` | `(toml_path, node_ids=None, role="derivation", transition="", include_closure=True, eval_json=None, allow_refuted=False)` | *(Optional)* Project a PhysAnchor subgraph into Paragraph Skeleton IR |
| `check_skeleton_draft` | `(original, skeleton, variant="auto", context_path=None, rules_path=None)` | Step-1 gate: verify Original → Skeleton entity conservation, transparent `[[...]]` locks, drift alerts & input vague phrases |
| `draft_latex_paragraph` | `(skeleton, style="prl", n=4, seed=42, context_path=None, rules_path=None, selection_mode="style_first", mix=None, locked_terms=None, top_k=None, original=None, must_preserve=None, forbidden_terms=None, max_words=None, adaptive_waves=False, auto_redraft=True, auto_lock_premises=True, prev_paragraph=None)` | Step-2 Brush: Extract Locks & Auto-Premises → Mask (+ Comet 4.0 `### PREV_END`) → Single/Mixed Best-of-N (+ Adaptive Waves & Auto-Redraft) → Fidelity-Tiered Style-First Rank (incl. 5-gram `prev_bleed` Tier-2 guard) → Canonical Restoration & Unmask |
| `redraft_latex_paragraph` | `(skeleton, missing_premises, style="prl", original=None, forbidden_terms=None, locked_terms=None, max_words=None, n=4, seed=1042, mix=None, top_k=None, context_path=None, rules_path=None, prev_paragraph=None)` | Guided premise-preserving redraft (回炉重排): folds `missing_premises` directly into `[POINTS]` and re-flows natively through Comet with `forbidden_terms` & optional `prev_paragraph` |
| `draft_latex_batch` | `(items, style="prb_prx", n=4, seed=42, concurrency=None, adaptive_waves=True, wave_size=2, auto_redraft=True, context_path=None, rules_path=None)` | Bounded-concurrency batch drafting for multi-paragraph sections & SM on 8 GB GPUs (with per-item `prev_paragraph`, dynamic `n_predict`, and adaptive early-stop) |
| `validate_latex_draft` | `(skeleton, candidate, style="prl")` | Single-pair deterministic hard-gate & epistemic warning check |
| `audit_latex_rewrite` | `(original, candidate, skeleton=None, style="prl", physanchor_toml=None, known_acronyms=None, context_path=None, rules_path=None, locked_terms=None, strict_alerts=True)` | Step-3 cross-step audit: entity conservation, 15 drift alerts (10 high-risk fidelity blockers, incl. `if it exists` & `DROPPED_TERM_GLOSS`), `fidelity_passed`, actionable `missing_premises`, readability + rules lint, optional `physanchor lint`, `claim_checklist` |
| `mentor_lint_draft` | `(text, known_acronyms=None, context_path=None, rules_path=None, profile="prl_main", role=None, is_abstract=False)` | Standalone advisory universal readability (incl. R12/R13, cognitive density, sentence load, coined terms, Phase 1.5 scope/hedge checks) & optional `.asr-rules.yaml` lint |

---

## Optional Cloud Sync Layout

See [`configs/drive_manifest.example.json`](configs/drive_manifest.example.json) for a clean template layout (copy to gitignored `configs/drive_manifest.json` with your own folder IDs if syncing private runs):

- `code/` — repository snapshots, `styles.yaml`, `SKILL.md`
- `data/group_tex/{prl,prb_prx}/` — optional private local `.tex` manuscripts
- `data/01_to_aiize/`, `data/02_aiized_raw/`, `data/03_sft_ready/` — private masked skeleton & gated training splits
- `runs/` — LoRA/DPO training runs, logs, metrics, and blind evaluation reports
- `releases/` — release GGUF LoRA adapters (`comet-4.1-prelude-f16.gguf`, `comet-4.1-fugue-f16.gguf`), `SHA256SUMS.txt`, and `SKILL.md`

---

## License, Attribution & Responsible Use

- **Code:** Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
- **Base Model:** Stylus's Comet adapters target **`google/gemma-4-12B` Base**, released by Google under the **Apache License 2.0**. Users are responsible for complying with the base model license when downloading and running weights.
- **Comet LoRA Weights (`Comet-4.1-Prelude` & `Comet-4.1-Fugue`):** Trained on placeholder-masked public arXiv condensed-matter and theoretical physics LaTeX prose (`<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<NUM_k>`), intended for academic and research use. The raw training corpus is **not** redistributed in this repository or its release assets.
- **Responsible Scientific Use:** Stylus is designed strictly as a readability reviewer and style-first drafting assistant — it enforces deterministic LaTeX entity conservation and claim-by-claim auditing so equations, numbers, citations, and physical claims are never fabricated. Authors remain solely responsible for scientific accuracy, originality, and compliance with target venue AI-assistance policies.
