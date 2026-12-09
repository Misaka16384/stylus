# Stylus v4.2.0 — Extended CLI, MCP & Protocol Reference

Companion reference for [`../SKILL.md`](../SKILL.md) (kept external so `SKILL.md` stays well under agent 24 KB context limits). Every `stylus` / `stylus-mcp` invocation also works identically under the legacy `asr` / `asr-mcp` aliases.

---

## 1. Environment Detection, Persistent Config & Serving (`detect_environment` / `stylus serve`)

```text
CLI: stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]
MCP: detect_environment(workspace_dir=".", check_server=True)
```

Key returned JSON fields:

| Field | Values / Meaning |
|---|---|
| `mode` | `draft_only` (default, no `physanchor.toml`), `physanchor_static` (`physanchor.toml` found, `physanchor` CLI absent), `physanchor_full` (both present) |
| `project_rules_path` | Path to nearest upward `.asr-rules.yaml` if present, else `null` |
| `pdf_renderer` | Detected renderer (`pdftoppm`, `mutool`, `pypdfium2`, or `fitz`) for `render-pages` |
| `os_name`, `arch` | Host OS (`Linux`, `Darwin`, `Windows`) and CPU architecture |
| `gpu_name`, `gpu_vendor`, `gpu_vram_gb` | Discrete/Apple GPU name, vendor (`nvidia` \| `amd` \| `intel` \| `apple` \| `null`), and dedicated VRAM in GiB (probed via `nvidia-smi`, Windows DXGI, `vulkaninfo`, Linux DRM sysfs, or Apple Silicon Metal) |
| `system_ram_gb` | Total host RAM in GiB (used for Apple Silicon unified memory and CPU fallback) |
| `llama_server_path`, `llama_install_hint` | Resolved `llama-server` executable and platform/vendor-tailored install hint (CUDA for NVIDIA, Vulkan for AMD/Intel, Homebrew Metal for Apple Silicon) |
| `llama_devices` | Active `llama-server --list-devices` probe entries (device ID, adapter name, total/free MiB) used to distinguish discrete GPUs from integrated iGPUs |
| `user_config_path` | Active persistent user/plugin `config.json` path (if found), else `null` |
| `calibrated_device`, `calibrated_ngl`, `preferred_backend` | Persisted discrete GPU device (`Vulkan0` / `CUDA0`), calibrated `--n-gpu-layers` (e.g. `38` on 8 GB Windows GPUs), and preferred backend (`local` \| `colab` \| `hf_space` \| `phase1_only`) |
| `local_models` | Presence map `{base_gguf, prl_lora, prb_lora}` resolved across **both** workspace-relative `models/` and persisted absolute paths in `user_config_path` |
| `colab_cli_path` | Resolved `colab` CLI path if `google-colab-cli` is installed |
| `phase1_ready` | Always `true` (Phase 1 macro scan, visual review, build check, and deterministic audit need 0 GPU) |
| `server_reachable`, `serving_backend` | Live reachability of configured `llama_server`, `openai_compat`, or `hf_space` endpoint |
| `recommended_backend` | `local_gpu_12gb`, `local_gpu_8gb`, `apple_silicon_24gb`, `apple_silicon_16gb`, `colab`, or `colab_or_hf_space` |
| `recommended_quant`, `recommended_preset` | Base GGUF quant (`Q4_K_M` or `IQ4_XS`) and `serve-cmd` preset (`12gb`, `8gb`, `default`, `apple-16gb`, `cpu`) |

### Persistent User/Plugin Config, Active Calibration & 1-Command `stylus serve`

- **Config Resolution Order:**
  1. `$STYLUS_CONFIG_DIR/config.json` (when `STYLUS_CONFIG_DIR` is set)
  2. `$PLUGIN_DATA/config.json` (Antigravity / Codex plugin data directory)
  3. `~/.gemini/antigravity/plugin_data/stylus/config.json` (if present / Antigravity plugin data dir exists)
  4. Platform user config: `%APPDATA%\stylus\config.json` (Windows) or `~/.config/stylus/config.json` (macOS/Linux)
- **Active Dual-GPU & WDDM Cliff Calibration (`stylus setup`):** Probes `llama-server --list-devices` to pin the discrete GPU (`--device Vulkan0`/`CUDA0`) on dual-GPU laptops, then runs a fast 10–15s `llama-bench` micro-calibration around the VRAM heuristic estimate to detect Windows WDDM shared-memory swap cliffs (e.g., picking `--n-gpu-layers 38` on 8 GB Windows GPUs with 2 × 125 MiB LoRAs + 2-slot `q8_0` KV to avoid the 7.6× cliff at `ngl=42+`), persisting absolute model paths + calibrated profile to `config.json`.
- **1-Command Serving From Any Paper Workspace:** Run **`stylus serve`** from any `.tex` directory to launch `llama-server` with persisted absolute paths and calibrated `--device` / `--n-gpu-layers` (override via `--preset`, `--device`, `--n-gpu-layers`, `--model`, `--port`, or inspect via `--dry-run` / `stylus serve-cmd`).

### Colab Serving (`stylus colab-serve`) — `0.7.5` & `0.8.1+` + Loopback `exec_bridge`

- Uses `colab new` + `colab exec` (compatible with both `google-colab-cli 0.7.5` and `0.8.1+`) with `stdin=DEVNULL` to prevent interactive OAuth hangs; preflight checks via `colab usage` bill `0.00 CU`.
- Defaults to fast datacenter download of SHA-256-verified official `v4.1.2` Comet LoRAs on Colab (local upload only when `--prl-lora` / `--prb-lora` are explicitly passed).
- `stylus colab-serve tunnel --transport auto|ssh|exec_bridge`: in `auto` mode probes OpenSSH `ProxyCommand` (`colab ssh --proxy-mode`) and automatically falls back to a private loopback `exec_bridge` HTTP forwarder (`127.0.0.1:8080` → Colab `127.0.0.1:18080`) when SSH returns HTTP 403.

### Native Plugin Awareness & Windows Antigravity Safe Upgrade

When running `stylus setup` or `stylus install-agent`, Stylus checks for existing native plugin installs (Google Antigravity `~/.gemini/config/plugins/stylus` or `<ws>/.agents/plugins/stylus`, Claude Code `~/.claude/plugins/`, OpenAI Codex `~/.codex/plugins/`, Gemini CLI `~/.gemini/extensions/stylus/`). When present, Stylus skips writing duplicate loose `SKILL.md` / `references/` / MCP config files and reports `skill_status: "managed_by_native_plugin"` and `mcp_status: "managed_by_native_plugin"` alongside `native_plugin_path` (pass `--force` only to intentionally override).

- **Windows Antigravity Safe Upgrade:** Because `stylus-mcp.exe` holds the plugin directory as `cwd`, disable before uninstalling: `agy plugin disable stylus` → wait ~2s → `agy plugin uninstall stylus` → `agy plugin install https://github.com/Misaka16384/stylus`. Reload/restart the Antigravity App once for Stylus to appear in Customizations -> Installed (skills & MCP tools work immediately in new turns).

---

## 2. Extended Phase 1 Checklists (Layers A + B + C & Visual Review)

### Layer A — Notation, Definitions, Acronyms & Coined Jargon (`scan-paper`)

- **`suspect_undefined_symbols`**: symbols used without nearby definition cues, or first introduced inside a parenthetical or figure caption before being defined in the main text.
- **`acronym_issues`**: acronyms defined only in the Abstract and never re-expanded on first Main-Text use (from Introduction onward), plus one-off acronyms used only once.
- **`jargon_findings` (Two-Category Protocol)**:
  - **`unpackable_compound`** *(e.g., `reflection-twisted`, `central-Z`, `tau-commuting`)*: syntactically self-evident coined hyphen compounds — unpack directly into plain English.
  - **`vague_metaphor`** *(e.g., `interaction's geometry`, `encode`, bare `shift`, `algebraic structure`, `tapestry`/`machinery`)*: semantically ambiguous phrasing. Check `defined_in_paper`:
    - If `false`, inspect surrounding manuscript equations/definitions and propose a concrete, paper-grounded replacement (e.g., `"spatial support of a single interaction"`).
    - Record author-approved replacements in `paper_context.json` under `"approved_rephrases"` so `stylus audit --context` confirms removal without false `MISSING_TERMS` warnings.
    - On single-paragraph excerpts lacking manuscript context, **flag for the author — never invent physical meaning**.
- **`project_banned` / `project_preferred`**: hits from optional `.asr-rules.yaml` with exact `file:line`.

### Layer B — Narrative Architecture & Supplemental Material

- Inspect `sections`, `structure_summary`, and `structure_alerts`:
  - `BURIED_MAIN_RESULT`: key claim or main theorem arrives too late without early physical motivation.
  - `FORMALISM_WALL`: long stretches of abstract definitions before any concrete physical example or statement of main results.
  - `SM_TOC_BLOAT`: overly dense Supplemental Material scaffolding or repetitive cross-references.
  - `HEAVY_SM_DEPENDENCE`: main text cannot be read self-contained without constantly flipping to the SM.

### Layer C — Figure Captions & Visual/Typesetting Readiness

- Inspect `figures` for missing `\includegraphics` assets, empty or non-self-contained captions, undefined symbols/acronyms inside captions, and inconsistent subfigure labels (`(a)` vs `a)`).
- Inspect `visual_review_readiness.compiled_pdfs` and `figures[*].image_paths`.

### Visual & Typesetting Legibility Checklist (`render-pages`)

```text
CLI: stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--json | --no-json]
MCP: render_pdf_for_visual_review(pdf_path, out_dir, pages=None, dpi=150, max_pages=20)
```

Check strictly for **scientific legibility and typesetting defects** (NEVER police color palettes or subjective styling):
1. Equations, wide formulas, or tables overflowing margins / two-column boundaries;
2. Clipped floats, distorted aspect ratios, or awkward half-empty page breaks;
3. Illegible tiny axis ticks, subfigure labels, or math annotations;
4. Overlapping text, curve labels, or legends obscuring plotted data;
5. Mismatch between rendered figure labels (`(a)`, `(b)`, symbol names) and caption/main text.

### `paper_context.json` Structure

Exported by `stylus scan-paper main.tex --export-context paper_context.json` and updated before Phase 2 (and refreshed after each edited section):

```json
{
  "defined_symbols": ["H", "L", "\\Delta"],
  "known_acronyms": ["MPS", "DMRG", "LSM"],
  "approved_rephrases": {
    "interaction's geometry": "spatial support of a single interaction",
    "algebraic decay": "power-law decay"
  }
}
```

---

## 3. Skeleton IR, Transparent `[[...]]` Locking & Style-First Mechanics

### Full Paragraph Skeleton IR Template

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

### Detailed Skeleton Contract Rules

1. **Zero hidden facts & honest `[rigor: ...]` tags**: never label a `derivation`, `numerical`, or `conjecture` point as `proof`.
2. **Keep primary symbols in narrative order inside `[POINTS]`**: on math-dense paragraphs (10+ math spans), weave primary symbols into `[POINTS]` and keep `[CONDITIONS]` brief so the 12B Brush does not drop trailing placeholders.
3. **Vary grammatical role anchors naturally**: pair each LaTeX object with a crisp 1–2 word role noun (`Hamiltonian $H$`, `bulk gap $\Delta$`, `Eq.~\eqref{eq:1}`), without repeating identical awkward anchor phrases across adjacent bullets.
4. **No duplicate entities**: never repeat the same raw `$...$` / `\cite{}` / `\eqref{}` across `[POINTS]` and `[CONDITIONS]`.
5. **Apply macro cleanups inside the skeleton**: unpack coined hyphen compounds and apply approved rephrases in the skeleton itself; leave unapproved vague phrases flagged rather than inventing definitions.

### Transparent Term Locking (`[[...]]`, `[LOCKED_TERMS]`, `--locked-term`)

- Wrap exact proper nouns, model/class identifiers, and precision physics qualifiers **outside** `$...$` math in `[[...]]` (e.g., `[[Lieb--Schultz--Mattis]]`, `[[linear system size]]`, `[[coherence]]`, `[[C1S2]]`), list them in `[LOCKED_TERMS]`, or pass repeatable `--locked-term "TERM"` / `locked_terms=[...]`.
- Do **not** wrap expressions inside `$...$` math (already 100% locked as `<MATH_k>` / `<DMATH_k>`).
- **Pre-Brush stripping**: Stylus deterministically strips `[[...]]` to plain English and removes `[LOCKED_TERMS]` before masking and prompting the 12B Comet Brush — zero out-of-distribution bracket tokens, zero grammar distortion.
- **Post-Brush canonical restoration**: Stylus matches each locked term case-insensitively with `-`/`--`/`–` hyphen equivalence (skipping math, comments, LaTeX command names, and `\cite`/`\ref`/`\label`/`\url` arguments), restores exact canonical spelling/dashes (preserving sentence-initial capitalization only for lowercase-initial canonical terms at sentence start), records changes in `canonical_restorations`, flags absences in `repair_needed` (`missing_locked_term:<term>`), and hard-enforces presence in `stylus audit` (`MISSING_LOCKED_TERM`).

### Style-First Best-of-N Scoring & Repairability (`stylus draft`)

When `selection_mode="style_first"` (default; pass `clean_first` only if zero-repair candidates are strictly required):
1. **Deterministic safe auto-repairs** run before ranking: `dmath_spacing`, `latex_quote_balance`, `eqref_parens` (logged in `auto_repairs_applied`), plus `canonical_restorations`.
2. **Pure style scoring (`style_penalty`)**: combines `prose_penalty`, consecutive-sentence `adjacent_4gram_repeats`, residual AI-isms, and `long_parenthetical_count`.
3. **Catastrophic vs. repairable split**: only catastrophic outputs (empty output, unexpected paragraph split, template/IR/chat leakage, extreme `word_ratio` outside `[0.40, 3.50]`, or `>3` missing/extra placeholders) go to `rejected` (inspect **ONLY** `candidates`, never `rejected`; exit code `3` when `passed_count == 0`).
4. **Deduplicated ranking**: unique non-catastrophic candidates return in `candidates` with top-level `best_style_index`, `best_clean_index`, `clean_count`, `repairable_count`, `locked_terms`, and per-candidate `adapter_label`, `style_penalty`, `adjacent_4gram_repeats`, `is_clean`, `needs_repair`, `auto_repairs_applied`, `canonical_restorations`, and explicit `repair_needed` tags (`missing_<PLACEHOLDER>`, `missing_locked_term:<term>`, `dmath_as_ref:<DMATH_k>`, `bare_ref_parens:<REF_k>`).

### Multi-Adapter Serving (No Retraining Required)

- **Mixed-Adapter Best-of-N (`--mix`)**: pass `--mix prb_prx:2,prl:2` (or `--mix prb_prx,prl` to split `--n` evenly, or configure `mix_styles:` in `configs/styles.yaml`) to sample concurrently across **`Comet-3.7-L-12B`** (`prl`) and **`Comet-3.6-B-12B`** (`prb_prx`) in one call; `adapter_label` marks each candidate's source adapter.
- **Runtime Additive Multi-LoRA (`lora_adapters`)**: define a virtual profile under `styles:` in `configs/styles.yaml`:
  ```yaml
  prl_prb_blend:
    display_name: "PRL + PRB/PRX Additive Blend"
    description: "Runtime additive LoRA blend combining Comet-3.7-L-12B and Comet-3.6-B-12B."
    lora_adapters:
      - { id: 0, scale: 0.5 }
      - { id: 1, scale: 0.5 }
  ```
  `llama-server` evaluates `s1*B1*A1*x + s2*B2*A2*x` per request with zero cross-terms and zero duplicated GGUFs in VRAM.

---

## 4. Cross-Step Audit (`stylus audit`) & Build Gate (`stylus check-build`)

### All 8 Deterministic `drift_alerts`

| Alert | Trigger / Action |
|---|---|
| `NEGATION_SHIFT` | Polarity or negation flipped between original and candidate |
| `QUANTIFIER_SHIFT` | Universal/existential quantifier (`all`, `every`, `some`, `unique`, `only`) altered |
| `DROPPED_CONDITION` | Physical regime, limit, or assumption clause omitted |
| `CERTAINTY_INFLATION` | Epistemic strength inflated (e.g., conjecture/numerical stated as rigorous proof) |
| `MISSING_TERMS` | Significant technical term dropped *(automatically exempts `approved_rephrases` in `paper_context.json`)* |
| `MISSING_LOCKED_TERM` | **High-severity hard fail** — a `[[...]]` / `[LOCKED_TERMS]` / `--locked-term` term is absent |
| `SIGN_OR_BOUND_SHIFT` | Sign, inequality direction, or bound qualifier changed |
| `DEPRECATED_TERM_RETAINED` | An `approved_rephrases` source phrase was still retained in the candidate |

### `claim_checklist` Verification

Every sentence (`S1..Sk`) and skeleton point (`P1..Pm`) MUST be classified as `ENTAILED | STRENGTHENED | INVERTED | DROPPED | INVENTED`. Accept **ONLY** when **100% are `ENTAILED`** and `hard_passed: true` with `missing_locked_terms: []`. Always re-run `stylus audit` after any minimal-span surgical repair.

### Compile-Loop Regression Gate (`stylus check-build`)

- **Default `--log-only` (`run_build=False`)**: instant, side-effect-free `.log` regression parsing.
- **Active compile `--run-build` (`run_build=True`)**: runs detected TeX engine (`latexmk` > `pdflatex` > `xelatex` > `lualatex`, configurable via `--engine`).
- **PRL length check**: pass `--page-limit 4` (`page_limit=4`) to flag `page_limit_exceeded`.
- **Reported fields**: `status` (`ok | warnings | failed | log_missing | engine_missing`), `errors`, `undefined_refs`, `undefined_citations`, `multiply_defined_labels`, `overfull_hboxes` (`>= overfull_threshold_pt`, default `5.0` pt), `page_count`, `page_limit_exceeded`, and `suggested_render_pages` (feed directly to `stylus render-pages --pages <pages>`).

---

## 5. Complete CLI Flag Reference

```bash
# Onboarding, Weights & Agent Integration
stylus setup [--non-interactive] [--agent auto|claude|antigravity|codex|cursor|copilot|windsurf|opencode|generic|all] \
  [--scope user|project] [--workspace DIR] [--backend auto|local|colab|hf_space|phase1_only] \
  [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--with-mcp | --no-mcp] [--download | --no-download] [--force] [--dry-run] [--json | --no-json]
stylus download-models [--quant auto|Q4_K_M|IQ4_XS|Q3_K_M] [--dry-run] [--json | --no-json]
stylus install-agent [--agent auto|claude|antigravity|codex|cursor|copilot|windsurf|opencode|generic|all] \
  [--scope user|project] [--workspace DIR] [--with-mcp | --no-mcp] [--force] [--dry-run] [--json | --no-json]

# Environment & Serving
stylus detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]
stylus styles [--json]
stylus serve [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 38] [--model PATH] [--port 8080] [--dry-run]
stylus serve-cmd [--preset default|12gb|8gb|apple-16gb|cpu] [--device Vulkan0] [--n-gpu-layers 38] [--shell auto|posix|powershell] [--model PATH]
stylus colab-serve start|tunnel|status|cmd|stop [--gpu T4|L4] [--transport auto|ssh|exec_bridge] [--no-json]

# Phase 1 — Whole-Manuscript Review (Zero GPU)
stylus scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] [--export-context paper_context.json] [--json | --no-json]
stylus render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--json | --no-json]

# Phase 2 — Masking, PhysAnchor, Skeleton Gate, Drafting, Audit, Lint & Build Gate
stylus mask [FILE|-]
stylus unmask [FILE|-]
stylus from-physanchor path/to/physanchor.toml [--list-nodes] [--eval-json frontier.json] \
  [--nodes C-1,S-2] [--role derivation] [--transition "..."] [--allow-refuted]
stylus check-skeleton --original draft.tex --skeleton skeleton.txt \
  [--variant auto|physanchor_ir|plain_bullets] [--context paper_context.json] [--rules .asr-rules.yaml]
stylus draft --style <prl|prb_prx> --n 4 --input skeleton.txt [--seed 42] \
  [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] [--locked-term "TERM"] [--top-k K] \
  [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--backend llama_server|openai_compat|hf_space] [--base-url URL] [--json | --no-json]
stylus validate --source skeleton_masked.txt --candidate cand_masked.txt --style <prl|prb_prx>
stylus audit --original draft.tex --candidate cand.tex [--skeleton skeleton.txt] --style <prl|prb_prx> \
  [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] \
  [--physanchor path/to/physanchor.toml] [--known-acronyms "MPS,DMRG"] [--strict-alerts] [--json | --no-json]
stylus check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] \
  [--overfull-pt 5.0] [--page-limit 4] [--timeout 120] [--json | --no-json]
stylus lint [FILE] [--masked] [--context paper_context.json] [--rules .asr-rules.yaml] [--known-acronyms "MPS,DMRG"]
```

---

## 6. Complete 11-Tool MCP Server Signatures (`stylus-mcp` / `asr-mcp`)

1. `detect_environment(workspace_dir=".", check_server=True)`
2. `list_styles()`
3. `scan_latex_paper(main_tex, sm_tex=None, rules_path=None, export_context=None)`
4. `render_pdf_for_visual_review(pdf_path, out_dir, pages=None, dpi=150, max_pages=20)`
5. `check_latex_build(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120)`
6. `physanchor_to_skeleton(toml_path, node_ids=None, role="derivation", transition="", include_closure=True, eval_json=None, allow_refuted=False)`
7. `check_skeleton_draft(original, skeleton, variant="auto", context_path=None, rules_path=None)`
8. `draft_latex_paragraph(skeleton, style="prl", n=4, seed=42, context_path=None, rules_path=None, selection_mode="style_first", mix=None, locked_terms=None, top_k=None)`
9. `validate_latex_draft(skeleton, candidate, style="prl")`
10. `audit_latex_rewrite(original, candidate, skeleton=None, style="prl", physanchor_toml=None, known_acronyms=None, context_path=None, rules_path=None, locked_terms=None)`
11. `mentor_lint_draft(text, known_acronyms=None, context_path=None, rules_path=None)`

---

## 7. Optional Recipes: `.asr-rules.yaml` & `PhysAnchor`

### `.asr-rules.yaml` (Auto-Discovered Upward from Manuscript Directory)

```yaml
banned_phrases:
  - "new mechanism"
  - "for the first time"
preferred_terms:
  "interaction's geometry": "spatial support of a single interaction"
  "algebraic decay": "power-law decay"
notation_rules:
  uppercase_dimension_d: true      # Flag `2d`, `$n+1$d` -> `2D`, `$n+1$D`
  max_chained_equalities: 3        # Flag equations with >= 4 chained `=` signs
known_acronyms: ["HOCA", "SymTFT"]
known_symbols: ["\\mathbb{Z}_2", "\\mathbb{F}_2"]
allowed_compounds: ["site-centered", "bond-centered", "unit-cell"]
```

### Optional `PhysAnchor` Workflow (`physanchor_static` / `physanchor_full`)

```bash
# Inspect ledger nodes (works even when physanchor CLI is absent)
stylus from-physanchor path/to/physanchor.toml --list-nodes

# In physanchor_full mode: export dynamic frontier grades & REFUTED status, then project IR
physanchor frontier --manifest path/to/physanchor.toml --json > frontier.json
stylus from-physanchor path/to/physanchor.toml --eval-json frontier.json --nodes C-1,S-2 --role derivation
# Hard-blocks REFUTED nodes with exit code 4 unless --allow-refuted is passed.

# Closed-loop post-edit checks in physanchor_full mode
stylus audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --physanchor path/to/physanchor.toml
physanchor lint && physanchor coverage
```
