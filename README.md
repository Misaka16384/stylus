# Stylus

> **Whole-Manuscript LaTeX Readability Reviewer & Style-First Drafting Engine for Theoretical Physics**
> Powered by **Comet** (*COndensed Matter Exposition Transformer* — `Comet-12B-PRL` & `Comet-12B-PRB`)

Cross-platform (**Windows, macOS Apple Silicon, and Linux**), agent-callable **whole-manuscript scientific readability reviewer and journal-style drafting toolchain** (`stylus` / `stylus-mcp`, with `asr` / `asr-mcp` kept as backward-compatible CLI aliases), built around a **Brain — Guardrail — Brush** architecture (**Pure Scientific Readability ONLY — zero color policing, zero anti-AI paranoia; Draft-First by default; `.asr-rules.yaml` and PhysAnchor strictly optional**):

1. **Upstream Agent (Brain)**: runs `detect-env`; on whole manuscripts executes **Phase 1 Macro Review** (`scan-paper` Layers A+B+C + multimodal visual/typesetting review via `render-pages` + Two-Phase confirmation or `auto` mode); then runs **Phase 2 Micro Prose** by stripping drafts into a lossless Paragraph Skeleton IR with transparent `[[...]]` term locks, selecting the best authentic journal voice under **Style-First Best-of-4 + Minimal-Span Surgical Repair**, verifying every claim is `ENTAILED` against the deterministic audit checklist, and closing the section/manuscript loop via `stylus check-build` → `stylus render-pages` ([`SKILL.md`](skills/academic-style-rewriter/SKILL.md)).
2. **Deterministic Guardrail Layer (`stylus` / `asr` CLI core + thin `stylus-mcp` / `asr-mcp` server, 11 tools)**:
   - **Auto-environment detection (`stylus detect-env`)**: detects `draft_only` (default), `physanchor_static`, or `physanchor_full`, auto-discovers optional `.asr-rules.yaml`, detects available PDF renderers (`pdftoppm` / `mutool` / `pypdfium2` / `fitz`), reports OS/architecture and hardware backend hint (Metal / CUDA / Vulkan / CPU), and probes local `llama-server`, Google Colab CLI, or hosted `hf_space`;
   - **Whole-Manuscript Multi-File Scanner (`stylus scan-paper`)**: recursively resolves `\input`/`\include` + custom preamble macros across main text and optional Supplemental Material (`--sm`) for **Layer A** (symbol first-use definitions, main-text acronym reset independent of Abstract, two-category vague AI metaphors vs unpackable coined compounds, optional `.asr-rules.yaml`), **Layer B** (section/`\letterhead` tree, buried main results, formalism walls, SM TOC bloat & reliance), and **Layer C** (figure captions, missing assets, subfigure `(a)` vs `a)` consistency, PDF readiness), exporting `paper_context.json` (`--export-context`);
   - **Cross-Platform PDF Page Renderer (`stylus render-pages`)**: renders compiled manuscript PDF pages to PNGs for multimodal layout, equation margin-overflow, table clipping, and figure legibility inspection (zero color policing);
   - **Two-Layer Readability Rules (`.asr-rules.yaml`)**: strictly universal scientific readability defaults out of the box, plus optional per-project/group rulebooks (see [`configs/rules/group_rules.example.yaml`](configs/rules/group_rules.example.yaml));
   - **Brace-balanced LaTeX/Markdown Masker** (`<DMATH_k>`, `<MATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`, `<COMMENT_k>`) shared identically between training preprocessing and inference (UTF-8 and LF/CRLF safe);
   - **Transparent Term Locking & Canonical Restoration (`[[...]]` / `[LOCKED_TERMS]`)**: marks exact proper nouns & critical physics qualifiers (e.g., `[[Lieb--Schultz--Mattis]]`, `[[linear system size]]`, `[[coherence]]`, `[[C1S2]]`), strips markers to plain English *before* the 12B Brush (zero OOD tokens, zero grammar damage), canonically restores exact spelling/hyphens post-generation (`canonical_restorations`), and hard-enforces presence via `MISSING_LOCKED_TERM` in `stylus audit`;
   - **Step-1 Skeleton Gate (`stylus check-skeleton`)**: blocks Original Draft → Skeleton drift (100% entity conservation, transparent `[[...]]` extraction, drift alerts, and input vague-phrase surfacing);
   - **Style-First Best-of-N (`N=4`) & Multi-Adapter Brush Sampling (`stylus draft`)**: defaults to `selection_mode="style_first"` with deterministic safe auto-repairs (`dmath_spacing`, `latex_quote_balance`, `eqref_parens`), anti-echo & pure style scoring (`style_penalty`, `adjacent_4gram_repeats`, `long_parenthetical_count`), deduplication, `best_style_index` vs `best_clean_index`, and explicit `repair_needed` tags for minimal-span surgical repair; supports Mixed-Adapter Best-of-N (`--mix prb_prx:2,prl:2` or `mix_styles`) and `llama-server` runtime additive multi-LoRA (`lora_adapters`) over local `llama-server`, Google Colab CLI (`stylus colab-serve`), OpenAI-compatible servers, or **Hugging Face Spaces ZeroGPU** (`--backend hf_space`);
   - **Context-Aware Cross-Step Audit (`stylus audit --context`)**: order-independent math/BibTeX/ref/label/macro/number conservation, **8 deterministic semantic drift alerts** (`NEGATION_SHIFT`, `QUANTIFIER_SHIFT`, `DROPPED_CONDITION`, `CERTAINTY_INFLATION`, `MISSING_TERMS` with `approved_rephrases` exemption, hard-failing `MISSING_LOCKED_TERM`, `SIGN_OR_BOUND_SHIFT`, `DEPRECATED_TERM_RETAINED`), advisory readability + `.asr-rules.yaml` lint, optional `physanchor lint`, and a structured sentence/bullet `claim_checklist`;
   - **Compile-Loop LaTeX Build & `.log` Regression Checker (`stylus check-build`)**: cross-platform deterministic TeX `.log` parser and optional local build runner (`--log-only` default or `--run-build` via `latexmk`/`pdflatex`/`xelatex`/`lualatex`) catching TeX errors, undefined references/citations, multiply-defined labels, overfull `\hbox` overflows (`>=5` pt default), and journal page limits (`--page-limit 4` for PRL), outputting `suggested_render_pages` for targeted `stylus render-pages` inspection.
3. **Local or Cloud Small Model (Brush — `Comet-12B`)**: 1 shared **`google/gemma-4-12B` Base** model + hot-swapped lightweight **Comet** (*COndensed Matter Exposition Transformer*) LoRA adapters (**`Comet-12B-PRL`** & **`Comet-12B-PRB`**, plus optional `--mix` or runtime additive `lora_adapters`) configured in [`configs/styles.yaml`](configs/styles.yaml).

> **Zero-Dependency Optional Extensions:** Neither `.asr-rules.yaml` nor `physanchor.toml` is required. When placed in a manuscript folder (or parent directory), Stylus discovers them automatically. Every `stylus` / `stylus-mcp` command below also works identically under the legacy `asr` / `asr-mcp` alias.

---

## Comet-12B Active Champion Release Models (*COndensed Matter Exposition Transformer*)

- **Base Model:** **`google/gemma-4-12B`** (**Base ONLY — NEVER `-it`!**), e.g., `Xylolabs/gemma-4-12B-GGUF` (Apache 2.0, ungated).
- **Comet-12B LoRA Adapters** (GGUF `f16`, 125 MB each for local `llama-server` & Colab CLI; PEFT safetensors tarballs for Hugging Face Spaces ZeroGPU; verified on unchanged 80-row held-out blind evals & 4 independent double-blind referees):

| Model Name | Style | `lora_id` | Local Path (`styles.yaml`) | Active Champion Filename | Size | Blind Eval Pass@1 | Blind Eval Pass@4 | Group Pass@1 | Double-Blind Referees (80-row) |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| **`Comet-12B-PRL`** | `prl` | `0` | `models/loras/asr-prl.gguf` | `asr-gemma4-12b-prl-dpo-v3_7-f16.gguf` *(promoted)* | 125 MB | **97.50%** *(cand 98.44%, 0.0% AI-ism)* | **100.0%** | **90.0%** *(curated 100%)* | **46–34 vs v3.6_iter** *(22–12 strong, **15–5 group**, 0 referee losses)* |
| **`Comet-12B-PRB`** | `prb_prx` | `1` | `models/loras/asr-prb_prx.gguf` | `asr-gemma4-12b-prb_prx-dpo-v3_6_2x-f16.gguf` *(retained)* | 125 MB | **98.75%** | **100.0%** | **40/40 (100%)** | **44–36 vs v3.7** *(and 50–30 vs v3.5; v3.7 & SVD archived without promotion)* |

---

## Installation

Works identically on **Windows, macOS, and Linux** (Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/)):

```bash
# Core deterministic CLI (`stylus` / `asr`)
uv sync

# With MCP stdio server (`stylus-mcp` / `asr-mcp`)
uv sync --extra mcp

# With dev/test dependencies
uv sync --dev
```

---

## Local Serving Quickstart (`llama-server` Multi-LoRA — Windows / macOS / Linux / CPU)

Ollama `>= 0.34.1` removed Modelfile `ADAPTER` support. Run **`llama-server` (`llama.cpp >= 1.1`)** to serve **1 shared Base GGUF + multiple hot-swapped LoRA adapters** with concurrent Best-of-N batching. *(No local GPU? Jump to [Cloud Option: Hugging Face Spaces (ZeroGPU)](#cloud-option-hugging-face-spaces-zerogpu).)*

### Critical `llama.cpp >= 1.1` Rules (Verified Live on `llama.cpp 1.1.1-dev`)

1. **Base checkpoint ONLY:** Always load `google/gemma-4-12B` Base GGUF — **never** `gemma-4-12B-it`.
2. **Comma-separated multi-LoRA:** Pass all adapters in a **single** `--lora` flag separated by commas:
   `--lora models/loras/asr-prl.gguf,models/loras/asr-prb_prx.gguf`
   *(Repeating `--lora` twice drops the first adapter! In Windows PowerShell, wrap the comma-separated list in double quotes `"..."` so `,` is not parsed as PowerShell's array operator.)*
3. **Context per slot:** `--ctx-size` is split across `--parallel` slots. Always keep `ctx_size / parallel >= 1024` (e.g., `--ctx-size 4096 --parallel 4` or `--ctx-size 2048 --parallel 2`) together with `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`.

### Hardware & Quantization Matrix

| Platform / Hardware Tier | Recommended Base Model (`google/gemma-4-12B`) | Preset / Backend | Key Flags | Memory & Verified Benchmark |
|---|---|---|---|---|
| **8 GB Discrete GPU** *(Windows/Linux: NVIDIA CUDA, AMD RDNA / Intel Vulkan)* | `gemma-4-12B-IQ4_XS.gguf` (6.18 GiB) | `--preset 8gb` | `--n-gpu-layers 99 --ctx-size 2048 --parallel 2` | Verified **7,308 MiB** VRAM, **64/64 (100.0%)** pass (`prose_penalty = 0.0`, zero drop vs bf16) |
| **8 GB Discrete GPU — Tight Desktop Fallback** *(if OS desktop uses >1 GB VRAM)* | `gemma-4-12B-Q3_K_M.gguf` (5.67 GiB) | `--preset 8gb` | `--n-gpu-layers 99 --ctx-size 2048 --parallel 2` | Verified **6,786 MiB** VRAM, **98.4%** cand pass / **100%** Pass@4 |
| **16 GB Apple Silicon Mac** *(M1/M2/M3/M4, Metal unified memory)* | `gemma-4-12B-IQ4_XS.gguf` (6.18 GiB) | `--preset apple-16gb` | `--n-gpu-layers 99 --ctx-size 2048 --parallel 2` | ~7.3 GB unified memory (comfortable headroom for macOS + editor) |
| **12–24 GB+ Discrete GPU** *(Windows/Linux: CUDA / Vulkan / ROCm)* **or 24 GB+ Apple Silicon Mac** *(Metal)* | `gemma-4-12B-Q4_K_M.gguf` (6.87 GiB) | `--preset 12gb` *(or `default`)* | `--n-gpu-layers 99 --ctx-size 4096 --parallel 4` | Verified **8,376 MiB** VRAM, **64/64 (100.0%)** pass, ~10–13 s per Best-of-4 |
| **CPU-Only Fallback** *(Windows / macOS / Linux, 16+ GB RAM)* | `gemma-4-12B-IQ4_XS.gguf` or `Q4_K_M.gguf` | `--preset cpu` | `--n-gpu-layers 0 --ctx-size 2048 --parallel 1` | Works without a GPU (slower; consider `--n 2` when drafting) |
| **Cloud — Hugging Face Spaces (ZeroGPU)** *(no local GPU required)* | `google/gemma-4-12B` Base (bf16 PEFT) | `--backend hf_space` ([`deploy/hf_space/`](deploy/hf_space/)) | Local masking before HTTP; optional `HF_TOKEN` | Uses your HF ZeroGPU quota; Space only sees `<MATH_k>` placeholders |
| **Cloud — On-Demand Google Colab** *(T4 16 GB / L4 24 GB)* | `gemma-4-12B-Q4_K_M.gguf` | [`colab_serve_llama.sh`](scripts/colab_serve_llama.sh) | `--n-gpu-layers 99 --ctx-size 4096 --parallel 4` | Remote GPU over local SSH tunnel (`PORT=18080` default) |

### Step 1: Install `llama-server` (`llama.cpp >= 1.1`)

- **macOS (Apple Silicon / Metal):** `brew install llama.cpp` *(Metal GPU acceleration is enabled automatically)*.
- **Windows (NVIDIA CUDA / AMD & Intel Vulkan / CPU):** Download the official prebuilt `llama.cpp` GitHub Release zip matching your GPU (`cuda` for NVIDIA, `vulkan` for AMD/Intel GPUs — no ROCm setup needed, or CPU) and add the extracted folder to `PATH`.
- **Linux (NVIDIA CUDA / AMD & Intel Vulkan / ROCm / CPU):** Download the official prebuilt `llama.cpp` GitHub Release (`cuda` or `vulkan` — no ROCm setup needed for AMD Vulkan), or build with CMake (`-DGGML_CUDA=ON`, `-DGGML_VULKAN=ON`, or `-DGGML_HIP=ON` for ROCm).

### Step 2: Place Models Locally

Download **`google/gemma-4-12B` (Base)** GGUF (e.g., `gemma-4-12B-IQ4_XS.gguf` or `gemma-4-12B-Q4_K_M.gguf` from `Xylolabs/gemma-4-12B-GGUF`) and the two Active Champion LoRA GGUFs from Google Drive `releases/`, then place them where [`configs/styles.yaml`](configs/styles.yaml) expects them *(or pass `--model <path>` to `asr serve-cmd`)*:

**macOS / Linux (Bash / Zsh):**
```bash
mkdir -p models/loras
ln -sf /path/to/gemma-4-12B-IQ4_XS.gguf models/base.gguf                                # or Q4_K_M for 12–24 GB+ / 24 GB+ Mac
ln -sf /path/to/asr-gemma4-12b-prl-dpo-v3_7-f16.gguf models/loras/asr-prl.gguf          # lora_id: 0
ln -sf /path/to/asr-gemma4-12b-prb_prx-dpo-v3_6_2x-f16.gguf models/loras/asr-prb_prx.gguf  # lora_id: 1
```

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force models\loras | Out-Null
Copy-Item C:\path\to\gemma-4-12B-IQ4_XS.gguf models\base.gguf                                # or Q4_K_M for 12+ GB VRAM
Copy-Item C:\path\to\asr-gemma4-12b-prl-dpo-v3_7-f16.gguf models\loras\asr-prl.gguf          # lora_id: 0
Copy-Item C:\path\to\asr-gemma4-12b-prb_prx-dpo-v3_6_2x-f16.gguf models\loras\asr-prb_prx.gguf  # lora_id: 1
```

### Step 3: Generate & Run the Exact Launch Command (`asr serve-cmd`)

`asr serve-cmd` emits the exact command for your hardware preset and shell (`--shell auto` automatically selects PowerShell on Windows and POSIX on macOS/Linux):

```bash
# Auto-detect shell and print launch command for your hardware tier:
uv run asr serve-cmd                    # default preset from styles.yaml (--n-gpu-layers 99, ctx=4096, parallel=4)
uv run asr serve-cmd --preset 8gb       # 8 GB discrete GPU (--n-gpu-layers 99, ctx=2048, parallel=2)
uv run asr serve-cmd --preset apple-16gb  # 16 GB Apple Silicon Mac (--n-gpu-layers 99, ctx=2048, parallel=2)
uv run asr serve-cmd --preset 12gb      # 12–24 GB+ GPU or 24 GB+ Mac (--n-gpu-layers 99, ctx=4096, parallel=4)
uv run asr serve-cmd --preset cpu       # CPU-only fallback (--n-gpu-layers 0, ctx=2048, parallel=1)

# Override shell formatting or base GGUF path explicitly:
uv run asr serve-cmd --preset 8gb --shell posix --model models/gemma-4-12B-IQ4_XS.gguf
uv run asr serve-cmd --preset 8gb --shell powershell --model models/gemma-4-12B-IQ4_XS.gguf
```

**Direct Copy-Paste Example — macOS (Metal) / Linux (CUDA or Vulkan), 8 GB GPU or 16 GB Mac:**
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
  --lora models/loras/asr-prl.gguf,models/loras/asr-prb_prx.gguf \
  --host 127.0.0.1 \
  --port 8080
```
*(For 12–24 GB+ GPUs or 24 GB+ Apple Silicon Macs with `Q4_K_M`, change to `--ctx-size 4096 --parallel 4`.)*

**Direct Copy-Paste Example — Windows PowerShell (NVIDIA CUDA / AMD or Intel Vulkan), 8 GB GPU:**
```powershell
llama-server `
  --model models/base.gguf `
  --n-gpu-layers 99 `
  --ctx-size 2048 `
  --parallel 2 `
  --flash-attn on `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --lora-init-without-apply `
  --lora "models/loras/asr-prl.gguf,models/loras/asr-prb_prx.gguf" `
  --host 127.0.0.1 `
  --port 8080
```
*(For 12+ GB VRAM with `Q4_K_M`, change to `--ctx-size 4096 --parallel 4`; for CPU-only fallback, use `--n-gpu-layers 0 --ctx-size 2048 --parallel 1`.)*

### Step 4: Verify OS, Server & Workspace Detection

```bash
uv run asr detect-env --no-json
```
Confirm detected platform/backend info (`platform_os`, `arch`, `serving_backend`, `hardware_backend_hint`) and `server: http://127.0.0.1:8080 (reachable, 2 LoRA(s))` for local `llama-server` *(or `server: https://<user>-<space>.hf.space (reachable, hf_space)` when configured with `serving.backend: hf_space`)* before drafting.

---

## Cloud Option: Hugging Face Spaces (ZeroGPU)

No local GPU (or want to share a hosted Brush with collaborators)? Deploy ASR's standalone Gradio 5 + ZeroGPU Space from [`deploy/hf_space/`](deploy/hf_space/) — runs **`google/gemma-4-12B` Base** natively in `bf16` on 48 GB+ ZeroGPU *(optional `ASR_LOAD_IN_4BIT=1` is for dedicated CUDA Spaces only)* with both hot-swapped Active Champion PEFT LoRAs (`prl` `v3_7` & `prb_prx` `v3_6_2x`) using your own Hugging Face ZeroGPU quota.

### Privacy-First Architecture

When called from your local machine via `asr draft --backend hf_space`, **local `asr` runs deterministic LaTeX masking (`mask_text`) BEFORE any HTTP request leaves your computer**:
- The cloud Space **ONLY receives opaque placeholders** (`<MATH_k>`, `<DMATH_k>`, `<CITE_k>`, `<REF_k>`, `<NUM_k>`) — never your raw unpublished equations, numerical results, or BibTeX keys.
- Hard-gate validation, lossless unmasking, and cross-step `asr audit` all stay **100% local**.
- Uses pure `httpx` (already a core dependency — zero `gradio_client` bloat) over Gradio 5's `/gradio_api/call/generate_candidates` SSE API.
- *(Do not paste confidential unmasked equations directly into a public Space Web UI tab; use local `asr draft --backend hf_space` or a Private Space.)*

### Quick Setup & Usage

1. **Deploy the Space:** Follow [`deploy/hf_space/README.md`](deploy/hf_space/README.md) to upload the two Active Champion PEFT adapter tarballs (`adapter_prl_dpo_v3_7` & `adapter_prb_prx_dpo_v3_6_2x`) to HF Hub, upload [`deploy/hf_space/`](deploy/hf_space/) (`app.py`, `requirements.txt`, `README.md`) to a ZeroGPU Space, and set `ASR_PRL_LORA` / `ASR_PRB_LORA`.
2. **Draft from your local CLI** *(accepts either `https://<user>-<space>.hf.space` or `https://huggingface.co/spaces/<user>/<space>`)*:

**macOS / Linux (Bash / Zsh):**
```bash
# Optional: set HF_TOKEN for Private Spaces or Hugging Face PRO 8x daily ZeroGPU quota
export HF_TOKEN="hf_..."

uv run asr draft --backend hf_space --base-url https://<user>-<space>.hf.space --style prl --n 4 --input skeleton.txt
```

**Windows (PowerShell):**
```powershell
# Optional: Private Spaces or Hugging Face PRO 8x daily ZeroGPU quota
$env:HF_TOKEN = "hf_..."

uv run asr draft --backend hf_space --base-url https://<user>-<space>.hf.space --style prl --n 4 --input skeleton.txt
```

3. **Use with `asr-mcp` & `asr detect-env` (zero local GPU agent workflow):** Set `serving.backend: hf_space` and `serving.base_url: "https://<user>-<space>.hf.space"` in a custom `styles.yaml` (passed via `asr-mcp --config` / `ASR_CONFIG`, and verifiable with `uv run asr detect-env --config <hf-styles.yaml> --no-json`, which prints `(reachable, hf_space)` without requiring `llama-server` on `PATH`).

---

## Cloud Option B: Google Colab CLI (`asr colab-serve` — Ideal for Gemini / Google AI Pro & Colab Subscribers)

Have a **Google AI Pro / Ultra (Gemini)** or **Google Colab** subscription and no local GPU (or on a thin laptop across **Windows, macOS, or Linux**)? Use `asr colab-serve` backed by [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) to launch `google/gemma-4-12B` Base + both Champion LoRAs on an on-demand Colab **T4 (~1.3 CU/hr)** or **L4 (~2.7 CU/hr)** GPU and bridge it privately to `http://127.0.0.1:8080`:

- **Fast ~7-second boot:** Downloads the official prebuilt `llama.cpp` Ubuntu CUDA binary and pulls `gemma-4-12B-Q4_K_M.gguf` directly on Colab's datacenter link (~12 s, zero home upload for the 6.9 GB base model!).
- **T4 vs L4 auto-tuning:** Automatically detects GPU SM compute capability (`--flash-attn auto` on T4 SM 7.5 to prevent slow non-MMA `q8_0` fallback; `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` on L4/A100/G4).
- **Zero `styles.yaml` edits:** Remote `llama-server` binds `127.0.0.1:18080` (avoiding Colab's port `8080` proxy) and tunnels locally to `http://127.0.0.1:8080` over OpenSSH `ProxyCommand` (`colab ssh --proxy-mode`) so `asr draft`, `asr detect-env`, and `asr-mcp` work seamlessly out of the box.

```bash
# 1. One-time install & sign-in with your Google / Gemini account
uv tool install --with keyrings.alt google-colab-cli
colab login   # or verify with `colab whoami`

# 2. Boot multi-LoRA llama-server on Colab T4 (~1.3 CU/hr) or L4 (~2.7 CU/hr)
#    Uploads local models/loras/*.gguf (or pass --prl-url / --prb-url for zero local model files)
uv run asr colab-serve start --gpu T4 --no-json
# (or faster L4: `uv run asr colab-serve start --gpu L4 --no-json`)

# 3. Open the private local SSH tunnel (in a second terminal; forwards Colab :18080 -> local :8080)
uv run asr colab-serve tunnel
# (Or print the cross-platform ssh command for PowerShell/POSIX: `uv run asr colab-serve cmd`)

# 4. Draft normally — zero config changes!
uv run asr detect-env --no-json
uv run asr draft --style prl --n 4 --input skeleton.txt

# 5. Check CU burn rate / health anytime, and STOP immediately when done (0.00 CU/hr!)
uv run asr colab-serve status --no-json
uv run asr colab-serve stop --no-json
```

*(Manual Colab VM script also available at [`scripts/colab_serve_llama.sh`](scripts/colab_serve_llama.sh).)*

---

## CLI Quick Reference

All CLI commands normalize UTF-8 and LF/CRLF line endings automatically across Windows, macOS, and Linux.

### Whole-Manuscript Macro Review (Phase 1 — Layers A + B + C)

```bash
# Scan entire multi-file manuscript (+ optional Supplemental Material & .asr-rules.yaml) and export paper_context.json
uv run asr scan-paper main.tex [--sm supplement.tex] [--rules .asr-rules.yaml] --export-context paper_context.json [--json | --no-json]

# Render compiled PDF pages to PNGs for multimodal layout, equation-overflow & figure legibility review (NO color policing)
uv run asr render-pages main.pdf --out ./_asr_pages [--pages 1-8] [--dpi 150] [--max-pages 20] [--json | --no-json]
```

> **Optional Group / Project Rulebook (`.asr-rules.yaml`):** Place `.asr-rules.yaml` in your manuscript directory (or a parent folder) to add optional group-specific conventions (`banned_phrases`, `preferred_terms`, `known_acronyms`, `known_symbols`, `allowed_compounds`, `notation_rules.uppercase_dimension_d`, `notation_rules.max_chained_equalities`). See [`configs/rules/group_rules.example.yaml`](configs/rules/group_rules.example.yaml) for a ready-to-copy template. Without `.asr-rules.yaml`, only universal scientific readability defaults apply.

### Micro Prose Workflow (Phase 2 — Draft-First, Style-First Best-of-4)

```bash
# 0. Auto-detect environment mode, .asr-rules.yaml, PDF renderer, OS/backend & server health
uv run asr detect-env [WORKSPACE] [--no-check-server] [--json | --no-json]

# Print cross-platform llama-server launch command
uv run asr serve-cmd [--preset default|8gb|12gb|apple-16gb|cpu] [--shell auto|posix|powershell] [--model PATH]

# List configured journal style profiles
uv run asr styles [--json]

# Deterministic LaTeX mask / lossless unmask (omit file or pass '-' for stdin)
uv run asr mask paragraph.tex
uv run asr mask paragraph.tex | uv run asr unmask

# 1. Step-1 Gate: verify Original Draft -> Skeleton IR entity conservation, [[...]] term locks, drift alerts & input vague phrases (exit 2 on fail)
uv run asr check-skeleton --original draft.tex --skeleton skeleton.txt [--context paper_context.json] [--rules .asr-rules.yaml] [--variant auto|physanchor_ir|plain_bullets]

# 2. Step-2 Brush: Style-First Best-of-N guarded drafting (alias: `asr rewrite`; exit 3 if 0 non-catastrophic candidates)
#    Supports inline `[[term]]` / `[LOCKED_TERMS]` in skeleton, `--locked-term`, `--selection-mode style_first|clean_first`,
#    and optional Mixed-Adapter Best-of-N (`--mix prb_prx:2,prl:2` or `mix_styles` / `lora_adapters` in configs/styles.yaml)
uv run asr draft --style prl --n 4 --input skeleton.txt [--seed 42] \
  [--selection-mode style_first|clean_first] [--mix prb_prx:2,prl:2] [--locked-term "TERM"] [--top-k K] \
  [--context paper_context.json] [--rules .asr-rules.yaml] [--backend llama_server|openai_compat|hf_space] [--base-url URL] [--json | --no-json]

# 3. Step-3 Cross-Step Audit: Original <-> Candidate conservation, 8 drift alerts (incl. hard-failing MISSING_LOCKED_TERM & approved_rephrases), readability lint, claim_checklist
# Simplest form (direct Original <-> Candidate without intermediate skeleton; add --no-json for compact terminal summary):
uv run asr audit --original draft.tex --candidate cand.tex --style prl [--context paper_context.json] [--no-json]

# Full form (with intermediate skeleton, locked terms, paper context, project rules, optional PhysAnchor, strict high-alert exit 2):
uv run asr audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --style prl [--locked-term "TERM"] [--context paper_context.json] [--rules .asr-rules.yaml] [--physanchor path/to/physanchor.toml] [--known-acronyms "MPS,DMRG"] [--strict-alerts] [--json | --no-json]

# Standalone masked hard-gate check (exit 2 on fail) & advisory universal readability + `.asr-rules.yaml` lint
uv run asr validate --source skeleton_masked.txt --candidate cand_masked.txt --style prl
uv run asr lint cand.tex [--masked] [--context paper_context.json] [--rules .asr-rules.yaml] [--known-acronyms "MPS,DMRG"]
```

### Compile-Loop Gate & Post-Section Refresh (`asr check-build`)

```bash
# Refresh paper_context.json after editing a section so symbol/acronym state stays synchronized across sections
uv run asr scan-paper main.tex [--sm supplement.tex] --export-context paper_context.json

# Fast `.log` regression check (`--log-only`, default) or full local compile (`--run-build`) with PRL 4-page limit check
uv run asr check-build main.tex [--log-only | --run-build] [--engine auto|latexmk|pdflatex|xelatex|lualatex] \
  [--overfull-pt 5.0] [--page-limit 4] [--timeout 120] [--json | --no-json]

# Feed non-empty `suggested_render_pages` directly into targeted visual verification:
uv run asr render-pages main.pdf --out ./_asr_pages --pages <suggested_render_pages>
```

### Optional PhysAnchor Integration (Zero Dependency Unless Present)

```bash
# Inspect ledger nodes
uv run asr from-physanchor path/to/physanchor.toml --list-nodes

# (When physanchor CLI is installed) Export dynamic grades + REFUTED status, then project Skeleton IR
physanchor frontier --manifest path/to/physanchor.toml --json > frontier.json
uv run asr from-physanchor path/to/physanchor.toml --eval-json frontier.json --nodes C-1,S-2 --role derivation

# Audit with optional closed-loop physanchor lint (gracefully skipped if physanchor CLI is absent)
uv run asr audit --original draft.tex --candidate cand.tex --skeleton skeleton.txt --physanchor path/to/physanchor.toml
```

### Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | Passed (`check-build` returns `0` on `ok` / `warnings`) |
| `1` | Unmask / input / config / server / PDF renderer error (or `check-build` failed / missing `.log` or TeX engine) |
| `2` | Hard gate failed (`check-skeleton`, `audit`, `validate`), invalid CLI range/spec, or high-severity alert with `audit --strict-alerts` |
| `3` | `draft` / `rewrite` produced 0 passing candidates |
| `4` | `from-physanchor` blocked a `REFUTED` PhysAnchor node (override only with `--allow-refuted`) |

### Corpus & Training Utilities

```bash
uv run asr harvest --recipe configs/corpus_recipe.yaml --work-dir .
uv run asr export-aiize data/human_masked.jsonl data/01_to_aiize
uv run asr gate-aiized data/02_aiized_raw/pairs.jsonl data/03_sft_ready
```

---

## MCP Server Setup (`asr-mcp`, 11 Tools)

ASR ships a thin, zero-duplicated-logic MCP stdio server (`asr-mcp`) compatible with both **`mcp 2.x` (`MCPServer`)** and **`mcp 1.x` (`FastMCP`)** across Windows, macOS, and Linux (passing strings directly with zero temp files).

```bash
uv sync --extra mcp
uv run asr-mcp [--config path/to/styles.yaml]   # or set ASR_CONFIG=/path/to/styles.yaml
```

Example MCP client configuration *(on Windows, use forward slashes like `C:/path/to/academic-style-rewriter` or escaped backslashes in JSON)*:

```json
{
  "mcpServers": {
    "academic-style-rewriter": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/academic-style-rewriter", "asr-mcp"]
    }
  }
}
```

### Registered MCP Tools (11)

| Tool | Signature | Purpose |
|---|---|---|
| `detect_environment` | `(workspace_dir=".", check_server=True)` | Detect workspace mode, `.asr-rules.yaml`, PDF renderer, OS/backend context & server health/LoRAs |
| `list_styles` | `()` | List configured journal styles (`prl`, `prb_prx`) and `lora_id` metadata |
| `scan_latex_paper` | `(main_tex, sm_tex=None, rules_path=None, export_context=None)` | Whole-manuscript multi-file Layer A+B+C diagnostic scan + `paper_context.json` export |
| `render_pdf_for_visual_review` | `(pdf_path, out_dir, pages=None, dpi=150, max_pages=20)` | Render compiled PDF pages to PNGs for multimodal layout, typesetting & figure readability inspection |
| `check_latex_build` | `(tex_path, run_build=False, engine="auto", overfull_threshold_pt=5.0, page_limit=None, timeout_seconds=120)` | Compile-loop & `.log` regression check (TeX errors, undefined refs/citations, overfull `\hbox`, page limits & `suggested_render_pages`) |
| `physanchor_to_skeleton` | `(toml_path, node_ids=None, role="derivation", transition="", include_closure=True, eval_json=None, allow_refuted=False)` | *(Optional)* Project a PhysAnchor subgraph into Paragraph Skeleton IR |
| `check_skeleton_draft` | `(original, skeleton, variant="auto", context_path=None, rules_path=None)` | Step-1 gate: verify Original → Skeleton entity conservation, transparent `[[...]]` locks, drift alerts & input vague phrases |
| `draft_latex_paragraph` | `(skeleton, style="prl", n=4, seed=42, context_path=None, rules_path=None, selection_mode="style_first", mix=None, locked_terms=None, top_k=None)` | Step-2 Brush: Extract `[[...]]` Locks → Mask → Single/Mixed Best-of-N → Safe Auto-Repair → Style-First Rank → Canonical Restoration & Unmask (+ optional `context_lint`) |
| `validate_latex_draft` | `(skeleton, candidate, style="prl")` | Single-pair deterministic hard-gate & epistemic warning check |
| `audit_latex_rewrite` | `(original, candidate, skeleton=None, style="prl", physanchor_toml=None, known_acronyms=None, context_path=None, rules_path=None, locked_terms=None)` | Step-3 cross-step audit: entity conservation, 8 drift alerts (incl. hard-failing `MISSING_LOCKED_TERM` & `approved_rephrases`), readability + rules lint, optional `physanchor lint`, `claim_checklist` |
| `mentor_lint_draft` | `(text, known_acronyms=None, context_path=None, rules_path=None)` | Standalone advisory universal readability & optional `.asr-rules.yaml` lint |

---

## Optional Cloud Sync Layout (`stylus/` / `academic-style-rewriter/`)

See [`configs/drive_manifest.example.json`](configs/drive_manifest.example.json) for a template layout (copy to `configs/drive_manifest.json`, which is gitignored):
- `code/` — repository snapshots, `styles.yaml`, `SKILL.md`
- `data/group_tex/{prl,prb_prx}/` — optional private local `.tex` manuscripts
- `data/01_to_aiize/` — masked paragraphs + skeleton extraction templates (kept private)
- `data/02_aiized_raw/` — externally extracted skeleton pairs returned for admission gating (kept private)
- `data/03_sft_ready/` — gated, paper-disjoint SFT JSONL splits (kept private)
- `runs/` — Colab LoRA/DPO training runs, logs, metrics, and blind evaluation reports
- `releases/` — final Active Champion GGUF LoRA adapters (`asr-gemma4-12b-prl-dpo-v3_7-f16.gguf`, `asr-gemma4-12b-prb_prx-dpo-v3_6_2x-f16.gguf`), checksums, CLI/MCP bundle, and `SKILL.md`
