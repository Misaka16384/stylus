---
title: Stylus — Comet-12B ZeroGPU
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.1
app_file: app.py
suggested_hardware: zero-a10g
python_version: 3.11
pinned: false
license: apache-2.0
short_description: Stylus + Comet-12B (COndensed Matter Exposition Transformer) PRL & PRB LoRAs on ZeroGPU
---

# Stylus — Comet-12B on Hugging Face Spaces (ZeroGPU)

Run **Stylus**'s **Comet-12B** (*COndensed Matter Exposition Transformer*) Active Champion LoRAs (`google/gemma-4-12B` Base + hot-swapped **`Comet-12B-PRL` (`v3_7`)** and **`Comet-12B-PRB` (`v3_6_2x`)** PEFT adapters) on **Hugging Face Spaces ZeroGPU** — no local GPU required!

## Privacy-First Architecture

When called from your local machine via `asr draft --backend hf_space`, **local `asr` runs deterministic LaTeX masking (`mask_text`) BEFORE any HTTP request leaves your computer**:

1. **Local machine (`asr` CLI / MCP):** replaces every equation (`<MATH_k>`, `<DMATH_k>`), BibTeX citation (`<CITE_k>`), reference (`<REF_k>`), macro (`<MACRO_k>`), and numeric value (`<NUM_k>`) with opaque placeholders.
2. **Hugging Face ZeroGPU Space (`app.py`):** only receives the placeholder-masked skeleton prompt, switches the PEFT adapter (`prl` or `prb_prx`), and generates Best-of-N masked prose candidates in a single GPU batch.
3. **Local machine (`asr` CLI / MCP):** runs hard-gate validation, lossless unmasking, and cross-step drift audit (`asr audit`).

> **Important:** Never paste unpublished, confidential raw LaTeX equations directly into the public Web UI tab. Use the local `asr draft --backend hf_space` client (or deploy a **Private** Space with `HF_TOKEN`).

---

## Step-by-Step Deployment Guide

### Step 1: Upload the Two Active Champion PEFT Adapter Tarballs to Hugging Face Hub

Hugging Face Spaces runs PyTorch + `transformers` + `peft`, so upload the **PEFT safetensors adapters** (not the `.gguf` LoRAs used by local `llama-server`):

- **PRL Champion LoRA:** `adapter_prl_dpo_v3_7` (tarball from Google Drive `runs/gemma4_12b_v1/prl_dpo_v3_7/`)
- **PRB / PRX Champion LoRA:** `adapter_prb_prx_dpo_v3_6_2x` (tarball from Google Drive `runs/gemma4_12b_v1/prb_prx_dpo_v3_6_2x/`)

Extract each tarball locally (`--strip-components=1` strips the top-level `adapter/` folder inside ASR tarballs) and verify `adapter_config.json` + `adapter_model.safetensors` sit directly inside each directory:

```bash
# 1. Extract both Active Champion PEFT adapter tarballs
mkdir -p ./asr_adapters/prl ./asr_adapters/prb_prx
tar -xzf adapter_prl_dpo_v3_7.tar.gz -C ./asr_adapters/prl --strip-components=1
tar -xzf adapter_prb_prx_dpo_v3_6_2x.tar.gz -C ./asr_adapters/prb_prx --strip-components=1
ls ./asr_adapters/prl ./asr_adapters/prb_prx  # confirm adapter_config.json + adapter_model.safetensors

# 2. Authenticate with Hugging Face Hub
pip install -U huggingface_hub
huggingface-cli login
```

**Option A (Recommended — Single HF Model Repo with Subfolders):**

```bash
huggingface-cli repo create asr-gemma4-12b-champion-loras --type model
huggingface-cli upload <your-hf-user>/asr-gemma4-12b-champion-loras ./asr_adapters/prl prl
huggingface-cli upload <your-hf-user>/asr-gemma4-12b-champion-loras ./asr_adapters/prb_prx prb_prx
```

*(Make sure `adapter_config.json` sits directly inside `prl/` and `prb_prx/` in the repo, not nested one extra folder deep.)*

**Option B (Two Separate HF Model Repos):**

```bash
huggingface-cli repo create asr-gemma4-12b-prl-dpo-v3_7 --type model
huggingface-cli repo create asr-gemma4-12b-prb-prx-dpo-v3_6_2x --type model
huggingface-cli upload <your-hf-user>/asr-gemma4-12b-prl-dpo-v3_7 ./asr_adapters/prl .
huggingface-cli upload <your-hf-user>/asr-gemma4-12b-prb-prx-dpo-v3_6_2x ./asr_adapters/prb_prx .
```

### Step 2: Create the ZeroGPU Space & Upload `deploy/hf_space/`

1. On Hugging Face, click **New Space**:
   - **SDK:** `Gradio`
   - **Hardware:** **ZeroGPU** (`zero-a10g`, dynamic 48 GB+ Blackwell GPU allocation; free accounts can host up to 2 ZeroGPU Spaces)
   - **Visibility:** Public (share with labmates) or Private (requires passing `HF_TOKEN` from your local CLI)
2. Upload all 3 files from `deploy/hf_space/` to the Space repository root:
   - `app.py`
   - `requirements.txt`
   - `README.md`

```bash
huggingface-cli upload <your-hf-user>/<your-space> deploy/hf_space . --repo-type space
```

### Step 3: Set Space Variables (`Settings -> Variables and secrets`)

Configure the following Space **Variables** (or **Secrets** for `HF_TOKEN`):

| Variable | Required | Default | Example Value |
|---|---|---|---|
| `ASR_BASE_MODEL` | No | `google/gemma-4-12B` | `google/gemma-4-12B` *(Base ONLY — never `-it`!)* |
| `ASR_PRL_LORA` | **Yes** | *(empty)* | `<your-hf-user>/asr-gemma4-12b-champion-loras::prl` *(or separate repo ID)* |
| `ASR_PRB_LORA` | **Yes** | *(empty)* | `<your-hf-user>/asr-gemma4-12b-champion-loras::prb_prx` *(or separate repo ID)* |
| `ASR_LOAD_IN_4BIT` | No | `0` | Keep `0` on ZeroGPU (runs native `bf16` on 48 GB+ Blackwell GPUs). `1` (4-bit NF4 + uncomment `bitsandbytes` in `requirements.txt`) is **only for dedicated CUDA Spaces** (e.g., 24 GB L4/A10G), not ZeroGPU |
| `ASR_GPU_DURATION` | No | `60` | Per-call `@spaces.GPU` duration limit in seconds (`15`–`300`) |
| `ASR_SEQUENTIAL_SEED` | No | `0` | `0` for fast batched Best-of-N; `1` for strict per-candidate sequential seeding |
| `HF_TOKEN` *(Secret)* | Only if private | *(empty)* | Read token if your adapter repos are private or base model is gated |

*(You may also pass `ASR_PRL_LORA_SUBFOLDER` / `ASR_PRB_LORA_SUBFOLDER` instead of the `repo_id::subfolder` shorthand.)*

Wait for the Space to finish building (`Running on ZeroGPU`).

### Step 4: Connect Local `asr` CLI & MCP Server

Your Space's direct API base URL is `https://<user>-<space>.hf.space` (lowercase, underscores/dots replaced by hyphens).

**macOS / Linux (Bash / Zsh):**

```bash
# Optional: pass your own HF token for private Spaces or HF PRO 8x ZeroGPU quota
export HF_TOKEN="hf_..."

# Draft with local masking + remote ZeroGPU + local hard-gate & unmasking
uv run asr draft \
  --backend hf_space \
  --base-url https://<user>-<space>.hf.space \
  --style prl \
  --n 4 \
  --input skeleton.txt

# Switch to PRB / PRX Long Paper adapter on the same Space
uv run asr draft \
  --backend hf_space \
  --base-url https://<user>-<space>.hf.space \
  --style prb_prx \
  --n 4 \
  --input skeleton.txt
```

**Windows (PowerShell):**

```powershell
# Optional: private Spaces or HF PRO 8x ZeroGPU quota
$env:HF_TOKEN = "hf_..."

uv run asr draft `
  --backend hf_space `
  --base-url https://<user>-<space>.hf.space `
  --style prl `
  --n 4 `
  --input skeleton.txt
```

**Using with `asr-mcp` (Zero Local GPU Agent Setup):**

Set `serving.backend` and `serving.base_url` in a custom `styles.yaml` (passed via `ASR_CONFIG` or `asr-mcp --config`):

```yaml
serving:
  backend: hf_space
  base_url: "https://<user>-<space>.hf.space"
  timeout_seconds: 180.0
```

Then `draft_latex_paragraph` automatically routes through your ZeroGPU Space while keeping all masking, validation, unmasking, and `audit_latex_rewrite` checks local!

---

## Programmatic HTTP API Reference (Gradio 5)

ASR's `HfSpaceBackend` talks to this Space using pure `httpx` (no `gradio_client` required):

1. **Submit job:** `POST /gradio_api/call/generate_candidates`
   ```json
   {
     "data": [
       "<|style:prl|>\n### SKELETON\n...\n### PARAGRAPH\n",
       "prl",
       4,
       42,
       0.45,
       0.88,
       640
     ]
   }
   ```
   Returns `{"event_id": "<id>"}`.

2. **Stream result:** `GET /gradio_api/call/generate_candidates/<event_id>` (Server-Sent Events)
   Emits `event: complete` whose `data` array contains a JSON string:
   ```json
   {
     "style": "prl",
     "model": "google/gemma-4-12B",
     "adapter": "prl",
     "candidates": [
       {"index": 0, "seed": 42, "raw_text": "...<|end_paragraph|>"},
       {"index": 1, "seed": 43, "raw_text": "...<|end_paragraph|>"}
     ]
   }
   ```

---

## Troubleshooting

- **ZeroGPU Quota Exceeded:** Free Hugging Face accounts have a shared daily ZeroGPU allowance. Set `HF_TOKEN` with a Hugging Face PRO account for **8× daily quota & priority queue**, or pass `--n 2` to use half the GPU time per paragraph.
- **HTTP 401 / 403:** Set `HF_TOKEN` (`export HF_TOKEN=hf_...`) with read access to the Space (required for Private Spaces).
- **HTTP 503 / Cold Start Timeout:** Spaces sleep after inactivity. Open `https://<user>-<space>.hf.space` in a browser to wake it, or wait ~30–60 seconds and retry.
