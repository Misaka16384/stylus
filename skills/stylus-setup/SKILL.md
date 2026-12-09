---
name: stylus-setup
description: >-
  First-time onboarding and hardware triage for Stylus (v4.1.3): detect OS,
  GPU vendor/VRAM (NVIDIA CUDA, AMD/Intel Vulkan) or Apple Silicon RAM, llama-server,
  Colab CLI, and installed coding agents; clarify that Phase 1 whole-manuscript review
  needs zero GPU; and guide the user step-by-step to configure Local GPU/Mac, Google
  Colab, or Hugging Face ZeroGPU for Comet-3.7-L-12B and Comet-3.6-B-12B drafting.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus Setup (v4.1.3) — First-Time Onboarding & Hardware Triage

Guide a first-time Stylus user from zero to productive in under a minute. Always detect the local environment first, lead with zero-GPU immediate value, and recommend the single best compute path for their hardware without dumping every backend at once.

> [!IMPORTANT]
> **Phase 1 Needs ZERO GPU:** Whole-manuscript notation/definition/acronym/jargon scanning (`stylus scan-paper`), compiled PDF & figure legibility review (`stylus render-pages`), compile-loop `.log` regression checks (`stylus check-build`), and deterministic audit/lint work **immediately with zero GPU and zero model downloads**.
> **Phase 2 Requires Comet:** Paragraph-level *PRL* / *PRB* / *PRX* drafting (`stylus draft`) uses **`Comet-3.7-L-12B`** (`prl`, `lora_id: 0`) and **`Comet-3.6-B-12B`** (`prb_prx`, `lora_id: 1`) on **`google/gemma-4-12B` Base** (**never `-it`**). Never silently bypass Comet by writing raw journal prose yourself when the server is unreachable.

---

## Step 1 — Inspect Environment (`detect_environment` / `stylus detect-env`)

Run the environment probe immediately (prefer the MCP tool when `stylus-mcp` is connected):

- **MCP:** `detect_environment(workspace_dir=".", check_server=True)`
- **CLI:** `stylus detect-env --json` *(or `stylus detect-env --no-json` for a compact terminal summary; legacy alias `asr detect-env` works identically)*

Inspect and summarize the detected state in 3–5 concise bullets:
1. **Platform & Hardware:** `os_name`, `arch`, `gpu_name`, `gpu_vendor` (`nvidia` CUDA / `amd`·`intel` Vulkan / `apple` Metal), `gpu_vram_gb`, `system_ram_gb`.
2. **Local Runtime & Weights:** `llama_server_path` *(plus vendor-tailored `llama_install_hint` if missing)* and `local_models` (`base_gguf`, `prl_lora`, `prb_lora`).
3. **Phase-1 Readiness, Cloud CLI & Live Server:** `phase1_ready` *(always `true`)*, `colab_cli_path`, `server_reachable`, and `serving_backend`.
4. **Auto-Recommendation:** `recommended_backend` (`local_gpu_12gb`, `local_gpu_8gb`, `apple_silicon_24gb`, `apple_silicon_16gb`, `colab`, or `colab_or_hf_space`), `recommended_quant` (`Q4_K_M` or `IQ4_XS`), and `recommended_preset` (`12gb`, `8gb`, `default`, `apple-16gb`, or `cpu`).

If `server_reachable` is already `true` with both Comet LoRAs loaded, congratulate the user—Stylus is fully ready for both Phase 1 and Phase 2 via `/stylus` (`skills/stylus/SKILL.md`).

---

## Step 2 — Reassure Immediate Value (Zero GPU Required)

Before asking the user to install anything or download weights, state clearly:

- **Ready right now (0 GPU):** You can immediately run **Phase 1 whole-manuscript review** on any `.tex` project—`stylus scan-paper` (multi-file notation, symbol first-use, abstract/main-text acronym reset, vague-metaphor triage, narrative architecture, figure captions), `stylus render-pages` (PDF typesetting & figure legibility check), `stylus check-build` (LaTeX `.log` / compile-loop regression gate), and deterministic `stylus lint` / `stylus audit`.
- **Optional for Phase 2 (Comet-12B prose drafting):** Only needed when you want authentic *PRL* or *PRB/PRX* paragraph drafting via `stylus draft`.

Ask whether the user wants to **start Phase 1 review right away** or **set up Phase 2 Comet-12B drafting now**.

---

## Step 3 — Pick Phase-2 Compute Path (3-Way Triage)

Present the path matching **`recommended_backend` FIRST** as the default recommendation, while briefly mentioning the other two alternatives so the user can choose.

*(Users in a terminal can also run the guided interactive wizard `stylus setup` at any time to perform hardware check, agent install, and model download in one flow.)*

### Path A — Local GPU (`>= 8 GB` VRAM) or Apple Silicon (`>= 16 GB` Unified Memory)

Best when `gpu_vram_gb >= 8` (`gpu_vendor`: `nvidia` CUDA, or `amd` / `intel` Vulkan) or macOS `arm64` (`gpu_vendor: "apple"`) with `system_ram_gb >= 16`:

1. **Ensure `llama-server` (`llama.cpp >= 1.1`) is installed:**
   - If `llama_server_path` is `null`, share the vendor-tailored `llama_install_hint`:
     - **macOS (Apple Silicon / Metal):** `brew install llama.cpp`
     - **Windows:** `winget install ggml.llamacpp` *(or download the official `llama.cpp` CUDA release for NVIDIA or `win-vulkan-x64` Vulkan release for AMD/Intel GPUs and add it to `PATH`)*
     - **Linux:** Download the official prebuilt `llama.cpp` CUDA (NVIDIA) or Vulkan (AMD/Intel — no ROCm needed) release tarball (or build with CMake `-DGGML_CUDA=ON` / `-DGGML_VULKAN=ON`).
2. **Download & SHA-256-verify Comet LoRAs + Base Model:**
   ```bash
   stylus download-models --quant auto
   ```
   - Automatically selects `recommended_quant` (`IQ4_XS` for 8 GB GPU / 16 GB Apple Silicon, `Q4_K_M` for `>= 12 GB` GPU / `>= 24 GB` Mac), downloads & SHA-256-verifies **`Comet-3.7-L-12B`** (`models/loras/comet-3.7-L-12B-f16.gguf`) and **`Comet-3.6-B-12B`** (`models/loras/comet-3.6-B-12B-f16.gguf`) from GitHub Releases `v4.1.2`, and saves the matching **`google/gemma-4-12B` Base** GGUF directly to `models/base.gguf` (**CRITICAL: Base checkpoint ONLY — never `gemma-4-12B-it`!**).
3. **Print & Launch `llama-server`:**
   ```bash
   stylus serve-cmd --preset <recommended_preset>
   ```
   *(Valid presets: `8gb`, `apple-16gb`, `12gb`, `default`, `cpu`; pass `--shell powershell` on Windows if needed. Note: multi-LoRA MUST pass both adapters comma-separated in a single `--lora` flag.)*
4. **Verify Readiness:**
   Re-run `detect_environment` (`stylus detect-env --no-json`) and confirm `server_reachable: true` with 2 LoRAs loaded at `http://127.0.0.1:8080`.

### Path B — Zero Local GPU via Google Colab (`google-colab-cli`, Google AI Pro / Colab)

Best when the user has no qualifying local GPU and has a **Google AI Pro / Ultra (Gemini)** or **Google Colab** subscription (zero local model downloads):

1. **Install & Authenticate `google-colab-cli` (only if `colab_cli_path` is `null`):**
   ```bash
   uv tool install --with keyrings.alt google-colab-cli && colab login
   ```
2. **Boot Multi-LoRA Comet Server on Colab:**
   ```bash
   stylus colab-serve start --gpu T4 --no-json   # or --gpu L4
   ```
   - Automatically fetches **`Comet-3.7-L-12B`** & **`Comet-3.6-B-12B`** from GitHub Releases `v4.1.2` plus **`google/gemma-4-12B` Base** GGUF directly onto the Colab VM.
3. **Open Private Local Tunnel (second terminal):**
   ```bash
   stylus colab-serve tunnel
   ```
   - Forwards Colab `:18080` → `http://127.0.0.1:8080` with zero `styles.yaml` edits. Re-run `stylus detect-env --no-json` to verify `server_reachable: true`.
4. **ALWAYS Remind the User to Stop Billing When Done:**
   ```bash
   stylus colab-serve stop --no-json   # drops compute usage immediately to 0.00 CU/hr!
   ```

### Path C — Zero Local GPU via Hugging Face Spaces ZeroGPU — OR Phase 1 Only

1. **Free Hosted Hugging Face Spaces ZeroGPU:**
   - Follow `deploy/hf_space/README.md` to deploy or connect to a Stylus ZeroGPU Space (`google/gemma-4-12B` Base + Comet PEFT LoRAs).
   - Draft locally with:
     ```bash
     stylus draft --backend hf_space --base-url https://<user>-<space>.hf.space --style prl --n 4 --input skeleton.txt
     ```
   - **Privacy guarantee:** Local `stylus` deterministically masks all LaTeX equations, citations, references, and numbers to `<MATH_k>` / `<DMATH_k>` / `<CITE_k>` *before* sending any HTTP request, so your equations never leave your machine in plain text. *(Optional `HF_TOKEN` unlocks private Spaces or HF PRO quota.)*
2. **Phase 1 Only (Zero GPU):**
   - Skip Phase-2 server setup completely and switch straight to `/stylus` for whole-manuscript Layer A/B/C scanning, visual PDF/figure legibility review, and `stylus check-build` verification.

---

## Step 4 — Install Stylus in Additional Coding Agents (Optional)

If the user wants Stylus (both `/stylus` and `/stylus-setup` skills + the 11-tool `stylus-mcp` server) available across their other coding agents, share the native 1-command install for their tool:

- **Google Antigravity:**
  ```bash
  agy plugin install https://github.com/Misaka16384/stylus
  ```
- **Claude Code:**
  ```bash
  claude plugin marketplace add Misaka16384/stylus && claude plugin install stylus@stylus-plugins
  ```
- **OpenAI Codex:**
  ```bash
  codex plugin marketplace add Misaka16384/stylus
  ```
- **Gemini CLI:**
  ```bash
  gemini extensions install https://github.com/Misaka16384/stylus
  ```
- **Interactive Setup / Multi-Agent Installer (Cursor, GitHub Copilot, Windsurf, OpenCode, or all detected agents — zero Node.js):**
  ```bash
  stylus setup
  # Or non-interactive agent Skill + MCP installation:
  stylus install-agent --agent auto --with-mcp
  ```
  *(Without a local install yet, run either via `uvx --from "git+https://github.com/Misaka16384/stylus.git" stylus setup`. Agents already installed via a native plugin are auto-detected as `managed_by_native_plugin` and skipped to prevent duplicate skills/MCP entries unless `--force` is passed.)*

---

## Handoff to `/stylus`

Once the user chooses Phase 1 only or confirms `server_reachable: true` via `detect_environment`, proceed directly to **`/stylus`** (`skills/stylus/SKILL.md`) to review or draft their LaTeX manuscript.
