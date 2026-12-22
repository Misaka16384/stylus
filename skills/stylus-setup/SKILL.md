---
name: stylus-setup
description: >-
  First-time onboarding and hardware triage for Stylus (v5.6.0): detect OS,
  GPU vendor/VRAM (NVIDIA CUDA, AMD/Intel Vulkan) or Apple Silicon RAM, llama-server
  devices & persistent calibrated config, Colab CLI, and installed coding agents; clarify
  that Phase 1 whole-manuscript review needs zero GPU; and guide the user step-by-step to
  configure Local GPU/Mac (`stylus serve`), Google Colab (`exec_bridge`/SSH), or Hugging Face
  ZeroGPU for Comet-4.1-Prelude and Comet-4.1-Fugue drafting.
license: Apache-2.0
compatibility: Requires Python >=3.11 and uv (or pip) for stylus CLI / stylus-mcp.
---
# Stylus Setup (v5.6.0) — First-Time Onboarding & Hardware Triage

Guide a first-time Stylus user from zero to productive in under a minute. Always detect the local environment first, lead with zero-GPU immediate value, and recommend the single best compute path for their hardware without dumping every backend at once.

> [!IMPORTANT]
> **Phase 1 Needs ZERO GPU:** Whole-manuscript notation/definition/acronym/jargon scanning (`stylus scan-paper`), compiled PDF & figure legibility review (`stylus render-pages`), compile-loop `.log` regression checks (`stylus check-build`), and deterministic audit/lint work **immediately with zero GPU and zero model downloads**.
> **Phase 2 Requires Comet:** Paragraph-level *PRL* / *PRB* / *PRX* drafting (`stylus draft`) uses **`Comet-4.1-Prelude`** (`prl`, `lora_id: 0`) and **`Comet-4.1-Fugue`** (`prb_prx`, `lora_id: 1`) on **`google/gemma-4-12B` Base** (**never `-it`**). Never silently bypass Comet by writing raw journal prose yourself when the server is unreachable.

---

## Step 1 — Inspect Environment (`detect_environment` / `stylus detect-env`)

Run the environment probe immediately (prefer the MCP tool when `stylus-mcp` is connected):

- **MCP:** `detect_environment(workspace_dir=".", check_server=True)`
- **CLI:** `stylus detect-env --json` *(or `stylus detect-env --no-json` for a compact terminal summary; legacy alias `asr detect-env` works identically)*

Inspect and summarize the detected state in 3–5 concise bullets:
1. **Platform & Hardware:** `os_name`, `arch`, `gpu_name`, `gpu_vendor` (`nvidia` CUDA / `amd`·`intel` Vulkan / `apple` Metal), `gpu_vram_gb`, `system_ram_gb`, `llama_devices` (from `llama-server --list-devices`).
2. **Local Runtime, Persistent Config & Weights:** `llama_server_path` *(plus vendor-tailored `llama_install_hint` if missing)*, `user_config_path`, `calibrated_device`, `calibrated_ngl`, and `local_models` (`base_gguf`, `prl_lora`, `prb_lora` — auto-resolved across workspaces from persistent config).
3. **Phase-1 Readiness, Cloud CLI & Live Server:** `phase1_ready` *(always `true`)*, `colab_cli_path`, `server_reachable`, and `serving_backend`.
4. **Auto-Recommendation & Updates:** `recommended_backend` (`local_gpu_12gb`, `local_gpu_8gb`, `apple_silicon_24gb`, `apple_silicon_16gb`, `colab`, or `colab_or_hf_space`), `recommended_quant` (`Q4_K_M` or `IQ4_XS`), `recommended_preset` (`12gb`, `8gb`, `default`, `apple-16gb`, `cpu`), and 24h-cached release check (`stylus_version`, `latest_version`, `update_available`, `upgrade_command`). If `update_available: true`, offer `stylus upgrade` (preserves Comet weights & GPU calibration).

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

*(Users in a terminal can run the guided interactive wizard `stylus setup` at any time to perform hardware check, active GPU calibration, persistent config save, agent install, and model download in one flow.)*

### Path A — Local GPU (`>= 8 GB` VRAM) or Apple Silicon (`>= 16 GB` Unified Memory)

Best when `gpu_vram_gb >= 8` (`gpu_vendor`: `nvidia` CUDA, or `amd` / `intel` Vulkan) or macOS `arm64` (`gpu_vendor: "apple"`) with `system_ram_gb >= 16`:

1. **Ensure `llama-server` (`llama.cpp >= 1.1`) is installed:**
   - If `llama_server_path` is `null`, share the vendor-tailored `llama_install_hint`:
     - **macOS (Apple Silicon / Metal):** `brew install llama.cpp`
     - **Windows:** `winget install ggml.llamacpp` *(or download the official rolling `bXXXX` `llama.cpp` CUDA release for NVIDIA or `win-vulkan-x64.zip` Vulkan release for AMD/Intel GPUs and add it to `PATH`)*
     - **Linux:** Download the official prebuilt `llama.cpp` CUDA (NVIDIA) or Vulkan (AMD/Intel — no ROCm needed) release tarball (or build with CMake `-DGGML_CUDA=ON` / `-DGGML_VULKAN=ON`).
2. **Download, SHA-256-Verify & Auto-Calibrate (`stylus setup` or `stylus download-models`):**
   ```bash
   stylus setup   # recommended: downloads weights, probes --list-devices + runs 10–15s llama-bench calibration, and saves persistent config
   # Or download weights standalone:
   stylus download-models --quant auto
   ```
   - Automatically selects `recommended_quant` (`IQ4_XS` for 8 GB GPU / 16 GB Apple Silicon, `Q4_K_M` for `>= 12 GB` GPU / `>= 24 GB` Mac), downloads & SHA-256-verifies **`Comet-4.1-Prelude`** & **`Comet-4.1-Fugue`** from the `v5.5.0` weights archive + **`google/gemma-4-12B` Base** GGUF (**CRITICAL: Base ONLY — never `gemma-4-12B-it`!**).
   - **Dual-GPU & 8 GB WDDM Safety:** Active calibration pins discrete `--device Vulkan0`/`CUDA0` on dual-GPU laptops and picks a safe `--n-gpu-layers` (default `36` on 8 GB Windows GPUs with 2 × 125 MiB LoRAs + 2-slot `q8_0` KV to avoid the 7.6× WDDM shared-memory swap cliff), saving absolute paths & profile to persistent config (`$STYLUS_CONFIG_DIR/config.json`, Antigravity `PLUGIN_DATA`, `%APPDATA%\stylus\config.json`, or `~/.config/stylus/config.json`).
3. **Launch `llama-server` in 1 Command From Any Workspace:**
   ```bash
   stylus serve
   # Or inspect / override command explicitly:
   stylus serve-cmd --preset <recommended_preset> [--device Vulkan0] [--n-gpu-layers 36]
   ```
   *(Valid presets: `8gb`, `apple-16gb`, `12gb`, `default`, `cpu`; pass `--shell powershell` on Windows if printing manually. Multi-LoRA MUST pass both adapters comma-separated in a single `--lora` flag.)*
4. **Verify Readiness:**
   Re-run `detect_environment` (`stylus detect-env --no-json`) and confirm `server_reachable: true` with 2 LoRAs loaded at `http://127.0.0.1:8080`.

### Path B — Zero Local GPU via Google Colab (`google-colab-cli`, Google AI Pro / Colab)

Best when the user has no qualifying local GPU and has a **Google AI Pro / Ultra (Gemini)** or **Google Colab** subscription (zero local model downloads; works on **`google-colab-cli` `0.7.5` and `0.8.1+`** via `colab new` + `colab exec`):

1. **Install & Authenticate `google-colab-cli` (only if `colab_cli_path` is `null`):**
   ```bash
   uv tool install --with keyrings.alt google-colab-cli && colab login
   ```
2. **Boot Multi-LoRA Comet Server on Colab:**
   ```bash
   stylus colab-serve start --gpu T4 --no-json   # or --gpu L4
   ```
   - Defaults to fast datacenter download of SHA-256-verified **`Comet-4.1-Prelude`** & **`Comet-4.1-Fugue`** from the `v5.5.0` weights archive + **`google/gemma-4-12B` Base** GGUF directly onto Colab (no slow local upload unless `--prl-lora`/`--prb-lora` explicitly passed).
3. **Open Private Loopback Tunnel (second terminal):**
   ```bash
   stylus colab-serve tunnel [--transport auto|ssh|exec_bridge]
   ```
   - Forwards Colab `:18080` → `http://127.0.0.1:8080` with zero `styles.yaml` edits; automatically falls back to a private loopback **`exec_bridge`** HTTP forwarder if `colab ssh --proxy-mode` returns HTTP 403! Re-run `stylus detect-env --no-json` to verify `server_reachable: true`.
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

## Step 4 — Install or Upgrade Stylus in Coding Agents (Optional)

- **1-Command Cross-Platform & Multi-Agent Upgrade:** Run `stylus upgrade` (or `uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus upgrade`; add `--check` or `--dry-run` to preview). Automatically updates `uv tool` CLI, refreshes `uvx` cache, upgrades detected native plugins (Antigravity in-place `git pull` or safe `disable -> uninstall -> install`, Claude Code, Gemini CLI, Codex), and refreshes loose skills (`Cursor`/`Copilot`/`Windsurf`/`OpenCode`) while preserving local Comet weights & `config.json`.
- **Google Antigravity:** `agy plugin install https://github.com/Misaka16384/stylus` *(reload or restart the Antigravity App once for Stylus to appear in Customizations -> Installed; skills & MCP tools work immediately in new turns. On Windows upgrades, prefer `stylus upgrade` or run `agy plugin disable stylus`, wait ~2s for `stylus-mcp.exe` to exit, then `agy plugin uninstall stylus` and `agy plugin install ...`.)*
- **Claude Code:** `claude plugin marketplace add Misaka16384/stylus && claude plugin install stylus@stylus-plugins`
- **OpenAI Codex:** `codex plugin marketplace add Misaka16384/stylus`
- **Gemini CLI:** `gemini extensions install https://github.com/Misaka16384/stylus`
- **Cursor, GitHub Copilot, Windsurf, OpenCode or All Detected Agents (zero Node.js):** `stylus setup` or `stylus install-agent --agent auto --with-mcp` *(or via `uvx --refresh --from "git+https://github.com/Misaka16384/stylus.git" stylus setup`; pass `--native-plugin` to invoke `agy`/`claude`/`codex` directly when present, and existing native plugins report `managed_by_native_plugin` to avoid duplicate loose files)*.

---

## Handoff to `/stylus`

Once the user chooses Phase 1 only or confirms `server_reachable: true` via `detect_environment`, proceed directly to **`/stylus`** (`skills/stylus/SKILL.md`) to review or draft their LaTeX manuscript.
