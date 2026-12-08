"""Google Colab CLI (`google-colab-cli`) on-demand remote GPU serving adapter for Stylus.

Allows users with a Google AI Pro / Ultra (Gemini) or Colab subscription to run
Stylus's `google/gemma-4-12B` Base + hot-swapped Comet multi-LoRA `llama-server`
(`Comet-3.7-L-12B` for PRL and `Comet-3.6-B-12B` for PRB/PRX) on an on-demand
Colab T4 (~1.3 CU/hr) or L4 (~2.7 CU/hr) GPU with ZERO local GPU or local weights
required, bridged privately to `http://127.0.0.1:8080` via OpenSSH `ProxyCommand`
(`colab ssh --proxy-mode`).

Key live-verified Colab engineering guarantees baked in:
- Downloads official prebuilt `llama.cpp` Ubuntu CUDA binaries (~7s boot vs ~8 min CMake compile)
  with `/usr/lib64-nvidia` on `LD_LIBRARY_PATH` (falls back to CMake only if release fetch fails).
- Automatically falls back to the Stylus v4.1.2 GitHub Release GGUF URLs for `Comet-3.7-L-12B`
  and `Comet-3.6-B-12B` whenever local LoRA files are not present on disk.
- Auto-detects GPU compute capability: uses `--flash-attn off` (with fp16 KV cache) on SM < 8
  GPUs such as Turing T4 (SM 7.5) to avoid slow non-MMA Flash-Attention fallback on Gemma 4,
  and `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` on Ada/Ampere L4/A100/G4 (SM >= 8.0).
- Runs remote `llama-server` on port `18080` (Colab's own proxy occupies `8080`) and forwards
  locally to `127.0.0.1:8080` so `stylus draft`, `stylus detect-env`, and `stylus-mcp`
  (and legacy `asr` / `asr-mcp` aliases) work out of the box with zero `styles.yaml` edits.
- Uses comma-separated `--lora a,b` (`llama.cpp >= 1.1`) and keeps `ctx_size / parallel >= 1024`.
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr.config import AppConfig

DEFAULT_COLAB_SESSION = "asr-serve"
DEFAULT_COLAB_GPU = "T4"
VALID_COLAB_GPUS = ("T4", "L4", "G4", "A100", "H100")
DEFAULT_REMOTE_PORT = 18080
DEFAULT_LOCAL_PORT = 8080
DEFAULT_BASE_GGUF_REPO = "Xylolabs/gemma-4-12B-GGUF"
DEFAULT_PRL_LORA_URL = (
    "https://github.com/Misaka16384/stylus/releases/download/v4.1.2/comet-3.7-L-12B-f16.gguf"
)
DEFAULT_PRB_LORA_URL = (
    "https://github.com/Misaka16384/stylus/releases/download/v4.1.2/comet-3.6-B-12B-f16.gguf"
)
QUANT_GGUF_FILES: dict[str, str] = {
    "Q4_K_M": "gemma-4-12B-Q4_K_M.gguf",
    "IQ4_XS": "gemma-4-12B-IQ4_XS.gguf",
    "Q3_K_M": "gemma-4-12B-Q3_K_M.gguf",
}
COLAB_INSTALL_HINT = (
    "Install google-colab-cli (`uv tool install --with keyrings.alt google-colab-cli`) "
    "and authenticate once with your Google / Gemini account (`colab login` or `colab whoami`)."
)


@dataclass
class ColabServeStatus:
    session: str
    colab_cli_path: str | None
    session_active: bool
    remote_port: int
    local_port: int
    remote_healthy: bool
    remote_lora_adapters: list[dict[str, Any]] = field(default_factory=list)
    local_tunnel_reachable: bool = False
    usage_summary: str = ""
    tunnel_command: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_colab_cli() -> str | None:
    """Locate `colab` CLI binary on PATH or standard user-local install locations."""
    found = shutil.which("colab")
    if found:
        return found
    home = Path.home()
    candidates = (
        [home / ".local" / "bin" / "colab.exe", home / ".local" / "bin" / "colab"]
        if platform.system().lower() == "windows"
        else [home / ".local" / "bin" / "colab"]
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _resolve_shell(shell: str) -> str:
    if shell == "auto":
        return "powershell" if platform.system().lower() == "windows" else "posix"
    if shell not in ("posix", "powershell"):
        raise ValueError(f"Invalid shell '{shell}'. Expected 'auto', 'posix', or 'powershell'.")
    return shell


def _ps_quote(arg: str) -> str:
    if arg and all(c.isalnum() or c in "._-/:\\=,@" for c in arg):
        return arg
    return '"' + arg.replace('"', '`"') + '"'


def build_colab_tunnel_command(
    session: str = DEFAULT_COLAB_SESSION,
    *,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    colab_bin: str = "colab",
    identity: str | None = None,
    shell: str = "auto",
) -> list[str]:
    """Build cross-platform OpenSSH port-forward command via `colab ssh --proxy-mode`."""
    resolved_shell = _resolve_shell(shell)
    null_hosts = "NUL" if resolved_shell == "powershell" else "/dev/null"
    proxy_parts = [colab_bin, "ssh", "--proxy-mode", "-s", session]
    if identity:
        proxy_parts.extend(["-i", identity])
    proxy_cmd = " ".join(
        _ps_quote(p) if resolved_shell == "powershell" else shlex.quote(p) for p in proxy_parts
    )
    cmd = [
        "ssh",
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_hosts}",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
    ]
    if identity:
        cmd.extend(["-i", identity])
    cmd.append("root@colab")
    return cmd


def format_colab_tunnel_shell(
    session: str = DEFAULT_COLAB_SESSION,
    *,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    colab_bin: str = "colab",
    identity: str | None = None,
    shell: str = "auto",
) -> str:
    """Format a copy-pasteable single-line SSH tunnel command for POSIX or PowerShell."""
    resolved_shell = _resolve_shell(shell)
    args = build_colab_tunnel_command(
        session=session,
        local_port=local_port,
        remote_port=remote_port,
        colab_bin=colab_bin,
        identity=identity,
        shell=resolved_shell,
    )
    if resolved_shell == "powershell":
        return " ".join(_ps_quote(a) for a in args)
    return " ".join(shlex.quote(a) for a in args)


def build_remote_bootstrap_script(
    *,
    base_repo: str = DEFAULT_BASE_GGUF_REPO,
    quant: str = "Q4_K_M",
    remote_port: int = DEFAULT_REMOTE_PORT,
    ctx_size: int = 4096,
    parallel: int = 4,
    prl_url: str | None = None,
    prb_url: str | None = None,
) -> str:
    """Generate the self-contained Colab GPU bootstrap script for multi-LoRA `llama-server`."""
    if quant not in QUANT_GGUF_FILES:
        valid = ", ".join(QUANT_GGUF_FILES.keys())
        raise ValueError(f"Invalid quant '{quant}'. Expected one of: {valid}.")
    if ctx_size // max(parallel, 1) < 1024:
        raise ValueError(
            f"ctx_size ({ctx_size}) / parallel ({parallel}) must be >= 1024 to prevent truncation."
        )

    base_file = QUANT_GGUF_FILES[quant]
    base_url = f"https://huggingface.co/{base_repo}/resolve/main/{base_file}"
    prl_dl = (
        f'if [[ ! -f /content/models/asr-prl.gguf ]]; then\n'
        f'  echo "[asr-colab] Downloading PRL LoRA GGUF..."\n'
        f'  curl -fL --retry 3 -o /content/models/asr-prl.gguf {shlex.quote(prl_url)}\n'
        f'fi\n'
        if prl_url
        else ""
    )
    prb_dl = (
        f'if [[ ! -f /content/models/asr-prb_prx.gguf ]]; then\n'
        f'  echo "[asr-colab] Downloading PRB/PRX LoRA GGUF..."\n'
        f'  curl -fL --retry 3 -o /content/models/asr-prb_prx.gguf {shlex.quote(prb_url)}\n'
        f'fi\n'
        if prb_url
        else ""
    )

    return f"""#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="/content/models"
BIN_DIR="/content/llama_bin"
BASE_GGUF="${{MODEL_DIR}}/{base_file}"
PRL_LORA="${{MODEL_DIR}}/asr-prl.gguf"
PRB_LORA="${{MODEL_DIR}}/asr-prb_prx.gguf"
PORT="{remote_port}"
CTX_SIZE="{ctx_size}"
PARALLEL="{parallel}"
LOG_FILE="/content/asr_llama_server.log"
PID_FILE="/content/asr_llama_server.pid"

mkdir -p "${{MODEL_DIR}}" "${{BIN_DIR}}"

# 1. Obtain llama-server (fast prebuilt Ubuntu CUDA release; CMake fallback)
find_llama_bin() {{
  find "${{BIN_DIR}}" -maxdepth 3 -type f -name llama-server -perm -u+x 2>/dev/null | head -n 1 || true
}}
LLAMA_BIN="$(find_llama_bin)"
if [[ -z "${{LLAMA_BIN}}" ]] && command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server)"
fi

if [[ -z "${{LLAMA_BIN}}" ]]; then
  echo "[asr-colab] Fetching prebuilt llama.cpp Ubuntu CUDA binary..."
  python3 - <<'PY' || true
import json, urllib.request, tarfile, io
from pathlib import Path

bin_dir = Path("/content/llama_bin")
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    headers={{"User-Agent": "asr-colab-serve"}},
)
with urllib.request.urlopen(req, timeout=25) as r:
    rels = json.loads(r.read().decode("utf-8"))
cuda_tar = None
cudart_tar = None
for rel in rels:
    assets = rel.get("assets", [])
    cand = next(
        (a for a in assets if a["name"].startswith("llama-") and "ubuntu" in a["name"] and "cuda-12" in a["name"] and "x64" in a["name"] and a["name"].endswith(".tar.gz")),
        None,
    ) or next(
        (a for a in assets if a["name"].startswith("llama-") and "ubuntu" in a["name"] and "cuda" in a["name"] and "x64" in a["name"] and a["name"].endswith(".tar.gz")),
        None,
    )
    if cand is not None:
        cuda_tar = cand
        ver_tag = "cuda-12" if "cuda-12" in cand["name"] else "cuda"
        cudart_tar = next(
            (a for a in assets if a["name"].startswith("cudart-llama-") and "ubuntu" in a["name"] and ver_tag in a["name"] and "x64" in a["name"] and a["name"].endswith(".tar.gz")),
            None,
        )
        break
for asset in (cuda_tar, cudart_tar):
    if asset is None:
        continue
    print(f"[asr-colab] Downloading {{asset['name']}}...")
    with urllib.request.urlopen(asset["browser_download_url"], timeout=120) as resp:
        data = resp.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(bin_dir)
PY
  LLAMA_BIN="$(find_llama_bin)"
fi

if [[ -z "${{LLAMA_BIN}}" ]]; then
  echo "[asr-colab] Prebuilt download unavailable; building llama-server with CUDA..."
  if [[ ! -d /content/llama.cpp ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
  fi
  cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
  cmake --build /content/llama.cpp/build --target llama-server -j "$(nproc)"
  LLAMA_BIN="/content/llama.cpp/build/bin/llama-server"
fi

# Copy extracted cudart .so files next to llama-server so rpath=$ORIGIN resolves libggml-cuda.so cleanly
LLAMA_DIR="$(dirname "${{LLAMA_BIN}}")"
find "${{BIN_DIR}}" -type f -name "*.so*" -exec cp -n {{}} "${{LLAMA_DIR}}/" \\; 2>/dev/null || true

# Collect all extracted library dirs + /usr/lib64-nvidia + /usr/local/cuda/lib64 so CUDA resolves cleanly
LIB_DIRS="/usr/lib64-nvidia:/usr/local/cuda/lib64:${{LLAMA_DIR}}"
while IFS= read -r d; do
  LIB_DIRS="${{LIB_DIRS}}:${{d}}"
done < <(find "${{BIN_DIR}}" -maxdepth 3 -type d 2>/dev/null)
export LD_LIBRARY_PATH="${{LIB_DIRS}}:${{LD_LIBRARY_PATH:-}}"

# 2. Download Base GGUF directly onto Colab datacenter network if missing
if [[ ! -f "${{BASE_GGUF}}" ]]; then
  echo "[asr-colab] Downloading {base_file} from {base_repo}..."
  curl -fL --retry 3 -C - -o "${{BASE_GGUF}}" {shlex.quote(base_url)}
fi
{prl_dl}{prb_dl}
for f in "${{BASE_GGUF}}" "${{PRL_LORA}}" "${{PRB_LORA}}"; do
  if [[ ! -f "${{f}}" ]]; then
    echo "[asr-colab] ERROR: Missing required GGUF file: ${{f}}" >&2
    exit 1
  fi
done

# 3. Stop any existing ASR llama-server cleanly before relaunching
if [[ -f "${{PID_FILE}}" ]]; then
  OLD_PID="$(cat "${{PID_FILE}}" || true)"
  if [[ -n "${{OLD_PID}}" ]] && kill -0 "${{OLD_PID}}" 2>/dev/null; then
    kill "${{OLD_PID}}" || true
    sleep 2
  fi
fi

# 4. Auto-select Flash-Attention / KV-cache flags by GPU SM compute capability
# Turing T4 (SM 7.5): `--flash-attn off` avoids ultra-slow non-MMA FA fallback on Gemma 4.
# Ada/Ampere L4/A100/G4 (SM >= 8.0): `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`.
CAP_MAJOR="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | cut -d. -f1 | tr -d '[:space:]')"
if [[ "${{CAP_MAJOR:-0}}" -ge 8 ]]; then
  FA_FLAGS=(--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0)
  echo "[asr-colab] GPU SM ${{CAP_MAJOR}}.x detected -> Flash-Attn ON + q8_0 KV cache."
else
  FA_FLAGS=(--flash-attn off)
  echo "[asr-colab] GPU SM ${{CAP_MAJOR:-?}}.x detected (e.g. T4) -> Flash-Attn OFF + fp16 KV cache (avoids SM75 slowdown)."
fi

echo "[asr-colab] Launching llama-server on 127.0.0.1:${{PORT}} (ctx=${{CTX_SIZE}}, parallel=${{PARALLEL}})..."
nohup "${{LLAMA_BIN}}" \\
  --model "${{BASE_GGUF}}" \\
  --n-gpu-layers 99 \\
  --ctx-size "${{CTX_SIZE}}" \\
  --parallel "${{PARALLEL}}" \\
  "${{FA_FLAGS[@]}}" \\
  --lora-init-without-apply \\
  --lora "${{PRL_LORA}},${{PRB_LORA}}" \\
  --host 127.0.0.1 \\
  --port "${{PORT}}" \\
  > "${{LOG_FILE}}" 2>&1 < /dev/null &
SERVER_PID=$!
echo "${{SERVER_PID}}" > "${{PID_FILE}}"

# 5. Wait until /health returns 200 and LoRAs are loaded
for i in $(seq 1 60); do
  if ! kill -0 "${{SERVER_PID}}" 2>/dev/null; then
    echo "[asr-colab] ERROR: llama-server exited prematurely! Last 40 log lines:" >&2
    tail -n 40 "${{LOG_FILE}}" >&2 || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${{PORT}}/health" | grep -q '"ok"'; then
    echo "[asr-colab] READY on 127.0.0.1:${{PORT}} (PID=${{SERVER_PID}})"
    curl -sf "http://127.0.0.1:${{PORT}}/lora-adapters" || true
    echo ""
    exit 0
  fi
  sleep 2
done

echo "[asr-colab] ERROR: Timed out waiting for llama-server /health. Last 40 log lines:" >&2
tail -n 40 "${{LOG_FILE}}" >&2 || true
exit 1
"""


def _run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [colab_bin, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _upload_file_to_colab(
    colab_bin: str,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """Upload a local file to Colab, preferring `scp` over proxy-mode for large (>10 MB) GGUFs."""
    scp_bin = shutil.which("scp")
    try:
        file_size = local_path.stat().st_size
    except OSError:
        file_size = 0
    if scp_bin and file_size >= 10 * 1024 * 1024:
        null_hosts = "NUL" if platform.system().lower() == "windows" else "/dev/null"
        proxy_cmd = f"{colab_bin} ssh --proxy-mode -s {session}"
        scp_proc = subprocess.run(
            [
                scp_bin,
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                f"UserKnownHostsFile={null_hosts}",
                "-o",
                f"ProxyCommand={proxy_cmd}",
                str(local_path),
                f"root@colab:{remote_path}",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if scp_proc.returncode == 0:
            return scp_proc
    return _run_colab(colab_bin, ["upload", "-s", session, str(local_path), remote_path], timeout=timeout)


def _session_exists(colab_bin: str, session: str) -> bool:
    proc = _run_colab(colab_bin, ["sessions"], timeout=30.0)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return f"[{session}]" in out or f" {session} " in out or f"'{session}'" in out


def start_colab_server(
    cfg: AppConfig,
    *,
    session: str = DEFAULT_COLAB_SESSION,
    gpu: str = DEFAULT_COLAB_GPU,
    quant: str = "Q4_K_M",
    base_repo: str = DEFAULT_BASE_GGUF_REPO,
    remote_port: int = DEFAULT_REMOTE_PORT,
    local_port: int = DEFAULT_LOCAL_PORT,
    ctx_size: int = 4096,
    parallel: int = 4,
    prl_lora_path: Path | None = None,
    prb_lora_path: Path | None = None,
    prl_url: str | None = None,
    prb_url: str | None = None,
    shell: str = "auto",
) -> dict[str, Any]:
    """Provision/reuse a Colab GPU runtime, deploy multi-LoRA `llama-server`, and verify `/health`."""
    colab_bin = detect_colab_cli()
    if colab_bin is None:
        raise RuntimeError(f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}")

    gpu_up = gpu.upper()
    if gpu_up not in VALID_COLAB_GPUS:
        raise ValueError(f"Unsupported Colab GPU '{gpu}'. Expected one of: {', '.join(VALID_COLAB_GPUS)}.")

    # Resolve local LoRA paths; auto-fall back to Stylus v4.1.2 GitHub Release URLs when absent locally
    prl_local = prl_lora_path or Path(cfg.styles["prl"].lora_path)
    prb_local = prb_lora_path or Path(cfg.styles["prb_prx"].lora_path)
    if not prl_url and not prl_local.is_file():
        prl_url = DEFAULT_PRL_LORA_URL
    if not prb_url and not prb_local.is_file():
        prb_url = DEFAULT_PRB_LORA_URL

    # 1. Reuse existing session or create new GPU session
    created = False
    if not _session_exists(colab_bin, session):
        proc = _run_colab(colab_bin, ["start", "-s", session, "--gpu", gpu_up], timeout=120.0)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start Colab {gpu_up} session '{session}': {(proc.stderr or proc.stdout).strip()}"
            )
        created = True

    # 2. Ensure /content/models exists and upload local LoRA GGUFs if needed
    mk = _run_colab(colab_bin, ["ssh", "-s", session, "--", "mkdir -p /content/models /content/scripts"], timeout=60.0)
    if mk.returncode != 0:
        raise RuntimeError(f"Colab SSH setup failed: {(mk.stderr or mk.stdout).strip()}")

    if not prl_url:
        up1 = _upload_file_to_colab(
            colab_bin, session, prl_local, "/content/models/asr-prl.gguf", timeout=300.0
        )
        if up1.returncode != 0:
            raise RuntimeError(f"Failed to upload PRL LoRA: {(up1.stderr or up1.stdout).strip()}")
    if not prb_url:
        up2 = _upload_file_to_colab(
            colab_bin, session, prb_local, "/content/models/asr-prb_prx.gguf", timeout=300.0
        )
        if up2.returncode != 0:
            raise RuntimeError(f"Failed to upload PRB/PRX LoRA: {(up2.stderr or up2.stdout).strip()}")

    # 3. Upload and run remote bootstrap script
    script_text = build_remote_bootstrap_script(
        base_repo=base_repo,
        quant=quant,
        remote_port=remote_port,
        ctx_size=ctx_size,
        parallel=parallel,
        prl_url=prl_url,
        prb_url=prb_url,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="\n") as tmp:
        tmp.write(script_text)
        tmp_path = Path(tmp.name)
    try:
        up_sh = _run_colab(
            colab_bin, ["upload", "-s", session, str(tmp_path), "/content/scripts/run_asr_colab_serve.sh"], timeout=60.0
        )
        if up_sh.returncode != 0:
            raise RuntimeError(f"Failed to upload bootstrap script: {(up_sh.stderr or up_sh.stdout).strip()}")
    finally:
        tmp_path.unlink(missing_ok=True)

    boot = _run_colab(
        colab_bin,
        ["ssh", "-s", session, "--", "chmod +x /content/scripts/run_asr_colab_serve.sh && bash /content/scripts/run_asr_colab_serve.sh"],
        timeout=600.0,
    )
    if boot.returncode != 0:
        raise RuntimeError(
            f"Colab llama-server bootstrap failed:\n{(boot.stdout or '').strip()}\n{(boot.stderr or '').strip()}"
        )

    usage = _run_colab(colab_bin, ["usage"], timeout=30.0)
    tunnel_cmd = format_colab_tunnel_shell(
        session=session,
        local_port=local_port,
        remote_port=remote_port,
        shell=shell,
    )
    return {
        "session": session,
        "gpu": gpu_up,
        "quant": quant,
        "created_new_session": created,
        "remote_port": remote_port,
        "local_port": local_port,
        "local_base_url": f"http://127.0.0.1:{local_port}",
        "prl_lora_source": prl_url or str(prl_local),
        "prb_lora_source": prb_url or str(prb_local),
        "tunnel_command": tunnel_cmd,
        "usage": (usage.stdout or "").strip(),
        "bootstrap_tail": "\n".join((boot.stdout or "").strip().splitlines()[-10:]),
        "next_steps": [
            f"1. Start the private local SSH tunnel (keeps port {local_port} bound to 127.0.0.1): `stylus colab-serve tunnel --session {session} --local-port {local_port}` (or run the printed `ssh` command).",
            f"2. Draft normally with zero `styles.yaml` changes: `stylus draft --style prl --input skeleton.txt` (or `--base-url http://127.0.0.1:{local_port}`).",
            f"3. When finished drafting, STOP the Colab GPU immediately to save compute units: `stylus colab-serve stop --session {session}`.",
        ],
    }


def status_colab_server(
    *,
    session: str = DEFAULT_COLAB_SESSION,
    remote_port: int = DEFAULT_REMOTE_PORT,
    local_port: int = DEFAULT_LOCAL_PORT,
    shell: str = "auto",
) -> ColabServeStatus:
    """Check Colab session state, CU burn rate, remote `llama-server` health, and local tunnel."""
    colab_bin = detect_colab_cli()
    tunnel_cmd = format_colab_tunnel_shell(
        session=session,
        local_port=local_port,
        remote_port=remote_port,
        shell=shell,
    )
    if colab_bin is None:
        return ColabServeStatus(
            session=session,
            colab_cli_path=None,
            session_active=False,
            remote_port=remote_port,
            local_port=local_port,
            remote_healthy=False,
            tunnel_command=tunnel_cmd,
            notes=[f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}"],
        )

    notes: list[str] = []
    active = _session_exists(colab_bin, session)
    usage_proc = _run_colab(colab_bin, ["usage"], timeout=30.0)
    usage_str = (usage_proc.stdout or usage_proc.stderr or "").strip()

    remote_healthy = False
    adapters: list[dict[str, Any]] = []
    if active:
        probe = _run_colab(
            colab_bin,
            [
                "ssh",
                "-s",
                session,
                "--",
                f"curl -sf http://127.0.0.1:{remote_port}/health && echo '' && curl -sf http://127.0.0.1:{remote_port}/lora-adapters || true",
            ],
            timeout=30.0,
        )
        out = (probe.stdout or "").strip()
        if '"ok"' in out:
            remote_healthy = True
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(lines) >= 2:
                import json

                try:
                    parsed = json.loads(lines[-1])
                    if isinstance(parsed, list):
                        adapters = [a for a in parsed if isinstance(a, dict)]
                except ValueError:
                    pass
        else:
            notes.append(f"Colab session '{session}' is active, but llama-server is not responding on remote port {remote_port}.")
    else:
        notes.append(f"Colab session '{session}' is not active (0 CU billed for it).")

    # Probe local forwarded tunnel
    local_ok = False
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"http://127.0.0.1:{local_port}/health")
            local_ok = r.status_code == 200
    except (httpx.HTTPError, OSError):
        local_ok = False

    if remote_healthy and not local_ok:
        notes.append(
            f"Remote llama-server is healthy, but local tunnel http://127.0.0.1:{local_port} is not open yet. "
            f"Run: `stylus colab-serve tunnel --session {session} --local-port {local_port}`."
        )

    return ColabServeStatus(
        session=session,
        colab_cli_path=colab_bin,
        session_active=active,
        remote_port=remote_port,
        local_port=local_port,
        remote_healthy=remote_healthy,
        remote_lora_adapters=adapters,
        local_tunnel_reachable=local_ok,
        usage_summary=usage_str,
        tunnel_command=tunnel_cmd,
        notes=notes,
    )


def stop_colab_server(session: str = DEFAULT_COLAB_SESSION) -> dict[str, Any]:
    """Stop the Colab GPU runtime immediately and report post-stop compute unit rate."""
    colab_bin = detect_colab_cli()
    if colab_bin is None:
        raise RuntimeError(f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}")
    proc = _run_colab(colab_bin, ["stop", "-s", session], timeout=60.0)
    usage = _run_colab(colab_bin, ["usage"], timeout=30.0)
    return {
        "session": session,
        "stopped": proc.returncode == 0,
        "stop_output": (proc.stdout or proc.stderr or "").strip(),
        "usage": (usage.stdout or usage.stderr or "").strip(),
    }
