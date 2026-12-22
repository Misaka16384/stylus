"""Google Colab CLI (`google-colab-cli`) on-demand remote GPU serving adapter for Stylus.

Allows users with a Google AI Pro / Ultra (Gemini) or Colab subscription to run
Stylus's `google/gemma-4-12B` Base + hot-swapped Comet multi-LoRA `llama-server`
(`Comet-4.1-Prelude` for PRL and `Comet-4.1-Fugue` for PRB/PRX) on an on-demand
Colab T4 (~1.3 CU/hr) or L4 (~2.7 CU/hr) GPU with ZERO local GPU or local weights
required, bridged privately to `http://127.0.0.1:8080` via OpenSSH `ProxyCommand`
(`colab ssh --proxy-mode`) or the automatic pure-stdlib `exec_bridge` HTTP forwarder.

Key live-verified Colab engineering guarantees baked in:
- Compatible with BOTH `google-colab-cli` 0.7.5 and 0.8.1+: provisions via `colab new`
  and runs remote setup/health checks via `colab exec -f <tmp.py>` (never invalid
  `colab start` or `colab ssh -s <session> -- <cmd>`).
- Never hangs on interactive OAuth prompts: passes `stdin=subprocess.DEVNULL` to all
  `colab` / `ssh` / `scp` subprocesses and detects OAuth prompt cues cleanly.
- Downloads official prebuilt `llama.cpp` Ubuntu CUDA binaries (~7s boot vs ~8 min CMake compile)
  with `/usr/lib64-nvidia` on `LD_LIBRARY_PATH` (falls back to CMake only if release fetch fails).
- Defaults to the Stylus v5.5.0 GitHub Release GGUF URLs for `Comet-4.1-Prelude` and
  `Comet-4.1-Fugue` (fast ~2s Colab datacenter fetch) even when local LoRA files exist,
  uploading local LoRAs only when explicitly passed via `--prl-lora` / `--prb-lora`.
- Auto-detects GPU compute capability: uses `--flash-attn off` (with fp16 KV cache) on SM < 8
  GPUs such as Turing T4 (SM 7.5) to avoid slow non-MMA Flash-Attention fallback on Gemma 4,
  and `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` on Ada/Ampere L4/A100/G4 (SM >= 8.0).
- Runs remote `llama-server` on port `18080` (Colab's own proxy occupies `8080`) and forwards
  locally to `127.0.0.1:8080` via SSH or automatic loopback `exec_bridge` fallback (when
  `colab ssh --proxy-mode` returns HTTP 403) so `stylus draft`, `stylus detect-env`, and
  `stylus-mcp` (and legacy `asr` / `asr-mcp` aliases) work out of the box with zero
  `styles.yaml` edits.
- Uses comma-separated `--lora a,b` (`llama.cpp >= 1.1`) and keeps `ctx_size / parallel >= 1024`.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from asr.config import AppConfig

DEFAULT_COLAB_SESSION = "asr-serve"
DEFAULT_COLAB_GPU = "T4"
VALID_COLAB_GPUS = ("T4", "L4", "G4", "A100", "H100")
VALID_COLAB_TRANSPORTS = ("auto", "ssh", "exec_bridge")
DEFAULT_REMOTE_PORT = 18080
DEFAULT_LOCAL_PORT = 8080
DEFAULT_BASE_GGUF_REPO = "Xylolabs/gemma-4-12B-GGUF"
DEFAULT_PRL_LORA_URL = (
    "https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-prelude-f16.gguf"
)
DEFAULT_PRB_LORA_URL = (
    "https://github.com/Misaka16384/stylus/releases/download/v5.5.0/comet-4.1-fugue-f16.gguf"
)
QUANT_GGUF_FILES: dict[str, str] = {
    "Q4_K_M": "gemma-4-12B-Q4_K_M.gguf",
    "IQ4_XS": "gemma-4-12B-IQ4_XS.gguf",
    "Q3_K_M": "gemma-4-12B-Q3_K_M.gguf",
}
COLAB_INSTALL_HINT = (
    "Install google-colab-cli (`uv tool install --with keyrings.alt google-colab-cli`) "
    "and authenticate once in an interactive terminal (`colab usage`)."
)
COLAB_AUTH_ERROR_MSG = (
    "Colab OAuth session expired or unauthenticated; run 'colab usage' in an interactive terminal to re-authenticate."
)
_OAUTH_PROMPT_CUES: tuple[str, ...] = (
    "accounts.google.com/o/oauth2",
    "enter the authorization code",
    "paste the authorization code",
    "verification code",
    "please visit this url",
)
BRIDGE_RESP_MARKER = "STYLUS_BRIDGE_RESP:"
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_BASE64_LINE_RE = re.compile(r"^[A-Za-z0-9+/=]+$")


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
    local_port_in_use_by_other: bool = False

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


def _combined_output(proc: subprocess.CompletedProcess[str]) -> str:
    return ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()


def _check_colab_auth_prompt(output: str) -> str | None:
    """Detect interactive Google OAuth prompt cues and return an actionable error message."""
    lower = (output or "").lower()
    if any(cue in lower for cue in _OAUTH_PROMPT_CUES):
        return COLAB_AUTH_ERROR_MSG
    return None


def _raise_if_colab_auth_prompt(proc: subprocess.CompletedProcess[str]) -> None:
    auth_err = _check_colab_auth_prompt(_combined_output(proc))
    if auth_err is not None:
        raise RuntimeError(auth_err)


def _format_proxy_command(colab_bin: str, session: str, *, identity: str | None = None) -> str:
    proxy_parts = [colab_bin, "ssh", "--proxy-mode", "-s", session]
    if identity:
        proxy_parts.extend(["-i", identity])
    if platform.system().lower() == "windows":
        return subprocess.list2cmdline(proxy_parts)
    return shlex.join(proxy_parts)


def _run_colab(colab_bin: str, args: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [colab_bin, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _exec_bash_on_colab(
    colab_bin: str,
    session: str,
    bash_cmd: str,
    *,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash command inside Colab via `colab exec -s <session> -f <tmp.py>`.

    Compatible with BOTH `google-colab-cli` 0.7.5 and 0.8.1+ across Windows/macOS/Linux
    without requiring `colab ssh --proxy-mode` (which returns HTTP 403 on standard OAuth2
    Colab accounts).
    """
    snippet = (
        "import subprocess, sys\n"
        f"p = subprocess.run(['bash', '-lc', {bash_cmd!r}], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors='replace')\n"
        "if p.stdout:\n"
        "    sys.stdout.write(p.stdout)\n"
        "    sys.stdout.flush()\n"
        "if p.stderr:\n"
        "    sys.stderr.write(p.stderr)\n"
        "    sys.stderr.flush()\n"
        "if p.returncode != 0:\n"
        "    sys.exit(p.returncode)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as tmp:
        tmp.write(snippet)
        tmp_py = Path(tmp.name)
    try:
        proc = _run_colab(
            colab_bin,
            ["exec", "-s", session, "-f", str(tmp_py), "--timeout", str(max(1, int(timeout)))],
            timeout=timeout + 30.0,
        )
    finally:
        tmp_py.unlink(missing_ok=True)
    _raise_if_colab_auth_prompt(proc)
    return proc


def probe_colab_ssh(
    colab_bin: str,
    session: str,
    *,
    timeout: float = 15.0,
    identity: str | None = None,
) -> tuple[bool, str]:
    """Probe whether `ssh` via `colab ssh --proxy-mode` succeeds for this session."""
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return (False, "OpenSSH client (`ssh`) not found on PATH.")

    null_hosts = "NUL" if platform.system().lower() == "windows" else "/dev/null"
    proxy_cmd = _format_proxy_command(colab_bin, session, identity=identity)
    connect_timeout = min(10, max(3, int(timeout)))
    cmd = [
        ssh_bin,
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_hosts}",
        "-o",
        f"ConnectTimeout={connect_timeout}",
    ]
    if identity:
        cmd.extend(["-i", identity])
    cmd.extend(["root@colab", "echo STYLUS_SSH_OK"])

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (False, f"SSH probe timed out after {int(timeout)}s.")
    except OSError as exc:
        return (False, f"Failed to invoke ssh: {exc}")

    combined = _combined_output(proc)
    auth_err = _check_colab_auth_prompt(combined)
    if auth_err is not None:
        return (False, auth_err)

    if proc.returncode == 0 and "STYLUS_SSH_OK" in (proc.stdout or ""):
        return (True, "ok")

    one_line = " ".join(combined.splitlines()).strip()
    if len(one_line) > 220:
        one_line = one_line[:217] + "..."
    lower = one_line.lower()
    if "403" in lower or "forbidden" in lower:
        detail = f" ({one_line})" if one_line else ""
        return (False, f"HTTP 403 Forbidden from `colab ssh --proxy-mode`{detail}")
    if "404" in lower or "not found" in lower:
        detail = f" ({one_line})" if one_line else ""
        return (False, f"HTTP 404 Not Found from `colab ssh --proxy-mode`{detail}")
    return (False, one_line or f"SSH probe failed with exit code {proc.returncode}.")


def _parse_bridge_response(stdout: str) -> dict[str, Any] | None:
    """Extract and decode the JSON object emitted after `STYLUS_BRIDGE_RESP:`."""
    cleaned = _ANSI_ESCAPE_RE.sub("", stdout or "")
    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        pos = line.find(BRIDGE_RESP_MARKER)
        if pos == -1:
            continue
        candidate = line[pos + len(BRIDGE_RESP_MARKER):].strip()
        try:
            decoded = json.loads(base64.b64decode(candidate).decode("utf-8"))
            if isinstance(decoded, dict) and "status" in decoded:
                return decoded
        except (ValueError, UnicodeDecodeError):
            # Handle soft-wrapped output by joining contiguous base64 continuation lines
            acc = candidate
            for next_line in lines[idx + 1:]:
                piece = next_line.strip()
                if not piece or not _BASE64_LINE_RE.match(piece):
                    break
                acc += piece
                try:
                    decoded = json.loads(base64.b64decode(acc).decode("utf-8"))
                    if isinstance(decoded, dict) and "status" in decoded:
                        return decoded
                except (ValueError, UnicodeDecodeError):
                    continue
    return None


def forward_http_via_colab_exec(
    colab_bin: str,
    session: str,
    *,
    method: str,
    path: str,
    body: bytes = b"",
    remote_port: int = DEFAULT_REMOTE_PORT,
    timeout: float = 180.0,
) -> tuple[int, str, bytes]:
    """Forward a single local HTTP request to Colab `127.0.0.1:{remote_port}` via `colab exec`."""
    norm_method = method.strip().upper()
    norm_path = path if path.startswith("/") else f"/{path}"
    if "\r" in norm_path or "\n" in norm_path:
        raise ValueError(f"Invalid HTTP path: {path!r}")

    payload = {
        "method": norm_method,
        "path": norm_path,
        "body_b64": base64.b64encode(body).decode("ascii"),
        "remote_port": int(remote_port),
        "timeout": max(5.0, float(timeout) - 10.0),
    }
    payload_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    snippet = (
        "import base64, json, urllib.error, urllib.request\n"
        f"req_cfg = json.loads(base64.b64decode({payload_b64!r}).decode('utf-8'))\n"
        "raw_b64 = req_cfg.get('body_b64') or ''\n"
        "method = req_cfg['method']\n"
        "body = base64.b64decode(raw_b64) if raw_b64 else (b'' if method in ('POST', 'PUT', 'PATCH') else None)\n"
        "headers = {'Content-Type': 'application/json'} if body is not None else {}\n"
        "url = f\"http://127.0.0.1:{req_cfg['remote_port']}{req_cfg['path']}\"\n"
        "req = urllib.request.Request(url, data=body, headers=headers, method=method)\n"
        "try:\n"
        "    with urllib.request.urlopen(req, timeout=req_cfg.get('timeout', 170.0)) as resp:\n"
        "        status = int(resp.status)\n"
        "        ctype = resp.headers.get('Content-Type', 'application/json')\n"
        "        raw = resp.read()\n"
        "except urllib.error.HTTPError as exc:\n"
        "    status = int(exc.code)\n"
        "    ctype = exc.headers.get('Content-Type', 'application/json') if exc.headers else 'text/plain; charset=utf-8'\n"
        "    raw = exc.read()\n"
        "except Exception as exc:\n"
        "    status = 502\n"
        "    ctype = 'application/json'\n"
        "    raw = json.dumps({'error': f'Colab remote request failed: {exc}'}).encode('utf-8')\n"
        "out = {'status': status, 'content_type': ctype, 'body_b64': base64.b64encode(raw).decode('ascii')}\n"
        f"print({BRIDGE_RESP_MARKER!r} + base64.b64encode(json.dumps(out).encode('utf-8')).decode('ascii'), flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as tmp:
        tmp.write(snippet)
        tmp_py = Path(tmp.name)
    try:
        proc = _run_colab(
            colab_bin,
            ["exec", "-s", session, "-f", str(tmp_py), "--timeout", str(max(1, int(timeout)))],
            timeout=timeout + 30.0,
        )
    finally:
        tmp_py.unlink(missing_ok=True)

    _raise_if_colab_auth_prompt(proc)
    parsed = _parse_bridge_response(proc.stdout or "")
    if parsed is None:
        detail = _combined_output(proc)
        raise RuntimeError(
            f"Colab exec_bridge did not receive a valid response marker (rc={proc.returncode}): {detail}"
        )
    status_code = int(parsed["status"])
    content_type = str(parsed.get("content_type") or "application/json")
    resp_body = base64.b64decode(parsed.get("body_b64") or "")
    return (status_code, content_type, resp_body)


class _ColabBridgeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_colab_exec_bridge_server(
    session: str,
    *,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    colab_bin: str | None = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only `ThreadingHTTPServer` forwarding requests via `colab exec`."""
    resolved_colab = colab_bin or detect_colab_cli()
    if resolved_colab is None:
        raise RuntimeError(f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}")

    exec_lock = threading.Lock()

    class _BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _forward(self, method: str, *, include_body: bool = True) -> None:
            raw_body = b""
            if method in ("POST", "PUT", "PATCH"):
                length_hdr = self.headers.get("Content-Length")
                try:
                    content_len = max(0, int(length_hdr)) if length_hdr else 0
                except ValueError:
                    content_len = 0
                if content_len > 0:
                    raw_body = self.rfile.read(content_len)
            try:
                with exec_lock:
                    status, content_type, resp_body = forward_http_via_colab_exec(
                        resolved_colab,
                        session,
                        method=method,
                        path=self.path,
                        body=raw_body,
                        remote_port=remote_port,
                    )
            except Exception as exc:
                status = 502
                content_type = "application/json"
                resp_body = json.dumps({"error": str(exc)}).encode("utf-8")

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(resp_body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if include_body and resp_body:
                self.wfile.write(resp_body)

        def do_GET(self) -> None:  # noqa: N802
            self._forward("GET", include_body=True)

        def do_HEAD(self) -> None:  # noqa: N802
            self._forward("GET", include_body=False)

        def do_POST(self) -> None:  # noqa: N802
            self._forward("POST", include_body=True)

    return _ColabBridgeHTTPServer(("127.0.0.1", local_port), _BridgeHandler)


def serve_colab_exec_bridge(
    session: str,
    *,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    colab_bin: str | None = None,
) -> int:
    """Run the pure-stdlib loopback HTTP bridge forwarding `127.0.0.1:{local_port}` via `colab exec`."""
    server = create_colab_exec_bridge_server(
        session,
        local_port=local_port,
        remote_port=remote_port,
        colab_bin=colab_bin,
    )
    bound_port = server.server_address[1]
    print(
        f"Forwarding Colab session '{session}' (127.0.0.1:{remote_port}) -> "
        f"http://127.0.0.1:{bound_port} via exec_bridge (Ctrl+C to stop)...",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


def run_colab_tunnel(
    session: str = DEFAULT_COLAB_SESSION,
    *,
    local_port: int = DEFAULT_LOCAL_PORT,
    remote_port: int = DEFAULT_REMOTE_PORT,
    transport: str = "auto",
    identity: str | None = None,
) -> int:
    """Start a private loopback bridge to Colab `llama-server` (`auto` | `ssh` | `exec_bridge`)."""
    transport_norm = transport.strip().lower()
    if transport_norm not in VALID_COLAB_TRANSPORTS:
        raise ValueError(
            f"Invalid transport '{transport}'. Expected one of: {', '.join(VALID_COLAB_TRANSPORTS)}."
        )

    colab_bin = detect_colab_cli()
    if colab_bin is None:
        raise RuntimeError(f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}")

    chosen = transport_norm
    if transport_norm == "auto":
        ssh_ok, reason = probe_colab_ssh(colab_bin, session, identity=identity)
        if ssh_ok:
            chosen = "ssh"
        else:
            print(
                f"[stylus] Colab SSH proxy unavailable ({reason}). "
                f"Falling back to private loopback exec_bridge on http://127.0.0.1:{local_port}...",
                flush=True,
            )
            chosen = "exec_bridge"

    if chosen == "exec_bridge":
        return serve_colab_exec_bridge(
            session,
            local_port=local_port,
            remote_port=remote_port,
            colab_bin=colab_bin,
        )

    cmd = build_colab_tunnel_command(
        session=session,
        local_port=local_port,
        remote_port=remote_port,
        colab_bin=colab_bin,
        identity=identity,
        shell="auto",
    )
    print(
        f"Forwarding Colab session '{session}' (127.0.0.1:{remote_port}) -> "
        f"http://127.0.0.1:{local_port} via SSH (Ctrl+C to close tunnel)...",
        flush=True,
    )
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, check=False)
    except KeyboardInterrupt:
        return 0
    return int(proc.returncode)


def preflight_colab_cli() -> dict[str, Any]:
    """Check `colab` CLI presence and OAuth authentication status via `colab usage` (0 CU billed)."""
    colab_bin = detect_colab_cli()
    if colab_bin is None:
        return {
            "colab_cli_path": None,
            "authenticated": False,
            "usage": "",
            "error": f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}",
        }

    try:
        proc = _run_colab(colab_bin, ["usage"], timeout=20.0)
    except subprocess.TimeoutExpired:
        return {
            "colab_cli_path": colab_bin,
            "authenticated": False,
            "usage": "",
            "error": COLAB_AUTH_ERROR_MSG,
        }
    except OSError as exc:
        return {
            "colab_cli_path": colab_bin,
            "authenticated": False,
            "usage": "",
            "error": f"Failed to execute `{colab_bin} usage`: {exc}",
        }

    combined = _combined_output(proc)
    auth_err = _check_colab_auth_prompt(combined)
    if auth_err is not None:
        return {
            "colab_cli_path": colab_bin,
            "authenticated": False,
            "usage": "",
            "error": auth_err,
        }
    if proc.returncode != 0:
        return {
            "colab_cli_path": colab_bin,
            "authenticated": False,
            "usage": combined,
            "error": combined or f"`colab usage` exited with code {proc.returncode}.",
        }
    return {
        "colab_cli_path": colab_bin,
        "authenticated": True,
        "usage": (proc.stdout or "").strip(),
        "error": None,
    }


def _upload_file_to_colab(
    colab_bin: str,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    timeout: float = 300.0,
    use_scp: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Upload a local file to Colab, using `scp` only when SSH proxy is verified (`use_scp=True`)."""
    scp_bin = shutil.which("scp") if use_scp else None
    try:
        file_size = local_path.stat().st_size
    except OSError:
        file_size = 0
    if use_scp and scp_bin and file_size >= 10 * 1024 * 1024:
        null_hosts = "NUL" if platform.system().lower() == "windows" else "/dev/null"
        proxy_cmd = _format_proxy_command(colab_bin, session)
        scp_proc = subprocess.run(
            [
                scp_bin,
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                f"UserKnownHostsFile={null_hosts}",
                "-o",
                f"ProxyCommand={proxy_cmd}",
                str(local_path),
                f"root@colab:{remote_path}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        if scp_proc.returncode == 0:
            return scp_proc
    proc = _run_colab(colab_bin, ["upload", "-s", session, str(local_path), remote_path], timeout=timeout)
    _raise_if_colab_auth_prompt(proc)
    return proc


def _check_session_active(colab_bin: str, session: str) -> tuple[bool, str | None]:
    proc = _run_colab(colab_bin, ["sessions"], timeout=30.0)
    combined = _combined_output(proc)
    auth_err = _check_colab_auth_prompt(combined)
    if auth_err is not None:
        return (False, auth_err)
    if proc.returncode != 0:
        return (False, None)
    stdout = proc.stdout or ""
    pattern = rf"(?:^|[\s\[\(\'\"│|]){re.escape(session)}(?:$|[\s\]\)\'\"│|:,])"
    return (bool(re.search(pattern, stdout, re.MULTILINE)), None)


def _session_exists(colab_bin: str, session: str) -> bool:
    active, auth_err = _check_session_active(colab_bin, session)
    if auth_err is not None:
        raise RuntimeError(auth_err)
    return active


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

    # Default to fast Colab datacenter download of official v5.5.0 Release LoRAs even when
    # local models/loras/*.gguf exist; only upload a local LoRA if explicitly passed by the user.
    upload_prl: Path | None = None
    if prl_url:
        pass
    elif prl_lora_path is not None and prl_lora_path.is_file():
        upload_prl = prl_lora_path
    else:
        prl_url = DEFAULT_PRL_LORA_URL

    upload_prb: Path | None = None
    if prb_url:
        pass
    elif prb_lora_path is not None and prb_lora_path.is_file():
        upload_prb = prb_lora_path
    else:
        prb_url = DEFAULT_PRB_LORA_URL

    # 1. Reuse existing session or create new GPU session via `colab new` (0.7.5 & 0.8.1+ compatible)
    created = False
    if not _session_exists(colab_bin, session):
        proc = _run_colab(colab_bin, ["new", "-s", session, "--gpu", gpu_up], timeout=120.0)
        _raise_if_colab_auth_prompt(proc)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to start Colab {gpu_up} session '{session}': {(proc.stderr or proc.stdout).strip()}"
            )
        created = True

    # 2. If explicit local LoRA files were requested, probe SSH for scp eligibility, ensure
    #    /content/models exists via `colab exec`, and upload the requested GGUF(s).
    ssh_probed = False
    ssh_ok = False
    ssh_reason = ""
    if upload_prl is not None or upload_prb is not None:
        ssh_ok, ssh_reason = probe_colab_ssh(colab_bin, session)
        ssh_probed = True
        mk = _exec_bash_on_colab(colab_bin, session, "mkdir -p /content/models", timeout=60.0)
        if mk.returncode != 0:
            raise RuntimeError(f"Colab remote directory setup failed: {(mk.stderr or mk.stdout).strip()}")

    if upload_prl is not None:
        up1 = _upload_file_to_colab(
            colab_bin,
            session,
            upload_prl,
            "/content/models/asr-prl.gguf",
            timeout=300.0,
            use_scp=ssh_ok,
        )
        if up1.returncode != 0:
            raise RuntimeError(f"Failed to upload PRL LoRA: {(up1.stderr or up1.stdout).strip()}")
    if upload_prb is not None:
        up2 = _upload_file_to_colab(
            colab_bin,
            session,
            upload_prb,
            "/content/models/asr-prb_prx.gguf",
            timeout=300.0,
            use_scp=ssh_ok,
        )
        if up2.returncode != 0:
            raise RuntimeError(f"Failed to upload PRB/PRX LoRA: {(up2.stderr or up2.stdout).strip()}")

    # 3. Upload bootstrap script directly into existing /content root and execute via `colab exec`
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
            colab_bin,
            ["upload", "-s", session, str(tmp_path), "/content/run_asr_colab_serve.sh"],
            timeout=60.0,
        )
        _raise_if_colab_auth_prompt(up_sh)
        if up_sh.returncode != 0:
            raise RuntimeError(f"Failed to upload bootstrap script: {(up_sh.stderr or up_sh.stdout).strip()}")
    finally:
        tmp_path.unlink(missing_ok=True)

    boot = _exec_bash_on_colab(
        colab_bin,
        session,
        "chmod +x /content/run_asr_colab_serve.sh && bash /content/run_asr_colab_serve.sh",
        timeout=600.0,
    )
    if boot.returncode != 0:
        raise RuntimeError(
            f"Colab llama-server bootstrap failed:\n{(boot.stdout or '').strip()}\n{(boot.stderr or '').strip()}"
        )

    if not ssh_probed:
        ssh_ok, ssh_reason = probe_colab_ssh(colab_bin, session)

    transport = "ssh" if ssh_ok else "exec_bridge"
    transport_note = (
        "Colab SSH proxy verified; native OpenSSH port forwarding is available."
        if ssh_ok
        else (
            f"Colab SSH proxy unavailable ({ssh_reason}); `stylus colab-serve tunnel` will "
            "automatically use the private loopback exec_bridge transport."
        )
    )

    usage = _run_colab(colab_bin, ["usage"], timeout=30.0)
    _raise_if_colab_auth_prompt(usage)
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
        "prl_lora_source": prl_url or str(upload_prl),
        "prb_lora_source": prb_url or str(upload_prb),
        "transport": transport,
        "transport_note": transport_note,
        "tunnel_command": tunnel_cmd,
        "usage": (usage.stdout or "").strip(),
        "bootstrap_tail": "\n".join((boot.stdout or "").strip().splitlines()[-10:]),
        "next_steps": [
            (
                f"1. Start the private local bridge (auto-selects {transport}; binds 127.0.0.1:{local_port}): "
                f"`stylus colab-serve tunnel --session {session} --local-port {local_port}`."
            ),
            f"2. Draft normally with zero `styles.yaml` changes: `stylus draft --style prl --input skeleton.txt` (or `--base-url http://127.0.0.1:{local_port}`).",
            f"3. When finished drafting, STOP the Colab GPU immediately to save compute units: `stylus colab-serve stop --session {session}`.",
        ],
    }


def _probe_local_health_port(local_port: int) -> bool:
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"http://127.0.0.1:{local_port}/health")
            return r.status_code == 200
    except (httpx.HTTPError, OSError):
        return False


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
    active, auth_err = _check_session_active(colab_bin, session)
    usage_str = ""
    if auth_err is not None:
        notes.append(auth_err)
    else:
        usage_proc = _run_colab(colab_bin, ["usage"], timeout=30.0)
        usage_auth_err = _check_colab_auth_prompt(_combined_output(usage_proc))
        if usage_auth_err is not None:
            notes.append(usage_auth_err)
        else:
            usage_str = (usage_proc.stdout or usage_proc.stderr or "").strip()

    remote_healthy = False
    adapters: list[dict[str, Any]] = []
    if active:
        probe_error = False
        try:
            probe = _exec_bash_on_colab(
                colab_bin,
                session,
                (
                    f"curl -sf http://127.0.0.1:{remote_port}/health && echo '' && "
                    f"curl -sf http://127.0.0.1:{remote_port}/lora-adapters || true"
                ),
                timeout=30.0,
            )
            out = (probe.stdout or "").strip()
        except RuntimeError as exc:
            out = ""
            probe_error = True
            notes.append(str(exc))

        if '"ok"' in out:
            remote_healthy = True
            for ln in reversed([x.strip() for x in out.splitlines() if x.strip()]):
                if not ln.startswith("["):
                    continue
                try:
                    parsed = json.loads(ln)
                    if isinstance(parsed, list):
                        adapters = [a for a in parsed if isinstance(a, dict)]
                        break
                except ValueError:
                    continue
        elif not probe_error:
            notes.append(
                f"Colab session '{session}' is active, but llama-server is not responding on remote port {remote_port}."
            )
    elif auth_err is None:
        notes.append(f"Colab session '{session}' is not active (0 CU billed for it).")

    # Probe local port without false-reporting an unrelated local llama-server as a Colab tunnel
    local_port_responding = _probe_local_health_port(local_port)
    local_ok = False
    local_port_in_use_by_other = False
    if not active:
        local_ok = False
        if local_port_responding:
            local_port_in_use_by_other = True
            notes.append(
                f"Local port {local_port} is already serving a local llama-server (not this Colab session); "
                "pass --local-port 18081 for Colab to avoid port collision."
            )
    elif remote_healthy:
        local_ok = local_port_responding
    elif local_port_responding:
        local_ok = False
        local_port_in_use_by_other = True
        notes.append(
            f"Local port {local_port} is already serving a local llama-server (not this Colab session); "
            "pass --local-port 18081 for Colab to avoid port collision."
        )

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
        local_port_in_use_by_other=local_port_in_use_by_other,
    )


def stop_colab_server(session: str = DEFAULT_COLAB_SESSION) -> dict[str, Any]:
    """Stop the Colab GPU runtime immediately and report post-stop compute unit rate."""
    colab_bin = detect_colab_cli()
    if colab_bin is None:
        raise RuntimeError(f"`colab` CLI not found on PATH. {COLAB_INSTALL_HINT}")
    proc = _run_colab(colab_bin, ["stop", "-s", session], timeout=60.0)
    _raise_if_colab_auth_prompt(proc)
    usage = _run_colab(colab_bin, ["usage"], timeout=30.0)
    _raise_if_colab_auth_prompt(usage)
    return {
        "session": session,
        "stopped": proc.returncode == 0,
        "stop_output": (proc.stdout or proc.stderr or "").strip(),
        "usage": (usage.stdout or usage.stderr or "").strip(),
    }
