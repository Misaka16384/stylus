#!/usr/bin/env bash
# On-demand Colab T4/L4 multi-LoRA `llama-server` host for Academic Style Rewriter (ASR).
#
# Ideal for users with Google AI Pro / Ultra (Gemini) or Google Colab subscriptions!
# Preferred zero-hassle CLI entrypoint from your local laptop (Windows / macOS / Linux):
#   uv run asr colab-serve start --gpu T4    # or --gpu L4
#   uv run asr colab-serve tunnel            # forwards remote :18080 -> local http://127.0.0.1:8080
#   uv run asr colab-serve stop              # releases GPU immediately (0.00 CU/hr)
#
# Direct manual usage on a Colab VM:
#   bash colab_serve_llama.sh [BASE_GGUF_PATH] [PRL_LORA_GGUF] [PRB_LORA_GGUF]

set -euo pipefail

BASE_GGUF="${1:-/content/models/gemma-4-12B-Q4_K_M.gguf}"
PRL_LORA="${2:-/content/models/asr-prl.gguf}"
PRB_LORA="${3:-/content/models/asr-prb_prx.gguf}"
PORT="${PORT:-18080}"
CTX_SIZE="${CTX_SIZE:-4096}"
PARALLEL="${PARALLEL:-4}"
BIN_DIR="/content/llama_bin"

find_llama_bin() {
  find "${BIN_DIR}" -maxdepth 3 -type f -name llama-server -perm -u+x 2>/dev/null | head -n 1 || true
}

LLAMA_BIN="$(find_llama_bin)"
if [[ -z "${LLAMA_BIN}" ]] && command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server)"
fi

if [[ -z "${LLAMA_BIN}" ]]; then
  echo "[asr-serve] Fetching prebuilt llama.cpp Ubuntu CUDA binary..."
  mkdir -p "${BIN_DIR}"
  python3 - <<'PY' || true
import json, urllib.request, tarfile, io
from pathlib import Path

bin_dir = Path("/content/llama_bin")
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
    headers={"User-Agent": "asr-colab-serve"},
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
    print(f"[asr-serve] Downloading {asset['name']}...")
    with urllib.request.urlopen(asset["browser_download_url"], timeout=120) as resp:
        data = resp.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(bin_dir)
PY
  LLAMA_BIN="$(find_llama_bin)"
fi

if [[ -z "${LLAMA_BIN}" ]]; then
  echo "[asr-serve] Prebuilt release unavailable; building llama-server from source..."
  if [[ ! -d /content/llama.cpp ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
  fi
  cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF
  cmake --build /content/llama.cpp/build --target llama-server -j "$(nproc)"
  LLAMA_BIN="/content/llama.cpp/build/bin/llama-server"
fi

LLAMA_DIR="$(dirname "${LLAMA_BIN}")"
find "${BIN_DIR}" -type f -name "*.so*" -exec cp -n {} "${LLAMA_DIR}/" \; 2>/dev/null || true

LIB_DIRS="/usr/lib64-nvidia:/usr/local/cuda/lib64:${LLAMA_DIR}"
while IFS= read -r d; do
  LIB_DIRS="${LIB_DIRS}:${d}"
done < <(find "${BIN_DIR}" -maxdepth 3 -type d 2>/dev/null)
export LD_LIBRARY_PATH="${LIB_DIRS}:${LD_LIBRARY_PATH:-}"

for f in "${BASE_GGUF}" "${PRL_LORA}" "${PRB_LORA}"; do
  if [[ ! -f "${f}" ]]; then
    echo "[asr-serve] Missing file: ${f}" >&2
    exit 1
  fi
done

CAP_MAJOR="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | cut -d. -f1 | tr -d '[:space:]')"
if [[ "${CAP_MAJOR:-0}" -ge 8 ]]; then
  FA_FLAGS=(--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0)
else
  # T4 (SM 7.5): avoid ultra-slow non-MMA FA kernel fallback on Gemma 4
  FA_FLAGS=(--flash-attn off)
fi

echo "[asr-serve] Starting multi-LoRA llama-server on 127.0.0.1:${PORT} (ctx=${CTX_SIZE}, parallel=${PARALLEL}, SM=${CAP_MAJOR:-?}.x)"
exec "${LLAMA_BIN}" \
  --model "${BASE_GGUF}" \
  --n-gpu-layers 99 \
  --ctx-size "${CTX_SIZE}" \
  --parallel "${PARALLEL}" \
  "${FA_FLAGS[@]}" \
  --lora-init-without-apply \
  --lora "${PRL_LORA},${PRB_LORA}" \
  --host 127.0.0.1 \
  --port "${PORT}"
