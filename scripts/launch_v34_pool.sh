#!/usr/bin/env bash
# Launch v3.4 Pure On-Policy Pool Sampling directly from DPO v2 (ZERO SFT drift!).
# Samples 220 stratified prompts x N=6 @ T=0.72 in fast native bf16 merged-LoRA mode on A100
# (or 4-bit on L4), preserving DPO v2's abstract precision and hard-gate discipline.

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

STYLE="${1:-prb_prx}"
GPU_LIST="${2:-A100 L4 G4}"
MAX_PROMPTS="${3:-220}"
SESSION="asr-gemma4-v34-pool"
MAX_ALLOWED_RATE="18.0"
ADAPTER_TGZ="runs/gemma4_12b_v1/${STYLE}_dpo_v2/adapter_${STYLE}_dpo_v2.tar.gz"

if [[ ! -f "${ADAPTER_TGZ}" ]]; then
  echo "[v34-pool] Missing DPO v2 adapter tarball: ${ADAPTER_TGZ}" >&2
  exit 1
fi

if colab sessions 2>&1 | grep -q "\[${SESSION}\]"; then
  echo "[v34-pool] Session '${SESSION}' is ALREADY active!"
  colab usage
  exit 0
fi

HARD_BALANCE_FLOOR="${HARD_BALANCE_FLOOR:-50.0}"
BAL=$(colab usage | awk '/Current balance:/ {print $3}')
echo "[v34-pool] Current Colab balance: ${BAL} CU (hard floor: ${HARD_BALANCE_FLOOR} CU)"
python3 -c "import sys; sys.exit(0 if float('${BAL}') >= float('${HARD_BALANCE_FLOOR}') else 1)" || {
  echo "[v34-pool] ABORT: Balance ${BAL} CU below hard floor ${HARD_BALANCE_FLOOR} CU!" >&2
  exit 1
}

ALLOCATED_GPU=""
LAUNCH_COMPLETED=0
cleanup_on_fail() {
  if [[ "${LAUNCH_COMPLETED}" -eq 0 && -n "${ALLOCATED_GPU}" ]]; then
    echo "[v34-pool] ERROR during setup after allocating ${ALLOCATED_GPU}! Stopping '${SESSION}' immediately..." >&2
    colab stop -s "${SESSION}" || true
  fi
}
trap cleanup_on_fail EXIT

for GPU in ${GPU_LIST}; do
  echo "[v34-pool] Probing ${GPU}..."
  if colab start -s "${SESSION}" --gpu "${GPU}"; then
    ALLOCATED_GPU="${GPU}"
    break
  fi
done

if [[ -z "${ALLOCATED_GPU}" ]]; then
  echo "[v34-pool] GPUs (${GPU_LIST}) all temporarily unavailable (503). Zero CU billed."
  colab usage
  exit 10
fi

USAGE_OUT=$(colab usage)
echo "${USAGE_OUT}"
RATE=$(echo "${USAGE_OUT}" | awk -F'[:/]' '/Usage rate:/ {gsub(/ /,"",$2); print $2}')
VRAM_MIB=$(colab ssh -s "${SESSION}" "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits" | tr -d '\r' | grep -Eo '^[0-9]+$' | head -n 1)
echo "[v34-pool] Allocated ${ALLOCATED_GPU}: rate=${RATE} CU/hr, VRAM=${VRAM_MIB} MiB"

if ! python3 -c "import sys; sys.exit(0 if float('${RATE}') <= float('${MAX_ALLOWED_RATE}') and int('${VRAM_MIB}') >= 22000 else 1)"; then
  echo "[v34-pool] SAFETY STOP: rate=${RATE} or VRAM=${VRAM_MIB} out of bounds!" >&2
  exit 1
fi

cat <<'EOF' > /tmp/run_v34_pool_on_colab.sh
#!/usr/bin/env bash
set -euo pipefail
STYLE="${1:-prb_prx}"
MAX_PROMPTS="${2:-220}"
ADAPTER_DIR="/content/out_${STYLE}_dpo_v2/adapter"
POOL_DIR="/content/out_${STYLE}_v34_pool"
mkdir -p "${POOL_DIR}"
rm -f /content/V34_POOL_DONE /content/V34_POOL_FAILED
trap 'echo "[v34-pool:${STYLE}] FAILED at line $LINENO" >&2; touch /content/V34_POOL_FAILED' ERR

echo "[v34-pool:${STYLE}] Ensuring Python ML dependencies on $(date -u)..."
pip install -q -U bitsandbytes 'transformers>=5.5.0' peft accelerate datasets pyyaml pydantic

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
POOL_BP=3
POOL_EXTRA=(--load-in-4bit --fast-eos-only)
if [[ "${VRAM_MIB:-0}" -ge 38000 ]]; then
  POOL_BP=4
  POOL_EXTRA=(--merge-lora --fast-eos-only)
fi
echo "[v34-pool:${STYLE}] Sampling ${MAX_PROMPTS} prompts x N=6 @ T=0.72 directly from DPO v2 (VRAM=${VRAM_MIB} MiB, bp=${POOL_BP}, extra=${POOL_EXTRA[*]}) on $(date -u)"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_sample_v3_pool.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${ADAPTER_DIR}" \
  --train-jsonl "/content/sft_ready/train_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-jsonl "${POOL_DIR}/onpolicy_pool_${STYLE}_v34.jsonl" \
  --max-prompts "${MAX_PROMPTS}" \
  --n-samples 6 \
  --batch-prompts "${POOL_BP}" \
  --max-new-tokens 448 \
  --temperature 0.72 \
  --top-p 0.92 \
  "${POOL_EXTRA[@]}" \
  --seed 202604

(
  cd "${POOL_DIR}"
  sha256sum \
    "onpolicy_pool_${STYLE}_v34.jsonl" \
    "onpolicy_pool_${STYLE}_v34.stats.json" \
    > SHA256SUMS.txt
)
cat "${POOL_DIR}/SHA256SUMS.txt"
touch /content/V34_POOL_DONE
echo "[v34-pool:${STYLE}] COMPLETED CLEANLY on $(date -u)"
EOF

tar -czf /tmp/v34_pool_bundle.tar.gz \
  src/asr \
  scripts/colab_train_lora.py \
  scripts/colab_sample_v3_pool.py \
  "data/03_sft_ready/train_${STYLE}.jsonl"

colab upload -s "${SESSION}" /tmp/v34_pool_bundle.tar.gz /content/v34_pool_bundle.tar.gz
colab upload -s "${SESSION}" /tmp/run_v34_pool_on_colab.sh /content/run_v34_pool_on_colab.sh
colab ssh -s "${SESSION}" "set -euo pipefail
mkdir -p /content/sft_ready /content/out_${STYLE}_dpo_v2 /content/scripts
cd /content
tar -xzf /content/v34_pool_bundle.tar.gz
mv -f data/03_sft_ready/* /content/sft_ready/
mv -f /content/run_v34_pool_on_colab.sh /content/scripts/run_v34_pool_on_colab.sh
chmod +x /content/scripts/run_v34_pool_on_colab.sh
"

echo "[v34-pool] Streaming DPO v2 ${STYLE} adapter over SSH..."
cat "${ADAPTER_TGZ}" | colab ssh -s "${SESSION}" "tar -xzf - -C /content/out_${STYLE}_dpo_v2/ && ls -lh /content/out_${STYLE}_dpo_v2/adapter/"

echo "[v34-pool] Launching detached v3.4 pool sampling on ${SESSION} (${ALLOCATED_GPU})..."
PROC_CHECK=$(colab ssh -s "${SESSION}" "nohup bash /content/scripts/run_v34_pool_on_colab.sh ${STYLE} ${MAX_PROMPTS} > /content/v34_pool.log 2>&1 < /dev/null & sleep 4; ps -ef | grep -E '[r]un_v34_pool|[c]olab_sample_v3_pool' || true")
echo "${PROC_CHECK}"
if ! echo "${PROC_CHECK}" | grep -qE "run_v34_pool|colab_sample_v3_pool"; then
  echo "[v34-pool] ERROR: Pool sampling process did not stay alive! Last log lines:" >&2
  colab ssh -s "${SESSION}" "tail -n 40 /content/v34_pool.log || true" >&2
  exit 1
fi

LAUNCH_COMPLETED=1
echo "[v34-pool] SUCCESS: ${STYLE} v3.4 pool sampling (${MAX_PROMPTS} prompts from DPO v2) is RUNNING on ${SESSION} (${ALLOCATED_GPU}, ${RATE} CU/hr)!"
