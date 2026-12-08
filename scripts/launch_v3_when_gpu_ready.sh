#!/usr/bin/env bash
# Probe Colab 24+ GB bf16 GPUs (L4 -> A100 -> G4) and immediately launch ASR v3 Phase 2
# (clean high-fluency SFT continuation + N=6 T=0.72 on-policy pool sampling) once available.
#
# Exit codes:
#   0  = GPU allocated and v3 Phase 2 launched cleanly (or already running)
#   10 = All 24+ GB GPUs temporarily unavailable (HTTP 503); zero CU billed
#   1  = Unexpected error

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

STYLE="${1:-prb_prx}"
GPU_LIST="${2:-A100 L4 G4}"
SESSION="asr-gemma4-v3"
MAX_ALLOWED_RATE="18.0"

# Guard: if session already exists, don't duplicate
if colab sessions 2>&1 | grep -q "\[${SESSION}\]"; then
  echo "[v3-launcher] Session '${SESSION}' is ALREADY active!"
  colab usage
  exit 0
fi

# Budget guard: never start if balance < HARD_BALANCE_FLOOR
HARD_BALANCE_FLOOR="${HARD_BALANCE_FLOOR:-50.0}"
BAL=$(colab usage | awk '/Current balance:/ {print $3}')
echo "[v3-launcher] Current Colab balance: ${BAL} CU (hard floor: ${HARD_BALANCE_FLOOR} CU)"
python3 -c "import sys; sys.exit(0 if float('${BAL}') >= float('${HARD_BALANCE_FLOOR}') else 1)" || {
  echo "[v3-launcher] ABORT: Balance ${BAL} CU below hard floor ${HARD_BALANCE_FLOOR} CU!" >&2
  exit 1
}

ALLOCATED_GPU=""
LAUNCH_COMPLETED=0
cleanup_on_fail() {
  if [[ "${LAUNCH_COMPLETED}" -eq 0 && -n "${ALLOCATED_GPU}" ]]; then
    echo "[v3-launcher] ERROR during setup after allocating ${ALLOCATED_GPU}! Stopping '${SESSION}' immediately to prevent idle CU billing..." >&2
    colab stop -s "${SESSION}" || true
  fi
}
trap cleanup_on_fail EXIT

for GPU in ${GPU_LIST}; do
  echo "[v3-launcher] Probing ${GPU}..."
  if colab start -s "${SESSION}" --gpu "${GPU}"; then
    ALLOCATED_GPU="${GPU}"
    break
  fi
done

if [[ -z "${ALLOCATED_GPU}" ]]; then
  echo "[v3-launcher] L4/A100/G4 all temporarily unavailable (503). Zero CU billed."
  colab usage
  exit 10
fi

USAGE_OUT=$(colab usage)
echo "${USAGE_OUT}"
RATE=$(echo "${USAGE_OUT}" | awk -F'[:/]' '/Usage rate:/ {gsub(/ /,"",$2); print $2}')
VRAM_MIB=$(colab ssh -s "${SESSION}" "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits" | tr -d '\r' | grep -Eo '^[0-9]+$' | head -n 1)
echo "[v3-launcher] Allocated ${ALLOCATED_GPU}: rate=${RATE} CU/hr, VRAM=${VRAM_MIB} MiB"

# Safety check: must be >= 22 GB VRAM and rate <= MAX_ALLOWED_RATE
if ! python3 -c "import sys; sys.exit(0 if float('${RATE}') <= float('${MAX_ALLOWED_RATE}') and int('${VRAM_MIB}') >= 22000 else 1)"; then
  echo "[v3-launcher] SAFETY STOP: rate=${RATE} or VRAM=${VRAM_MIB} out of bounds! Stopping ${SESSION}..." >&2
  exit 1
fi

echo "[v3-launcher] Packaging clean leak-free v3 code & data bundle..."
tar -czf /tmp/v3_code_data.tar.gz \
  src/asr \
  scripts/colab_train_lora.py \
  scripts/colab_sample_v3_pool.py \
  scripts/colab_train_dpo.py \
  scripts/colab_eval_lora.py \
  scripts/run_v3_phase2_on_colab.sh \
  scripts/run_v3_phase4_on_colab.sh \
  "data/03_sft_ready/train_${STYLE}.jsonl" \
  "data/03_sft_ready/blind_eval_${STYLE}.jsonl" \
  "data/03_sft_v3/train_${STYLE}_fluency.jsonl" \
  "data/03_sft_v3/val_${STYLE}_fluency.jsonl"

colab upload -s "${SESSION}" /tmp/v3_code_data.tar.gz /content/v3_code_data.tar.gz
colab ssh -s "${SESSION}" "set -euo pipefail
mkdir -p /content/sft_ready /content/sft_v3 /content/out_${STYLE}
cd /content
tar -xzf /content/v3_code_data.tar.gz
mv -f data/03_sft_ready/* /content/sft_ready/
mv -f data/03_sft_v3/* /content/sft_v3/
"

echo "[v3-launcher] Streaming Stage-1 ${STYLE} adapter over SSH..."
cat "runs/gemma4_12b_v1/${STYLE}/adapter_${STYLE}.tar.gz" | colab ssh -s "${SESSION}" "tar -xzf - -C /content/out_${STYLE}/ && ls -lh /content/out_${STYLE}/adapter/"

echo "[v3-launcher] Launching detached v3 Phase 2 on ${SESSION} (${ALLOCATED_GPU})..."
PROC_CHECK=$(colab ssh -s "${SESSION}" "nohup bash /content/scripts/run_v3_phase2_on_colab.sh ${STYLE} > /content/v3_phase2.log 2>&1 < /dev/null & sleep 4; ps -ef | grep -E '[r]un_v3_phase2|[c]olab_train_lora' || true")
echo "${PROC_CHECK}"
if ! echo "${PROC_CHECK}" | grep -qE "run_v3_phase2|colab_train_lora"; then
  echo "[v3-launcher] ERROR: Phase 2 process did not stay alive! Last log lines:" >&2
  colab ssh -s "${SESSION}" "tail -n 40 /content/v3_phase2.log || true" >&2
  exit 1
fi

LAUNCH_COMPLETED=1
echo "[v3-launcher] SUCCESS: ${STYLE} v3 Phase 2 is RUNNING on ${SESSION} (${ALLOCATED_GPU}, ${RATE} CU/hr)!"
