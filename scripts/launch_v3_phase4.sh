#!/usr/bin/env bash
# Allocate 24+ GB bf16 GPU (A100 -> L4 -> G4), stream v3 SFT adapter + RLAIF pairs,
# and launch detached ASR v3 Phase 4 (Pure On-Policy RLAIF DPO+RPO + GGUF f16 export + 80-row blind eval).
#
# Exit codes:
#   0  = GPU allocated and Phase 4 confirmed running
#   10 = All listed GPUs temporarily 503 (zero CU billed)
#   1  = Unexpected error (allocated session auto-stopped via EXIT trap)

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

STYLE="${1:-prb_prx}"
GPU_LIST="${2:-A100 L4 G4}"
EVAL_TEMP="${3:-0.45}"
SESSION="asr-gemma4-v3-p4"
MAX_ALLOWED_RATE="18.0"

ADAPTER_TGZ="runs/gemma4_12b_v1/${STYLE}_v3_phase2/adapter_${STYLE}_v3_sft.tar.gz"
PAIRS_JSONL="runs/gemma4_12b_v1/${STYLE}_v3_rlaif/rlaif_pairs_${STYLE}_v3.jsonl"

for req in "${ADAPTER_TGZ}" "${PAIRS_JSONL}"; do
  if [[ ! -f "${req}" ]]; then
    echo "[v3-p4-launcher] Missing required input: ${req}" >&2
    exit 1
  fi
done

if colab sessions 2>&1 | grep -q "\[${SESSION}\]"; then
  echo "[v3-p4-launcher] Session '${SESSION}' is ALREADY active!"
  colab usage
  exit 0
fi

HARD_BALANCE_FLOOR="${HARD_BALANCE_FLOOR:-50.0}"
BAL=$(colab usage | awk '/Current balance:/ {print $3}')
echo "[v3-p4-launcher] Current Colab balance: ${BAL} CU (hard floor: ${HARD_BALANCE_FLOOR} CU)"
python3 -c "import sys; sys.exit(0 if float('${BAL}') >= float('${HARD_BALANCE_FLOOR}') else 1)" || {
  echo "[v3-p4-launcher] ABORT: Balance ${BAL} CU below hard floor ${HARD_BALANCE_FLOOR} CU!" >&2
  exit 1
}

ALLOCATED_GPU=""
LAUNCH_COMPLETED=0
cleanup_on_fail() {
  if [[ "${LAUNCH_COMPLETED}" -eq 0 && -n "${ALLOCATED_GPU}" ]]; then
    echo "[v3-p4-launcher] ERROR during setup after allocating ${ALLOCATED_GPU}! Stopping '${SESSION}' immediately..." >&2
    colab stop -s "${SESSION}" || true
  fi
}
trap cleanup_on_fail EXIT

for GPU in ${GPU_LIST}; do
  echo "[v3-p4-launcher] Probing ${GPU}..."
  if colab start -s "${SESSION}" --gpu "${GPU}"; then
    ALLOCATED_GPU="${GPU}"
    break
  fi
done

if [[ -z "${ALLOCATED_GPU}" ]]; then
  echo "[v3-p4-launcher] GPUs (${GPU_LIST}) all temporarily unavailable (503). Zero CU billed."
  colab usage
  exit 10
fi

USAGE_OUT=$(colab usage)
echo "${USAGE_OUT}"
RATE=$(echo "${USAGE_OUT}" | awk -F'[:/]' '/Usage rate:/ {gsub(/ /,"",$2); print $2}')
VRAM_MIB=$(colab ssh -s "${SESSION}" "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits" | tr -d '\r' | grep -Eo '^[0-9]+$' | head -n 1)
echo "[v3-p4-launcher] Allocated ${ALLOCATED_GPU}: rate=${RATE} CU/hr, VRAM=${VRAM_MIB} MiB"

if ! python3 -c "import sys; sys.exit(0 if float('${RATE}') <= float('${MAX_ALLOWED_RATE}') and int('${VRAM_MIB}') >= 22000 else 1)"; then
  echo "[v3-p4-launcher] SAFETY STOP: rate=${RATE} or VRAM=${VRAM_MIB} out of bounds!" >&2
  exit 1
fi

echo "[v3-p4-launcher] Packaging Phase 4 code & blind_eval bundle..."
tar -czf /tmp/v3_phase4_bundle.tar.gz \
  src/asr \
  scripts/colab_train_lora.py \
  scripts/colab_train_dpo.py \
  scripts/colab_eval_lora.py \
  scripts/run_v3_phase4_on_colab.sh \
  "data/03_sft_ready/blind_eval_${STYLE}.jsonl"

colab upload -s "${SESSION}" /tmp/v3_phase4_bundle.tar.gz /content/v3_phase4_bundle.tar.gz
colab upload -s "${SESSION}" "${PAIRS_JSONL}" "/content/rlaif_pairs_${STYLE}_v3.jsonl"
colab ssh -s "${SESSION}" "set -euo pipefail
mkdir -p /content/sft_ready /content/out_${STYLE}_v3_sft /content/out_${STYLE}_v3_dpo
cd /content
tar -xzf /content/v3_phase4_bundle.tar.gz
mv -f data/03_sft_ready/* /content/sft_ready/
mv -f /content/rlaif_pairs_${STYLE}_v3.jsonl /content/out_${STYLE}_v3_dpo/rlaif_pairs_${STYLE}_v3.jsonl
"

echo "[v3-p4-launcher] Streaming Phase 2 v3 SFT adapter over SSH..."
cat "${ADAPTER_TGZ}" | colab ssh -s "${SESSION}" "tar -xzf - -C /content/out_${STYLE}_v3_sft/ && ls -lh /content/out_${STYLE}_v3_sft/adapter/"

echo "[v3-p4-launcher] Launching detached Phase 4 on ${SESSION} (${ALLOCATED_GPU})..."
PROC_CHECK=$(colab ssh -s "${SESSION}" "nohup bash /content/scripts/run_v3_phase4_on_colab.sh ${STYLE} ${EVAL_TEMP} > /content/v3_phase4.log 2>&1 < /dev/null & sleep 4; ps -ef | grep -E '[r]un_v3_phase4|[c]olab_train_dpo' || true")
echo "${PROC_CHECK}"
if ! echo "${PROC_CHECK}" | grep -qE "run_v3_phase4|colab_train_dpo"; then
  echo "[v3-p4-launcher] ERROR: Phase 4 process did not stay alive! Last log lines:" >&2
  colab ssh -s "${SESSION}" "tail -n 40 /content/v3_phase4.log || true" >&2
  exit 1
fi

LAUNCH_COMPLETED=1
echo "[v3-p4-launcher] SUCCESS: ${STYLE} v3 Phase 4 is RUNNING on ${SESSION} (${ALLOCATED_GPU}, ${RATE} CU/hr)!"
