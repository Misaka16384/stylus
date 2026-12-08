#!/usr/bin/env bash
# Launch v3.4 Pure On-Policy RLAIF+Safety DPO+RPO directly from DPO v2 (gentle lr=8e-6, beta=1.5,
# lambda_sft=0.35, epochs=2.0) + f16 GGUF export + native bf16 accelerated 80-row blind eval.

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

STYLE="${1:-prb_prx}"
GPU_LIST="${2:-A100 L4 G4}"
EVAL_TEMP="${3:-0.45}"
VERSION_TAG="${VERSION_TAG:-v3_4}"
DPO_BETA="${DPO_BETA:-1.5}"
DPO_LAMBDA_SFT="${DPO_LAMBDA_SFT:-0.35}"
DPO_LR="${DPO_LR:-8.0e-6}"
DPO_EPOCHS="${DPO_EPOCHS:-2.0}"
SESSION="asr-gemma4-${VERSION_TAG}-dpo"
MAX_ALLOWED_RATE="18.0"

ADAPTER_TGZ="${ADAPTER_TGZ:-runs/gemma4_12b_v1/${STYLE}_dpo_v2/adapter_${STYLE}_dpo_v2.tar.gz}"
PAIRS_JSONL="${PAIRS_JSONL:-runs/gemma4_12b_v1/${STYLE}_v34_rlaif/rlaif_pairs_${STYLE}_v34.jsonl}"

for req in "${ADAPTER_TGZ}" "${PAIRS_JSONL}"; do
  if [[ ! -f "${req}" ]]; then
    echo "[${VERSION_TAG}-dpo] Missing required input: ${req}" >&2
    exit 1
  fi
done

if colab sessions 2>&1 | grep -q "\[${SESSION}\]"; then
  echo "[${VERSION_TAG}-dpo] Session '${SESSION}' is ALREADY active!"
  colab usage
  exit 0
fi

HARD_BALANCE_FLOOR="${HARD_BALANCE_FLOOR:-50.0}"
BAL=$(colab usage | awk '/Current balance:/ {print $3}')
echo "[${VERSION_TAG}-dpo] Current Colab balance: ${BAL} CU (hard floor: ${HARD_BALANCE_FLOOR} CU) | beta=${DPO_BETA}, lambda_sft=${DPO_LAMBDA_SFT}, lr=${DPO_LR}, epochs=${DPO_EPOCHS}"
python3 -c "import sys; sys.exit(0 if float('${BAL}') >= float('${HARD_BALANCE_FLOOR}') else 1)" || {
  echo "[${VERSION_TAG}-dpo] ABORT: Balance ${BAL} CU below hard floor ${HARD_BALANCE_FLOOR} CU!" >&2
  exit 1
}

ALLOCATED_GPU=""
LAUNCH_COMPLETED=0
cleanup_on_fail() {
  if [[ "${LAUNCH_COMPLETED}" -eq 0 && -n "${ALLOCATED_GPU}" ]]; then
    echo "[${VERSION_TAG}-dpo] ERROR during setup after allocating ${ALLOCATED_GPU}! Stopping '${SESSION}' immediately..." >&2
    colab stop -s "${SESSION}" || true
  fi
}
trap cleanup_on_fail EXIT

for GPU in ${GPU_LIST}; do
  echo "[${VERSION_TAG}-dpo] Probing ${GPU}..."
  if colab start -s "${SESSION}" --gpu "${GPU}"; then
    ALLOCATED_GPU="${GPU}"
    break
  fi
done

if [[ -z "${ALLOCATED_GPU}" ]]; then
  echo "[${VERSION_TAG}-dpo] GPUs (${GPU_LIST}) all temporarily unavailable (503). Zero CU billed."
  colab usage
  exit 10
fi

USAGE_OUT=$(colab usage)
echo "${USAGE_OUT}"
RATE=$(echo "${USAGE_OUT}" | awk -F'[:/]' '/Usage rate:/ {gsub(/ /,"",$2); print $2}')
VRAM_MIB=$(colab ssh -s "${SESSION}" "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits" | tr -d '\r' | grep -Eo '^[0-9]+$' | head -n 1)
echo "[${VERSION_TAG}-dpo] Allocated ${ALLOCATED_GPU}: rate=${RATE} CU/hr, VRAM=${VRAM_MIB} MiB"

if ! python3 -c "import sys; sys.exit(0 if float('${RATE}') <= float('${MAX_ALLOWED_RATE}') and int('${VRAM_MIB}') >= 22000 else 1)"; then
  echo "[${VERSION_TAG}-dpo] SAFETY STOP: rate=${RATE} or VRAM=${VRAM_MIB} out of bounds!" >&2
  exit 1
fi

cat <<'EOF' > /tmp/run_v34_dpo_on_colab.sh
#!/usr/bin/env bash
set -euo pipefail

STYLE="${1:-prb_prx}"
EVAL_TEMP="${2:-0.45}"
VERSION_TAG="${3:-v3_4}"
DPO_BETA="${4:-1.5}"
DPO_LAMBDA_SFT="${5:-0.35}"
DPO_LR="${6:-8.0e-6}"
DPO_EPOCHS="${7:-2.0}"

INIT_ADAPTER="/content/out_${STYLE}_init/adapter"
PAIRS_JSONL="/content/out_${STYLE}_${VERSION_TAG}_dpo/rlaif_pairs_${STYLE}_${VERSION_TAG}.jsonl"
OUT_DIR="/content/out_${STYLE}_${VERSION_TAG}_dpo"

MAX_EVAL_TOK=448
if [[ "${STYLE}" == "prb_prx" ]]; then
  MAX_EVAL_TOK=512
fi

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}/DONE" "${OUT_DIR}/FAILED"
trap 'echo "[${VERSION_TAG}-dpo:${STYLE}] FAILED at line $LINENO" >&2; touch "${OUT_DIR}/FAILED"' ERR

echo "[${VERSION_TAG}-dpo:${STYLE}] Ensuring Python ML dependencies on $(date -u)..."
pip install -q -U bitsandbytes 'transformers>=5.5.0' peft accelerate datasets pyyaml pydantic

echo "================================================================"
echo "[${VERSION_TAG}-dpo:${STYLE}] [1/3] Training Pure On-Policy RLAIF+Safety DPO+RPO ${VERSION_TAG} (beta=${DPO_BETA}, lambda_sft=${DPO_LAMBDA_SFT}, lr=${DPO_LR}, epochs=${DPO_EPOCHS}) on $(date -u)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_train_dpo.py \
  --base-model google/gemma-4-12B \
  --stage1-adapter "${INIT_ADAPTER}" \
  --pairs-jsonl "${PAIRS_JSONL}" \
  --output-dir "${OUT_DIR}" \
  --style "${STYLE}" \
  --beta "${DPO_BETA}" \
  --lambda-sft "${DPO_LAMBDA_SFT}" \
  --lr "${DPO_LR}" \
  --epochs "${DPO_EPOCHS}" \
  --grad-accum 16 \
  --max-seq-len 1536 \
  --val-frac 0.12 \
  --load-in-4bit \
  --seed 202605

echo "================================================================"
echo "[${VERSION_TAG}-dpo:${STYLE}] [2/3] Exporting ${VERSION_TAG} DPO adapter to GGUF (f16) on $(date -u)"
echo "================================================================"
if [[ ! -f /content/llama.cpp/convert_lora_to_gguf.py ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
fi
pip install -q gguf sentencepiece
GGUF_PATH="${OUT_DIR}/asr-gemma4-12b-${STYLE}-dpo-${VERSION_TAG}-f16.gguf"
python3 /content/llama.cpp/convert_lora_to_gguf.py \
  "${OUT_DIR}/adapter" \
  --base-model-id google/gemma-4-12B \
  --outfile "${GGUF_PATH}" \
  --outtype f16
ls -lh "${GGUF_PATH}"

echo "================================================================"
echo "[${VERSION_TAG}-dpo:${STYLE}] [3/3] Full 80-row blind_eval (Best-of-4, T=${EVAL_TEMP}) on $(date -u)"
echo "================================================================"
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
EVAL_BP=4
EVAL_EXTRA=(--load-in-4bit --fast-eos-only)
if [[ "${VRAM_MIB:-0}" -ge 38000 ]]; then
  EVAL_BP=6
  EVAL_EXTRA=(--merge-lora --fast-eos-only)
fi
echo "[${VERSION_TAG}-dpo:${STYLE}] Blind eval config: VRAM=${VRAM_MIB} MiB -> bp=${EVAL_BP}, extra=${EVAL_EXTRA[*]}"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_eval_lora.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${OUT_DIR}/adapter" \
  --eval-jsonl "/content/sft_ready/blind_eval_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-dir "${OUT_DIR}/blind_eval" \
  --n-samples 4 \
  --max-examples 0 \
  --max-new-tokens "${MAX_EVAL_TOK}" \
  --temperature "${EVAL_TEMP}" \
  --top-p 0.88 \
  --batch-prompts "${EVAL_BP}" \
  "${EVAL_EXTRA[@]}"

tar -czf "${OUT_DIR}/adapter_${STYLE}_dpo_${VERSION_TAG}.tar.gz" -C "${OUT_DIR}" adapter
(
  cd "${OUT_DIR}"
  sha256sum \
    "asr-gemma4-12b-${STYLE}-dpo-${VERSION_TAG}-f16.gguf" \
    "adapter_${STYLE}_dpo_${VERSION_TAG}.tar.gz" \
    "dpo_summary.json" \
    "rlaif_pairs_${STYLE}_${VERSION_TAG}.jsonl" \
    "blind_eval/eval_summary_${STYLE}_lora.json" \
    "blind_eval/eval_outputs_${STYLE}_lora.jsonl" \
    > SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"
touch "${OUT_DIR}/DONE"
echo "[${VERSION_TAG}-dpo:${STYLE}] ALL STEPS COMPLETED CLEANLY on $(date -u)"
EOF

tar -czf /tmp/v34_dpo_bundle.tar.gz \
  src/asr \
  scripts/colab_train_lora.py \
  scripts/colab_train_dpo.py \
  scripts/colab_eval_lora.py \
  "data/03_sft_ready/blind_eval_${STYLE}.jsonl"

colab upload -s "${SESSION}" /tmp/v34_dpo_bundle.tar.gz /content/v34_dpo_bundle.tar.gz
colab upload -s "${SESSION}" /tmp/run_v34_dpo_on_colab.sh /content/run_v34_dpo_on_colab.sh
colab upload -s "${SESSION}" "${PAIRS_JSONL}" "/content/rlaif_pairs_${STYLE}_${VERSION_TAG}.jsonl"
colab ssh -s "${SESSION}" "set -euo pipefail
mkdir -p /content/sft_ready /content/out_${STYLE}_init /content/out_${STYLE}_${VERSION_TAG}_dpo /content/scripts
cd /content
tar -xzf /content/v34_dpo_bundle.tar.gz
mv -f data/03_sft_ready/* /content/sft_ready/
mv -f /content/run_v34_dpo_on_colab.sh /content/scripts/run_v34_dpo_on_colab.sh
chmod +x /content/scripts/run_v34_dpo_on_colab.sh
mv -f /content/rlaif_pairs_${STYLE}_${VERSION_TAG}.jsonl /content/out_${STYLE}_${VERSION_TAG}_dpo/rlaif_pairs_${STYLE}_${VERSION_TAG}.jsonl
"

echo "[${VERSION_TAG}-dpo] Streaming init ${STYLE} adapter (${ADAPTER_TGZ}) over SSH..."
cat "${ADAPTER_TGZ}" | colab ssh -s "${SESSION}" "tar -xzf - -C /content/out_${STYLE}_init/ && ls -lh /content/out_${STYLE}_init/adapter/"

echo "[${VERSION_TAG}-dpo] Launching detached ${VERSION_TAG} DPO training on ${SESSION} (${ALLOCATED_GPU})..."
PROC_CHECK=$(colab ssh -s "${SESSION}" "nohup bash /content/scripts/run_v34_dpo_on_colab.sh ${STYLE} ${EVAL_TEMP} ${VERSION_TAG} ${DPO_BETA} ${DPO_LAMBDA_SFT} ${DPO_LR} ${DPO_EPOCHS} > /content/${VERSION_TAG}_dpo.log 2>&1 < /dev/null & sleep 4; ps -ef | grep -E '[r]un_v34_dpo|[c]olab_train_dpo' || true")
echo "${PROC_CHECK}"
if ! echo "${PROC_CHECK}" | grep -qE "run_v34_dpo|colab_train_dpo"; then
  echo "[${VERSION_TAG}-dpo] ERROR: DPO process did not stay alive! Last log lines:" >&2
  colab ssh -s "${SESSION}" "tail -n 40 /content/${VERSION_TAG}_dpo.log || true" >&2
  exit 1
fi

LAUNCH_COMPLETED=1
echo "[${VERSION_TAG}-dpo] SUCCESS: ${STYLE} ${VERSION_TAG} DPO+RPO is RUNNING on ${SESSION} (${ALLOCATED_GPU}, ${RATE} CU/hr)!"
