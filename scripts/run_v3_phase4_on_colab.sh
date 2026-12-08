#!/usr/bin/env bash
set -euo pipefail

STYLE="${1:-prb_prx}"
EVAL_TEMP="${2:-0.45}"
V3_SFT_ADAPTER="/content/out_${STYLE}_v3_sft/adapter"
PAIRS_JSONL="/content/out_${STYLE}_v3_dpo/rlaif_pairs_${STYLE}_v3.jsonl"
OUT_DIR="/content/out_${STYLE}_v3_dpo"

MAX_EVAL_TOK=448
if [[ "${STYLE}" == "prb_prx" ]]; then
  MAX_EVAL_TOK=512
fi

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}/DONE" "${OUT_DIR}/FAILED"
trap 'echo "[v3-phase4:${STYLE}] FAILED at line $LINENO" >&2; touch "${OUT_DIR}/FAILED"' ERR

echo "[v3-phase4:${STYLE}] Ensuring Python ML dependencies on $(date -u)..."
pip install -q -U bitsandbytes 'transformers>=5.5.0' peft accelerate datasets pyyaml pydantic

echo "================================================================"
echo "[v3-phase4:${STYLE}] [1/3] Training Pure On-Policy RLAIF Fluency DPO+RPO v3 on $(date -u)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_train_dpo.py \
  --base-model google/gemma-4-12B \
  --stage1-adapter "${V3_SFT_ADAPTER}" \
  --pairs-jsonl "${PAIRS_JSONL}" \
  --output-dir "${OUT_DIR}" \
  --style "${STYLE}" \
  --beta 1.5 \
  --lambda-sft 0.35 \
  --lr 1.0e-5 \
  --epochs 2.0 \
  --grad-accum 16 \
  --max-seq-len 1536 \
  --val-frac 0.12 \
  --load-in-4bit \
  --seed 2026

echo "================================================================"
echo "[v3-phase4:${STYLE}] [2/3] Exporting v3 RLAIF DPO adapter to GGUF (f16) on $(date -u)"
echo "================================================================"
if [[ ! -f /content/llama.cpp/convert_lora_to_gguf.py ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
fi
pip install -q gguf sentencepiece
GGUF_PATH="${OUT_DIR}/asr-gemma4-12b-${STYLE}-dpo-v3-f16.gguf"
python3 /content/llama.cpp/convert_lora_to_gguf.py \
  "${OUT_DIR}/adapter" \
  --base-model-id google/gemma-4-12B \
  --outfile "${GGUF_PATH}" \
  --outtype f16
ls -lh "${GGUF_PATH}"

echo "================================================================"
echo "[v3-phase4:${STYLE}] [3/3] Full 80-row blind_eval (Best-of-4, T=${EVAL_TEMP}) on $(date -u)"
echo "================================================================"
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
EVAL_BP=2
EVAL_EXTRA=(--load-in-4bit --fast-eos-only)
if [[ "${VRAM_MIB:-0}" -ge 38000 ]]; then
  EVAL_BP=6
  EVAL_EXTRA=(--merge-lora --fast-eos-only)
fi
echo "[v3-phase4:${STYLE}] Blind eval config: VRAM=${VRAM_MIB} MiB -> bp=${EVAL_BP}, extra=${EVAL_EXTRA[*]}"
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

tar -czf "${OUT_DIR}/adapter_${STYLE}_dpo_v3.tar.gz" -C "${OUT_DIR}" adapter
(
  cd "${OUT_DIR}"
  sha256sum \
    "asr-gemma4-12b-${STYLE}-dpo-v3-f16.gguf" \
    "adapter_${STYLE}_dpo_v3.tar.gz" \
    "dpo_summary.json" \
    "rlaif_pairs_${STYLE}_v3.jsonl" \
    "blind_eval/eval_summary_${STYLE}_lora.json" \
    "blind_eval/eval_outputs_${STYLE}_lora.jsonl" \
    > SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"
touch "${OUT_DIR}/DONE"
echo "[v3-phase4:${STYLE}] ALL STEPS COMPLETED CLEANLY on $(date -u)"
