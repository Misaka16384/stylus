#!/usr/bin/env bash
set -euo pipefail

STYLE="${1:?Usage: $0 <prl|prb_prx>}"
if [[ "${STYLE}" != "prl" && "${STYLE}" != "prb_prx" ]]; then
  echo "Invalid style: ${STYLE} (expected prl or prb_prx)" >&2
  exit 2
fi

S1_ADAPTER="/content/out_${STYLE}/adapter"
OUT_DIR="/content/out_${STYLE}_dpo"
MAX_GEN_TOK=400
MAX_EVAL_TOK=448
if [[ "${STYLE}" == "prb_prx" ]]; then
  MAX_GEN_TOK=448
  MAX_EVAL_TOK=512
fi

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}/DONE" "${OUT_DIR}/FAILED"
trap 'echo "[stage2-dpo:${STYLE}] FAILED at line $LINENO" >&2; touch "${OUT_DIR}/FAILED"' ERR

echo "================================================================"
echo "[stage2-dpo:${STYLE}] [1/4] Sampling on-policy Stage-1 pairs on $(date -u)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_sample_dpo_pairs.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${S1_ADAPTER}" \
  --train-jsonl "/content/sft_ready/train_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-jsonl "${OUT_DIR}/dpo_pairs_${STYLE}.jsonl" \
  --max-prompts 280 \
  --n-samples 2 \
  --batch-prompts 4 \
  --max-new-tokens "${MAX_GEN_TOK}" \
  --temperature 0.75 \
  --top-p 0.92 \
  --load-in-4bit \
  --seed 42

echo "================================================================"
echo "[stage2-dpo:${STYLE}] [2/4] Training Stage-2 Length-Normalized DPO+RPO on $(date -u)"
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_train_dpo.py \
  --base-model google/gemma-4-12B \
  --stage1-adapter "${S1_ADAPTER}" \
  --pairs-jsonl "${OUT_DIR}/dpo_pairs_${STYLE}.jsonl" \
  --output-dir "${OUT_DIR}" \
  --style "${STYLE}" \
  --beta 2.0 \
  --lambda-sft 0.15 \
  --lr 1.5e-5 \
  --epochs 2.0 \
  --grad-accum 16 \
  --max-seq-len 1536 \
  --val-frac 0.10 \
  --load-in-4bit \
  --seed 42

echo "================================================================"
echo "[stage2-dpo:${STYLE}] [3/4] Exporting Stage-2 DPO adapter to GGUF (f16) on $(date -u)"
echo "================================================================"
GGUF_PATH="${OUT_DIR}/asr-gemma4-12b-${STYLE}-dpo-f16.gguf"
python3 /content/llama.cpp/convert_lora_to_gguf.py \
  "${OUT_DIR}/adapter" \
  --base-model-id google/gemma-4-12B \
  --outfile "${GGUF_PATH}" \
  --outtype f16
ls -lh "${GGUF_PATH}"

echo "================================================================"
echo "[stage2-dpo:${STYLE}] [4/4] Full 80-row blind_eval (Best-of-4) on $(date -u)"
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_eval_lora.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${OUT_DIR}/adapter" \
  --eval-jsonl "/content/sft_ready/blind_eval_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-dir "${OUT_DIR}/blind_eval" \
  --n-samples 4 \
  --max-examples 0 \
  --max-new-tokens "${MAX_EVAL_TOK}" \
  --temperature 0.65 \
  --top-p 0.90 \
  --batch-prompts 2 \
  --load-in-4bit

tar -czf "${OUT_DIR}/adapter_${STYLE}_dpo.tar.gz" -C "${OUT_DIR}" adapter
(
  cd "${OUT_DIR}"
  sha256sum \
    "asr-gemma4-12b-${STYLE}-dpo-f16.gguf" \
    "adapter_${STYLE}_dpo.tar.gz" \
    "dpo_summary.json" \
    "dpo_pairs_${STYLE}.jsonl" \
    "dpo_pairs_${STYLE}.stats.json" \
    "blind_eval/eval_summary_${STYLE}_lora.json" \
    "blind_eval/eval_outputs_${STYLE}_lora.jsonl" \
    > SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"
touch "${OUT_DIR}/DONE"
echo "[stage2-dpo:${STYLE}] ALL STEPS COMPLETED CLEANLY on $(date -u)"
