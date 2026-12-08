#!/usr/bin/env bash
set -euo pipefail

STYLE="${1:?Usage: $0 <prl|prb_prx>}"
if [[ "${STYLE}" != "prl" && "${STYLE}" != "prb_prx" ]]; then
  echo "Invalid style: ${STYLE} (expected prl or prb_prx)" >&2
  exit 2
fi

OUT_DIR="/content/out_${STYLE}"
MAX_NEW_TOKENS=448
if [[ "${STYLE}" == "prb_prx" ]]; then
  MAX_NEW_TOKENS=512
fi

mkdir -p "${OUT_DIR}"
rm -f "${OUT_DIR}/DONE" "${OUT_DIR}/FAILED"
trap 'echo "[stage1:${STYLE}] FAILED at line $LINENO" >&2; touch "${OUT_DIR}/FAILED"' ERR

echo "================================================================"
echo "[stage1:${STYLE}] Starting Stage-1 LoRA training on $(date -u)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
df -h /content
echo "================================================================"

python3 /content/colab_train_lora.py \
  --base-model google/gemma-4-12B \
  --train-jsonl "/content/sft_ready/train_${STYLE}.jsonl" \
  --val-jsonl "/content/sft_ready/val_${STYLE}.jsonl" \
  --output-dir "${OUT_DIR}" \
  --style "${STYLE}" \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --lr 8e-5 \
  --epochs 2.5 \
  --batch-size 1 \
  --grad-accum 16 \
  --max-seq-len 1536 \
  --eval-steps 35 \
  --load-in-4bit \
  --attn-implementation sdpa \
  --smoke-gen-samples 4 \
  --seed 42

echo "================================================================"
echo "[stage1:${STYLE}] Exporting PEFT adapter to GGUF (f16) on $(date -u)"
echo "================================================================"
GGUF_PATH="${OUT_DIR}/asr-gemma4-12b-${STYLE}-f16.gguf"
python3 /content/llama.cpp/convert_lora_to_gguf.py \
  "${OUT_DIR}/adapter" \
  --base-model-id google/gemma-4-12B \
  --outfile "${GGUF_PATH}" \
  --outtype f16
ls -lh "${GGUF_PATH}"

echo "================================================================"
echo "[stage1:${STYLE}] Running full 80-row blind_eval (Best-of-4) on $(date -u)"
echo "================================================================"
python3 /content/scripts/colab_eval_lora.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${OUT_DIR}/adapter" \
  --eval-jsonl "/content/sft_ready/blind_eval_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-dir "${OUT_DIR}/blind_eval" \
  --n-samples 4 \
  --max-examples 0 \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --temperature 0.65 \
  --top-p 0.90 \
  --batch-prompts 2 \
  --load-in-4bit

echo "================================================================"
echo "[stage1:${STYLE}] Packaging adapter tarball & SHA256 checksums"
echo "================================================================"
tar -czf "${OUT_DIR}/adapter_${STYLE}.tar.gz" -C "${OUT_DIR}" adapter
(
  cd "${OUT_DIR}"
  sha256sum \
    "asr-gemma4-12b-${STYLE}-f16.gguf" \
    "adapter_${STYLE}.tar.gz" \
    "run_summary.json" \
    "smoke_generations.json" \
    "blind_eval/eval_summary_${STYLE}_lora.json" \
    "blind_eval/eval_outputs_${STYLE}_lora.jsonl" \
    > SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"

# Clean up intermediate trainer checkpoints once final adapter + GGUF + eval are verified
rm -rf "${OUT_DIR}/checkpoints"

touch "${OUT_DIR}/DONE"
echo "[stage1:${STYLE}] ALL STEPS COMPLETED CLEANLY on $(date -u)"
