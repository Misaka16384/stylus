#!/usr/bin/env bash
set -euo pipefail

STYLE="${1:-prb_prx}"
S1_ADAPTER="/content/out_${STYLE}/adapter"
V3_SFT_DIR="/content/out_${STYLE}_v3_sft"
V3_POOL_DIR="/content/out_${STYLE}_v3_pool"

mkdir -p "${V3_SFT_DIR}" "${V3_POOL_DIR}"
rm -f /content/V3_PHASE2_DONE /content/V3_PHASE2_FAILED
trap 'echo "[v3-phase2:${STYLE}] FAILED at line $LINENO" >&2; touch /content/V3_PHASE2_FAILED' ERR

echo "[v3-phase2:${STYLE}] Ensuring Python ML dependencies on $(date -u)..."
pip install -q -U bitsandbytes 'transformers>=5.5.0' peft accelerate datasets pyyaml pydantic

VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
SFT_BS=1
SFT_GA=16
POOL_BP=1
POOL_EXTRA_FLAGS=(--load-in-4bit --fast-eos-only)
if [[ "${VRAM_MIB:-0}" -ge 38000 ]]; then
  SFT_BS=2
  SFT_GA=8
  POOL_BP=4
  POOL_EXTRA_FLAGS=(--merge-lora --fast-eos-only)
fi
echo "[v3-phase2:${STYLE}] Detected VRAM=${VRAM_MIB} MiB -> SFT_BS=${SFT_BS}, SFT_GA=${SFT_GA}, POOL_BP=${POOL_BP}, POOL_EXTRA=${POOL_EXTRA_FLAGS[*]}"

echo "================================================================"
echo "[v3-phase2:${STYLE}] [1/2] Curated High-Fluency SFT continuation (1.0 epoch, lr=2.5e-5) on $(date -u)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_train_lora.py \
  --base-model google/gemma-4-12B \
  --style "${STYLE}" \
  --init-adapter "${S1_ADAPTER}" \
  --train-jsonl "/content/sft_v3/train_${STYLE}_fluency.jsonl" \
  --val-jsonl "/content/sft_v3/val_${STYLE}_fluency.jsonl" \
  --output-dir "${V3_SFT_DIR}" \
  --epochs 1.0 \
  --lr 2.5e-5 \
  --batch-size "${SFT_BS}" \
  --grad-accum "${SFT_GA}" \
  --max-seq-len 1536 \
  --eval-steps 10 \
  --load-in-4bit \
  --smoke-gen-samples 2 \
  --seed 2026

tar -czf "${V3_SFT_DIR}/adapter_${STYLE}_v3_sft.tar.gz" -C "${V3_SFT_DIR}" adapter

echo "================================================================"
echo "[v3-phase2:${STYLE}] [2/2] Sampling diverse N=6 on-policy candidate pool (T=0.72, 180 prompts) on $(date -u)"
echo "================================================================"
PYTHONPATH="/content:/content/scripts:/content/src" python3 /content/scripts/colab_sample_v3_pool.py \
  --base-model google/gemma-4-12B \
  --adapter-dir "${V3_SFT_DIR}/adapter" \
  --train-jsonl "/content/sft_ready/train_${STYLE}.jsonl" \
  --style "${STYLE}" \
  --out-jsonl "${V3_POOL_DIR}/onpolicy_pool_${STYLE}_v3.jsonl" \
  --max-prompts 180 \
  --n-samples 6 \
  --batch-prompts "${POOL_BP}" \
  --max-new-tokens 448 \
  --temperature 0.72 \
  --top-p 0.92 \
  "${POOL_EXTRA_FLAGS[@]}" \
  --seed 2026

cp -f "${V3_SFT_DIR}/adapter_${STYLE}_v3_sft.tar.gz" "${V3_POOL_DIR}/"
cp -f "${V3_SFT_DIR}/run_summary.json" "${V3_POOL_DIR}/sft_v3_run_summary.json"
(
  cd "${V3_POOL_DIR}"
  sha256sum \
    "onpolicy_pool_${STYLE}_v3.jsonl" \
    "onpolicy_pool_${STYLE}_v3.stats.json" \
    "adapter_${STYLE}_v3_sft.tar.gz" \
    "sft_v3_run_summary.json" \
    > SHA256SUMS.txt
)
cat "${V3_POOL_DIR}/SHA256SUMS.txt"
touch /content/V3_PHASE2_DONE
echo "[v3-phase2:${STYLE}] COMPLETED CLEANLY on $(date -u)"
