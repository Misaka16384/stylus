#!/usr/bin/env bash
set -euo pipefail

echo "=== [1/5] Hardware & Base Environment ==="
nvidia-smi
python3 --version
df -h /content

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
echo "Detected GPU VRAM: ${VRAM_MB} MiB"
BS=2
GA=4
MAXLEN=1280
EXTRA_FLAGS=""
if [ "${VRAM_MB:-0}" -lt 18000 ]; then
  echo "VRAM < 18 GB (T4 class) -> batch_size=1, grad_accum=4, max_seq_len=1024, --load-in-4bit"
  BS=1
  GA=4
  MAXLEN=1024
  EXTRA_FLAGS="--load-in-4bit"
elif [ "${VRAM_MB:-0}" -lt 38000 ]; then
  echo "VRAM 18-38 GB (L4 class) -> batch_size=2, grad_accum=4, max_seq_len=1280, --load-in-4bit"
  EXTRA_FLAGS="--load-in-4bit"
else
  echo "VRAM >= 38 GB (A100/G4/H100 class) -> pure bf16 LoRA!"
fi

echo "=== [2/5] Installing/Upgrading Transformers + PEFT + BitsAndBytes ==="
pip install -q -U "transformers>=5.0.0" peft accelerate bitsandbytes datasets sentencepiece protobuf gguf
python3 - <<'PY'
import torch, transformers, peft, bitsandbytes
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported())
print("transformers:", transformers.__version__, "peft:", peft.__version__, "bnb:", bitsandbytes.__version__)
print("has AutoModelForMultimodalLM:", hasattr(transformers, "AutoModelForMultimodalLM"))
PY

echo "=== [3/5] Running 20-step LoRA Smoke Test on google/gemma-4-12B ==="
python3 /content/colab_train_lora.py \
  --base-model google/gemma-4-12B \
  --train-jsonl /content/smoke_train.jsonl \
  --val-jsonl /content/smoke_val.jsonl \
  --output-dir /content/out_smoke \
  --style prl \
  --max-steps 20 \
  --batch-size "${BS}" \
  --grad-accum "${GA}" \
  --max-seq-len "${MAXLEN}" \
  --smoke-gen-samples 3 \
  ${EXTRA_FLAGS}

echo "=== [4/5] Verifying llama.cpp convert_lora_to_gguf.py ==="
if [ ! -d /content/llama.cpp ]; then
  git clone --depth=1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
fi
python3 /content/llama.cpp/convert_lora_to_gguf.py \
  /content/out_smoke/adapter \
  --base-model-id google/gemma-4-12B \
  --outfile /content/out_smoke/asr-gemma4-smoke-f16.gguf \
  --outtype f16
ls -lh /content/out_smoke/asr-gemma4-smoke-f16.gguf

echo "=== [5/5] Smoke Test Complete ==="
cat /content/out_smoke/smoke_generations.json
