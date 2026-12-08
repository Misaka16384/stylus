#!/usr/bin/env python3
"""Colab GPU LoRA SFT training driver (Stage 1) with strict output-only loss masking.

Designed for `colab` L4 (20-step smoke test) and A100 (full bf16 Stage 1).
Key design guarantees:
1. Strict output-only cross-entropy loss: prompt tokens (`<|style:...|> ... ### PARAGRAPH\\n`)
   are masked with label `-100` so gradients train purely on target human journal prose.
2. Safe LoRA target modules (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`)
   restricted to text/language-model layers with frozen embeddings — 100% compatible with
   `llama.cpp/convert_lora_to_gguf.py` across Gemma 4 Unified Base, Qwen3.5 Base, Qwen3 Base, etc.
3. Supports both text-only CausalLMs (`AutoModelForCausalLM`) and unified multimodal checkpoints
   like `google/gemma-4-12B` (`Gemma4UnifiedForConditionalGeneration` via `AutoModelForMultimodalLM`).
4. Saves adapter weights, training metrics JSON, optional post-train smoke generations, and
   SHA256 checksums for verified retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import time
from pathlib import Path


SAFE_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_base_model(model_id: str, *, quant_cfg, dtype, attn_impl: str | None = None):
    """Load either a text CausalLM or a unified MultimodalLM (e.g. google/gemma-4-12B)."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_multimodal = any(
        ("ConditionalGeneration" in a or "Multimodal" in a or "Gemma4" in a) for a in archs
    ) or str(getattr(cfg, "model_type", "")).startswith("gemma4")

    kwargs: dict = {"device_map": "auto"}
    if quant_cfg is not None:
        kwargs["quantization_config"] = quant_cfg
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    def _from_pretrained(cls):
        sig = inspect.signature(cls.from_pretrained)
        call_kwargs = dict(kwargs)
        if "dtype" in sig.parameters:
            call_kwargs["dtype"] = dtype
        else:
            call_kwargs["torch_dtype"] = dtype
        return cls.from_pretrained(model_id, **call_kwargs)

    loader_cls = AutoModelForCausalLM
    if is_multimodal:
        for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            if hasattr(transformers, name):
                loader_cls = getattr(transformers, name)
                break
    try:
        model = _from_pretrained(loader_cls)
        print(f"[train] Loaded {model_id} with {loader_cls.__name__} (class={type(model).__name__})")
        return model
    except Exception as first_err:
        if loader_cls is AutoModelForCausalLM:
            for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
                if hasattr(transformers, name):
                    alt = getattr(transformers, name)
                    print(f"[train] AutoModelForCausalLM failed ({first_err}); retrying with {name}")
                    model = _from_pretrained(alt)
                    print(f"[train] Loaded {model_id} with {name} (class={type(model).__name__})")
                    return model
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR Stage 1 LoRA SFT Trainer (Output-Only Loss)")
    parser.add_argument("--base-model", required=True, help="HF model ID (e.g. google/gemma-4-12B)")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--style", required=True, help="Style label for metadata (prl | prb_prx)")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--epochs", type=float, default=2.5)
    parser.add_argument("--max-steps", type=int, default=-1, help="Set e.g. 20 for L4 smoke test")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--eval-steps", type=int, default=0, help="Override eval/save cadence (0 = auto)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable QLoRA 4-bit base weights")
    parser.add_argument("--attn-implementation", default="sdpa", help="sdpa | flash_attention_2 | eager")
    parser.add_argument("--smoke-gen-samples", type=int, default=3, help="Generate N val samples post-train")
    parser.add_argument("--init-adapter", type=Path, default=None, help="Optional existing LoRA adapter dir to continue SFT from")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tokenize_pair(example: dict) -> dict:
        prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=True)
        comp_ids = tokenizer.encode(example["completion"], add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            comp_ids = comp_ids + [tokenizer.eos_token_id]

        input_ids = (prompt_ids + comp_ids)[: args.max_seq_len]
        # Mask prompt tokens with -100 so loss is strictly output-only
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)
    train_ds = Dataset.from_list(train_rows).map(tokenize_pair, remove_columns=list(train_rows[0].keys()))
    val_ds = Dataset.from_list(val_rows).map(tokenize_pair, remove_columns=list(val_rows[0].keys()))

    # Verify output-only loss masking on sample 0 before touching GPU memory
    sample0 = train_ds[0]
    masked_cnt = sum(1 for x in sample0["labels"] if x == -100)
    unmasked_cnt = sum(1 for x in sample0["labels"] if x != -100)
    assert masked_cnt > 0 and unmasked_cnt > 0, (
        f"Invalid output-only mask on sample 0: masked={masked_cnt}, unmasked={unmasked_cnt}"
    )
    seq_lens = [len(x["input_ids"]) for x in train_ds]
    print(
        f"[train] Verified output-only loss mask on sample 0: prompt_masked={masked_cnt}, "
        f"target_loss={unmasked_cnt} | train={len(train_ds)} val={len(val_ds)} "
        f"seq_len(median={sorted(seq_lens)[len(seq_lens)//2]}, max={max(seq_lens)})"
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[train] Precision mode: {'bf16' if use_bf16 else 'fp16 (Turing/T4 fallback)'} | load_in_4bit={args.load_in_4bit}")

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = load_base_model(
        args.base_model,
        quant_cfg=quant_cfg,
        dtype=compute_dtype,
        attn_impl=args.attn_implementation or None,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        print(f"[train] Continuing SFT from existing LoRA adapter: {args.init_adapter}")
    else:
        # Freeze any non-text multimodal embedders explicitly and attach LoRA ONLY to language layers
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=SAFE_LORA_TARGETS,
            exclude_modules=["vision_embedder", "embed_vision", "embed_audio", "vision_tower", "audio_tower", "multi_modal_projector"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Verify matched LoRA modules are strictly inside language model layers
    lora_names = [n for n, _ in model.named_parameters() if "lora_" in n]
    bad_lora = [n for n in lora_names if any(bad in n.lower() for bad in ("vision", "audio", "embed_tokens", "lm_head"))]
    assert not bad_lora, f"Unexpected non-LM LoRA params: {bad_lora[:5]}"
    print(f"[train] Verified {len(lora_names)} LoRA parameter tensors (sample: {lora_names[:4]})")

    def collate_fn(features: list[dict]) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [pad_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    eff_batch = args.batch_size * args.grad_accum
    est_total_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, math.ceil((len(train_ds) * args.epochs) / eff_batch))
    )
    warmup_steps = max(2, int(round(est_total_steps * 0.06)))
    eval_steps = args.eval_steps if args.eval_steps > 0 else (10 if args.max_steps > 0 else max(25, est_total_steps // 5))

    ta_kwargs: dict = dict(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        bf16=use_bf16,
        fp16=(not use_bf16 and torch.cuda.is_available()),
        max_grad_norm=1.0,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=(args.max_steps <= 0),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    # Filter to valid TrainingArguments parameters for cross-version safety
    ta_sig = inspect.signature(TrainingArguments.__init__)
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_sig.parameters}
    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    adapter_dir = args.output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # Optional quick post-train generation sanity check
    smoke_generations: list[dict] = []
    if args.smoke_gen_samples > 0 and val_rows:
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
            model.config.text_config.use_cache = True
        tokenizer.padding_side = "left"
        for row in val_rows[: args.smoke_gen_samples]:
            enc = tokenizer(row["prompt"], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=384,
                    do_sample=True,
                    temperature=0.65,
                    top_p=0.90,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            gen_text = tokenizer.decode(out_ids[0][enc["input_ids"].shape[-1] :], skip_special_tokens=True)
            smoke_generations.append(
                {
                    "paragraph_id": row.get("paragraph_id", ""),
                    "section_role": row.get("section_role", ""),
                    "prompt_variant": row.get("prompt_variant", ""),
                    "generated_raw": gen_text,
                    "target_completion": row["completion"],
                }
            )
        (args.output_dir / "smoke_generations.json").write_text(
            json.dumps(smoke_generations, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Record provenance & checksums
    checksums = {
        str(p.relative_to(adapter_dir)): sha256_file(p)
        for p in sorted(adapter_dir.rglob("*"))
        if p.is_file()
    }
    summary = {
        "style": args.style,
        "base_model": args.base_model,
        "model_class": type(model.base_model.model).__name__,
        "load_in_4bit": args.load_in_4bit,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_param_tensors": len(lora_names),
        "lr": args.lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "elapsed_seconds": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
        "adapter_sha256": checksums,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
