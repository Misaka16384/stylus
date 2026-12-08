#!/usr/bin/env python3
"""Stage-2 Length-Normalized DPO + NLL Anchor (RPO) Trainer for Gemma-4-12B LoRA on L4 (24GB).

Memory-optimal 2-phase design (100% compatible with transformers>=5.x & Gemma4UnifiedForConditionalGeneration):
  Phase A: Precompute exact per-token mean reference log-probs under the frozen Stage-1 LoRA
           (`torch.no_grad()`), eliminating the need to hold a second 12B reference model in VRAM.
  Phase B: Fine-tune the Stage-1 LoRA directly with length-normalized DPO + SFT NLL anchor (RPO):
             L = -log sigmoid(beta * ((l_theta(w) - l_ref(w)) - (l_theta(l) - l_ref(l))))
                 + lambda_sft * (-l_theta(w))
           where `l(y)` is mean per-token log-probability over completion tokens ONLY (prompt masked).
           Saves best validation reward-accuracy/loss checkpoint and SHA256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from colab_train_lora import load_base_model, sha256_file


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_pair_side(tokenizer, prompt: str, completion: str, max_seq_len: int) -> tuple[list[int], list[int]]:
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    c_ids = tokenizer.encode(completion, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        c_ids = c_ids + [tokenizer.eos_token_id]
    input_ids = (p_ids + c_ids)[:max_seq_len]
    prompt_len = min(len(p_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return input_ids, labels


def mean_completion_logp(model, input_ids: list[int], labels: list[int], device) -> tuple:
    """Compute exact per-token mean log-prob on unmasked completion tokens only."""
    import torch
    import torch.nn.functional as F

    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
    attn_t = torch.ones_like(ids_t)

    out = model(input_ids=ids_t, attention_mask=attn_t, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    shift_labels = lbl_t[:, 1:]
    mask = shift_labels != -100
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 0

    safe_labels = shift_labels.clamp(min=0)
    log_probs = F.log_softmax(logits, dim=-1)
    tok_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    mean_lp = (tok_logp * mask).sum() / n_tok
    return mean_lp, n_tok


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR Stage-2 Length-Normalized DPO + NLL (RPO) Trainer")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--stage1-adapter", type=Path, required=True)
    parser.add_argument("--pairs-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--beta", type=float, default=2.0, help="Length-normalized DPO temperature (2.0 ≈ 0.1/tok-sum)")
    parser.add_argument("--lambda-sft", type=float, default=0.15, help="RPO NLL anchor weight on chosen human gold")
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import bitsandbytes as bnb
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_pairs = load_jsonl(args.pairs_jsonl)
    encoded_pairs = []
    for rec in raw_pairs:
        c_ids, c_lbl = encode_pair_side(tokenizer, rec["prompt"], rec["chosen"], args.max_seq_len)
        r_ids, r_lbl = encode_pair_side(tokenizer, rec["prompt"], rec["rejected"], args.max_seq_len)
        if sum(1 for x in c_lbl if x != -100) < 5 or sum(1 for x in r_lbl if x != -100) < 5:
            continue
        encoded_pairs.append(
            {
                "paragraph_id": rec["paragraph_id"],
                "category": rec.get("category", ""),
                "c_ids": c_ids,
                "c_lbl": c_lbl,
                "r_ids": r_ids,
                "r_lbl": r_lbl,
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(encoded_pairs)
    n_val = max(12, int(round(len(encoded_pairs) * args.val_frac)))
    val_pairs = encoded_pairs[:n_val]
    train_pairs = encoded_pairs[n_val:]
    print(f"[dpo:{args.style}] Encoded {len(encoded_pairs)} pairs -> train={len(train_pairs)}, val={len(val_pairs)}", flush=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        if args.load_in_4bit
        else None
    )

    base_model = load_base_model(args.base_model, quant_cfg=quant_cfg, dtype=compute_dtype, attn_impl="sdpa")
    if hasattr(base_model.config, "use_cache"):
        base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config") and hasattr(base_model.config.text_config, "use_cache"):
        base_model.config.text_config.use_cache = False

    if args.load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model = PeftModel.from_pretrained(base_model, str(args.stage1_adapter), is_trainable=True)
    # Disable LoRA dropout during short Stage-2 DPO so no-grad margin & grad passes are exact and stable
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.print_trainable_parameters()
    lora_names = [n for n, _ in model.named_parameters() if "lora_" in n]
    assert len(lora_names) > 0, "No trainable LoRA parameters loaded!"
    print(f"[dpo:{args.style}] Loaded {len(lora_names)} trainable LoRA tensors from {args.stage1_adapter}", flush=True)
    device = next(model.parameters()).device

    # Phase A: Precompute reference log-probs under frozen Stage-1 LoRA
    print(f"[dpo:{args.style}] Phase A: Precomputing reference mean log-probs on {len(encoded_pairs)} pairs...", flush=True)
    model.eval()
    t_ref = time.time()
    with torch.no_grad():
        for idx, item in enumerate(encoded_pairs):
            ref_c, _ = mean_completion_logp(model, item["c_ids"], item["c_lbl"], device)
            ref_r, _ = mean_completion_logp(model, item["r_ids"], item["r_lbl"], device)
            item["ref_c"] = float(ref_c.item())
            item["ref_r"] = float(ref_r.item())
            if (idx + 1) % 60 == 0 or (idx + 1) == len(encoded_pairs):
                print(f"[dpo:{args.style}] ref precompute {idx + 1}/{len(encoded_pairs)} ({time.time() - t_ref:.1f}s)", flush=True)

    def evaluate_dpo(split: list[dict]) -> dict:
        model.eval()
        losses, margins, accs, nlls_c, nlls_r = [], [], [], [], []
        with torch.no_grad():
            for item in split:
                lp_c, _ = mean_completion_logp(model, item["c_ids"], item["c_lbl"], device)
                lp_r, _ = mean_completion_logp(model, item["r_ids"], item["r_lbl"], device)
                r_c = lp_c.item() - item["ref_c"]
                r_r = lp_r.item() - item["ref_r"]
                margin = args.beta * (r_c - r_r)
                dpo_l = -math.log(max(1e-12, 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin))))))
                nll_c = -lp_c.item()
                nll_r = -lp_r.item()
                losses.append(dpo_l + args.lambda_sft * nll_c)
                margins.append(margin)
                accs.append(1.0 if r_c > r_r else 0.0)
                nlls_c.append(nll_c)
                nlls_r.append(nll_r)
        return {
            "val_loss": round(sum(losses) / max(len(losses), 1), 4),
            "val_margin": round(sum(margins) / max(len(margins), 1), 4),
            "val_reward_acc": round(sum(accs) / max(len(accs), 1), 4),
            "val_chosen_nll": round(sum(nlls_c) / max(len(nlls_c), 1), 4),
            "val_rejected_nll": round(sum(nlls_r) / max(len(nlls_r), 1), 4),
        }

    # Baseline eval at step 0 (Stage-1 reference has margin=0.0)
    init_eval = evaluate_dpo(val_pairs)
    print(f"[dpo:{args.style}] Step 0 eval (Stage-1 init): {init_eval}", flush=True)

    # Phase B: Trainable Stage-2 LoRA DPO+RPO loop (exact single-graph chain-rule backward)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = (
        bnb.optim.PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
        if args.load_in_4bit
        else torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    )

    total_examples = int(round(len(train_pairs) * args.epochs))
    total_opt_steps = max(1, math.ceil(total_examples / args.grad_accum))
    warmup_steps = max(2, int(round(total_opt_steps * 0.10)))
    eval_every = max(6, total_opt_steps // 4)
    print(
        f"[dpo:{args.style}] Phase B: total_examples={total_examples}, opt_steps={total_opt_steps}, "
        f"warmup={warmup_steps}, eval_every={eval_every}, lr={args.lr}, beta={args.beta}, lambda_sft={args.lambda_sft}",
        flush=True,
    )

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best_score = -1e9
    best_eval = dict(init_eval)
    adapter_dir = args.output_dir / "adapter"
    log_history: list[dict] = [{"step": 0, **init_eval}]

    opt_step = 0
    seen_examples = 0
    acc_loss = acc_dpo = acc_nll = acc_margin = acc_win = 0.0
    acc_cnt = 0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    while seen_examples < total_examples:
        order = list(train_pairs)
        rng.shuffle(order)
        for item in order:
            if seen_examples >= total_examples:
                break
            # Exact single-graph DPO+RPO backward:
            # 1) Evaluate scalar log-probs under no_grad (dropout=0 => exact match with grad passes)
            with torch.no_grad():
                lp_c_val, _ = mean_completion_logp(model, item["c_ids"], item["c_lbl"], device)
                lp_r_val, _ = mean_completion_logp(model, item["r_ids"], item["r_lbl"], device)
                r_c_f = float(lp_c_val.item()) - item["ref_c"]
                r_r_f = float(lp_r_val.item()) - item["ref_r"]
                m_f = args.beta * (r_c_f - r_r_f)
                m_clamped = max(-30.0, min(30.0, m_f))
                sig_neg_m = 1.0 / (1.0 + math.exp(m_clamped))  # sigmoid(-m)
                dpo_l_f = math.log1p(math.exp(-m_clamped)) if m_clamped >= 0.0 else (-m_clamped + math.log1p(math.exp(m_clamped)))
                nll_c_f = -float(lp_c_val.item())
                total_l_f = dpo_l_f + args.lambda_sft * nll_c_f

            # 2) Chosen backward ONLY (frees activation graph immediately!)
            coeff_c = -(args.beta * sig_neg_m + args.lambda_sft) / float(args.grad_accum)
            lp_c, _ = mean_completion_logp(model, item["c_ids"], item["c_lbl"], device)
            (coeff_c * lp_c).backward()
            del lp_c

            # 3) Rejected backward ONLY (frees activation graph immediately!)
            coeff_r = (args.beta * sig_neg_m) / float(args.grad_accum)
            lp_r, _ = mean_completion_logp(model, item["r_ids"], item["r_lbl"], device)
            (coeff_r * lp_r).backward()
            del lp_r

            acc_loss += total_l_f
            acc_dpo += dpo_l_f
            acc_nll += nll_c_f
            acc_margin += m_f
            acc_win += 1.0 if (r_c_f > r_r_f) else 0.0
            acc_cnt += 1
            seen_examples += 1

            if acc_cnt == args.grad_accum or seen_examples == total_examples:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                cur_lr = lr_at(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                rec_log = {
                    "step": opt_step,
                    "epoch": round(seen_examples / max(len(train_pairs), 1), 3),
                    "lr": round(cur_lr, 8),
                    "grad_norm": round(grad_norm, 3),
                    "loss": round(acc_loss / acc_cnt, 4),
                    "dpo_loss": round(acc_dpo / acc_cnt, 4),
                    "chosen_nll": round(acc_nll / acc_cnt, 4),
                    "margin": round(acc_margin / acc_cnt, 4),
                    "train_reward_acc": round(acc_win / acc_cnt, 4),
                }
                log_history.append(rec_log)
                if opt_step % 3 == 0 or opt_step == total_opt_steps:
                    print(f"[dpo:{args.style}] step {opt_step}/{total_opt_steps}: {rec_log}", flush=True)

                acc_loss = acc_dpo = acc_nll = acc_margin = acc_win = 0.0
                acc_cnt = 0

                if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                    ev = evaluate_dpo(val_pairs)
                    log_history.append({"step": opt_step, **ev})
                    # Composite selection: prefer higher reward_acc and lower val_loss without NLL degradation
                    nll_drift = max(0.0, ev["val_chosen_nll"] - init_eval["val_chosen_nll"] - 0.04)
                    score = ev["val_reward_acc"] - 0.5 * ev["val_loss"] - 2.0 * nll_drift
                    print(f"[dpo:{args.style}] EVAL step {opt_step}: {ev} (score={score:.4f})", flush=True)
                    if score > best_score:
                        best_score = score
                        best_eval = {"step": opt_step, **ev}
                        model.save_pretrained(adapter_dir)
                        tokenizer.save_pretrained(adapter_dir)
                        print(f"[dpo:{args.style}] Saved NEW BEST adapter at step {opt_step} -> {adapter_dir}", flush=True)
                    model.train()

    if not adapter_dir.exists():
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

    checksums = {
        str(p.relative_to(adapter_dir)): sha256_file(p)
        for p in sorted(adapter_dir.rglob("*"))
        if p.is_file()
    }
    summary = {
        "stage": "stage2_dpo_rpo",
        "style": args.style,
        "base_model": args.base_model,
        "stage1_adapter": str(args.stage1_adapter),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "beta": args.beta,
        "lambda_sft": args.lambda_sft,
        "lr": args.lr,
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "init_eval": init_eval,
        "best_eval": best_eval,
        "elapsed_seconds": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "log_history": log_history,
        "adapter_sha256": checksums,
    }
    (args.output_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
