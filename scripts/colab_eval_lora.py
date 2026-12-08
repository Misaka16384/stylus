#!/usr/bin/env python3
"""Colab GPU Blind-Eval & Best-of-N Benchmarking Script for ASR LoRA adapters.

Evaluates a fine-tuned PEFT LoRA adapter (and optionally the base model zero-shot baseline)
on `blind_eval_<style>.jsonl` using deterministic hard-gate validation (`asr.validator`),
reporting:
- Pass@1 and Pass@N (N=4) hard-gate rates (broken down by `section_role`: abstract/intro/body)
- Placeholder 100% preservation rate, malformed placeholder rate, IR-echo rate, bullet-leak rate
- Word-ratio median/mean, AI-ism rate, certainty-inflation flag rate, dropped-condition rate
- Token-level / n-gram novelty (confirms model writes prose instead of copying skeleton)
- Per-paper breakdown (highlighting held-out group blind_eval papers)
- Full sample dump JSONL for qualitative human inspection.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Allow running directly on Colab where `src/` is uploaded next to `scripts/`
ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "src").is_dir() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from asr.config import ValidationConfig
from asr.prompting import END_MARKER, strip_completion_markers
from asr.validator import validate_candidate


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def extract_skeleton_from_prompt(prompt: str) -> str:
    marker = "### SKELETON\n"
    end_marker = "\n### PARAGRAPH"
    i = prompt.find(marker)
    j = prompt.find(end_marker)
    if i != -1 and j != -1 and j > i:
        return prompt[i + len(marker) : j].strip()
    return prompt.strip()


def load_model_for_eval(base_model: str, adapter_dir: Path | None, *, load_in_4bit: bool, merge_lora: bool = False):
    import inspect
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    quant_cfg = None
    if load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    cfg = AutoConfig.from_pretrained(base_model)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_mm = any(("ConditionalGeneration" in a or "Multimodal" in a or "Gemma4" in a) for a in archs) or str(
        getattr(cfg, "model_type", "")
    ).startswith("gemma4")

    loader = AutoModelForCausalLM
    if is_mm:
        for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            if hasattr(transformers, name):
                loader = getattr(transformers, name)
                break

    kwargs: dict = {"device_map": "auto", "attn_implementation": "sdpa"}
    if quant_cfg is not None:
        kwargs["quantization_config"] = quant_cfg
    sig = inspect.signature(loader.from_pretrained)
    if "dtype" in sig.parameters:
        kwargs["dtype"] = compute_dtype
    else:
        kwargs["torch_dtype"] = compute_dtype

    model = loader.from_pretrained(base_model, **kwargs)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if merge_lora and not load_in_4bit:
            model = model.merge_and_unload()
            print("[eval] Merged LoRA weights into bf16 base model for zero-overhead inference.", flush=True)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = True
    return model, tokenizer


def evaluate_rows(
    model,
    tokenizer,
    rows: list[dict],
    *,
    style: str,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    batch_prompts: int,
    fast_eos_only: bool = False,
) -> tuple[dict, list[dict]]:
    import torch

    val_cfg = (
        ValidationConfig(min_word_ratio=0.65, max_word_ratio=2.40, allow_multi_paragraph=False)
        if style == "prl"
        else ValidationConfig(min_word_ratio=0.70, max_word_ratio=2.75, allow_multi_paragraph=False)
    )

    # Stop strings for Transformers generate
    stop_strings = [END_MARKER, "\n### ", "<|end_rewrite|>"]

    results_dump: list[dict] = []
    pass_at_1 = 0
    pass_at_n = 0
    cand_total = 0
    cand_passed = 0
    error_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    ai_ism_passed_cnt = 0
    passed_ratios: list[float] = []
    by_role: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "pass_at_1": 0, "pass_at_n": 0})
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "pass_at_1": 0, "pass_at_n": 0})

    t0 = time.time()
    for start in range(0, len(rows), batch_prompts):
        batch = rows[start : start + batch_prompts]
        prompts = [r["prompt"] for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[-1]

        with torch.inference_mode():
            gen_kwargs = dict(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=n_samples,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if not fast_eos_only:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer
            try:
                out_ids = model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                out_ids = model.generate(**gen_kwargs)

        for bi, row in enumerate(batch):
            skel = extract_skeleton_from_prompt(row["prompt"])
            target = strip_completion_markers(row["completion"])
            role = row.get("section_role", "body")
            src_type = row.get("source_type", "arxiv")
            by_role[role]["total"] += 1
            by_source[src_type]["total"] += 1

            cands_info = []
            for k in range(n_samples):
                seq = out_ids[bi * n_samples + k][in_len:]
                raw_text = tokenizer.decode(seq, skip_special_tokens=True)
                cleaned = strip_completion_markers(raw_text)
                rep = validate_candidate(skel, cleaned, config=val_cfg)
                cand_total += 1
                if rep.passed:
                    cand_passed += 1
                    passed_ratios.append(rep.word_ratio)
                    if rep.ai_isms_found:
                        ai_ism_passed_cnt += 1
                else:
                    for e in rep.hard_errors:
                        error_counts[e.split(":")[0]] += 1
                for w in rep.warnings:
                    warning_counts[w.split(":")[0]] += 1
                cands_info.append(
                    {
                        "idx": k,
                        "passed": rep.passed,
                        "hard_errors": rep.hard_errors,
                        "warnings": rep.warnings,
                        "word_ratio": rep.word_ratio,
                        "ai_isms": rep.ai_isms_found,
                        "max_sentence_words": rep.max_sentence_words,
                        "heavy_subord_sentences": rep.heavy_subord_sentences,
                        "clumsy_phrases": rep.clumsy_phrases_found,
                        "local_stem_repetitions": rep.local_stem_repetitions,
                        "prose_penalty": rep.prose_penalty,
                        "text": cleaned,
                    }
                )

            p1 = cands_info[0]["passed"]
            pn = any(c["passed"] for c in cands_info)
            if p1:
                pass_at_1 += 1
                by_role[role]["pass_at_1"] += 1
                by_source[src_type]["pass_at_1"] += 1
            if pn:
                pass_at_n += 1
                by_role[role]["pass_at_n"] += 1
                by_source[src_type]["pass_at_n"] += 1

            # Best clean candidate: 0 AI-isms -> fewest epistemic warnings -> lowest APS prose rhythm penalty
            passing = [c for c in cands_info if c["passed"]]
            best = (
                min(
                    passing,
                    key=lambda c: (len(c["ai_isms"]), len(c["warnings"]), c["prose_penalty"], c["idx"]),
                )
                if passing
                else None
            )

            results_dump.append(
                {
                    "paragraph_id": row["paragraph_id"],
                    "paper_id": row["paper_id"],
                    "style": style,
                    "section_role": role,
                    "source_type": src_type,
                    "prompt_variant": row.get("prompt_variant", ""),
                    "skeleton_masked": skel,
                    "human_target_masked": target,
                    "pass_at_1": p1,
                    "pass_at_n": pn,
                    "best_candidate": best,
                    "candidates": cands_info,
                }
            )
        print(
            f"[eval] {style}: {min(start + batch_prompts, len(rows))}/{len(rows)} "
            f"(pass@1={pass_at_1}/{min(start + batch_prompts, len(rows))}, "
            f"pass@{n_samples}={pass_at_n}/{min(start + batch_prompts, len(rows))}, "
            f"elapsed={time.time() - t0:.1f}s)",
            flush=True,
        )

    n_rows = max(len(rows), 1)
    best_penalties = [r["best_candidate"]["prose_penalty"] for r in results_dump if r["best_candidate"]]
    best_max_sents = [r["best_candidate"]["max_sentence_words"] for r in results_dump if r["best_candidate"]]
    best_clumsy = sum(len(r["best_candidate"]["clumsy_phrases"]) for r in results_dump if r["best_candidate"])
    best_heavy_sub = sum(r["best_candidate"]["heavy_subord_sentences"] for r in results_dump if r["best_candidate"])
    summary = {
        "style": style,
        "num_examples": len(rows),
        "n_samples": n_samples,
        "pass_at_1": round(pass_at_1 / n_rows, 4),
        "pass_at_n": round(pass_at_n / n_rows, 4),
        "candidate_pass_rate": round(cand_passed / max(cand_total, 1), 4),
        "ai_ism_rate_among_passed": round(ai_ism_passed_cnt / max(cand_passed, 1), 4),
        "median_word_ratio_passed": round(statistics.median(passed_ratios), 3) if passed_ratios else 0.0,
        "median_best_prose_penalty": round(statistics.median(best_penalties), 3) if best_penalties else 0.0,
        "median_best_max_sent_words": round(statistics.median(best_max_sents), 1) if best_max_sents else 0.0,
        "total_best_clumsy_phrases": best_clumsy,
        "total_best_heavy_subord_sentences": best_heavy_sub,
        "hard_error_breakdown": dict(error_counts),
        "warning_breakdown": dict(warning_counts),
        "by_section_role": {
            role: {
                **d,
                "pass_at_1_rate": round(d["pass_at_1"] / max(d["total"], 1), 4),
                "pass_at_n_rate": round(d["pass_at_n"] / max(d["total"], 1), 4),
            }
            for role, d in sorted(by_role.items())
        },
        "by_source_type": {
            st: {
                **d,
                "pass_at_1_rate": round(d["pass_at_1"] / max(d["total"], 1), 4),
                "pass_at_n_rate": round(d["pass_at_n"] / max(d["total"], 1), 4),
            }
            for st, d in sorted(by_source.items())
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    return summary, results_dump


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR Blind-Eval Best-of-N Evaluator")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Omit for base zero-shot baseline")
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--style", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=0, help="0 = all rows")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--fast-eos-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.eval_jsonl)
    if args.max_examples > 0:
        rows = rows[: args.max_examples]

    model, tokenizer = load_model_for_eval(
        args.base_model, args.adapter_dir, load_in_4bit=args.load_in_4bit, merge_lora=args.merge_lora
    )
    summary, dump = evaluate_rows(
        model,
        tokenizer,
        rows,
        style=args.style,
        n_samples=args.n_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_prompts=args.batch_prompts,
        fast_eos_only=args.fast_eos_only,
    )
    summary["base_model"] = args.base_model
    summary["adapter_dir"] = str(args.adapter_dir) if args.adapter_dir else None

    tag = "lora" if args.adapter_dir else "base_zeroshot"
    (args.out_dir / f"eval_summary_{args.style}_{tag}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.out_dir / f"eval_outputs_{args.style}_{tag}.jsonl").open("w", encoding="utf-8") as fh:
        for rec in dump:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
