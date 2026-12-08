#!/usr/bin/env python3
"""Sample diverse N=6 on-policy candidate pools on Colab GPU for RLAIF Reader-Fluency DPO v3.

Unlike regex-only mining (DPO v2), this script saves ALL N=6 on-policy candidates per prompt
along with deterministic hard-gate validation metadata so that an external Reader-Fluency LLM
Judge can select the most effortless, natural-flowing human candidate vs the stiffest / most
bureaucratic / flawed candidate (100% on-policy, zero off-policy likelihood displacement).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from asr.config import ValidationConfig  # noqa: E402
from asr.prompting import END_MARKER, strip_completion_markers  # noqa: E402
from asr.validator import validate_candidate  # noqa: E402
from colab_train_lora import load_base_model, load_jsonl  # noqa: E402


def extract_skeleton_from_prompt(prompt: str) -> str:
    marker = "### SKELETON\n"
    end_marker = "\n### PARAGRAPH"
    i = prompt.find(marker)
    j = prompt.find(end_marker)
    if i == -1 or j == -1:
        return prompt.strip()
    return prompt[i + len(marker) : j].strip()


def select_stratified_fluency_prompts(rows: list[dict], max_prompts: int, seed: int) -> list[dict]:
    """Stratify prompts emphasizing intro/abstract + held-out group papers where discourse flow matters most."""
    rng = random.Random(seed)
    # Shuffle deterministically within buckets
    groups: dict[str, list[dict]] = {
        "group_all": [],
        "abstract": [],
        "intro": [],
        "body": [],
    }
    for r in rows:
        if r.get("source_type") == "group":
            groups["group_all"].append(r)
        elif r.get("section_role") == "abstract":
            groups["abstract"].append(r)
        elif r.get("section_role") == "intro":
            groups["intro"].append(r)
        else:
            groups["body"].append(r)

    for v in groups.values():
        rng.shuffle(v)

    # Target quotas for max_prompts=180: ~35 group, ~30 non-group abstract, ~65 non-group intro, ~50 non-group body
    q_group = min(len(groups["group_all"]), max(20, int(max_prompts * 0.20)))
    q_abs = min(len(groups["abstract"]), max(20, int(max_prompts * 0.17)))
    q_intro = min(len(groups["intro"]), max(40, int(max_prompts * 0.36)))
    q_body = max(0, max_prompts - q_group - q_abs - q_intro)

    picked = (
        groups["group_all"][:q_group]
        + groups["abstract"][:q_abs]
        + groups["intro"][:q_intro]
        + groups["body"][:q_body]
    )
    # Top up if any bucket ran short
    seen = {r["paragraph_id"] for r in picked}
    leftovers = [r for r in rows if r["paragraph_id"] not in seen]
    rng.shuffle(leftovers)
    while len(picked) < min(max_prompts, len(rows)) and leftovers:
        picked.append(leftovers.pop())

    rng.shuffle(picked)
    return picked[:max_prompts]


def select_v37_targeted_prompts(rows: list[dict], max_prompts: int, seed: int) -> list[dict]:
    """Stratify unused train prompts for v3.7 Pure Readability RLAIF:
    - ~35% dense multi-placeholder + [CONDITIONS] (targets trailing condition placeholder drops)
    - ~35% coined-compound / hyphen-rich & symbol-definition dense (targets unpacking & inline defs)
    - ~30% abstract / intro / group discourse-flow (preserves crisp openings & voice)
    """
    import re
    from asr.masker import PLACEHOLDER_RE
    from asr.mentor_lint import find_coined_compounds

    rng = random.Random(seed)
    dense_cond: list[dict] = []
    compound_def: list[dict] = []
    discourse: list[dict] = []
    other: list[dict] = []

    def_cue_re = re.compile(r"\b(?:where|denotes?|defined|called|termed|let)\b", re.IGNORECASE)

    for r in rows:
        skel = extract_skeleton_from_prompt(r["prompt"])
        n_ph = len(PLACEHOLDER_RE.findall(skel))
        has_cond = "[CONDITIONS]" in skel
        prose = PLACEHOLDER_RE.sub(" PH ", skel)
        coined = find_coined_compounds(prose)
        has_def = bool(def_cue_re.search(prose))

        if n_ph >= 9 and has_cond:
            dense_cond.append(r)
        elif len(coined) >= 2 or (has_def and n_ph >= 5):
            compound_def.append(r)
        elif r.get("source_type") == "group" or r.get("section_role") in ("abstract", "intro"):
            discourse.append(r)
        else:
            other.append(r)

    for bucket in (dense_cond, compound_def, discourse, other):
        rng.shuffle(bucket)

    q_dense = min(len(dense_cond), int(round(max_prompts * 0.35)))
    q_comp = min(len(compound_def), int(round(max_prompts * 0.35)))
    q_disc = min(len(discourse), max(0, max_prompts - q_dense - q_comp))

    picked = dense_cond[:q_dense] + compound_def[:q_comp] + discourse[:q_disc]
    seen = {r["paragraph_id"] for r in picked}
    leftovers = [r for r in rows if r["paragraph_id"] not in seen]
    rng.shuffle(leftovers)
    while len(picked) < min(max_prompts, len(rows)) and leftovers:
        picked.append(leftovers.pop())

    rng.shuffle(picked)
    return picked[:max_prompts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample diverse N=6 on-policy candidate pool for RLAIF DPO v3")
    parser.add_argument("--base-model", default="google/gemma-4-12B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--style", required=True, choices=["prl", "prb_prx"])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=180)
    parser.add_argument("--n-samples", type=int, default=6)
    parser.add_argument("--batch-prompts", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--merge-lora", action="store_true", help="Merge LoRA into bf16 base weights for faster inference")
    parser.add_argument("--fast-eos-only", action="store_true", help="Skip per-token CPU stop_strings decoding and rely on trained EOS token")
    parser.add_argument("--strategy", choices=["default", "v37_targeted"], default="default")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--exclude-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Optional JSONL file(s) whose paragraph_id entries will be excluded (for disjoint iterative RLAIF).",
    )
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    torch.manual_seed(args.seed)
    all_rows = load_jsonl(args.train_jsonl)
    excluded_ids: set[str] = set()
    for ex_path in args.exclude_jsonl:
        if ex_path.exists():
            for rec in load_jsonl(ex_path):
                if "paragraph_id" in rec:
                    excluded_ids.add(rec["paragraph_id"])
    if excluded_ids:
        before_n = len(all_rows)
        all_rows = [r for r in all_rows if r.get("paragraph_id") not in excluded_ids]
        print(
            f"[v3-pool:{args.style}] Excluded {before_n - len(all_rows)} previously sampled prompts "
            f"({len(all_rows)} unused training prompts remaining)",
            flush=True,
        )
    if args.strategy == "v37_targeted":
        rows = select_v37_targeted_prompts(all_rows, args.max_prompts, args.seed)
    else:
        rows = select_stratified_fluency_prompts(all_rows, args.max_prompts, args.seed)
    # Sort by prompt length to minimize left-padding waste inside batches
    rows.sort(key=lambda r: len(r["prompt"]))
    print(
        f"[v3-pool:{args.style}] Selected {len(rows)}/{len(all_rows)} prompts (strategy={args.strategy}, N={args.n_samples}, T={args.temperature}, "
        f"bp={args.batch_prompts}, 4bit={args.load_in_4bit}, merge={args.merge_lora}, fast_eos={args.fast_eos_only}) | "
        f"roles={dict(Counter(r.get('section_role') for r in rows))} | "
        f"sources={dict(Counter(r.get('source_type') for r in rows))}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = load_base_model(args.base_model, quant_cfg=quant_cfg, dtype=compute_dtype, attn_impl="sdpa")
    model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    if args.merge_lora and not args.load_in_4bit:
        model = model.merge_and_unload()
        print("[v3-pool] Merged LoRA weights into bf16 base model for zero-overhead inference.", flush=True)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = True

    val_cfg = ValidationConfig(
        min_word_ratio=0.65 if args.style == "prl" else 0.70,
        max_word_ratio=2.40 if args.style == "prl" else 2.75,
        allow_multi_paragraph=False,
    )
    stop_strings = [END_MARKER, "\n### ", "<end_of_turn>"]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pool_records: list[dict] = []
    prompts_with_2plus_pass = 0
    prompts_with_hard_contrast = 0
    total_cands = 0
    total_passed = 0
    next_log = 12

    def _generate_batch(prompts_list: list[str]) -> list[list[str]]:
        enc = tokenizer(prompts_list, return_tensors="pt", padding=True, truncation=True, max_length=1088).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen_kwargs = dict(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=1.05,
                num_return_sequences=args.n_samples,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if not args.fast_eos_only:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer
            try:
                out_ids = model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                out_ids = model.generate(**gen_kwargs)
        decoded: list[list[str]] = []
        for bi in range(len(prompts_list)):
            seqs = []
            for k in range(args.n_samples):
                seq = out_ids[bi * args.n_samples + k][in_len:]
                seqs.append(strip_completion_markers(tokenizer.decode(seq, skip_special_tokens=True)))
            decoded.append(seqs)
        del enc, out_ids
        return decoded

    for start in range(0, len(rows), args.batch_prompts):
        batch = rows[start : start + args.batch_prompts]
        prompts = [r["prompt"] for r in batch]
        try:
            decoded_batch = _generate_batch(prompts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[v3-pool:{args.style}] CUDA OOM at start={start} (bp={len(prompts)}); falling back to bp=1...", flush=True)
            decoded_batch = []
            for p_single in prompts:
                torch.cuda.empty_cache()
                decoded_batch.extend(_generate_batch([p_single]))
        torch.cuda.empty_cache()

        for bi, row in enumerate(batch):
            skel = extract_skeleton_from_prompt(row["prompt"])
            cands = []
            seen_texts: set[str] = set()
            for k, cleaned in enumerate(decoded_batch[bi]):
                rep = validate_candidate(skel, cleaned, config=val_cfg)
                total_cands += 1
                if rep.passed:
                    total_passed += 1
                is_dup = cleaned in seen_texts
                seen_texts.add(cleaned)
                cands.append(
                    {
                        "idx": k,
                        "passed": rep.passed,
                        "is_duplicate": is_dup,
                        "hard_errors": rep.hard_errors,
                        "warnings": rep.warnings,
                        "word_ratio": rep.word_ratio,
                        "ai_isms": rep.ai_isms_found,
                        "clumsy_phrases": rep.clumsy_phrases_found,
                        "prose_penalty": rep.prose_penalty,
                        "max_sentence_words": rep.max_sentence_words,
                        "text": cleaned,
                    }
                )

            uniq_pass = [c for c in cands if c["passed"] and not c["is_duplicate"]]
            failed = [c for c in cands if not c["passed"] and len(c["text"]) >= 40]
            if len(uniq_pass) >= 2:
                prompts_with_2plus_pass += 1
            if uniq_pass and failed:
                prompts_with_hard_contrast += 1

            pool_records.append(
                {
                    "paragraph_id": row["paragraph_id"],
                    "paper_id": row["paper_id"],
                    "style": args.style,
                    "section_role": row.get("section_role", "body"),
                    "source_type": row.get("source_type", "curated"),
                    "prompt_variant": row.get("prompt_variant", ""),
                    "prompt": row["prompt"],
                    "skeleton_masked": skel,
                    "human_target_masked": strip_completion_markers(row["completion"]),
                    "candidates": cands,
                }
            )

        done = min(start + args.batch_prompts, len(rows))
        if done >= next_log or done == len(rows):
            next_log = ((done // 12) + 1) * 12
            print(
                f"[v3-pool:{args.style}] {done}/{len(rows)} prompts | "
                f"cand_pass={total_passed}/{total_cands} ({100.0*total_passed/max(total_cands,1):.1f}%) | "
                f"2+uniq_pass={prompts_with_2plus_pass} | hard_contrast={prompts_with_hard_contrast} | "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in pool_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "style": args.style,
        "prompts_sampled": len(rows),
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "cand_pass_rate": round(total_passed / max(total_cands, 1), 4),
        "prompts_with_2plus_unique_pass": prompts_with_2plus_pass,
        "prompts_with_hard_contrast": prompts_with_hard_contrast,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    stats_path = args.out_jsonl.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
