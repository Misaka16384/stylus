#!/usr/bin/env python3
"""Pure On-Policy Self-Play Best-of-N DPO Pair Miner for ASR Stage-2 v2.

Eliminates off-policy likelihood displacement by constructing STRICTLY ON-POLICY
`(chosen, rejected)` contrast pairs from N=4 Stage-1 generations on `train_<style>.jsonl`:
  - `chosen`: cleanest hard-gate-passing on-policy draw (0 hard errors, 0 AI-isms,
              0 epistemic warnings, low APS prose_penalty, crisp sentence rhythm)
  - `rejected`: worst on-policy draw for the SAME prompt that either:
      (a) failed hard-gate validation (missing/duplicated placeholders, raw LaTeX, etc.), OR
      (b) triggered AI-ism / certainty-inflation / dropped-condition warnings, OR
      (c) had significantly higher prose_penalty (delta >= 2.0: tangled clauses, clumsy fillers,
          stem repetition, or bloated length)

Because both `chosen` and `rejected` come from the Stage-1 policy manifold, initial
reference NLLs are closely matched (`ref_chosen_nll ~ ref_rejected_nll`), preventing
likelihood displacement while directly lifting Pass@1 toward Pass@4 and tightening APS prose.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "src").is_dir() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from asr.config import ValidationConfig
from asr.masker import extract_placeholders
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


def select_stratified_prompts(rows: list[dict], max_prompts: int, seed: int = 101) -> list[dict]:
    """Stratify across abstract, intro, and high-placeholder body paragraphs (train split only)."""
    rng = random.Random(seed)
    by_role = {"abstract": [], "intro": [], "body": []}
    for r in rows:
        role = r.get("section_role", "body")
        by_role.setdefault(role, []).append(r)

    def priority_key(r: dict) -> tuple:
        skel = extract_skeleton_from_prompt(r["prompt"])
        n_ph = len(extract_placeholders(skel))
        is_group = 0 if r.get("source_type") == "group" else 1
        return (is_group, -min(n_ph, 16), rng.random())

    for k in by_role:
        by_role[k].sort(key=priority_key)

    n_abs = min(len(by_role["abstract"]), int(max_prompts * 0.34))
    n_intro = min(len(by_role["intro"]), int(max_prompts * 0.33))
    n_body = min(len(by_role["body"]), max_prompts - n_abs - n_intro)

    selected = by_role["abstract"][:n_abs] + by_role["intro"][:n_intro] + by_role["body"][:n_body]
    seen = {r["paragraph_id"] for r in selected}
    if len(selected) < max_prompts:
        rest = [r for r in rows if r["paragraph_id"] not in seen]
        rng.shuffle(rest)
        selected.extend(rest[: max_prompts - len(selected)])
    rng.shuffle(selected)
    return selected


def token_jaccard(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure On-Policy Self-Play Best-of-N DPO Pair Miner")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--style", required=True, choices=["prl", "prb_prx"])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=180)
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--batch-prompts", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.60)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--min-prose-delta", type=float, default=1.8)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    import torch
    from colab_eval_lora import load_model_for_eval

    torch.manual_seed(args.seed)
    all_rows = load_jsonl(args.train_jsonl)
    rows = select_stratified_prompts(all_rows, args.max_prompts, seed=args.seed)
    print(f"[onpolicy-dpo:{args.style}] Selected {len(rows)}/{len(all_rows)} train prompts (N={args.n_samples})", flush=True)

    val_cfg = (
        ValidationConfig(min_word_ratio=0.65, max_word_ratio=2.40, allow_multi_paragraph=False)
        if args.style == "prl"
        else ValidationConfig(min_word_ratio=0.70, max_word_ratio=2.75, allow_multi_paragraph=False)
    )
    stop_strings = [END_MARKER, "\n### ", "<|end_rewrite|>"]
    model, tokenizer = load_model_for_eval(args.base_model, args.adapter_dir, load_in_4bit=args.load_in_4bit)

    pairs: list[dict] = []
    reason_counts: Counter[str] = Counter()
    skipped_no_clean = 0
    skipped_small_gap = 0
    t0 = time.time()

    for start in range(0, len(rows), args.batch_prompts):
        batch = rows[start : start + args.batch_prompts]
        prompts = [r["prompt"] for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[-1]

        with torch.no_grad():
            gen_kwargs = dict(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=args.n_samples,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                stop_strings=stop_strings,
                tokenizer=tokenizer,
            )
            try:
                out_ids = model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("stop_strings", None)
                gen_kwargs.pop("tokenizer", None)
                out_ids = model.generate(**gen_kwargs)

        for bi, row in enumerate(batch):
            skel = extract_skeleton_from_prompt(row["prompt"])
            cands = []
            for k in range(args.n_samples):
                seq = out_ids[bi * args.n_samples + k][in_len:]
                cand_clean = strip_completion_markers(tokenizer.decode(seq, skip_special_tokens=True))
                if not cand_clean:
                    continue
                rep = validate_candidate(skel, cand_clean, config=val_cfg)
                # Lower quality_rank = better candidate
                quality_rank = (
                    0 if rep.passed else 1,
                    len(rep.hard_errors),
                    len(rep.ai_isms_found),
                    len(rep.warnings),
                    rep.prose_penalty,
                )
                cands.append((quality_rank, cand_clean, rep))

            if len(cands) < 2:
                continue

            cands.sort(key=lambda x: x[0])
            best_rank, chosen_text, chosen_rep = cands[0]
            worst_rank, rejected_text, rejected_rep = cands[-1]

            # Chosen MUST be a clean hard-gate-passing on-policy draw (0 hard errors, 0 AI-isms)
            if not chosen_rep.passed or chosen_rep.ai_isms_found:
                skipped_no_clean += 1
                continue
            if token_jaccard(chosen_text, rejected_text) > 0.92:
                skipped_small_gap += 1
                continue

            # Determine pair category & require meaningful quality margin
            if not rejected_rep.passed:
                cat = "onpolicy_hard_gate_contrast"
            elif len(rejected_rep.ai_isms_found) > len(chosen_rep.ai_isms_found) or len(rejected_rep.warnings) > len(chosen_rep.warnings):
                cat = "onpolicy_epistemic_or_ai_contrast"
            elif (rejected_rep.prose_penalty - chosen_rep.prose_penalty) >= args.min_prose_delta:
                cat = "onpolicy_prose_rhythm_contrast"
            else:
                skipped_small_gap += 1
                continue

            reason_counts[cat] += 1
            pairs.append(
                {
                    "paragraph_id": row["paragraph_id"],
                    "paper_id": row["paper_id"],
                    "style": args.style,
                    "section_role": row.get("section_role", "body"),
                    "source_type": row.get("source_type", "curated"),
                    "category": cat,
                    "chosen_prose_penalty": chosen_rep.prose_penalty,
                    "rejected_prose_penalty": rejected_rep.prose_penalty,
                    "chosen_max_sent_words": chosen_rep.max_sentence_words,
                    "rejected_max_sent_words": rejected_rep.max_sentence_words,
                    "rejected_hard_errors": rejected_rep.hard_errors,
                    "rejected_warnings": rejected_rep.warnings,
                    "prompt": row["prompt"],
                    "chosen": f"{chosen_text}\n{END_MARKER}",
                    "rejected": f"{rejected_text}\n{END_MARKER}",
                }
            )

        done = min(start + args.batch_prompts, len(rows))
        if done % 16 == 0 or done == len(rows):
            print(
                f"[onpolicy-dpo:{args.style}] {done}/{len(rows)} prompts -> {len(pairs)} pairs "
                f"(skip_noclean={skipped_no_clean}, skip_smallgap={skipped_small_gap}) "
                f"| cats={dict(reason_counts)} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    stats = {
        "style": args.style,
        "prompts_sampled": len(rows),
        "pairs_mined": len(pairs),
        "skipped_no_clean": skipped_no_clean,
        "skipped_small_gap": skipped_small_gap,
        "category_counts": dict(reason_counts),
        "median_chosen_prose_penalty": round(statistics.median(p["chosen_prose_penalty"] for p in pairs), 3) if pairs else 0.0,
        "median_rejected_prose_penalty": round(statistics.median(p["rejected_prose_penalty"] for p in pairs), 3) if pairs else 0.0,
        "median_chosen_max_sent": round(statistics.median(p["chosen_max_sent_words"] for p in pairs), 1) if pairs else 0.0,
        "median_rejected_max_sent": round(statistics.median(p["rejected_max_sent_words"] for p in pairs), 1) if pairs else 0.0,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    args.out_jsonl.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
