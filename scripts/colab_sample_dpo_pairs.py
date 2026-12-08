#!/usr/bin/env python3
"""On-policy Stage-1 LoRA sampler & DPO preference-pair miner for ASR Stage-2 alignment.

Samples N=2 on-policy generations from the Stage-1 LoRA on a stratified subset of `train_<style>.jsonl`
(strictly training split only — zero leakage from val or blind_eval), scores every draw with
`asr.validator.validate_candidate` + APS prose-rhythm metrics, and constructs high-signal
`(prompt, chosen=human_gold, rejected=flawed_on_policy)` preference pairs targeting:
  1. Hard-gate failures (missing/duplicated placeholders, raw LaTeX, truncation)
  2. Epistemic/style warnings (certainty inflation, dropped condition markers, AI-isms)
  3. Prose clumsiness (long nested clauses, stem echoes, filler phrasing, bloated ratio)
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


def select_stratified_prompts(rows: list[dict], max_prompts: int, seed: int = 42) -> list[dict]:
    """Prioritize abstracts, intros, high-placeholder body rows, and group/curated masters."""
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

    n_abs = min(len(by_role["abstract"]), int(max_prompts * 0.36))
    n_intro = min(len(by_role["intro"]), int(max_prompts * 0.32))
    n_body = min(len(by_role["body"]), max_prompts - n_abs - n_intro)

    selected = by_role["abstract"][:n_abs] + by_role["intro"][:n_intro] + by_role["body"][:n_body]
    # Top up if any bucket was smaller than target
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
    parser = argparse.ArgumentParser(description="Sample on-policy Stage-1 outputs and mine DPO pairs")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--style", required=True, choices=["prl", "prb_prx"])
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=280)
    parser.add_argument("--n-samples", type=int, default=2)
    parser.add_argument("--batch-prompts", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from colab_eval_lora import load_model_for_eval

    torch.manual_seed(args.seed)
    all_rows = load_jsonl(args.train_jsonl)
    rows = select_stratified_prompts(all_rows, args.max_prompts, seed=args.seed)
    print(f"[dpo-sample:{args.style}] Selected {len(rows)}/{len(all_rows)} stratified train prompts", flush=True)

    val_cfg = (
        ValidationConfig(min_word_ratio=0.65, max_word_ratio=2.40, allow_multi_paragraph=False)
        if args.style == "prl"
        else ValidationConfig(min_word_ratio=0.70, max_word_ratio=2.75, allow_multi_paragraph=False)
    )
    stop_strings = [END_MARKER, "\n### ", "<|end_rewrite|>"]

    model, tokenizer = load_model_for_eval(args.base_model, args.adapter_dir, load_in_4bit=args.load_in_4bit)

    pairs: list[dict] = []
    reason_counts: Counter[str] = Counter()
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
            human_clean = strip_completion_markers(row["completion"])
            human_rep = validate_candidate(skel, human_clean, config=val_cfg)

            scored_cands = []
            for k in range(args.n_samples):
                seq = out_ids[bi * args.n_samples + k][in_len:]
                raw_text = tokenizer.decode(seq, skip_special_tokens=True)
                cand_clean = strip_completion_markers(raw_text)
                if not cand_clean:
                    continue
                if token_jaccard(cand_clean, human_clean) > 0.88:
                    continue
                rep = validate_candidate(skel, cand_clean, config=val_cfg)
                # Higher flaw_score = stronger negative example for DPO
                flaw_score = (
                    (100.0 if not rep.passed else 0.0)
                    + 15.0 * len(rep.hard_errors)
                    + 10.0 * len(rep.ai_isms_found)
                    + 6.0 * len(rep.certainty_inflation_flags)
                    + 5.0 * len(rep.dropped_condition_markers)
                    + 1.5 * rep.prose_penalty
                )
                scored_cands.append((flaw_score, cand_clean, rep))

            if not scored_cands:
                continue

            # Pick the most informative flawed on-policy candidate as `rejected`
            scored_cands.sort(key=lambda x: -x[0])
            flaw_score, rej_clean, rej_rep = scored_cands[0]

            # Categorize why this pair is valuable
            if not rej_rep.passed:
                cat = "hard_gate_fail"
            elif rej_rep.ai_isms_found or rej_rep.certainty_inflation_flags or rej_rep.dropped_condition_markers:
                cat = "epistemic_or_ai_warning"
            elif rej_rep.prose_penalty > human_rep.prose_penalty + 0.8 or rej_rep.prose_penalty >= 2.5:
                cat = "prose_rhythm_or_clumsy"
            else:
                # Still include general on-policy vs human master prose contrast (style sharpening)
                cat = "human_master_style_contrast"

            reason_counts[cat] += 1
            pairs.append(
                {
                    "paragraph_id": row["paragraph_id"],
                    "paper_id": row["paper_id"],
                    "style": args.style,
                    "section_role": row.get("section_role", "body"),
                    "source_type": row.get("source_type", "curated"),
                    "category": cat,
                    "flaw_score": round(flaw_score, 2),
                    "human_prose_penalty": human_rep.prose_penalty,
                    "rejected_prose_penalty": rej_rep.prose_penalty,
                    "rejected_hard_errors": rej_rep.hard_errors,
                    "rejected_warnings": rej_rep.warnings,
                    "prompt": row["prompt"],
                    "chosen": f"{human_clean}\n{END_MARKER}",
                    "rejected": f"{rej_clean}\n{END_MARKER}",
                }
            )

        done = min(start + args.batch_prompts, len(rows))
        if done % 20 == 0 or done == len(rows):
            print(
                f"[dpo-sample:{args.style}] {done}/{len(rows)} prompts -> {len(pairs)} pairs "
                f"| cats={dict(reason_counts)} | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    med_h = statistics.median(p["human_prose_penalty"] for p in pairs) if pairs else 0.0
    med_r = statistics.median(p["rejected_prose_penalty"] for p in pairs) if pairs else 0.0
    stats = {
        "style": args.style,
        "prompts_sampled": len(rows),
        "pairs_mined": len(pairs),
        "category_counts": dict(reason_counts),
        "median_human_prose_penalty": round(med_h, 3),
        "median_rejected_prose_penalty": round(med_r, 3),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    args.out_jsonl.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
