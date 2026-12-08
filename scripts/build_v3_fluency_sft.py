#!/usr/bin/env python3
"""Build curated High-Fluency SFT split for ASR v3 (prb_prx / prl).

Selects the cleanest, most natural, non-flowery human published physics paragraphs from
`data/03_sft_ready/train_{style}.jsonl` (filtering out 40+ word tangled sentences, delayed-verb
traps, bureaucratic nominalizations, and hype/flowery adjectives) so a gentle 1-epoch SFT
continuation shifts the model prior onto effortless human theoretical-physics prose.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from asr.prompting import strip_completion_markers  # noqa: E402
from asr.validator import AI_ISM_PATTERNS, score_prose_quality, split_prose_sentences  # noqa: E402


def extract_skeleton(prompt: str) -> str:
    return prompt.split("### SKELETON\n", 1)[1].split("\n### PARAGRAPH", 1)[0].strip()


def bigram_novelty(skeleton: str, human: str) -> float:
    s_toks = re.findall(r"[a-z]{3,}", re.sub(r"<[A-Z]+_\d+>|\[[^\]]+\]", " ", skeleton).lower())
    h_toks = re.findall(r"[a-z]{3,}", re.sub(r"<[A-Z]+_\d+>", " ", human).lower())
    s_bi = set(zip(s_toks, s_toks[1:]))
    h_bi = set(zip(h_toks, h_toks[1:]))
    if not h_bi:
        return 0.0
    return 1.0 - (len(s_bi & h_bi) / len(h_bi))


def filter_high_fluency(rows: list[dict], *, max_rows: int = 560) -> tuple[list[dict], dict]:
    scored: list[tuple[float, dict]] = []
    rejected_reasons: Counter[str] = Counter()

    for r in rows:
        skel = extract_skeleton(r["prompt"])
        hum = strip_completion_markers(r["completion"])
        is_abs = r.get("section_role") == "abstract"

        if any(pat.search(hum) for _name, pat in AI_ISM_PATTERNS):
            rejected_reasons["ai_ism"] += 1
            continue

        sents = split_prose_sentences(hum)
        if len(sents) < 2:
            rejected_reasons["too_few_sentences"] += 1
            continue

        ms, hs, clumsy, stem_reps, pp = score_prose_quality(
            hum, source_masked=skel, word_ratio=1.0, is_abstract=is_abs
        )
        if clumsy:
            rejected_reasons["clumsy_pattern"] += 1
            continue
        if ms > (40 if is_abs else 38):
            rejected_reasons["long_sentence"] += 1
            continue
        if hs > 1:
            rejected_reasons["heavy_subord"] += 1
            continue

        novelty = bigram_novelty(skel, hum)
        if novelty < 0.55:
            rejected_reasons["low_restructuring"] += 1
            continue

        # Lower rank_score = better: low prose penalty, higher restructuring novelty, mild boost for intro/abstract & group
        role_bonus = -0.6 if r.get("section_role") in ("abstract", "intro") else 0.0
        grp_bonus = -0.4 if r.get("source_type") == "group" else 0.0
        rank_score = pp - 2.0 * novelty + role_bonus + grp_bonus + 0.1 * stem_reps
        scored.append((rank_score, r))

    scored.sort(key=lambda kv: kv[0])
    picked = [r for _s, r in scored[:max_rows]]

    # Collect summary stats
    picked_ms = []
    picked_pp = []
    picked_nov = []
    for r in picked:
        skel = extract_skeleton(r["prompt"])
        hum = strip_completion_markers(r["completion"])
        ms, _hs, _cl, _sr, pp = score_prose_quality(
            hum, source_masked=skel, word_ratio=1.0, is_abstract=(r.get("section_role") == "abstract")
        )
        picked_ms.append(ms)
        picked_pp.append(pp)
        picked_nov.append(bigram_novelty(skel, hum))

    stats = {
        "input_rows": len(rows),
        "eligible_rows": len(scored),
        "selected_rows": len(picked),
        "rejected_reasons": dict(rejected_reasons),
        "by_role": dict(Counter(r.get("section_role") for r in picked)),
        "by_source": dict(Counter(r.get("source_type") for r in picked)),
        "by_variant": dict(Counter(r.get("prompt_variant") for r in picked)),
        "median_max_sent": round(statistics.median(picked_ms), 1) if picked_ms else 0.0,
        "median_prose_penalty": round(statistics.median(picked_pp), 3) if picked_pp else 0.0,
        "median_bigram_novelty": round(statistics.median(picked_nov), 3) if picked_nov else 0.0,
    }
    return picked, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated High-Fluency SFT dataset for ASR v3")
    parser.add_argument("--style", required=True, choices=["prl", "prb_prx"])
    parser.add_argument("--sft-dir", type=Path, default=Path("data/03_sft_ready"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/03_sft_v3"))
    parser.add_argument("--max-train", type=int, default=560)
    args = parser.parse_args()

    train_in = [json.loads(l) for l in (args.sft_dir / f"train_{args.style}.jsonl").read_text().splitlines() if l.strip()]
    val_in = [json.loads(l) for l in (args.sft_dir / f"val_{args.style}.jsonl").read_text().splitlines() if l.strip()]

    picked_train, train_stats = filter_high_fluency(train_in, max_rows=args.max_train)
    picked_val, val_stats = filter_high_fluency(val_in, max_rows=len(val_in))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_train = args.out_dir / f"train_{args.style}_fluency.jsonl"
    out_val = args.out_dir / f"val_{args.style}_fluency.jsonl"
    out_stats = args.out_dir / f"fluency_sft_{args.style}.stats.json"

    out_train.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in picked_train) + "\n", encoding="utf-8")
    out_val.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in picked_val) + "\n", encoding="utf-8")
    summary = {"style": args.style, "train": train_stats, "val": val_stats}
    out_stats.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
