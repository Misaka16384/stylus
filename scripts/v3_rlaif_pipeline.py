#!/usr/bin/env python3
"""Prepare blinded RLAIF Reader-Fluency judging shards & merge verdicts into Pure On-Policy DPO v3 pairs."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def prepare_shards(pool_jsonl: Path, out_dir: Path, num_shards: int, seed: int) -> None:
    rows = [json.loads(l) for l in pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    judgeable: list[dict] = []
    skipped_lt2_pass = 0

    for r in rows:
        uniq_pass = [c for c in r["candidates"] if c["passed"] and not c.get("is_duplicate", False)]
        if len(uniq_pass) < 2:
            skipped_lt2_pass += 1
            continue
        # Strip ALL regex prose_penalty/clumsy fields so judges are 100% blind to heuristic scores!
        order = list(uniq_pass)
        rng.shuffle(order)
        judgeable.append(
            {
                "paragraph_id": r["paragraph_id"],
                "section_role": r["section_role"],
                "skeleton": r["skeleton_masked"],
                "candidates": [{"idx": c["idx"], "text": c["text"]} for c in order],
            }
        )

    shards: list[list[dict]] = [[] for _ in range(num_shards)]
    for i, item in enumerate(judgeable):
        shards[i % num_shards].append(item)

    manifest = {
        "pool_jsonl": str(pool_jsonl),
        "total_prompts": len(rows),
        "judgeable_prompts": len(judgeable),
        "skipped_lt2_unique_pass": skipped_lt2_pass,
        "num_shards": num_shards,
        "shard_sizes": [len(s) for s in shards],
    }
    for si, s in enumerate(shards):
        (out_dir / f"shard_{si:02d}.json").write_text(
            json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


import re

_STRICT_BAD_CHOSEN_RE = re.compile(
    r"(?:\(\s*<DMATH_\d+>\s*\)|(?<![A-Za-z])\.<CITE_\d+>|\{\\it\b|"
    r"\bIt is important to note that\b|\(\s*(?:Note that|This is a suggested|Not an established fact))",
    re.IGNORECASE,
)


def _hard_chosen_is_clean(text: str) -> bool:
    if _STRICT_BAD_CHOSEN_RE.search(text):
        return False
    # Reject bloated non-citation parentheticals (>=65 chars inside parens) on unranked hard-gate chosen
    for m in re.finditer(r"\(([^()]{65,})\)", text):
        if "<CITE_" not in m.group(1) and "<REF_" not in m.group(1):
            return False
    return True


def build_pairs(
    pool_jsonl: Path,
    verdicts_dir: Path,
    out_jsonl: Path,
    *,
    max_hard_gate_frac: float = 0.28,
    min_hard_gate_frac: float = 0.0,
    strict_hard_chosen: bool = False,
    seed: int = 2026,
) -> None:
    pool = {
        json.loads(l)["paragraph_id"]: json.loads(l)
        for l in pool_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    verdicts: dict[str, dict] = {}
    for vp in sorted(verdicts_dir.glob("verdict_*.json")):
        items = json.loads(vp.read_text(encoding="utf-8"))
        for it in items:
            verdicts[it["paragraph_id"]] = it

    fluency_pairs: list[dict] = []
    hard_pairs: list[dict] = []
    convertible_clear: list[tuple[dict, dict]] = []  # (fluency_pair, hard_pair)
    convertible_strong: list[tuple[dict, dict]] = []
    skip_reasons: Counter[str] = Counter()

    for pid, r in pool.items():
        cand_map = {c["idx"]: c for c in r["candidates"]}
        uniq_pass = [c for c in r["candidates"] if c["passed"] and not c.get("is_duplicate", False)]
        failed = [c for c in r["candidates"] if not c["passed"] and len(c["text"]) >= 40]

        v = verdicts.get(pid)
        best_c = None
        judge_ranked = False
        if v and v.get("best_idx") in cand_map and cand_map[v["best_idx"]]["passed"]:
            best_c = cand_map[v["best_idx"]]
            judge_ranked = True
        elif uniq_pass:
            best_c = uniq_pass[0]

        if not best_c:
            skip_reasons["no_passing_candidate"] += 1
            continue

        hard_rec = None
        if failed:
            if strict_hard_chosen and (not judge_ranked or not _hard_chosen_is_clean(best_c["text"])):
                skip_reasons["strict_hard_chosen_filtered"] += 1
            else:
                rej_c = sorted(failed, key=lambda c: (-len(c["hard_errors"]), c["idx"]))[0]
                hard_rec = {
                    "paragraph_id": pid,
                    "paper_id": r["paper_id"],
                    "style": r["style"],
                    "section_role": r["section_role"],
                    "source_type": r["source_type"],
                    "category": "onpolicy_hard_gate_contrast",
                    "prompt": r["prompt"],
                    "chosen": best_c["text"],
                    "rejected": rej_c["text"],
                    "judge_reason": f"hard_errors={rej_c['hard_errors'][:3]}",
                }

        # 1) Pure RLAIF Fluency Contrast (when judge saw a clear/strong gap among passing candidates)
        used_for_fluency = False
        if v and v.get("gap") in ("strong", "clear"):
            w_idx = v.get("worst_idx")
            if w_idx in cand_map and w_idx != best_c["idx"] and cand_map[w_idx]["passed"]:
                worst_c = cand_map[w_idx]
                fl_rec = {
                    "paragraph_id": pid,
                    "paper_id": r["paper_id"],
                    "style": r["style"],
                    "section_role": r["section_role"],
                    "source_type": r["source_type"],
                    "category": f"rlaif_fluency_{v['gap']}",
                    "prompt": r["prompt"],
                    "chosen": best_c["text"],
                    "rejected": worst_c["text"],
                    "judge_reason": v.get("reason", ""),
                }
                fluency_pairs.append(fl_rec)
                if hard_rec is not None:
                    if v["gap"] == "clear":
                        convertible_clear.append((fl_rec, hard_rec))
                    else:
                        convertible_strong.append((fl_rec, hard_rec))
                used_for_fluency = True
            else:
                skip_reasons["invalid_worst_idx"] += 1
        elif v and v.get("gap") == "tie":
            skip_reasons["judge_tie"] += 1

        # 2) Natural hard-gate contrasts from prompts not used for fluency (e.g., tie or 1 passing cand)
        if hard_rec is not None and not used_for_fluency:
            hard_pairs.append(hard_rec)

    rng = random.Random(seed)
    # Optional floor: convert clear (then strong) fluency pairs that ALSO have a failed candidate into
    # hard-gate safety contrasts (preserving judge's best_c as chosen and strictly unique paragraph_id!)
    if min_hard_gate_frac > 0.0:
        total_avail = len(fluency_pairs) + len(hard_pairs)
        target_hard = int(round(total_avail * min_hard_gate_frac))
        if len(hard_pairs) < target_hard:
            rng.shuffle(convertible_clear)
            rng.shuffle(convertible_strong)
            converted_pids: set[str] = set()
            for fl_rec, hg_rec in convertible_clear + convertible_strong:
                if len(hard_pairs) >= target_hard:
                    break
                converted_pids.add(fl_rec["paragraph_id"])
                hard_pairs.append(hg_rec)
            if converted_pids:
                fluency_pairs = [p for p in fluency_pairs if p["paragraph_id"] not in converted_pids]

    # Cap hard-gate pairs so fluency remains the dominant (~72%+) training signal
    rng.shuffle(hard_pairs)
    max_hard = int(round(len(fluency_pairs) * max_hard_gate_frac / max(1e-6, 1.0 - max_hard_gate_frac)))
    kept_hard = hard_pairs[:max_hard]

    combined = fluency_pairs + kept_hard
    rng.shuffle(combined)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in combined:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_pool_prompts": len(pool),
        "verdicts_loaded": len(verdicts),
        "fluency_pairs": len(fluency_pairs),
        "hard_gate_pairs_available": len(hard_pairs),
        "hard_gate_pairs_kept": len(kept_hard),
        "hard_gate_frac": round(len(kept_hard) / max(len(combined), 1), 4),
        "total_pairs_written": len(combined),
        "category_counts": dict(Counter(p["category"] for p in combined)),
        "by_role": dict(Counter(p["section_role"] for p in combined)),
        "by_source": dict(Counter(p["source_type"] for p in combined)),
        "skip_reasons": dict(skip_reasons),
    }
    stats_path = out_jsonl.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="ASR v3 RLAIF sharding and pair builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-shards")
    p1.add_argument("--pool-jsonl", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--num-shards", type=int, default=6)
    p1.add_argument("--seed", type=int, default=2026)

    p2 = sub.add_parser("build-pairs")
    p2.add_argument("--pool-jsonl", type=Path, required=True)
    p2.add_argument("--verdicts-dir", type=Path, required=True)
    p2.add_argument("--out-jsonl", type=Path, required=True)
    p2.add_argument("--max-hard-gate-frac", type=float, default=0.28)
    p2.add_argument("--min-hard-gate-frac", type=float, default=0.0)
    p2.add_argument(
        "--strict-hard-chosen",
        action="store_true",
        help="Require hard-gate chosen candidates to be judge-ranked and pass basic formatting/caveat hygiene",
    )
    p2.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.cmd == "prepare-shards":
        prepare_shards(args.pool_jsonl, args.out_dir, args.num_shards, args.seed)
    else:
        build_pairs(
            args.pool_jsonl,
            args.verdicts_dir,
            args.out_jsonl,
            max_hard_gate_frac=args.max_hard_gate_frac,
            min_hard_gate_frac=args.min_hard_gate_frac,
            strict_hard_chosen=args.strict_hard_chosen,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
