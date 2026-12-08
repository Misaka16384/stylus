#!/usr/bin/env python3
"""Honest, un-cherry-picked inspection & double-blind A/B prep for ASR DPO v3 vs v2 vs Stage-1.

Usage:
  uv run python scripts/inspect_v3_vs_v2.py \
    --style prb_prx \
    --s1-eval runs/gemma4_12b_v1/eval_s1_t045_prb_prx/eval_outputs_prb_prx_lora.jsonl \
    --v2-eval runs/gemma4_12b_v1/prb_prx_dpo_v2/blind_eval/eval_outputs_prb_prx_lora.jsonl \
    --v3-eval runs/gemma4_12b_v1/prb_prx_dpo_v3/blind_eval/eval_outputs_prb_prx_lora.jsonl \
    --out-dir runs/gemma4_12b_v1/blind_judge_prb_prx_v3_vs_v2 \
    --focus-id prb_prx_7c0aa822ed3b
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from asr.mentor_lint import lint_physics_prose  # noqa: E402

LONG_PAREN_RE = re.compile(r"\(([^()]{55,})\)")
CAVEAT_PARROT_RE = re.compile(
    r"\(\s*(?:this\s+is\s+a\s+suggested|note\s+that\s+this|as\s+a\s+caveat|not\s+an\s+established\s+fact)",
    re.IGNORECASE,
)


def load_by_id(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["paragraph_id"]] = rec
    return out


def summarize_eval(name: str, rows: dict[str, dict]) -> dict:
    total = len(rows)
    p1 = sum(1 for r in rows.values() if r.get("pass_at_1"))
    pn = sum(1 for r in rows.values() if r.get("pass_at_n"))
    total_cands = 0
    passed_cands = 0
    hard_errs = Counter()
    warns = Counter()
    ai_ism_cands = 0
    best_max_sents: list[int] = []
    cand0_max_sents: list[int] = []
    long_paren_best = 0
    caveat_parrot_best = 0
    mentor_lint_hits = Counter()
    mentor_lint_rows = 0

    for r in rows.values():
        cands = r.get("candidates", [])
        for c in cands:
            total_cands += 1
            if c.get("passed"):
                passed_cands += 1
                if c.get("ai_isms"):
                    ai_ism_cands += 1
            for e in c.get("hard_errors", []):
                hard_errs[e] += 1
            for w in c.get("warnings", []):
                warns[w] += 1
        if cands:
            cand0_max_sents.append(int(cands[0].get("max_sentence_words", 0)))
        best = r.get("best_candidate")
        if best and best.get("text"):
            txt = best["text"]
            best_max_sents.append(int(best.get("max_sentence_words", 0)))
            if LONG_PAREN_RE.search(txt):
                long_paren_best += 1
            if CAVEAT_PARROT_RE.search(txt):
                caveat_parrot_best += 1
            report = lint_physics_prose(txt, is_raw_latex=False)
            if report.issues:
                mentor_lint_rows += 1
                for issue in report.issues:
                    mentor_lint_hits[issue.rule_id] += 1

    def p90(vals: list[int]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return float(s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))])

    return {
        "model": name,
        "rows": total,
        "pass_at_1": f"{p1}/{total} ({100.0*p1/max(total,1):.2f}%)",
        "pass_at_4": f"{pn}/{total} ({100.0*pn/max(total,1):.2f}%)",
        "cand_pass_rate": f"{passed_cands}/{total_cands} ({100.0*passed_cands/max(total_cands,1):.2f}%)",
        "total_hard_errors": sum(hard_errs.values()),
        "top_hard_errors": dict(hard_errs.most_common(6)),
        "warnings": dict(warns),
        "ai_ism_passed_cand_rate": f"{ai_ism_cands}/{passed_cands} ({100.0*ai_ism_cands/max(passed_cands,1):.2f}%)",
        "cand0_max_sent_median": statistics.median(cand0_max_sents) if cand0_max_sents else 0,
        "best_max_sent_median": statistics.median(best_max_sents) if best_max_sents else 0,
        "best_max_sent_p90": p90(best_max_sents),
        "best_long_parenthetical_rows": long_paren_best,
        "best_caveat_meta_parrot_rows": caveat_parrot_best,
        "observational_mentor_lint_flagged_rows": mentor_lint_rows,
        "observational_mentor_lint_by_rule": dict(mentor_lint_hits.most_common()),
    }


def format_row_comparison(pid: str, v2_row: dict, v3_row: dict, *, show_all_v3_cands: bool) -> str:
    lines = [
        "=" * 88,
        f"PARAGRAPH: {pid} | paper={v3_row.get('paper_id')} | role={v3_row.get('section_role')} | source={v3_row.get('source_type')}",
        "-" * 88,
        "[SKELETON]:",
        v3_row.get("skeleton_masked", ""),
        "-" * 88,
        "[HUMAN REFERENCE (masked)]:",
        v3_row.get("human_target_masked", ""),
        "-" * 88,
        f"[DPO v2 BEST] (pass@1={v2_row.get('pass_at_1')} pass@4={v2_row.get('pass_at_n')}):",
        (v2_row.get("best_candidate") or {}).get("text", "<NONE>"),
    ]
    if show_all_v3_cands:
        lines.append("-" * 88)
        lines.append(
            f"[RLAIF DPO v3 — ALL {len(v3_row.get('candidates', []))} RAW CANDIDATES (cand 0 is UN-RERANKED)]:"
        )
        best_idx = (v3_row.get("best_candidate") or {}).get("idx")
        for c in v3_row.get("candidates", []):
            tag = " << BEST-OF-4 SELECTED" if c.get("idx") == best_idx else ""
            raw0 = " [RAW CAND 0 — UN-RERANKED]" if c.get("idx") == 0 else ""
            lines.append(
                f"\n--- v3 cand {c['idx']}{raw0}{tag} | passed={c['passed']} | "
                f"max_sent={c.get('max_sentence_words')} | hard_errors={c.get('hard_errors')} | warnings={c.get('warnings')} ---"
            )
            lines.append(c.get("text", ""))
    else:
        c0 = (v3_row.get("candidates") or [{}])[0]
        lines.append("-" * 88)
        lines.append(f"[RLAIF DPO v3 RAW CAND 0 (UN-RERANKED)] (passed={c0.get('passed')}, max_sent={c0.get('max_sentence_words')}):")
        lines.append(c0.get("text", "<NONE>"))
        lines.append("-" * 88)
        lines.append(f"[RLAIF DPO v3 BEST-OF-4] (pass@1={v3_row.get('pass_at_1')} pass@4={v3_row.get('pass_at_n')}):")
        lines.append((v3_row.get("best_candidate") or {}).get("text", "<NONE>"))
    return "\n".join(lines)


def build_double_blind_sheet(
    v2_rows: dict[str, dict],
    v3_rows: dict[str, dict],
    *,
    n_items: int,
    seed: int,
    focus_id: str | None,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    shared = sorted(
        pid
        for pid in set(v2_rows) & set(v3_rows)
        if (v2_rows[pid].get("best_candidate") or {}).get("text")
        and (v3_rows[pid].get("best_candidate") or {}).get("text")
        and v2_rows[pid]["best_candidate"]["text"].strip() != v3_rows[pid]["best_candidate"]["text"].strip()
    )
    # Stratified sample across group / intro / abstract / body, always including focus_id if present
    picked: list[str] = []
    if focus_id and focus_id in shared:
        picked.append(focus_id)

    buckets: dict[str, list[str]] = {"group": [], "abstract": [], "intro": [], "body": []}
    for pid in shared:
        if pid in picked:
            continue
        r = v3_rows[pid]
        if r.get("source_type") == "group":
            buckets["group"].append(pid)
        else:
            role = r.get("section_role", "body")
            buckets.get(role, buckets["body"]).append(pid)

    for b in buckets.values():
        rng.shuffle(b)

    quotas = [("group", 8), ("abstract", 4), ("intro", 4), ("body", 4)]
    for name, q in quotas:
        for pid in buckets[name][:q]:
            if len(picked) < n_items and pid not in picked:
                picked.append(pid)
    leftovers = [pid for pid in shared if pid not in picked]
    rng.shuffle(leftovers)
    while len(picked) < min(n_items, len(shared)) and leftovers:
        picked.append(leftovers.pop())

    rng.shuffle(picked)
    blind_items: list[dict] = []
    key_items: list[dict] = []
    for idx, pid in enumerate(picked, start=1):
        flip = rng.choice([True, False])
        v2_txt = v2_rows[pid]["best_candidate"]["text"]
        v3_txt = v3_rows[pid]["best_candidate"]["text"]
        text_a, text_b = (v3_txt, v2_txt) if flip else (v2_txt, v3_txt)
        blind_items.append(
            {
                "item_id": idx,
                "paragraph_id": pid,
                "section_role": v3_rows[pid].get("section_role", ""),
                "source_type": v3_rows[pid].get("source_type", ""),
                "skeleton": v3_rows[pid].get("skeleton_masked", ""),
                "candidate_A": text_a,
                "candidate_B": text_b,
            }
        )
        key_items.append(
            {
                "item_id": idx,
                "paragraph_id": pid,
                "source_type": v3_rows[pid].get("source_type", ""),
                "section_role": v3_rows[pid].get("section_role", ""),
                "A_is": "dpo_v3" if flip else "dpo_v2",
                "B_is": "dpo_v2" if flip else "dpo_v3",
            }
        )
    return blind_items, key_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest side-by-side comparison & double-blind A/B prep for ASR v3 vs v2")
    parser.add_argument("--style", required=True, choices=["prl", "prb_prx"])
    parser.add_argument("--s1-eval", type=Path, default=None)
    parser.add_argument("--v2-eval", type=Path, required=True)
    parser.add_argument("--v3-eval", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--focus-id", default="prb_prx_7c0aa822ed3b")
    parser.add_argument("--n-ab-items", type=int, default=20)
    parser.add_argument("--seed", type=int, default=202603)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    v2_rows = load_by_id(args.v2_eval)
    v3_rows = load_by_id(args.v3_eval)

    summaries = []
    if args.s1_eval and args.s1_eval.exists():
        summaries.append(summarize_eval("Stage-1 SFT (T=0.45)", load_by_id(args.s1_eval)))
    summaries.append(summarize_eval("DPO v2 (T=0.45)", v2_rows))
    summaries.append(summarize_eval("RLAIF DPO v3 (T=0.45)", v3_rows))

    (args.out_dir / "metrics_comparison.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))

    # Build naked inspection dump: focus_id (all 4 raw cands) + 3 deterministic unseen rows (abstract/intro/body)
    rng = random.Random(args.seed)
    shared = sorted(set(v2_rows) & set(v3_rows))
    spot_ids: list[str] = []
    for role in ("abstract", "intro", "body"):
        cands = [pid for pid in shared if pid != args.focus_id and v3_rows[pid].get("section_role") == role]
        if cands:
            spot_ids.append(rng.choice(cands))

    dump_parts: list[str] = []
    if args.focus_id in v2_rows and args.focus_id in v3_rows:
        dump_parts.append(format_row_comparison(args.focus_id, v2_rows[args.focus_id], v3_rows[args.focus_id], show_all_v3_cands=True))
    for pid in spot_ids:
        dump_parts.append(format_row_comparison(pid, v2_rows[pid], v3_rows[pid], show_all_v3_cands=False))

    dump_text = "\n\n".join(dump_parts) + "\n"
    (args.out_dir / "naked_inspection.txt").write_text(dump_text, encoding="utf-8")

    # Build 20-item blinded A/B study files (key saved separately so judge subagent never sees it)
    blind_items, key_items = build_double_blind_sheet(
        v2_rows, v3_rows, n_items=args.n_ab_items, seed=args.seed, focus_id=args.focus_id
    )
    (args.out_dir / "blind_ab_items.json").write_text(
        json.dumps(blind_items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "blind_ab_key.json").write_text(
        json.dumps(key_items, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote naked inspection ({1 + len(spot_ids)} rows) and {len(blind_items)} double-blind A/B items to {args.out_dir}")


if __name__ == "__main__":
    main()
