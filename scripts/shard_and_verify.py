#!/usr/bin/env python3
"""Deterministic shard splitter, merger, and strict Phase-2 gate verifier for subagent skeleton synthesis.

Usage:
    # Split a task JSONL into N-row shards
    uv run python scripts/shard_and_verify.py split \
        --input data/01_to_aiize/to_aiize_pilot_40.jsonl \
        --out-dir data/02_aiized_work/pilot_shards \
        --shard-size 20

    # Verify one or more extracted shard JSONLs against their source shards
    uv run python scripts/shard_and_verify.py verify \
        --source data/02_aiized_work/pilot_shards/shard_000.jsonl \
        --extracted data/02_aiized_work/pilot_out/shard_000.jsonl

    # Merge verified extracted shards into one deduplicated JSONL
    uv run python scripts/shard_and_verify.py merge \
        --inputs-dir data/02_aiized_work/pilot_out \
        --out data/02_aiized_raw/extracted_pilot_40.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from asr.validator import validate_skeleton

VALID_RIGOR_TAGS = frozenset(
    {"proof", "derivation", "numerical", "conjecture", "literature", "definition", "context"}
)
VALID_ROLES = frozenset({"abstract", "intro", "setup", "derivation", "result", "discussion"})
ROLE_HEADER_RE = re.compile(r"^\[ROLE\]\s+([A-Za-z_]+)\s*$", re.MULTILINE)
RIGOR_TAG_RE = re.compile(r"^\s*-\s+\[rigor:\s*([a-z_]+)\]\s+\S", re.IGNORECASE)
IR_HEADER_RE = re.compile(r"^\s*\[(?:ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS)\]", re.MULTILINE)
FENCE_RE = re.compile(r"```")


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _max_copied_ngram_run(human: str, skel: str) -> int:
    """Return longest contiguous exact word run (>=1) shared between human prose and skeleton."""
    h_toks = _word_tokens(human)
    s_toks = _word_tokens(skel)
    if not h_toks or not s_toks:
        return 0
    # Dynamic programming for longest common contiguous token subarray
    prev = [0] * (len(s_toks) + 1)
    best = 0
    for ht in h_toks:
        curr = [0] * (len(s_toks) + 1)
        for j, st in enumerate(s_toks, 1):
            if ht == st:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def verify_pair_strict(src_rec: dict, ext_rec: dict) -> tuple[list[str], list[str], float]:
    """Return (hard_failures, quality_warnings, word_ratio) for one extracted record."""
    failures: list[str] = []
    warnings: list[str] = []

    human = (src_rec.get("human_masked") or "").strip()
    skel = (ext_rec.get("skeleton_masked") or "").strip()
    variant = src_rec.get("prompt_variant", "physanchor_ir")
    sec_role = src_rec.get("section_role", "body")

    if ext_rec.get("human_masked", "").strip() != human:
        failures.append("human_masked_modified")
    if not (ext_rec.get("extractor_model") or "").strip():
        failures.append("missing_extractor_model")
    if FENCE_RE.search(skel):
        failures.append("markdown_code_fence_present")

    rep = validate_skeleton(human, skel, prompt_variant=variant)
    failures.extend(rep.hard_errors)
    if rep.dropped_condition_markers:
        failures.append(f"dropped_condition_markers:{','.join(rep.dropped_condition_markers)}")
    if rep.certainty_inflation_flags:
        failures.append(f"certainty_inflation:{','.join(rep.certainty_inflation_flags)}")

    if variant == "physanchor_ir":
        role_m = ROLE_HEADER_RE.search(skel)
        if not role_m:
            failures.append("missing_role_header")
        else:
            parsed_role = role_m.group(1).strip().lower()
            if parsed_role not in VALID_ROLES:
                failures.append(f"invalid_role:{parsed_role}")
            elif sec_role == "abstract" and parsed_role != "abstract":
                failures.append(f"abstract_must_have_role_abstract:got={parsed_role}")
        # Check [POINTS] bullets carry valid [rigor: ...] tags
        lines = skel.splitlines()
        in_points = False
        point_bullets = 0
        for ln in lines:
            stripped = ln.strip()
            if stripped.startswith("[") and stripped.endswith("]") or stripped.startswith("[ROLE]") or stripped.startswith("[TRANSITION]"):
                in_points = stripped == "[POINTS]"
                continue
            if in_points and stripped.startswith("-"):
                point_bullets += 1
                rm = RIGOR_TAG_RE.match(ln)
                if not rm:
                    failures.append("point_bullet_missing_rigor_tag")
                elif rm.group(1).lower() not in VALID_RIGOR_TAGS:
                    failures.append(f"invalid_rigor_tag:{rm.group(1)}")
        if point_bullets < 2:
            failures.append(f"too_few_point_bullets:{point_bullets}")
    elif variant == "plain_bullets":
        if IR_HEADER_RE.search(skel):
            failures.append("plain_bullets_contains_ir_headers")
        if re.search(r"\[rigor\s*:", skel, re.IGNORECASE):
            failures.append("plain_bullets_contains_rigor_tags")

    # Anti-copy check (advisory if >=12 words, hard failure if >=18 consecutive copied prose words)
    # Strip placeholders first so long math/cite sequences don't distort word run length
    clean_h = re.sub(r"<[A-Z]+_\d+>", " ", human)
    clean_s = re.sub(r"<[A-Z]+_\d+>", " ", skel)
    clean_s = re.sub(r"\[(?:ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS)\]|\[rigor:\s*[a-z_]+\]", " ", clean_s, flags=re.I)
    copy_run = _max_copied_ngram_run(clean_h, clean_s)
    if copy_run >= 18:
        failures.append(f"excessive_verbatim_copy:run={copy_run}_words")
    elif copy_run >= 12:
        warnings.append(f"long_verbatim_run:{copy_run}_words")

    return failures, warnings, rep.word_ratio


def cmd_split(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = args.shard_size
    manifest = []
    for idx in range(0, len(rows), n):
        shard_num = idx // n
        chunk = rows[idx : idx + n]
        out_path = args.out_dir / f"shard_{shard_num:03d}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for r in chunk:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest.append({"shard": f"shard_{shard_num:03d}", "count": len(chunk), "path": str(out_path)})
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split {len(rows)} rows into {len(manifest)} shards of size <= {n} in {args.out_dir}")


def cmd_verify(args: argparse.Namespace) -> None:
    src_rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not args.extracted.exists():
        print(f"FAIL: extracted file does not exist: {args.extracted}")
        sys.exit(1)
    ext_rows = [json.loads(line) for line in args.extracted.read_text(encoding="utf-8").splitlines() if line.strip()]

    src_by_id = {r["paragraph_id"]: r for r in src_rows}
    ext_by_id = {}
    dup_ids = []
    for r in ext_rows:
        pid = r.get("paragraph_id", "")
        if pid in ext_by_id:
            dup_ids.append(pid)
        ext_by_id[pid] = r

    missing_ids = [pid for pid in src_by_id if pid not in ext_by_id]
    extra_ids = [pid for pid in ext_by_id if pid not in src_by_id]

    failed_rows = []
    ratios = []
    warn_count = 0
    reason_counts: Counter[str] = Counter()

    for pid, src_rec in src_by_id.items():
        if pid not in ext_by_id:
            continue
        failures, warnings, ratio = verify_pair_strict(src_rec, ext_by_id[pid])
        ratios.append(ratio)
        if warnings:
            warn_count += 1
        if failures:
            for f in failures:
                reason_counts[f.split(":")[0]] += 1
            failed_rows.append((pid, failures))

    passed = len(src_by_id) - len(missing_ids) - len(failed_rows)
    med = statistics.median(ratios) if ratios else 0.0
    print(
        f"Verify {args.extracted.name}: {passed}/{len(src_by_id)} PASS | "
        f"missing={len(missing_ids)} extra={len(extra_ids)} dup={len(dup_ids)} "
        f"failed={len(failed_rows)} warnings={warn_count} median_ratio={med:.2f}x"
    )
    if missing_ids:
        print("  MISSING IDs:", missing_ids[:10])
    if extra_ids:
        print("  EXTRA IDs:", extra_ids[:10])
    if dup_ids:
        print("  DUP IDs:", dup_ids[:10])
    if failed_rows:
        print("  Failure breakdown:", dict(reason_counts))
        for pid, reasons in failed_rows:
            print(f"  FAIL {pid}: {'; '.join(reasons)}")
        sys.exit(1)
    if missing_ids or extra_ids or dup_ids:
        sys.exit(1)


def cmd_merge(args: argparse.Namespace) -> None:
    files = sorted(args.inputs_dir.glob("shard_*.jsonl"))
    seen: set[str] = set()
    merged: list[dict] = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec["paragraph_id"]
            if pid not in seen:
                seen.add(pid)
                merged.append(rec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Merged {len(merged)} unique records from {len(files)} shards -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split")
    p_split.add_argument("--input", type=Path, required=True)
    p_split.add_argument("--out-dir", type=Path, required=True)
    p_split.add_argument("--shard-size", type=int, default=20)
    p_split.set_defaults(func=cmd_split)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--source", type=Path, required=True)
    p_verify.add_argument("--extracted", type=Path, required=True)
    p_verify.set_defaults(func=cmd_verify)

    p_merge = sub.add_parser("merge")
    p_merge.add_argument("--inputs-dir", type=Path, required=True)
    p_merge.add_argument("--out", type=Path, required=True)
    p_merge.set_defaults(func=cmd_merge)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
