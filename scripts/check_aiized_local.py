#!/usr/bin/env python3
"""Zero-dependency local sanity checker for v3.0 lossless skeleton extraction outputs.

Usage:
    python3 check_aiized_local.py path/to/extracted_pilot_40.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PLACEHOLDER_RE = re.compile(r"<(?:DMATH|MATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_[1-9]\d*>")
PREAMBLE_RE = re.compile(r"^\s*(?:<think>|```|here\s+(?:is|are)|sure[,!:]|certainly[,!:]|below\s+is)", re.I)
IR_TAG_RE = re.compile(r"(?:\[(?:ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS)\]|\[rigor\s*:\s*[a-z_]+\])", re.I)
ROLE_LINE_RE = re.compile(r"(?:^|\n)\s*\[ROLE\]\s*[A-Za-z_]+\b", re.I)
BULLET_RE = re.compile(r"(?:^|\n)\s*[-*•]\s+\S")


def _content_word_count(text: str) -> int:
    cleaned = PLACEHOLDER_RE.sub(" ", text)
    cleaned = ROLE_LINE_RE.sub(" ", cleaned)
    cleaned = IR_TAG_RE.sub(" ", cleaned)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", cleaned))


def check_file(path: Path) -> None:
    total = ok = ph_fail = preamble_fail = empty_fail = struct_fail = unchanged_fail = ratio_fail = 0
    abs_role_warn = 0
    extractors: Counter[str] = Counter()
    variants: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    ratios_by_variant: dict[str, list[float]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total += 1
            rec = json.loads(line)
            extractor = rec.get("extractor_model") or rec.get("teacher_model") or "unknown"
            variant = rec.get("prompt_variant", "physanchor_ir")
            sec_role = rec.get("section_role", "body")
            extractors[extractor] += 1
            variants[variant] += 1
            roles[sec_role] += 1

            h = (rec.get("human_masked") or "").strip()
            s = (rec.get("skeleton_masked") or rec.get("ai_masked") or "").strip()

            if not s:
                empty_fail += 1
                continue
            if s == h:
                unchanged_fail += 1
                continue
            if Counter(PLACEHOLDER_RE.findall(h)) != Counter(PLACEHOLDER_RE.findall(s)):
                ph_fail += 1
                continue
            if PREAMBLE_RE.search(s):
                preamble_fail += 1
                continue

            bullets = len(BULLET_RE.findall(s))
            if variant in ("physanchor_ir", "plain_bullets") and bullets < 2:
                struct_fail += 1
                continue
            if variant == "physanchor_ir" and "[POINTS]" not in s:
                struct_fail += 1
                continue
            if variant == "physanchor_ir" and sec_role == "abstract" and not re.search(r"\[ROLE\]\s*abstract\b", s, re.I):
                abs_role_warn += 1

            hw = max(_content_word_count(h), 1)
            sw = _content_word_count(s)
            ratio = sw / hw
            ratios_by_variant[variant].append(ratio)
            if ratio < 0.35 or ratio > 1.45:
                ratio_fail += 1
                continue

            ok += 1

    pct = (100.0 * ok / total) if total else 0.0
    print(f"File: {path}")
    print(
        f"Total: {total} | Quick-pass: {ok} ({pct:.1f}%) | "
        f"ph={ph_fail}, preamble/fence={preamble_fail}, struct={struct_fail}, "
        f"unchanged={unchanged_fail}, ratio={ratio_fail}, empty={empty_fail}"
    )
    if abs_role_warn:
        print(f"Warning: {abs_role_warn} abstract physanchor_ir row(s) missing '[ROLE] abstract'")
    print(f"Roles: {dict(roles)} | Variants: {dict(variants)} | Extractors: {dict(extractors)}")
    for v, vals in sorted(ratios_by_variant.items()):
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        print(f"  content_ratio (skeleton/human) [{v}]: median={med:.2f}x, mean={mean:.2f}x (n={len(vals)})")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 check_aiized_local.py <extracted.jsonl> [more.jsonl ...]", file=sys.stderr)
        sys.exit(1)
    for arg in sys.argv[1:]:
        check_file(Path(arg))


if __name__ == "__main__":
    main()


