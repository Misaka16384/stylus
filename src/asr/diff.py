"""Structured word-level diff summary for upstream Agent fast semantic review."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field


_TOKEN_RE = re.compile(r"<[A-Z]+_[1-9]\d*>|[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[^\s]")


@dataclass
class DiffSpan:
    op: str  # "replace" | "delete" | "insert"
    original: str
    rewritten: str


@dataclass
class DiffSummary:
    similarity_ratio: float
    changed_word_fraction: float
    spans: list[DiffSpan] = field(default_factory=list)
    inline_preview: str = ""


def compute_diff_summary(original: str, rewritten: str, *, max_spans: int = 24) -> DiffSummary:
    """Compute a concise word/span diff between original and rewritten text."""
    a = _TOKEN_RE.findall(original)
    b = _TOKEN_RE.findall(rewritten)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    sim = round(sm.ratio(), 3)

    spans: list[DiffSpan] = []
    preview_parts: list[str] = []
    changed_tokens = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        seg_a = " ".join(a[i1:i2])
        seg_b = " ".join(b[j1:j2])
        if tag == "equal":
            preview_parts.append(seg_a)
            continue
        changed_tokens += max(i2 - i1, j2 - j1)
        if len(spans) < max_spans:
            spans.append(DiffSpan(op=tag, original=seg_a, rewritten=seg_b))
        if tag == "replace":
            preview_parts.append(f"[-{seg_a}-]{{+{seg_b}+}}")
        elif tag == "delete":
            preview_parts.append(f"[-{seg_a}-]")
        elif tag == "insert":
            preview_parts.append(f"{{+{seg_b}+}}")

    denom = max(len(a), len(b), 1)
    return DiffSummary(
        similarity_ratio=sim,
        changed_word_fraction=round(changed_tokens / denom, 3),
        spans=spans,
        inline_preview=" ".join(preview_parts),
    )
