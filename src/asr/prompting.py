"""Single source of truth for completion prompt formatting (train & serve parity).

Native Brain -> Guardrail -> Brush framing (`[PREV_END ->] SKELETON -> PARAGRAPH`):
- Uses pure ASCII completion markers rather than chat templates or added special tokens.
- Works identically across Gemma 4 Base, Qwen3.5 Base, Qwen3 Base, and Ministral 3 Base.
- Supports Comet 4.0 optional zero-pollution `### PREV_END` cross-paragraph continuity
  (inert unnumbered tokens `<EXPR>`, `<CITE>`, `<REF>`, `<TERM>`, `<NUM>` that can never
  collide with numbered `### SKELETON` placeholder IDs).
- Avoids `<think>` leakage, AI-slop copy-bias, and conversational preambles.
- Keeps `embed_tokens` / `lm_head` untouched so LoRA GGUF adapters stay small and portable.
"""

from __future__ import annotations

import re

from asr.masker import PLACEHOLDER_RE, mask_text
from asr.validator import ABBR_DOT_RE

END_MARKER = "<|end_paragraph|>"

INERT_PREV_TOKENS: tuple[str, ...] = (
    "<EXPR>",
    "<CITE>",
    "<REF>",
    "<TERM>",
    "<NUM>",
)

INERT_PREV_TOKEN_RE = re.compile(r"<(?:EXPR|CITE|REF|TERM|NUM)>")

_PLACEHOLDER_TO_INERT: dict[str, str] = {
    "DMATH": "<EXPR>",
    "MATH": "<EXPR>",
    "CITE": "<CITE>",
    "REF": "<REF>",
    "LABEL": "",
    "MACRO": "<TERM>",
    "NUM": "<NUM>",
    "COMMENT": "",
}

_PRL_LEADIN_RE = re.compile(
    r"^(?:\\(?:textit|emph|textbf)\{([A-Za-z][^{}]{1,45}\.?)\}|"
    r"\{\\(?:it|em|bf)\s+([A-Za-z][^{}]{1,45}\.?)\})\s*(?:---|--|—)\s*"
)
_TEMPLATE_MARKER_RE = re.compile(
    r"(?:<\|[^|<>]+\|>|(?:^|\s)###\s+(?:PREV_END|SKELETON|PARAGRAPH)\b)"
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;:?!])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_SENT_SPLIT_RE = re.compile(
    r"(?<=[.!?])(?:''|\"|\)|~?<CITE>|~?<REF>)?\s+(?=[A-Z0-9(\[_`\"\\<])"
)

STOP_SEQUENCES: tuple[str, ...] = (
    END_MARKER,
    "<|end_rewrite|>",
    "\n### ",
    "<|endoftext|>",
    "<eos>",
    "<end_of_turn>",
    "<|im_end|>",
)


def mask_prev_end_inert(raw_prev: str) -> str:
    """Convert a preceding paragraph/snippet into zero-pollution inert-masked prose.

    Replaces all LaTeX math, citations, cross-references, protected macros, and standalone
    quantitative values (as well as any pre-existing numbered ``<MATH_k>`` placeholders)
    with inert unnumbered tokens (``<EXPR>``, ``<CITE>``, ``<REF>``, ``<TERM>``, ``<NUM>``)
    so context in ``### PREV_END`` can never collide with ``### SKELETON`` placeholder IDs.
    Idempotent on already-inert text.
    """
    if not raw_prev or not raw_prev.strip():
        return ""
    text = raw_prev.replace("\r\n", "\n").replace("\r", "\n")
    text = _TEMPLATE_MARKER_RE.sub(" ", text)
    # Collapse line breaks into single spaces after masking so `%` comments terminate cleanly
    masked = mask_text(text, mask_numbers=True, preserve_comments=False).masked
    masked = re.sub(r"\s*\n+\s*", " ", masked).strip()
    masked = _PRL_LEADIN_RE.sub("", masked).strip()
    inert = PLACEHOLDER_RE.sub(
        lambda m: _PLACEHOLDER_TO_INERT.get(m.group("kind"), ""),
        masked,
    )
    inert = _MULTI_SPACE_RE.sub(" ", inert)
    inert = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", inert)
    # Remove orphaned tilde ties left behind when a label or comment was stripped
    inert = re.sub(r"~(?=\s|[.,;:?!]|$)", "", inert)
    return inert.strip()


def _split_inert_sentences(inert_text: str) -> list[str]:
    """Split inert-masked physics prose into sentences without breaking Ref./Eq./Fig."""
    if not inert_text or not inert_text.strip():
        return []
    protected = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "\x00"), inert_text)
    raw_sents = [
        s.replace("\x00", ".").strip()
        for s in _SENT_SPLIT_RE.split(protected)
        if s.strip()
    ]
    return raw_sents


def _inert_word_count(inert_text: str) -> int:
    cleaned = INERT_PREV_TOKEN_RE.sub(" ", inert_text)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", cleaned))


def extract_prev_end(
    raw_prev_paragraph: str,
    *,
    max_sentences: int = 2,
    max_words: int = 65,
) -> str:
    """Extract the inert-masked trailing 1–2 sentences of a preceding paragraph for ``### PREV_END``.

    - Returns empty string for empty input.
    - Keeps the last ``max_sentences`` (default 2) sentences when their combined prose word
      count is within ``max_words`` (default 65); otherwise keeps only the last sentence.
    - If a single trailing sentence exceeds ``max_words + 15`` words, trims from the left at
      a clean word boundary and prefixes ``... ``.
    - Guaranteed to contain zero numbered ``<KIND_k>`` placeholders.
    """
    inert = mask_prev_end_inert(raw_prev_paragraph)
    if not inert:
        return ""

    sents = _split_inert_sentences(inert)
    if not sents:
        sents = [inert]

    chosen = sents[-1]
    if max_sentences >= 2 and len(sents) >= 2:
        last_two = " ".join(sents[-max_sentences:])
        if _inert_word_count(last_two) <= max_words:
            chosen = last_two

    if _inert_word_count(chosen) > max_words + 15:
        tokens = chosen.split()
        keep_n = min(len(tokens), max_words)
        chosen = "... " + " ".join(tokens[-keep_n:])

    return chosen.strip()


def format_completion_prompt(
    style: str,
    masked_skeleton: str,
    *,
    prev_end: str | None = None,
) -> str:
    """Format the inference/training prompt prefix (everything before target paragraph).

    When ``prev_end`` is omitted or blank, emits the exact legacy Comet 3.x template
    (``<|style:...|>\\n### SKELETON\\n...\\n### PARAGRAPH\\n``).
    When ``prev_end`` is provided, sanitizes it into inert unnumbered tokens and injects
    a ``### PREV_END`` block immediately before ``### SKELETON``.
    """
    skeleton = masked_skeleton.strip()
    clean_prev = mask_prev_end_inert(prev_end) if prev_end and prev_end.strip() else ""
    if clean_prev:
        return (
            f"<|style:{style}|>\n"
            f"### PREV_END\n{clean_prev}\n"
            f"### SKELETON\n{skeleton}\n"
            f"### PARAGRAPH\n"
        )
    return f"<|style:{style}|>\n### SKELETON\n{skeleton}\n### PARAGRAPH\n"


def format_training_example(
    style: str,
    masked_skeleton: str,
    masked_target: str,
    *,
    prev_end: str | None = None,
) -> dict[str, str]:
    """Return prompt + completion fields for output-only-loss SFT trainers."""
    return {
        "prompt": format_completion_prompt(style, masked_skeleton, prev_end=prev_end),
        "completion": f"{masked_target.strip()}\n{END_MARKER}",
    }


_TRAILING_TEMPLATE_HEADER_RE = re.compile(
    r"(?:<\|style:[^|<>\r\n]+\|>|(?:\r?\n|[ \t]*)###\s+(?:PREV_END|SKELETON|PARAGRAPH)\b)"
)


def strip_completion_markers(text: str) -> str:
    """Remove trailing end marker, restarted prompt headers, and surrounding whitespace."""
    out = text
    for stop in STOP_SEQUENCES:
        idx = out.find(stop)
        if idx != -1:
            out = out[:idx]
    m_hdr = _TRAILING_TEMPLATE_HEADER_RE.search(out)
    if m_hdr is not None:
        out = out[: m_hdr.start()]
    return out.strip()
