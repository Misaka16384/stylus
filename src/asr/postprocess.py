"""ASR v4.1 Deterministic Postprocessing, Locked-Term Enforcement & Style-First Scoring.

Supports the Style-First Best-of-4 + Repair-Annotated architecture:
- Preserves authentic theoretical physics journal voice produced by the 12B LoRA.
- Extracts inline ``[[term]]`` annotations and optional ``[LOCKED_TERMS]`` blocks
  from skeletons without leaking out-of-distribution tokens to the LoRA.
- Applies 100% deterministic, zero-risk repairs on masked candidates before unmasking
  (display-math spacing, mismatched LaTeX double quotes, parenthesized equation refs).
- Flags non-auto-repairable placeholder syntax glitches for surgical upstream patching.
- Verifies and canonically restores locked terminology outside LaTeX math and commands.
- Computes pure prose style penalties (incorporating adjacent-sentence 4-gram echoing,
  AI-isms, and parenthetical clutter excluding ``<REF_k>`` equation refs) and classifies
  candidates into clean, repairable, or catastrophic buckets.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from asr.masker import (
    CITE_COMMANDS,
    PLACEHOLDER_RE,
    REF_COMMANDS,
    _is_escaped,
    _scan_delimited_pair,
    _scan_display_env,
    _scan_double_dollar_math,
    _scan_inline_dollar_math,
    _scan_macro_with_args,
    _scan_verb,
    mask_text,
    unmask_text,
)
from asr.mentor_lint import lint_physics_prose
from asr.prompting import INERT_PREV_TOKEN_RE
from asr.validator import ABBR_DOT_RE, ValidationReport

# Inline locked-term annotation outside math: `[[term]]` (no nested brackets or line breaks)
_INLINE_LOCKED_TERM_RE = re.compile(r"\[\[([^\[\]\r\n]+?)\]\]")

# Optional `[LOCKED_TERMS]` section block header & bullet lines
_LOCKED_TERMS_HEADER_RE = re.compile(r"^\s*\[LOCKED_TERMS\]\s*$", re.IGNORECASE)
_LOCKED_TERMS_BULLET_RE = re.compile(r"^\s*[-*•]\s+(.+?)\s*$")
_SKELETON_SECTION_HEADER_RE = re.compile(r"^\s*\[[A-Z][A-Z0-9 _-]*\]")
_WEIGHT_TAG_RE = re.compile(r"\[weight\s*:\s*([a-z_]+)\]", re.IGNORECASE)
_COND_OR_CAVEAT_HEADER_RE = re.compile(r"^\s*\[(?:CONDITIONS|CAVEATS)\]\s*$", re.IGNORECASE)

# Safe auto-repair regexes (masked space)
_DMATH_LEFT_GLUE_RE = re.compile(r"([A-Za-z0-9])(<DMATH_[1-9]\d*>)")
_DMATH_RIGHT_GLUE_RE = re.compile(r"(<DMATH_[1-9]\d*>)([A-Za-z0-9])")
_PAREN_REF_RE = re.compile(r"\(\s*(<REF_[1-9]\d*>)\s*\)")
_BARE_EQ_REF_RE = re.compile(r"\b(Eqs?\.(?:~|\s+))(<REF_[1-9]\d*>)", re.IGNORECASE)

# Non-auto-repairable placeholder syntax glitch regexes (masked space)
_DMATH_AS_REF_RE = re.compile(
    r"\(\s*(?P<paren><DMATH_[1-9]\d*>)\s*\)"
    r"|\bEqs?\.(?:~|\s+)(?P<eq><DMATH_[1-9]\d*>)",
    re.IGNORECASE,
)
_REF_TOKEN_RE = re.compile(r"<REF_[1-9]\d*>")

# Hyphen / en-dash equivalence & token splitting for locked terms
_DASH_SPLIT_RE = re.compile(r"((?:--|–|-)|\s+)")
_DASH_ONLY_RE = re.compile(r"^(?:--|–|-)$")

# LaTeX commands whose required brace arguments are non-prose identifiers/keys
_NON_PROSE_SINGLE_ARG_COMMANDS: frozenset[str] = frozenset(
    {"label", "url", "doi", "email", "begin", "end", "bibitem", "bibliography", "bibliographystyle"}
)
_LATEX_CMD_NAME_RE = re.compile(r"\\[A-Za-z]+\*?")

# Sentence-start detection helpers
_LEADING_PROSE_WRAPPERS_RE = re.compile(
    r"(?:\s+|``|`+|\"|'|\\(?:emph|textit|textbf|textrm|textsc|text)\s*\{|\{|\()+$"
)
_TRAILING_CLOSERS_RE = re.compile(r"(?:''|'+|\"|\)|\]|\})+$")
_END_DISPLAY_SENTENCE_RE = re.compile(
    r"[.!?]\s*(?:\\end\{(?:equation|align|alignat|flalign|gather|multline|eqnarray|subequations)\*?\}|\\\]|\$\$)\s*$"
)

# Catastrophic classification constants
MIN_REPAIRABLE_WORD_RATIO = 0.40
MAX_REPAIRABLE_WORD_RATIO = 3.50
MAX_REPAIRABLE_PLACEHOLDER_ERRORS = 3

_CATASTROPHIC_EXACT_ERRORS: frozenset[str] = frozenset(
    {
        "empty_output",
        "multi_paragraph_output",
        "template_leak",
        "chat_or_think_leakage",
        "ir_tag_leakage",
        "markdown_list_or_heading_injection",
    }
)
_CATASTROPHIC_PREFIX_ERRORS: tuple[str, ...] = (
    "unexpected_paragraph_split",
    "multi_paragraph_output",
    "template_leak",
)
_PLACEHOLDER_COUNT_PREFIXES: tuple[str, ...] = (
    "missing_placeholders:",
    "extra_or_duplicated_placeholders:",
    "extra_placeholders:",
    "duplicated_placeholders:",
)


@dataclass
class StyleScore:
    """Breakdown of pure prose style penalty used for Style-First Best-of-N ranking."""

    style_penalty: float
    adj_4gram_repeats: int
    long_paren_count: int
    prose_penalty: float = 0.0
    ai_ism_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class CandidateRepairability:
    """Repairability classification separating catastrophic failures from surgical-patch items."""

    is_catastrophic: bool
    is_clean: bool
    repair_needed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class PostprocessResult:
    """Combined postprocessing summary for a single candidate paragraph."""

    repaired_masked: str
    auto_repairs_applied: list[str] = field(default_factory=list)
    syntax_issues: list[str] = field(default_factory=list)
    restored_unmasked: str = ""
    missing_locked_terms: list[str] = field(default_factory=list)
    canonical_restorations: list[str] = field(default_factory=list)
    style_penalty: float = 0.0
    adj_4gram_repeats: int = 0
    long_paren_count: int = 0
    is_catastrophic: bool = False
    is_clean: bool = True
    repair_needed: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _find_protected_spans(
    text: str,
    *,
    protect_commands: bool = False,
) -> list[tuple[int, int]]:
    """Return sorted, non-overlapping ``(start, end)`` spans to leave untouched.

    Always protects LaTeX comments, display/inline math (``$$...$$``, ``$...$``,
    ``\\[...\\]``, ``\\(...\\)``, and display-math environments), and ``\\verb``.
    When ``protect_commands=True``, also protects LaTeX command names (``\\foo``)
    and non-prose macro arguments (citations, cross-references, labels, URLs,
    ``\\begin{...}``/``\\end{...}`` tags, and ``\\href`` target URLs).
    """
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        # 1. LaTeX comments (% to EOL, excluding escaped \%)
        if ch == "%" and not _is_escaped(text, i):
            nl = text.find("\n", i)
            end = n if nl == -1 else nl
            spans.append((i, end))
            i = end
            continue

        # 2. Display math $$...$$
        if ch == "$" and i + 1 < n and text[i + 1] == "$" and not _is_escaped(text, i):
            end = _scan_double_dollar_math(text, i)
            if end is not None:
                spans.append((i, end))
                i = end
                continue

        # 3. Inline math $...$
        if ch == "$" and not _is_escaped(text, i):
            end = _scan_inline_dollar_math(text, i)
            if end is not None:
                spans.append((i, end))
                i = end
                continue

        # 4. Backslash constructs
        if ch == "\\" and not _is_escaped(text, i):
            # Explicit line break `\\` — consume both backslashes so following prose stays searchable
            if i + 1 < n and text[i + 1] == "\\":
                i += 2
                continue

            # \[...\]
            if text.startswith("\\[", i):
                end = _scan_delimited_pair(text, i, "\\[", "\\]")
                if end is not None:
                    spans.append((i, end))
                    i = end
                    continue

            # \(...\)
            if text.startswith("\\(", i):
                end = _scan_delimited_pair(text, i, "\\(", "\\)")
                if end is not None:
                    spans.append((i, end))
                    i = end
                    continue

            # \begin{equation|align|...}...\end{...}
            if text.startswith("\\begin{", i):
                end = _scan_display_env(text, i)
                if end is not None:
                    spans.append((i, end))
                    i = end
                    continue

            # \verb|...|
            if text.startswith("\\verb", i):
                end = _scan_verb(text, i)
                if end is not None:
                    spans.append((i, end))
                    i = end
                    continue

            if protect_commands:
                j = i + 1
                while j < n and text[j].isalpha():
                    j += 1
                if j > i + 1 and j < n and text[j] == "*":
                    j += 1
                cmd = text[i + 1 : j]
                if cmd:
                    if cmd in CITE_COMMANDS:
                        end = _scan_macro_with_args(text, i, j, optional_brackets=2, required_braces=1)
                        spans.append((i, end if end is not None else j))
                        i = end if end is not None else j
                        continue
                    if cmd in REF_COMMANDS:
                        end = _scan_macro_with_args(text, i, j, optional_brackets=0, required_braces=1)
                        spans.append((i, end if end is not None else j))
                        i = end if end is not None else j
                        continue
                    if cmd in _NON_PROSE_SINGLE_ARG_COMMANDS:
                        end = _scan_macro_with_args(text, i, j, optional_brackets=1, required_braces=1)
                        spans.append((i, end if end is not None else j))
                        i = end if end is not None else j
                        continue
                    if cmd == "href":
                        # Protect `\href{url}` while leaving the visible link-text `{...}` searchable
                        end = _scan_macro_with_args(text, i, j, optional_brackets=0, required_braces=1)
                        spans.append((i, end if end is not None else j))
                        i = end if end is not None else j
                        continue
                    # Protect the command name itself (`\emph`, `\textbf`, `\section`, etc.)
                    spans.append((i, j))
                    i = j
                    continue

        i += 1

    return spans


def _iter_searchable_segments(
    text: str,
    protected_spans: list[tuple[int, int]],
) -> list[tuple[int, int, bool]]:
    """Partition ``text`` into contiguous ``(start, end, is_protected)`` segments."""
    segments: list[tuple[int, int, bool]] = []
    cursor = 0
    for start, end in protected_spans:
        if start > cursor:
            segments.append((cursor, start, False))
        segments.append((start, end, True))
        cursor = end
    if cursor < len(text):
        segments.append((cursor, len(text), False))
    return segments


def _extract_locked_terms_blocks(text: str) -> tuple[str, list[tuple[int, list[str]]]]:
    """Remove optional ``[LOCKED_TERMS]`` section blocks and return ``(cleaned_text, [(pos, terms)])``."""
    if "[locked_terms]" not in text.lower():
        return text, []

    math_spans = _find_protected_spans(text, protect_commands=False)

    def _in_protected(offset: int) -> bool:
        return any(s <= offset < e for s, e in math_spans)

    lines = text.splitlines(keepends=True)
    line_offsets: list[int] = []
    pos = 0
    for line in lines:
        line_offsets.append(pos)
        pos += len(line)

    keep = [True] * len(lines)
    blocks: list[tuple[int, list[str]]] = []

    idx = 0
    total_lines = len(lines)
    while idx < total_lines:
        raw_line = lines[idx]
        if not _in_protected(line_offsets[idx]) and _LOCKED_TERMS_HEADER_RE.match(raw_line):
            block_terms: list[str] = []
            keep[idx] = False
            j = idx + 1
            while j < total_lines:
                candidate_line = lines[j]
                if not candidate_line.strip():
                    # Consume blank lines inside the block only if followed by another bullet line
                    k = j + 1
                    while k < total_lines and not lines[k].strip():
                        k += 1
                    if (
                        k < total_lines
                        and not _in_protected(line_offsets[k])
                        and _LOCKED_TERMS_BULLET_RE.match(lines[k])
                    ):
                        keep[j] = False
                        j += 1
                        continue
                    break

                if _SKELETON_SECTION_HEADER_RE.match(candidate_line):
                    break

                m_bullet = _LOCKED_TERMS_BULLET_RE.match(candidate_line)
                if m_bullet and not _in_protected(line_offsets[j]):
                    raw_term = m_bullet.group(1).strip()
                    # Gracefully unwrap `- [[term]]` if an author double-annotated a block entry
                    m_inline = _INLINE_LOCKED_TERM_RE.fullmatch(raw_term)
                    if m_inline:
                        raw_term = m_inline.group(1).strip()
                    if raw_term:
                        block_terms.append(raw_term)
                    keep[j] = False
                    j += 1
                    continue
                break

            blocks.append((idx, block_terms))

            # Clean up duplicate/dangling blank lines right around the removed block
            has_before = any(keep[p] for p in range(idx))
            has_after = any(keep[p] for p in range(j, total_lines))
            if not has_after:
                # Block was at EOF: remove blank lines immediately preceding it
                p = idx - 1
                while p >= 0 and keep[p] and not lines[p].strip():
                    keep[p] = False
                    p -= 1
            elif not has_before:
                # Block was at BOF: remove blank lines immediately following it
                p = j
                while p < total_lines and keep[p] and not lines[p].strip():
                    keep[p] = False
                    p += 1
            else:
                # Block was between content: avoid leaving consecutive blank lines
                prev_idx = idx - 1
                while prev_idx >= 0 and not keep[prev_idx]:
                    prev_idx -= 1
                if prev_idx >= 0 and not lines[prev_idx].strip():
                    p = j
                    while p < total_lines and keep[p] and not lines[p].strip():
                        keep[p] = False
                        p += 1

            idx = j
            continue
        idx += 1

    if not blocks:
        return text, []

    # Map each line index to its exact character offset in `cleaned`
    cleaned_line_offsets: list[int] = []
    cleaned_pos = 0
    for line, kept in zip(lines, keep):
        cleaned_line_offsets.append(cleaned_pos)
        if kept:
            cleaned_pos += len(line)

    cleaned_blocks = [(cleaned_line_offsets[line_idx], terms) for line_idx, terms in blocks]
    cleaned = "".join(line for line, k in zip(lines, keep) if k)
    if not text.endswith(("\n", "\r")) and not keep[-1]:
        if cleaned.endswith("\r\n"):
            cleaned = cleaned[:-2]
        elif cleaned.endswith("\n"):
            cleaned = cleaned[:-1]
    return cleaned, cleaned_blocks


def _strip_weight_tags_from_line(
    core_line: str,
    line_offset: int,
    math_spans: list[tuple[int, int]],
) -> tuple[str, list[str]]:
    """Remove unprotected ``[weight: ...]`` tags from a single line and return ``(cleaned_line, found_weights)``."""
    matches = [
        m
        for m in _WEIGHT_TAG_RE.finditer(core_line)
        if not any(s <= (line_offset + m.start()) < e for s, e in math_spans)
    ]
    if not matches:
        return core_line, []

    found_weights = [m.group(1).strip().lower() for m in matches]
    cleaned = core_line
    for m in reversed(matches):
        s, e = m.start(), m.end()
        before = cleaned[:s]
        after = cleaned[e:]
        if before.endswith((" ", "\t")) and after.startswith((" ", "\t")):
            after = after.lstrip(" \t")
        elif not before and after.startswith((" ", "\t")):
            after = after.lstrip(" \t")
        elif before.endswith((" ", "\t")) and (not after or after[0] in ".,;:?!)"):
            before = before.rstrip(" \t")
        cleaned = before + after
    return cleaned, found_weights


def extract_skeleton_weights(
    text: str,
    *,
    drop_cut_candidates: bool = False,
) -> tuple[str, dict[str, list[str]]]:
    """Extract and strip ``[weight: core|context|cut_candidate]`` tags from a skeleton.

    Preserves LaTeX math, ``[rigor: ...]`` tags, and ``[[...]]`` markers so zero
    out-of-distribution ``[weight: ...]`` tokens ever reach Comet-4.1 GGUF.
    When ``drop_cut_candidates=True``, removes ``[weight: cut_candidate]`` bullets
    and drops any emptied ``[CONDITIONS]`` or ``[CAVEATS]`` headers.
    """
    summary: dict[str, list[str]] = {"core": [], "context": [], "cut_candidate": []}
    if not text or "[weight" not in text.lower():
        return text, summary

    math_spans = _find_protected_spans(text, protect_commands=False)
    lines = text.splitlines(keepends=True)
    line_offsets: list[int] = []
    pos = 0
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    def _in_protected(offset: int) -> bool:
        return any(s <= offset < e for s, e in math_spans)

    out_lines: list[str] = []
    keep = [True] * len(lines)
    dropped_cut_line = [False] * len(lines)

    for idx, raw_line in enumerate(lines):
        if raw_line.endswith("\r\n"):
            core_line, eol = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            core_line, eol = raw_line[:-1], "\n"
        elif raw_line.endswith("\r"):
            core_line, eol = raw_line[:-1], "\r"
        else:
            core_line, eol = raw_line, ""

        cleaned_core, found_weights = _strip_weight_tags_from_line(
            core_line, line_offsets[idx], math_spans
        )
        if not found_weights:
            out_lines.append(raw_line)
            continue

        # Build human-readable bullet text for weight_summary (strip bullet marker, [rigor: ...], and [[...]] wrappers)
        m_bul = _LOCKED_TERMS_BULLET_RE.match(cleaned_core)
        item_text = m_bul.group(1).strip() if m_bul else cleaned_core.strip()
        item_text = _RIGOR_PREFIX_RE.sub("", item_text).strip()
        item_text = _INLINE_LOCKED_TERM_RE.sub(lambda m: m.group(1).strip(), item_text)
        for w_kind in found_weights:
            if w_kind in summary and item_text:
                summary[w_kind].append(item_text)

        if drop_cut_candidates and "cut_candidate" in found_weights:
            keep[idx] = False
            dropped_cut_line[idx] = True
            out_lines.append("")
        else:
            out_lines.append(cleaned_core + eol)

    if drop_cut_candidates and any(dropped_cut_line):
        total = len(lines)
        idx = 0
        while idx < total:
            if (
                keep[idx]
                and not _in_protected(line_offsets[idx])
                and _COND_OR_CAVEAT_HEADER_RE.match(lines[idx])
            ):
                j = idx + 1
                while j < total:
                    if not _in_protected(line_offsets[j]) and _SKELETON_SECTION_HEADER_RE.match(lines[j]):
                        break
                    j += 1
                had_dropped_cut = any(dropped_cut_line[k] for k in range(idx + 1, j))
                has_kept_content = any(keep[k] and out_lines[k].strip() for k in range(idx + 1, j))
                if had_dropped_cut and not has_kept_content:
                    keep[idx] = False
                    for k in range(idx + 1, j):
                        keep[k] = False
                idx = j
                continue
            idx += 1

        # Clean up blank lines stranded by removed cut_candidates or emptied headers
        cleaned_keep = list(keep)
        i = 0
        while i < total:
            if not cleaned_keep[i]:
                # Collapse adjacent blank lines across removed span
                prev_i = i - 1
                while prev_i >= 0 and not cleaned_keep[prev_i]:
                    prev_i -= 1
                next_i = i + 1
                while next_i < total and not cleaned_keep[next_i]:
                    next_i += 1

                if prev_i < 0:
                    # Removed at BOF -> drop immediately following blank lines
                    while next_i < total and cleaned_keep[next_i] and not out_lines[next_i].strip():
                        cleaned_keep[next_i] = False
                        next_i += 1
                elif next_i >= total:
                    # Removed at EOF -> drop immediately preceding blank lines
                    while prev_i >= 0 and cleaned_keep[prev_i] and not out_lines[prev_i].strip():
                        cleaned_keep[prev_i] = False
                        prev_i -= 1
                elif not out_lines[prev_i].strip():
                    # Blank line before removed block -> drop blank lines right after removed block
                    while next_i < total and cleaned_keep[next_i] and not out_lines[next_i].strip():
                        cleaned_keep[next_i] = False
                        next_i += 1
                i = next_i
                continue
            i += 1
        keep = cleaned_keep

    cleaned_text = "".join(ln for ln, k in zip(out_lines, keep) if k)
    if not text.endswith(("\n", "\r")) and keep and not keep[-1]:
        if cleaned_text.endswith("\r\n"):
            cleaned_text = cleaned_text[:-2]
        elif cleaned_text.endswith(("\n", "\r")):
            cleaned_text = cleaned_text[:-1]
    return cleaned_text, summary


def prune_skeleton_cut_candidates(skeleton: str) -> str:
    """Remove ``[weight: cut_candidate]`` bullets (and emptied ``[CONDITIONS]``/``[CAVEATS]`` headers) and strip ``[weight: ...]`` tags."""
    cleaned, _ = extract_skeleton_weights(skeleton, drop_cut_candidates=True)
    return cleaned


def extract_locked_terms(text: str) -> tuple[str, list[str]]:
    """Extract inline ``[[term]]`` markers and optional ``[LOCKED_TERMS]`` blocks from a skeleton.

    Strips ``[weight: ...]`` tags and ``[[`` / ``]]`` wrappers outside LaTeX math so plain English
    stays visible to the drafting LoRA (zero OOD tokens), ignores empty ``[[]]``, removes any
    ``[LOCKED_TERMS]`` block, and returns ``(stripped_text, deduplicated_ordered_terms)``.
    """
    text_no_weights, _ = extract_skeleton_weights(text, drop_cut_candidates=False)
    cleaned, block_entries = _extract_locked_terms_blocks(text_no_weights)

    # Track inline terms with their approximate original offsets for natural document ordering
    # Map cleaned positions alongside block start offsets
    protected_spans = _find_protected_spans(cleaned, protect_commands=False)
    segments = _iter_searchable_segments(cleaned, protected_spans)

    out_parts: list[str] = []
    inline_entries: list[tuple[int, str]] = []

    for seg_start, seg_end, is_protected in segments:
        chunk = cleaned[seg_start:seg_end]
        if is_protected or "[[" not in chunk:
            out_parts.append(chunk)
            continue

        def _replace_inline(match: re.Match[str], base: int = seg_start) -> str:
            inner = match.group(1)
            term = inner.strip()
            if not term:
                return match.group(0)
            inline_entries.append((base + match.start(), term))
            return term

        out_parts.append(_INLINE_LOCKED_TERM_RE.sub(_replace_inline, chunk))

    stripped_text = "".join(out_parts)

    # Merge inline terms and `[LOCKED_TERMS]` block terms in document order with deduplication
    ordered_events: list[tuple[int, int, str]] = []
    seq = 0
    for offset, term in inline_entries:
        ordered_events.append((offset, seq, term))
        seq += 1
    for block_offset, block_terms in block_entries:
        for term in block_terms:
            ordered_events.append((block_offset, seq, term))
            seq += 1

    ordered_events.sort(key=lambda item: (item[0], item[1]))

    seen: set[str] = set()
    dedup_terms: list[str] = []
    for _, _, term in ordered_events:
        if term not in seen:
            seen.add(term)
            dedup_terms.append(term)

    return stripped_text, dedup_terms


def _repair_latex_quote_balance(text: str) -> tuple[str, bool]:
    """Replace closing straight ``"`` with ``''`` when paired with an open LaTeX `` `` ``."""
    if "``" not in text or '"' not in text:
        return text, False

    out: list[str] = []
    i = 0
    n = len(text)
    in_latex_quote = False
    changed = False

    while i < n:
        # Paragraph break resets unmatched quote state
        if text[i] == "\n" and i + 1 < n and text[i + 1] == "\n":
            in_latex_quote = False
            out.append("\n\n")
            i += 2
            continue

        # Preserve backslash-escaped characters (notably umlauts like \"o, \"{o})
        if text[i] == "\\" and i + 1 < n:
            out.append(text[i : i + 2])
            i += 2
            continue

        # Opening LaTeX double quote `` (excluding triple+ backtick fences ```)
        if text[i] == "`" and i + 1 < n and text[i + 1] == "`":
            run_end = i + 2
            while run_end < n and text[run_end] == "`":
                run_end += 1
            run_len = run_end - i
            out.append(text[i:run_end])
            if run_len == 2:
                in_latex_quote = True
            i = run_end
            continue

        # Properly closed LaTeX double quote ''
        if in_latex_quote and text[i] == "'" and i + 1 < n and text[i + 1] == "'":
            in_latex_quote = False
            out.append("''")
            i += 2
            continue

        # Mismatched straight closing quote " while inside `` ...
        if in_latex_quote and text[i] == '"':
            in_latex_quote = False
            out.append("''")
            changed = True
            i += 1
            continue

        out.append(text[i])
        i += 1

    return ("".join(out) if changed else text), changed


def strip_trailing_prev_end_echo(
    masked_candidate: str,
    masked_skeleton: str,
    prev_end: str | None,
) -> tuple[str, bool]:
    """Safely strip trailing sentence(s) that verbatim-echo ``prev_end`` or leak inert ``### PREV_END`` tags.

    Applies ONLY when:
    - ``prev_end`` is non-empty and the candidate has >= 2 sentences;
    - the trailing sentence contains ZERO numbered skeleton placeholders (``<MATH_k>``, etc.);
    - the trailing sentence either contains an inert ``### PREV_END`` token (``<EXPR>``/``<CITE>``/...)
      or shows strong verbatim overlap with ``prev_end`` (``count_prev_5gram_overlap >= 3``, or
      >= 2 when >= 60% of its alphabetic content words come from ``prev_end``);
    - the remaining prefix still preserves the exact skeleton placeholder multiset and is non-empty.
    """
    if not prev_end or not prev_end.strip() or not masked_candidate or not masked_candidate.strip():
        return masked_candidate, False

    from collections import Counter as _Counter
    from asr.masker import (
        diff_placeholder_bounds,
        expected_placeholder_bounds,
        extract_placeholders,
    )

    skel_min, skel_max = expected_placeholder_bounds(masked_skeleton)
    prev_words = {w for w in _extract_alpha_words(prev_end) if len(w) >= 3}

    work = masked_candidate.rstrip()
    stripped_any = False

    for _ in range(3):
        # Find sentence boundaries while respecting abbreviations (Eq., Fig., Ref., Sec., etc.)
        protected = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "\x00"), work)
        splits = list(
            re.finditer(
                r"((?<=[.!?])(?:''|\"|\)|~?<CITE_[1-9]\d*>|~?<REF_[1-9]\d*>)*)\s+(?=[A-Z0-9(\[_`\"\\<])",
                protected,
            )
        )
        if not splits:
            break
        cut_pos = splits[-1].end(1)
        prefix = work[:cut_pos].rstrip()
        tail = work[splits[-1].end() :].strip()
        if not prefix or not tail:
            break
        # Never strip any trailing sentence that carries a real skeleton placeholder
        if PLACEHOLDER_RE.search(tail):
            break

        has_inert = INERT_PREV_TOKEN_RE.search(tail) is not None
        ov5 = count_prev_5gram_overlap(tail, prev_end, masked_skeleton)
        tail_words = [w for w in _extract_alpha_words(tail) if len(w) >= 3]
        word_overlap_ratio = (
            sum(1 for w in tail_words if w in prev_words) / len(tail_words)
            if tail_words
            else 0.0
        )
        is_verbatim_echo = ov5 >= 3 or (
            ov5 >= 2 and len(tail_words) <= 25 and word_overlap_ratio >= 0.60
        )
        if not (has_inert or is_verbatim_echo):
            break

        miss_ph, extra_ph = diff_placeholder_bounds(
            _Counter(extract_placeholders(prefix)), skel_min, skel_max
        )
        if miss_ph or extra_ph:
            break

        work = prefix
        stripped_any = True

    return (work if stripped_any else masked_candidate), stripped_any


def apply_safe_auto_repairs(
    masked_candidate: str,
    masked_skeleton: str,
    *,
    prev_end: str | None = None,
) -> tuple[str, list[str]]:
    """Apply 100% deterministic, zero-risk repairs on a masked candidate before unmasking.

    Repairs applied (when triggered):
    - ``stripped_prev_end_echo``: removes trailing sentence(s) that echo ``### PREV_END`` or
      leak inert ``<EXPR>``/``<CITE>`` tokens while preserving 100% of skeleton placeholders.
    - ``dmath_spacing``: inserts a space between ``<DMATH_k>`` and an adjacent alphanumeric
      word while leaving punctuation (``,``, ``.``, ``;``, ``:``, ``)``) untouched.
    - ``latex_quote_balance``: closes mismatched `` ``...\" `` quotes with ``''`` while
      respecting LaTeX umlauts (``\\\"``) and already-balanced `` ``...'' `` quotes.
    - ``eqref_parens``: restores parentheses on bare ``Eq.~<REF_k>`` / ``Eq. <REF_k>``
      (and ``Eqs.~`` / ``Eqs. ``) whenever ``masked_skeleton`` parenthesized ``(<REF_k>)``.

    Returns ``(repaired_masked, applied_repair_tags)``.
    """
    repaired = masked_candidate
    applied_tags: list[str] = []

    # 0. stripped_prev_end_echo (only when `prev_end` is supplied and tail carries 0 skeleton placeholders)
    if prev_end:
        after_echo, echo_stripped = strip_trailing_prev_end_echo(repaired, masked_skeleton, prev_end)
        if echo_stripped:
            repaired = after_echo
            applied_tags.append("stripped_prev_end_echo")

    # 1. dmath_spacing
    after_left = _DMATH_LEFT_GLUE_RE.sub(r"\1 \2", repaired)
    after_right = _DMATH_RIGHT_GLUE_RE.sub(r"\1 \2", after_left)
    if after_right != repaired:
        repaired = after_right
        applied_tags.append("dmath_spacing")

    # 2. latex_quote_balance
    after_quotes, quotes_fixed = _repair_latex_quote_balance(repaired)
    if quotes_fixed:
        repaired = after_quotes
        applied_tags.append("latex_quote_balance")

    # 3. eqref_parens (only for <REF_k> tokens that were parenthesized in masked_skeleton)
    paren_refs = set(_PAREN_REF_RE.findall(masked_skeleton))
    if paren_refs:
        eqref_changed = False

        def _restore_eqref_parens(match: re.Match[str]) -> str:
            nonlocal eqref_changed
            prefix, ref_tok = match.group(1), match.group(2)
            if ref_tok in paren_refs:
                eqref_changed = True
                return f"{prefix}({ref_tok})"
            return match.group(0)

        after_eqref = _BARE_EQ_REF_RE.sub(_restore_eqref_parens, repaired)
        if eqref_changed:
            repaired = after_eqref
            applied_tags.append("eqref_parens")

    return repaired, applied_tags


def detect_placeholder_syntax_issues(
    masked_candidate: str,
    masked_skeleton: str,
) -> list[str]:
    """Flag non-auto-repairable placeholder syntax glitches for surgical Agent patching.

    Detects:
    - ``dmath_as_ref:<DMATH_k>`` when ``<DMATH_k>`` is wrapped like an equation reference
      (e.g. ``Eq.~(<DMATH_k>)``, ``Eq. (<DMATH_k>)``, ``Eqs.~(<DMATH_k>)``, ``(<DMATH_k>)``,
      or ``Eq.~<DMATH_k>``).
    - ``bare_ref_parens:<REF_k>`` when a ``<REF_k>`` that was parenthesized as ``(<REF_k>)``
      in ``masked_skeleton`` still appears without surrounding parentheses (e.g. bare
      ``Eq.~<REF_k>`` or unparenthesized ``<REF_k>``) in ``masked_candidate``.
    """
    issues: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        if tag not in seen:
            seen.add(tag)
            issues.append(tag)

    # 1. Display math wrapped as an equation reference
    for match in _DMATH_AS_REF_RE.finditer(masked_candidate):
        tok = match.group("paren") or match.group("eq")
        if tok:
            _add(f"dmath_as_ref:{tok}")

    # 2. Bare unparenthesized <REF_k> when masked_skeleton parenthesized (<REF_k>)
    paren_refs = set(_PAREN_REF_RE.findall(masked_skeleton))
    if paren_refs:
        cand_len = len(masked_candidate)
        for match in _REF_TOKEN_RE.finditer(masked_candidate):
            ref_tok = match.group(0)
            if ref_tok not in paren_refs:
                continue
            # Check whether this occurrence is immediately enclosed in `(...)` (ignoring spaces)
            left = match.start() - 1
            while left >= 0 and masked_candidate[left] in " \t":
                left -= 1
            right = match.end()
            while right < cand_len and masked_candidate[right] in " \t":
                right += 1
            is_parenthesized = (
                left >= 0
                and masked_candidate[left] == "("
                and right < cand_len
                and masked_candidate[right] == ")"
            )
            if not is_parenthesized:
                _add(f"bare_ref_parens:{ref_tok}")

    # 3. Inert context tokens leaked from `### PREV_END` (`<EXPR>`, `<CITE>`, `<REF>`, `<TERM>`, `<NUM>`)
    for m_inert in INERT_PREV_TOKEN_RE.finditer(masked_candidate):
        _add(f"inert_prev_token_leak:{m_inert.group(0)}")

    return issues


def _compile_locked_term_pattern(term: str) -> re.Pattern[str]:
    """Build a case-insensitive regex matching ``term`` with flexible hyphen/en-dash equivalence."""
    parts = _DASH_SPLIT_RE.split(term)
    regex_pieces: list[str] = []
    for part in parts:
        if not part:
            continue
        if _DASH_ONLY_RE.match(part):
            regex_pieces.append(r"(?:--|–|-)")
        elif part.isspace():
            regex_pieces.append(r"\s+")
        else:
            regex_pieces.append(re.escape(part))

    prefix = r"(?<![A-Za-z0-9_])" if (term[0].isalnum() or term[0] == "_") else ""
    suffix = r"(?![A-Za-z0-9_])" if (term[-1].isalnum() or term[-1] == "_") else ""
    return re.compile(f"{prefix}{''.join(regex_pieces)}{suffix}", re.IGNORECASE)


def _strip_latex_comments_for_sentence_check(prefix: str) -> str:
    """Strip unescaped LaTeX ``%...`` comments from ``prefix`` while preserving ``\\%`` and ``\\verb``."""
    normalized = prefix.replace("\r\n", "\n").replace("\r", "\n")
    if "%" not in normalized:
        return normalized

    out: list[str] = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        if ch == "\\" and normalized.startswith("\\verb", i) and not _is_escaped(normalized, i):
            verb_end = _scan_verb(normalized, i)
            if verb_end is not None:
                out.append(normalized[i:verb_end])
                i = verb_end
                continue
        if ch == "%" and not _is_escaped(normalized, i):
            nl = normalized.find("\n", i)
            # Detect whether this comment occupies its own full line (only spaces/tabs since last \n)
            line_start = normalized.rfind("\n", 0, i) + 1
            is_full_line = normalized[line_start:i].strip(" \t") == ""
            if is_full_line:
                # Trim horizontal whitespace already emitted for this comment-only line
                trim_len = i - line_start
                while trim_len > 0 and out:
                    if len(out[-1]) <= trim_len:
                        trim_len -= len(out[-1])
                        out.pop()
                    else:
                        out[-1] = out[-1][:-trim_len]
                        trim_len = 0
                i = (nl + 1) if nl != -1 else n
            else:
                i = nl if nl != -1 else n
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _is_sentence_start(text: str, pos: int) -> bool:
    """Return True if character offset ``pos`` begins a new sentence in LaTeX prose."""
    prefix = _strip_latex_comments_for_sentence_check(text[:pos])
    # Strip trailing whitespace, opening quotes, and inline formatting wrappers (\emph{, etc.)
    stripped = _LEADING_PROSE_WRAPPERS_RE.sub("", prefix)
    if not stripped:
        return True

    # Blank line (paragraph boundary)
    if "\n\n" in prefix[len(stripped) :]:
        return True

    # Sentence ending right inside a preceding display-math block (`... . \end{equation}`)
    if _END_DISPLAY_SENTENCE_RE.search(stripped):
        return True

    # Strip closing quotes/parens/braces after punctuation (e.g. `foo.'' Bar` or `(see Fig. 1). Bar`)
    core = _TRAILING_CLOSERS_RE.sub("", stripped)
    if not core:
        return True

    last_ch = core[-1]
    if last_ch in "!?":
        return True
    if last_ch == ".":
        # Exclude standard physics abbreviations (Eq., Fig., Ref., Sec., i.e., e.g., et al., ...)
        tail = core[-20:]
        for abbr_match in ABBR_DOT_RE.finditer(tail):
            if abbr_match.end() == len(tail):
                return False
        return True

    return False


# Physics eponyms and APS fixed-capitalization words that MUST retain uppercase
# mid-sentence even when a locked term otherwise has lowercase trailing letters.
_PROPER_CAPITALIZED_PHYSICS_WORDS: frozenset[str] = frozenset(
    {
        "abelian",
        "affleck",
        "anderson",
        "arf",
        "bayesian",
        "berezinskii",
        "berezinsky",
        "berry",
        "bethe",
        "bloch",
        "bogoliubov",
        "boltzmann",
        "boolean",
        "bose",
        "bosonic",
        "brillouin",
        "cartesian",
        "casimir",
        "chebyshev",
        "chern",
        "clifford",
        "coulomb",
        "curie",
        "debye",
        "dirac",
        "drude",
        "dyson",
        "einstein",
        "euclidean",
        "euler",
        "feynman",
        "fermi",
        "fermionic",
        "floquet",
        "fock",
        "fourier",
        "gauss",
        "gaussian",
        "gibbs",
        "ginzburg",
        "goldstone",
        "grassmann",
        "haldane",
        "hall",
        "hamiltonian",
        "hamiltonians",
        "hartree",
        "hastings",
        "heisenberg",
        "hermitian",
        "higgs",
        "hilbert",
        "hofstadter",
        "hubbard",
        "ising",
        "jacobi",
        "jordan",
        "josephson",
        "kagome",
        "kane",
        "kitaev",
        "kohn",
        "kondo",
        "kosterlitz",
        "kramers",
        "kronecker",
        "kubo",
        "lagrange",
        "lagrangian",
        "lagrangians",
        "landau",
        "laplace",
        "laughlin",
        "levin",
        "lieb",
        "lindblad",
        "liouville",
        "lorentz",
        "lorentzian",
        "luttinger",
        "lyapunov",
        "majorana",
        "markov",
        "markovian",
        "matsubara",
        "mattis",
        "maxwell",
        "mele",
        "mermin",
        "mills",
        "minkowski",
        "mobius",
        "möbius",
        "mott",
        "nambu",
        "neel",
        "néel",
        "neumann",
        "newton",
        "noether",
        "onsager",
        "oshikawa",
        "pauli",
        "peierls",
        "pfaffian",
        "planck",
        "poincare",
        "poincaré",
        "poisson",
        "potts",
        "rabi",
        "rayleigh",
        "riemann",
        "rydberg",
        "sachdev",
        "schrodinger",
        "schrödinger",
        "schultz",
        "schwinger",
        "seiberg",
        "shannon",
        "slater",
        "sommerfeld",
        "stokes",
        "thouless",
        "trotter",
        "virasoro",
        "wagner",
        "wannier",
        "wen",
        "weyl",
        "wick",
        "wigner",
        "wilson",
        "witten",
        "yang",
        "zak",
        "zeeman",
        "zener",
        "zeno",
    }
)


def _is_sentence_case_common_term(term: str) -> bool:
    """Return True when ``term`` only carries ordinary sentence-initial capitalization.

    Returns False for acronyms (``C1S2``, ``MIT``, ``Z2``, ``U1``), Title Case phrases
    (``Toric Code``), internal-uppercase/symbol terms (``Lieb--Schultz--Mattis``, ``U(1)``),
    and physics eponyms / APS fixed-capitalization words (``Ising``, ``Hamiltonian``, ...).
    """
    if len(term) < 2 or not term[0].isupper():
        return False
    rest = term[1:]
    if not all(ch.islower() or ch in " -–" for ch in rest):
        return False
    if not any(ch.islower() for ch in rest):
        return False
    first_word = re.split(r"[\s\-–]+", term, maxsplit=1)[0].lower()
    return first_word not in _PROPER_CAPITALIZED_PHYSICS_WORDS


def check_and_restore_locked_terms(
    unmasked_text: str,
    locked_terms: list[str],
) -> tuple[str, list[str], list[str]]:
    """Verify locked terms outside LaTeX math/commands and restore exact canonical spellings.

    Matches each locked term case-insensitively with flexible ``-`` / ``--`` / ``–``
    equivalence outside math environments and LaTeX command names. Whenever a match
    differs in casing or dash style from the canonical term, deterministically restores
    the canonical spelling — preserving sentence-initial capitalization when a lowercase
    locked term occurs at sentence start, and preserving mid-sentence lowercase when an
    ordinary sentence-case locked term (non-acronym, non-Title-Case, non-proper-noun)
    appears lowercase mid-sentence.

    Returns ``(restored_text, missing_terms, canonical_restorations_applied)``.
    """
    cleaned_terms: list[str] = []
    seen_terms: set[str] = set()
    for raw_term in locked_terms:
        t = raw_term.strip()
        if t and t not in seen_terms:
            seen_terms.add(t)
            cleaned_terms.append(t)

    if not cleaned_terms:
        return unmasked_text, [], []

    protected_spans = _find_protected_spans(unmasked_text, protect_commands=True)
    searchable_ranges = [
        (start, end)
        for start, end, is_protected in _iter_searchable_segments(unmasked_text, protected_spans)
        if not is_protected
    ]

    compiled = [(term, _compile_locked_term_pattern(term)) for term in cleaned_terms]

    # Collect candidate matches across searchable ranges; prioritize longer terms on overlaps
    found_terms: set[str] = set()
    raw_matches: list[tuple[int, int, str, str]] = []  # (abs_start, abs_end, term, surface)

    for term, pattern in compiled:
        for seg_start, seg_end in searchable_ranges:
            chunk = unmasked_text[seg_start:seg_end]
            for m in pattern.finditer(chunk):
                found_terms.add(term)
                raw_matches.append((seg_start + m.start(), seg_start + m.end(), term, m.group(0)))

    missing_terms = [term for term in cleaned_terms if term not in found_terms]

    # Select non-overlapping matches preferring longest span (then earliest position)
    raw_matches.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    selected: list[tuple[int, int, str, str]] = []
    for start, end, term, surface in raw_matches:
        if any(not (end <= s or start >= e) for s, e, _, _ in selected):
            continue
        selected.append((start, end, term, surface))

    selected.sort(key=lambda item: item[0])

    out_parts: list[str] = []
    restorations_applied: list[str] = []
    cursor = 0

    for start, end, term, surface in selected:
        out_parts.append(unmasked_text[cursor:start])
        expected = term
        if (
            term[0].islower()
            and surface
            and surface[0].isupper()
            and _is_sentence_start(unmasked_text, start)
        ):
            expected = term[0].upper() + term[1:]
        elif (
            _is_sentence_case_common_term(term)
            and surface
            and surface[0].islower()
            and not _is_sentence_start(unmasked_text, start)
        ):
            expected = term[0].lower() + term[1:]

        normalized_surface = re.sub(r"\s+", " ", surface)
        if normalized_surface != expected:
            out_parts.append(expected)
            restorations_applied.append(f"{normalized_surface}->{expected}")
        else:
            out_parts.append(surface)
        cursor = end

    out_parts.append(unmasked_text[cursor:])
    restored_text = "".join(out_parts)
    return restored_text, missing_terms, restorations_applied


def _split_sentences_for_ngrams(text: str) -> list[str]:
    """Split prose into sentences while masking raw LaTeX math/refs and respecting abbreviations."""
    if not text or not text.strip():
        return []

    # Mask any raw LaTeX math, citations, refs, labels, or protected macros first
    masked = mask_text(text, mask_numbers=False, preserve_comments=False).masked
    # Temporarily keep placeholder positions as a neutral uppercase token for split lookahead
    split_prep = PLACEHOLDER_RE.sub(" __PH__ ", masked)
    # Protect abbreviation dots without introducing alphabetic characters
    split_prep = ABBR_DOT_RE.sub(lambda m: m.group(0).replace(".", "\x00"), split_prep)
    raw_sentences = [
        s.replace("\x00", ".").strip()
        for s in re.split(r"(?<=[.!?])(?:''|\"|\))?\s+(?=[A-Z0-9(\[_`\"\\])", split_prep)
        if s.strip()
    ]
    return raw_sentences


def count_adjacent_4gram_repeats(text: str) -> int:
    """Count consecutive sentence pairs sharing at least one identical 4-word alphabetic n-gram.

    Strips placeholders and LaTeX commands before extracting lowercase alphabetic words,
    directly catching mechanical skeleton echoing between neighboring sentences.
    """
    sentences = _split_sentences_for_ngrams(text)
    if len(sentences) < 2:
        return 0

    sent_4grams: list[set[tuple[str, str, str, str]]] = []
    for sent in sentences:
        cleaned = sent.replace("__PH__", " ")
        cleaned = PLACEHOLDER_RE.sub(" ", cleaned)
        cleaned = _LATEX_CMD_NAME_RE.sub(" ", cleaned)
        words = re.findall(r"[a-z]+", cleaned.lower())
        if len(words) < 4:
            sent_4grams.append(set())
        else:
            sent_4grams.append(
                {(words[i], words[i + 1], words[i + 2], words[i + 3]) for i in range(len(words) - 3)}
            )

    repeats = 0
    for i in range(len(sent_4grams) - 1):
        if sent_4grams[i] and sent_4grams[i + 1] and (sent_4grams[i] & sent_4grams[i + 1]):
            repeats += 1
    return repeats


def _count_ai_ism_warnings(warnings: list[str]) -> int:
    """Count individual ``residual_ai_isms`` entries reported in ``ValidationReport.warnings``."""
    count = 0
    for warning in warnings:
        if warning.startswith("residual_ai_isms:"):
            payload = warning.split(":", 1)[1]
            items = [tok.strip() for tok in payload.split(",") if tok.strip()]
            count += len(items)
        elif warning == "residual_ai_isms":
            count += 1
    return count


_MULTI_PAREN_REF_RE = re.compile(
    r"\(\s*(<REF_[1-9]\d*>(?:\s*(?:,|;|--|-|and)\s*<REF_[1-9]\d*>)*)\s*\)"
)


def _strip_ref_parentheses_for_lint(text: str) -> str:
    """Remove parentheses strictly wrapping ``<REF_k>`` equation refs before parenthetical linting."""
    if not text or "(" not in text:
        return text

    masked_res = mask_text(text, mask_numbers=True, preserve_comments=True)
    stripped_masked = _MULTI_PAREN_REF_RE.sub(r"\1", masked_res.masked)
    if stripped_masked == masked_res.masked:
        return text
    return unmask_text(stripped_masked, masked_res.mapping, strict=False)


_SINGLE_WORD_OPENERS: frozenset[str] = frozenset(
    {
        "furthermore",
        "moreover",
        "however",
        "additionally",
        "consequently",
        "meanwhile",
        "finally",
        "similarly",
        "notably",
        "specifically",
        "alternatively",
        "nevertheless",
        "nonetheless",
    }
)
_TWO_WORD_OPENERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("in", "addition"),
        ("in", "contrast"),
        ("in", "particular"),
        ("in", "summary"),
        ("in", "this"),
        ("in", "the"),
        ("here", "we"),
        ("we", "also"),
        ("we", "now"),
        ("we", "show"),
        ("we", "find"),
        ("we", "note"),
        ("we", "study"),
        ("we", "consider"),
        ("to", "this"),
        ("as", "a"),
        ("on", "the"),
        ("at", "the"),
        ("for", "a"),
        ("for", "the"),
        ("this", "result"),
        ("these", "results"),
        ("building", "on"),
    }
)


def _extract_alpha_words(sentence: str) -> list[str]:
    cleaned = sentence.replace("__PH__", " ")
    cleaned = PLACEHOLDER_RE.sub(" ", cleaned)
    cleaned = INERT_PREV_TOKEN_RE.sub(" ", cleaned)
    cleaned = _LATEX_CMD_NAME_RE.sub(" ", cleaned)
    return re.findall(r"[a-z]+", cleaned.lower())


def count_prev_boundary_collisions(text: str, prev_end: str | None) -> int:
    """Count cross-paragraph opening collisions between ``prev_end`` and the opening sentence of ``text``.

    Detects two soft discourse flaws (returning 0, 1, or 2):
    1. **Opening-frame collision**: candidate's opening sentence starts with the exact same
       discourse opener (e.g. ``Furthermore, ...``, ``In addition, ...``, ``Here, we ...``)
       or identical leading 3-word prefix as a sentence in ``prev_end``.
    2. **Cross-boundary 4-gram echo**: candidate's opening sentence shares an identical
       alphabetic 4-gram with the final sentence of ``prev_end``.
    """
    if not prev_end or not prev_end.strip() or not text or not text.strip():
        return 0

    cand_sents = _split_sentences_for_ngrams(text)
    prev_sents = _split_sentences_for_ngrams(prev_end)
    if not cand_sents or not prev_sents:
        return 0

    cand_words = _extract_alpha_words(cand_sents[0])
    prev_word_lists = [_extract_alpha_words(ps) for ps in prev_sents]
    prev_word_lists = [wl for wl in prev_word_lists if wl]
    if not cand_words or not prev_word_lists:
        return 0

    opener_collision = 0
    for pw in prev_word_lists:
        if cand_words[0] in _SINGLE_WORD_OPENERS and pw[0] == cand_words[0]:
            opener_collision = 1
            break
        if (
            len(cand_words) >= 2
            and len(pw) >= 2
            and (cand_words[0], cand_words[1]) in _TWO_WORD_OPENERS
            and pw[:2] == cand_words[:2]
        ):
            opener_collision = 1
            break
        if len(cand_words) >= 3 and len(pw) >= 3 and cand_words[:3] == pw[:3]:
            opener_collision = 1
            break

    ngram_collision = 0
    last_prev = prev_word_lists[-1]
    if len(cand_words) >= 4 and len(last_prev) >= 4:
        cand_4g = {
            (cand_words[i], cand_words[i + 1], cand_words[i + 2], cand_words[i + 3])
            for i in range(len(cand_words) - 3)
        }
        prev_4g = {
            (last_prev[i], last_prev[i + 1], last_prev[i + 2], last_prev[i + 3])
            for i in range(len(last_prev) - 3)
        }
        if cand_4g & prev_4g:
            ngram_collision = 1

    return opener_collision + ngram_collision


def count_prev_5gram_overlap(text: str, prev_end: str | None, skeleton: str = "") -> int:
    """Count 5-word content shingles copied verbatim from ``prev_end`` (excluding ``skeleton`` shingles).

    Deterministically catches residual cross-paragraph verbatim ``prev_bleed`` in ``with_prev``
    mode while ignoring shared domain terminology already requested in ``skeleton``.
    Values ``>= 4`` indicate verbatim copying from ``prev_end``.
    """
    if not prev_end or not prev_end.strip() or not text or not text.strip():
        return 0
    pw = [w for w in _extract_alpha_words(prev_end) if len(w) >= 3]
    if len(pw) < 8:
        return 0
    sw = [w for w in _extract_alpha_words(skeleton) if len(w) >= 3] if skeleton else []
    s5 = {tuple(sw[i : i + 5]) for i in range(max(0, len(sw) - 4))}
    p5 = {tuple(pw[i : i + 5]) for i in range(max(0, len(pw) - 4))} - s5
    if len(p5) < 4:
        return 0
    cw = [w for w in _extract_alpha_words(text) if len(w) >= 3]
    c5 = {tuple(cw[i : i + 5]) for i in range(max(0, len(cw) - 4))}
    return len(c5 & p5)


_REF_TAIL_TOKEN = (
    r"(?:<(?:REF|CITE)_[1-9]\d*>|"
    r"\[\s*\d+(?:\s*(?:--|-|–|,)\s*\d+)*\s*\]|"
    r"\b(?:SM|Refs?|Eqs?|Figs?|Secs?|Apps?|and|or|in|of)\b\.?|"
    r"\b(?:S\d+(?:\.\d+)*|[IVXLCDM]+|\d+(?:\.\d+)*|[A-Z]\d*)\b)"
)
_REF_TAIL_SEQ = rf"(?:\(\s*)?{_REF_TAIL_TOKEN}(?:\s*\))?(?:[\s~,()\-–]+{_REF_TAIL_TOKEN}(?:\s*\))?)*"
# Orphaned reference fragment sentence: e.g. `... [34]. SM Sec.~S7 [26].` or `...~<CITE_1>. Sec.~<REF_1>.`
_ORPHAN_REF_SENT_RE = re.compile(
    rf"(?<=[.!?])\s+(?:SM\s+)?Secs?\.[\s~]+{_REF_TAIL_SEQ}\s*(?:[.!?]|$)"
)
# Trailing bare-comma SM reference without `see`/`in` (excluding `e.g.,`/`i.e.,`): `..., SM Sec.~S7 [26].`
_BARE_COMMA_SM_REF_RE = re.compile(
    rf"(?<!e\.g\.)(?<!i\.e\.),\s+SM\s+Secs?\.[\s~]+{_REF_TAIL_SEQ}\s*(?:[.!?;)]|$)"
)


def _count_dangling_ref_glitches(text: str) -> int:
    """Count orphaned section-reference fragments and trailing bare-comma SM references."""
    if not text or ("Sec." not in text and "Secs." not in text):
        return 0
    probe = mask_text(text, mask_numbers=False, preserve_comments=False).masked
    abbr_ends = {m.end() for m in ABBR_DOT_RE.finditer(probe)}
    glitches = 0
    for m in _ORPHAN_REF_SENT_RE.finditer(probe):
        if m.start() in abbr_ends:
            continue
        glitches += 1
    for _m in _BARE_COMMA_SM_REF_RE.finditer(probe):
        glitches += 1
    return glitches


def compute_style_score(
    masked_text: str,
    unmasked_text: str,
    report: ValidationReport,
    *,
    prev_end: str | None = None,
) -> tuple[float, int, int]:
    """Compute pure prose style penalty for Style-First Best-of-N reranking (lower is better).

    Formula:
        ``report.prose_penalty + 0.35 * adj_4gram_repeats + 0.60 * ai_ism_count
          + 1.50 * long_paren_count + multi_paren_penalty + 0.80 * dangling_ref_count
          + 0.35 * prev_boundary_collisions``

    where ``ai_ism_count`` counts ``residual_ai_isms`` warnings in ``report.warnings``,
    ``long_paren_count`` counts ``R7_long_parenthetical`` / ``R7_parenthetical_clutter``
    from ``asr.mentor_lint.lint_physics_prose(unmasked_text)`` excluding ``<REF_k>``
    equation references, ``multi_paren_penalty`` reuses ``lint_report.metrics`` (zero extra
    lint calls) to penalize ``>= 2`` short non-ref/non-subpanel/non-acronym prose
    parentheticals crammed into one sentence (or ``>= 3`` across a paragraph when not
    already captured by ``R7``), ``dangling_ref_count`` penalizes orphaned section-reference
    fragments (``... [34]. SM Sec.~S7 [26].``) and trailing bare-comma SM references
    (``..., SM Sec.~...`` without ``see``/``in``), and ``prev_boundary_collisions`` is 0
    unless ``prev_end`` is given.

    Returns ``(style_penalty_rounded_3, adj_4gram_repeats, long_paren_count)``.
    """
    adj_4gram_repeats = count_adjacent_4gram_repeats(masked_text or unmasked_text)
    ai_ism_count = _count_ai_ism_warnings(report.warnings)
    prev_collisions = count_prev_boundary_collisions(masked_text or unmasked_text, prev_end)
    dangling_ref_count = _count_dangling_ref_glitches(unmasked_text or masked_text)

    lint_input = _strip_ref_parentheses_for_lint(unmasked_text)
    lint_report = lint_physics_prose(lint_input)
    long_paren_count = sum(
        1
        for issue in lint_report.issues
        if issue.rule_id in ("R7_long_parenthetical", "R7_parenthetical_clutter")
    )

    max_sent_parens = int(lint_report.metrics.get("max_sentence_parens", 0) or 0)
    prose_paren_count = int(lint_report.metrics.get("prose_paren_count", 0) or 0)
    multi_paren_penalty = 0.0
    if max_sent_parens >= 2:
        if long_paren_count == 0:
            multi_paren_penalty += 1.60 + 0.80 * (max_sent_parens - 2)
        else:
            multi_paren_penalty += 0.80 * (max_sent_parens - 1)
    if prose_paren_count >= 3 and long_paren_count == 0:
        multi_paren_penalty += 0.50 * (prose_paren_count - 2)

    style_penalty = round(
        report.prose_penalty
        + 0.35 * adj_4gram_repeats
        + 0.60 * ai_ism_count
        + 1.50 * long_paren_count
        + multi_paren_penalty
        + 0.80 * dangling_ref_count
        + 0.35 * prev_collisions,
        3,
    )
    return style_penalty, adj_4gram_repeats, long_paren_count


def check_forbidden_terms(text: str, forbidden_terms: list[str]) -> list[str]:
    """Detect forbidden terms/phrases in prose outside LaTeX math, comments, and commands.

    Performs case-insensitive, word-boundary-aware matching (with hyphen/en-dash equivalence)
    across non-protected prose segments using ``_find_protected_spans(protect_commands=True)``.
    Returns deduplicated matched forbidden terms in input order.
    """
    if not text or not forbidden_terms:
        return []

    cleaned_terms: list[str] = []
    seen: set[str] = set()
    for raw in forbidden_terms:
        t = raw.strip()
        if t and t not in seen:
            seen.add(t)
            cleaned_terms.append(t)

    if not cleaned_terms:
        return []

    protected_spans = _find_protected_spans(text, protect_commands=True)
    searchable_ranges = [
        (start, end)
        for start, end, is_protected in _iter_searchable_segments(text, protected_spans)
        if not is_protected
    ]

    hits: list[str] = []
    for term in cleaned_terms:
        pattern = _compile_locked_term_pattern(term)
        if any(pattern.search(text[s:e]) for s, e in searchable_ranges):
            hits.append(term)
    return hits


_PREDICATE_FAMILY_GROUPS: tuple[tuple[str, ...], ...] = (
    ("forbid", "forbids", "forbade", "forbidden", "forbidding"),
    ("span", "spans", "spanned", "spanning"),
    ("cancel", "cancels", "canceled", "cancelled", "canceling", "cancelling", "cancellation", "cancellations"),
    ("hold", "holds", "held", "holding"),
    ("admit", "admits", "admitted", "admitting"),
    ("map", "maps", "mapped", "mapping"),
    ("pin", "pins", "pinned", "pinning"),
    ("factor", "factors", "factored", "factoring", "factorize", "factorizes", "factorized", "factorizing", "factorization"),
    ("commute", "commutes", "commuted", "commuting", "commutation"),
    (
        "anticommute",
        "anticommutes",
        "anticommuted",
        "anticommuting",
        "anticommutation",
        "anti-commute",
        "anti-commutes",
        "anti-commuted",
        "anti-commuting",
    ),
    ("annihilate", "annihilates", "annihilated", "annihilating", "annihilation"),
    ("converge", "converges", "converged", "converging", "convergence"),
    ("exclude", "excludes", "excluded", "excluding", "exclusion"),
    ("extend", "extends", "extended", "extending", "extension"),
    ("preserve", "preserves", "preserved", "preserving", "preservation"),
    ("stabilize", "stabilizes", "stabilized", "stabilizing", "stabilization"),
    ("guarantee", "guarantees", "guaranteed", "guaranteeing"),
    ("imply", "implies", "implied", "implying", "implication"),
    ("entail", "entails", "entailed", "entailing", "entailment"),
    ("vanish", "vanishes", "vanished", "vanishing"),
    ("go", "goes", "went", "gone", "going"),
    ("lie", "lies", "lay", "lain", "lying"),
    ("lead", "leads", "led", "leading"),
    ("break", "breaks", "broke", "broken", "breaking"),
    ("bind", "binds", "bound", "binding"),
    ("split", "splits", "splitting"),
    ("embed", "embeds", "embedded", "embedding"),
    ("prove", "proves", "proved", "proven", "proving"),
    ("give", "gives", "gave", "given", "giving"),
    ("take", "takes", "took", "taken", "taking"),
    ("leave", "leaves", "left", "leaving"),
    ("keep", "keeps", "kept", "keeping"),
    ("send", "sends", "sent", "sending"),
    ("arise", "arises", "arose", "arisen", "arising"),
    ("rise", "rises", "rose", "risen", "rising"),
    ("lose", "loses", "lost", "losing"),
    ("choose", "chooses", "chose", "chosen", "choosing"),
    ("build", "builds", "built", "building"),
    ("show", "shows", "showed", "shown", "showing"),
    ("find", "finds", "found", "finding"),
    ("control", "controls", "controlled", "controlling"),
    ("occur", "occurs", "occurred", "occurring"),
    ("transfer", "transfers", "transferred", "transferring"),
    ("permit", "permits", "permitted", "permitting"),
    ("use", "uses", "used", "using"),
    ("implement", "implements", "implemented", "implementing", "implementation"),
    ("obey", "obeys", "obeyed", "obeying"),
    ("satisfy", "satisfies", "satisfied", "satisfying", "satisfaction"),
    ("force", "forces", "forced", "forcing"),
    ("fix", "fixes", "fixed", "fixing"),
    ("rule", "rules", "ruled", "ruling"),
    ("intertwine", "intertwines", "intertwined", "intertwining"),
)
_IRREGULAR_PREDICATE_FAMILIES: dict[str, tuple[str, ...]] = {
    form: group for group in _PREDICATE_FAMILY_GROUPS for form in group
}

_COPULA_HEADS: frozenset[str] = frozenset({"is", "are", "was", "were", "be", "being", "been"})
_NON_VERB_HEADS: frozenset[str] = frozenset(
    {"the", "a", "an", "in", "on", "at", "of", "to", "for", "by", "with", "from", "no", "not", "non"}
)
_SILENT_E_ES_ENDINGS: tuple[str, ...] = (
    "ces",
    "ges",
    "zes",
    "tes",
    "des",
    "nes",
    "ves",
    "kes",
    "les",
    "mes",
    "pes",
    "res",
    "ses",
)
_SIBILANT_ES_ENDINGS: tuple[str, ...] = ("xes", "ches", "shes", "sses", "zzes", "oes")


def _inflect_english_verb_head(head: str) -> list[str]:
    """Return safe English verb inflection variants for a single alphabetic head word."""
    low = head.lower()
    if low in _IRREGULAR_PREDICATE_FAMILIES:
        return list(_IRREGULAR_PREDICATE_FAMILIES[low])
    if len(low) < 3 or low in _NON_VERB_HEADS or not low.isalpha():
        return [head]

    forms: list[str] = [low]
    if low.endswith("ies") and len(low) > 4:
        base = low[:-3] + "y"
        forms.extend([base, low[:-3] + "ied", base + "ing"])
    elif low.endswith("ied") and len(low) > 4:
        base = low[:-3] + "y"
        forms.extend([base, low[:-3] + "ies", base + "ing"])
    elif low.endswith("ying") and len(low) > 5:
        base = low[:-3]
        forms.extend([base, base[:-1] + "ies", base[:-1] + "ied"])
    elif low.endswith(_SIBILANT_ES_ENDINGS) and len(low) > 4:
        base = low[:-2]
        forms.extend([base, base + "ed", base + "ing"])
    elif low.endswith("ees") and len(low) > 4:
        base = low[:-1]
        forms.extend([base, base + "d", base + "ing"])
    elif low.endswith(_SILENT_E_ES_ENDINGS) and len(low) > 4:
        base = low[:-1]  # e.g. `forces` -> `force`, `intertwines` -> `intertwine`
        stem = base[:-1]
        forms.extend([base, base + "d", stem + "ing"])
    elif low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 3:
        base = low[:-1]
        forms.extend([base, base + "ed", base + "ing"])
    elif low.endswith("ed") and len(low) > 4:
        base_no_d = low[:-1]
        base_no_ed = low[:-2]
        forms.extend([base_no_ed, base_no_ed + "s", base_no_ed + "ing"])
        if base_no_d.endswith(("ce", "ge", "ze", "te", "de", "ne", "ve", "ke", "le", "me", "pe", "re", "se")):
            forms.extend([base_no_d, base_no_d + "s", base_no_d[:-1] + "ing"])
    elif low.endswith("ing") and len(low) > 5:
        stem = low[:-3]
        forms.extend([stem, stem + "s", stem + "ed", stem + "e", stem + "es", stem + "ed"])
    elif low.endswith("y") and len(low) > 3 and low[-2] not in "aeiou":
        forms.extend([low[:-1] + "ies", low[:-1] + "ied", low + "ing"])
    elif low.endswith("e") and not low.endswith("ee") and len(low) > 3:
        forms.extend([low + "s", low + "d", low[:-1] + "ing"])
    elif low.endswith(("x", "ch", "sh", "ss", "zz", "o")):
        forms.extend([low + "es", low + "ed", low + "ing"])
    else:
        forms.extend([low + "s", low + "ed", low + "ing"])

    dedup: list[str] = []
    seen: set[str] = set()
    for f in forms:
        if f and f not in seen:
            seen.add(f)
            dedup.append(f)
    return dedup


def expand_predicate_inflections(phrase: str) -> list[str]:
    """Generate safe inflection/copula variants for a locked academic predicate phrase."""
    cleaned = re.sub(r"\s+", " ", phrase.strip())
    if not cleaned:
        return []
    m_head = re.match(r"^([A-Za-z-]+)(.*)$", cleaned)
    if not m_head:
        return [cleaned]

    head, rest = m_head.group(1), m_head.group(2)
    head_low = head.lower()

    # Copula-headed predicates (`is quasi-equivalent to`) -> allow copula forms + bare predicate
    if head_low in _COPULA_HEADS and rest.strip():
        tail = rest.strip()
        variants = [cleaned, tail]
        for cop in ("is", "are", "was", "were", "be", "being", "been", "remains", "remain"):
            variants.append(f"{cop} {tail}")
        return list(dict.fromkeys(variants))

    # Past-participle passive phrase ending in `by` (`implemented by`, `generated by`) -> keep exact
    # (plus safe active voice for `implemented by`) so we do not generate ungrammatical `implement by`.
    if head_low.endswith("ed") and re.match(r"^\s+by\b", rest, re.IGNORECASE):
        if head_low == "implemented" and rest.strip().lower() == "by":
            return [cleaned, "implements", "implement", "implementing"]
        return [cleaned]

    variants = [cleaned]
    inflected_heads = _inflect_english_verb_head(head)
    for inf in inflected_heads:
        cand = f"{inf}{rest}"
        if cand.lower() != cleaned.lower():
            variants.append(cand)

    # Support adverb-reordering & nominalization for `<verb> <adverb-ly> <prep>` (e.g.
    # `extends uniquely to` <-> `uniquely extends to` / `unique extension to`).
    m_adv_tail = re.match(r"^\s+([A-Za-z]+ly)\s+(to|through|with|in|on|out)\b(.*)$", rest, re.IGNORECASE)
    if m_adv_tail:
        adv, prep, after = m_adv_tail.group(1), m_adv_tail.group(2), m_adv_tail.group(3)
        for inf in inflected_heads:
            if inf.endswith(("tion", "sion", "ment")):
                if adv.lower() == "uniquely":
                    variants.append(f"unique {inf} {prep}{after}")
            else:
                variants.append(f"{adv} {inf} {prep}{after}")

    return list(dict.fromkeys(variants))


def _compile_single_predicate_piece(form: str) -> str:
    """Compile one predicate surface form into a boundary-aware regex body (supporting optional adverb before particle)."""
    cleaned = re.sub(r"\s+", " ", form.strip())
    tokens = cleaned.split(" ")
    piece_patterns: list[str] = []
    for idx, tok in enumerate(tokens):
        parts = _DASH_SPLIT_RE.split(tok)
        tok_pieces: list[str] = []
        for p in parts:
            if not p:
                continue
            if _DASH_ONLY_RE.match(p):
                tok_pieces.append(r"(?:--|–|-)")
            elif p.isspace():
                tok_pieces.append(r"\s+")
            else:
                tok_pieces.append(re.escape(p))
        piece_patterns.append("".join(tok_pieces))
        if idx + 1 < len(tokens):
            nxt = tokens[idx + 1].lower()
            if idx == 0 and nxt in ("through", "to", "with", "in", "on", "out"):
                piece_patterns.append(r"(?:\s+[A-Za-z]+ly)?\s+")
            else:
                piece_patterns.append(r"\s+")
    body = "".join(piece_patterns)
    prefix = r"(?<![A-Za-z0-9_])" if (cleaned[0].isalnum() or cleaned[0] == "_") else ""
    suffix = r"(?![A-Za-z0-9_])" if (cleaned[-1].isalnum() or cleaned[-1] == "_") else ""
    return f"{prefix}{body}{suffix}"


def compile_locked_predicate_pattern(
    term: str,
    forms: list[str] | None = None,
) -> re.Pattern[str]:
    """Compile an inflection-safe, boundary-aware regex for a locked academic predicate."""
    all_forms: list[str] = []
    seen: set[str] = set()
    for candidate in [term, *(forms or []), *expand_predicate_inflections(term)]:
        c = re.sub(r"\s+", " ", str(candidate).strip())
        if c and c.lower() not in seen:
            seen.add(c.lower())
            all_forms.append(c)
    # Longest forms first to prefer full multi-word spans cleanly
    all_forms.sort(key=len, reverse=True)
    pieces = [_compile_single_predicate_piece(f) for f in all_forms if f]
    if not pieces:
        return re.compile(r"(?!x)x")
    return re.compile("|".join(f"(?:{p})" for p in pieces), re.IGNORECASE)


def match_locked_predicates(
    text: str,
    predicates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition `predicates` into `(present, missing)` strictly outside math/commands/comments."""
    if not predicates:
        return [], []
    if not text:
        return [], list(predicates)

    protected_spans = _find_protected_spans(text, protect_commands=True)
    searchable_ranges = [
        (start, end)
        for start, end, is_protected in _iter_searchable_segments(text, protected_spans)
        if not is_protected
    ]

    present: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for pred in predicates:
        term = str(pred.get("term") or "").strip()
        if not term:
            continue
        forms = list(pred.get("forms") or [])
        pat = compile_locked_predicate_pattern(term, forms=forms)
        if any(pat.search(text[s:e]) for s, e in searchable_ranges):
            present.append(pred)
        else:
            missing.append(pred)
    return present, missing


def select_active_project_locks(
    source_text: str,
    rules: Any | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return ONLY those `.asr-rules.yaml` `locked_terms` & `locked_predicates` present in `source_text`."""
    if rules is None or not source_text or not source_text.strip():
        return [], []

    raw_terms = [str(t).strip() for t in (getattr(rules, "locked_terms", None) or []) if str(t).strip()]
    raw_preds = list(getattr(rules, "locked_predicates", None) or [])

    active_terms = check_forbidden_terms(source_text, raw_terms) if raw_terms else []
    active_preds, _ = match_locked_predicates(source_text, raw_preds) if raw_preds else ([], [])
    return active_terms, active_preds


_SECTION_HEADER_CAPTURE_RE = re.compile(r"^\s*\[([A-Z][A-Z0-9 _-]*)\](.*)$")
_RIGOR_PREFIX_RE = re.compile(r"^\s*\[rigor\s*:\s*[a-z_]+\]\s*", re.IGNORECASE)
_CLAUSE_STARTER_RE = re.compile(
    r"^(?:assuming|provided|whenever|where|when|if|unless|under|for|in|with|"
    r"subject\s+to|holds|applies|restricted\s+to|conditioned\s+on|neglecting|ignoring)\b",
    re.IGNORECASE,
)


def _normalize_entity_for_dedup(token: str, raw: str) -> str:
    """Normalize a masked LaTeX entity for duplicate-placeholder prevention."""
    s = raw.strip()
    if token.startswith(("<MATH_", "<DMATH_")):
        if (s.startswith("$$") and s.endswith("$$") and len(s) >= 4) or (
            s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4
        ) or (s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4):
            inner = s[2:-2]
        elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
            inner = s[1:-1]
        else:
            inner = s
        inner = re.sub(r"\\leq(?:slant)?(?![A-Za-z])", r"\\le", inner)
        inner = re.sub(r"\\geq(?:slant)?(?![A-Za-z])", r"\\ge", inner)
        inner = re.sub(r"\\ne(?![A-Za-z])", r"\\neq", inner)
        inner = re.sub(r"([_^])\{([A-Za-z0-9])\}", r"\1\2", inner)
        inner = re.sub(r"\s+", "", inner)
        return f"MATH:{inner}"
    kind = token.split("_", 1)[0].lstrip("<")
    return f"{kind}:{re.sub(r'\s+', ' ', s)}"


def _extract_normalized_entity_keys(text: str) -> set[str]:
    """Return the set of normalized LaTeX/number entity keys present in ``text``."""
    m = mask_text(text, mask_numbers=True, preserve_comments=True)
    return {_normalize_entity_for_dedup(tok, raw) for tok, raw in m.mapping.items()}


def _premise_present_in_chunk(premise: str, chunk: str) -> bool:
    """Return True if ``premise`` (prose, math condition, or math-prefixed qualifier) appears in ``chunk``."""
    if not premise or not chunk:
        return False
    if premise.lower() in chunk.lower():
        return True

    p_mask = mask_text(premise, mask_numbers=True, preserve_comments=True)
    p_entities = {_normalize_entity_for_dedup(tok, raw) for tok, raw in p_mask.mapping.items()}

    if not p_entities:
        if _compile_locked_term_pattern(premise).search(chunk):
            return True
        from asr.audit import is_prose_qualifier_present

        return is_prose_qualifier_present(premise, chunk, is_clean_prose=False)

    c_entities = _extract_normalized_entity_keys(chunk)
    if not p_entities.issubset(c_entities):
        return False

    # Also check any non-placeholder alphabetic prose words attached to the math entity
    prose_part = PLACEHOLDER_RE.sub(" ", p_mask.masked)
    prose_tokens = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", prose_part)
    if not prose_tokens:
        return True
    chunk_low = chunk.lower()
    for tok in prose_tokens:
        tlow = tok.lower()
        if tlow in chunk_low:
            continue
        if len(tlow) >= 7 and "-" not in tlow and tlow[:6] in chunk_low:
            continue
        return False
    return True


_BARE_WEAK_NEG_FRAGMENT_RE = re.compile(
    r"^(?:"
    r"needs?\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?"
    r"|(?:do|does|did)\s+not\s+(?:need|have)\s+to"
    r"|(?:is|are|was|were|be|been|being)\s+not\s+(?:required|forced|obliged|guaranteed|bound)\s+to"
    r"|(?:may|might|can|could)\s+fail\s+to"
    r"|(?:may|might)\s+not(?:\s+(?:necessarily|always|generally|in\s+general))?"
    r"|(?:(?:do|does|did|is|are|was|were|will|would|should|must|can|could|has|have|had)\s+)?not"
    r"(?:\s*,?\s*in\s+general\s*,?|\s+(?:necessarily|always|generally|guaranteed\s+to|required\s+to|forced\s+to))"
    r"|(?:cannot|can\s+not)\s+(?:necessarily|always|generally|in\s+general)"
    r")$",
    re.IGNORECASE,
)


def _format_bare_weak_neg_clause(frag: str) -> str:
    """Format a standalone weak-negation modality fragment into a grammatical Skeleton IR clause."""
    low = re.sub(r"\s+", " ", frag.strip()).lower()
    if re.match(r"^(?:is|are|was|were|be|been|being)\s+not\s+(?:required|forced|obliged|guaranteed|bound)\s+to$", low):
        return f"The relation {frag.strip()} hold in general"
    if re.match(r"^(?:needs?\s+not|(?:do|does|did)\s+not|(?:may|might|can|could)\s+fail\s+to|(?:may|might)\s+not|(?:cannot|can\s+not)|(?:will|would|should|must)\s+not)\b", low):
        if low.endswith("to"):
            return f"The relation {frag.strip()} hold in general"
        return f"The relation {frag.strip()} hold"
    if re.match(r"^(?:is|are|was|were)\s+not\b", low):
        return f"The property {frag.strip()} satisfied"
    return f"The property is {frag.strip()} satisfied"


def _format_inlined_clause(items: list[str]) -> str:
    """Format one or more missing premises into a clean, neutral Skeleton IR clause."""
    cleaned = [item.strip().rstrip(".") for item in items if item.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        item = cleaned[0]
        if _BARE_WEAK_NEG_FRAGMENT_RE.fullmatch(item):
            text = _format_bare_weak_neg_clause(item)
        elif _CLAUSE_STARTER_RE.match(item):
            text = (item[0].upper() + item[1:]) if item[0].islower() else item
        else:
            text = f"Specifically, {item}"
    else:
        regular_items: list[str] = []
        weak_clauses: list[str] = []
        for it in cleaned:
            if _BARE_WEAK_NEG_FRAGMENT_RE.fullmatch(it):
                weak_clauses.append(_format_bare_weak_neg_clause(it))
            else:
                regular_items.append(it)
        parts_out: list[str] = []
        if len(regular_items) == 1:
            it = regular_items[0]
            if _CLAUSE_STARTER_RE.match(it):
                parts_out.append((it[0].upper() + it[1:]) if it[0].islower() else it)
            else:
                parts_out.append(f"Specifically, {it}")
        elif len(regular_items) == 2:
            parts_out.append(f"Specifically, {regular_items[0]} and {regular_items[1]}")
        elif len(regular_items) > 2:
            parts_out.append(
                f"Specifically, {', '.join(regular_items[:-1])}, and {regular_items[-1]}"
            )
        parts_out.extend(weak_clauses)
        text = "; ".join(parts_out)

    if not text.endswith((".", "!", "?")):
        text += "."
    return text


def _append_clause_to_bullet(bullet_line: str, clause: str) -> str:
    """Fold a concise prose clause onto an existing bullet line without introducing parentheses."""
    eol = ""
    core = bullet_line
    if core.endswith("\r\n"):
        eol = "\r\n"
        core = core[:-2]
    elif core.endswith("\n"):
        eol = "\n"
        core = core[:-1]

    stripped = core.rstrip()
    clean_clause = clause.strip().rstrip(".")
    if not clean_clause:
        return bullet_line
    if stripped.endswith((".", "!", "?")):
        punct = stripped[-1]
        base = stripped[:-1].rstrip()
        return f"{base}; specifically, {clean_clause}{punct}{eol}"
    return f"{stripped}; specifically, {clean_clause}.{eol}"


def inline_missing_premises_into_skeleton(
    skeleton: str,
    missing_premises: list[str],
) -> str:
    """Deterministically fold missing premises/conditions/math items into ``[POINTS]``.

    Ensures Comet-4.1-Prelude / Comet-4.1-Fugue natively weaves every dropped premise into prose
    without OOD tags or duplicate LaTeX placeholders:
    - If a missing item sits in ``[CONDITIONS]`` or ``[CAVEATS]``, that bullet is promoted
      directly into ``[POINTS]`` (and an empty ``[CONDITIONS]``/``[CAVEATS]`` header is
      removed), preserving the exact LaTeX placeholder multiset.
    - If a missing item is absent from ``[POINTS]`` and introduces no duplicate LaTeX
      entity, it is added as a concise ``[POINTS]`` bullet (with ``[rigor: context]`` when
      the skeleton uses rigor tags).
    - If a missing item contains a LaTeX entity already present in ``[POINTS]`` alongside
      missing prose qualifiers, only the missing prose is folded into the matching bullet
      so no placeholder is ever duplicated.
    """
    skeleton, _ = extract_skeleton_weights(skeleton, drop_cut_candidates=False)

    cleaned_missing: list[str] = []
    seen_missing: set[str] = set()
    for raw in missing_premises:
        item = raw.strip()
        if item and item not in seen_missing:
            seen_missing.add(item)
            cleaned_missing.append(item)

    if not cleaned_missing or not skeleton.strip():
        return skeleton

    eol = "\r\n" if "\r\n" in skeleton else "\n"
    has_trailing_nl = skeleton.endswith(("\n", "\r"))
    lines = skeleton.splitlines(keepends=True)

    # Identify protected math spans so headers inside math are never misparsed
    math_spans = _find_protected_spans(skeleton, protect_commands=False)
    line_offsets: list[int] = []
    pos = 0
    for ln in lines:
        line_offsets.append(pos)
        pos += len(ln)

    def _in_math(offset: int) -> bool:
        return any(s <= offset < e for s, e in math_spans)

    # Partition into sections: list of [section_name, header_line_or_None, body_lines]
    sections: list[list[object]] = []
    preamble_lines: list[str] = []
    current_sec: list[object] | None = None

    for idx, ln in enumerate(lines):
        m_hdr = None if _in_math(line_offsets[idx]) else _SECTION_HEADER_CAPTURE_RE.match(ln)
        if m_hdr:
            sec_name = m_hdr.group(1).strip().upper()
            current_sec = [sec_name, ln, []]
            sections.append(current_sec)
        elif current_sec is None:
            preamble_lines.append(ln)
        else:
            body_list: list[str] = current_sec[2]  # type: ignore[assignment]
            body_list.append(ln)

    points_sec: list[object] | None = next(
        (sec for sec in sections if sec[0] == "POINTS"), None
    )

    if points_sec is not None:
        points_body: list[str] = points_sec[2]  # type: ignore[assignment]
        uses_rigor = any(_RIGOR_PREFIX_RE.search(ln.lstrip("-*• \t")) for ln in points_body)

        def _insert_points_bullet(bullet_text: str) -> None:
            """Insert a formatted bullet right after the last non-blank line in `[POINTS]`."""
            body = bullet_text.strip()
            if uses_rigor and not _RIGOR_PREFIX_RE.match(body):
                body = f"[rigor: context] {body}"
            new_line = f"- {body}{eol}"
            if (
                not points_body
                and isinstance(points_sec[1], str)
                and not points_sec[1].endswith(("\n", "\r"))
            ):
                points_sec[1] = points_sec[1] + eol
            # Find last non-blank line in points_body so trailing blank spacing is preserved
            insert_at = len(points_body)
            while insert_at > 0 and not points_body[insert_at - 1].strip():
                insert_at -= 1
            if insert_at > 0 and not points_body[insert_at - 1].endswith(("\n", "\r")):
                points_body[insert_at - 1] = points_body[insert_at - 1] + eol
            points_body.insert(insert_at, new_line)

        handled: set[str] = set()

        # Step A: Promote matching bullets from [CONDITIONS] (and [CAVEATS]) into [POINTS]
        sections_to_drop: set[int] = set()
        for sec_idx, sec in enumerate(sections):
            sec_name = sec[0]
            if sec_name not in ("CONDITIONS", "CAVEATS"):
                continue
            sec_body: list[str] = sec[2]  # type: ignore[assignment]
            kept_body: list[str] = []
            promoted_any = False
            for ln in sec_body:
                m_bul = _LOCKED_TERMS_BULLET_RE.match(ln)
                if m_bul:
                    bul_content = m_bul.group(1).strip()
                    matched_here = [
                        p
                        for p in cleaned_missing
                        if p not in handled and _premise_present_in_chunk(p, bul_content)
                    ]
                    if matched_here:
                        _insert_points_bullet(bul_content)
                        # Mark all missing premises satisfied by this promoted bullet
                        for p in cleaned_missing:
                            if _premise_present_in_chunk(p, bul_content):
                                handled.add(p)
                        promoted_any = True
                        continue
                kept_body.append(ln)
            sec[2] = kept_body
            if promoted_any and not any(ln.strip() for ln in kept_body):
                sections_to_drop.add(sec_idx)

        if sections_to_drop:
            sections = [sec for i, sec in enumerate(sections) if i not in sections_to_drop]

        # Re-read updated full skeleton & [POINTS] text for duplicate-placeholder prevention
        def _render_sections() -> str:
            parts: list[str] = list(preamble_lines)
            for sec in sections:
                hdr = sec[1]
                if isinstance(hdr, str):
                    parts.append(hdr)
                parts.extend(sec[2])  # type: ignore[arg-type]
            return "".join(parts)

        existing_entities = _extract_normalized_entity_keys(_render_sections())
        points_text = "".join(points_body)

        # Step B: Fold any remaining unhandled premises into [POINTS] with zero duplicate entities
        new_bullet_items: list[str] = []
        for premise in cleaned_missing:
            if premise in handled:
                continue
            if _premise_present_in_chunk(premise, points_text):
                handled.add(premise)
                continue

            p_mask = mask_text(premise, mask_numbers=True, preserve_comments=True)
            dup_tokens: set[str] = set()
            fresh_entities: set[str] = set()
            dup_entity_keys: set[str] = set()
            for tok, raw in p_mask.mapping.items():
                ekey = _normalize_entity_for_dedup(tok, raw)
                if ekey in existing_entities:
                    dup_tokens.add(tok)
                    dup_entity_keys.add(ekey)
                else:
                    fresh_entities.add(ekey)

            if dup_tokens:
                # Strip already-present LaTeX entities so no placeholder is ever duplicated
                stripped_masked = p_mask.masked
                for tok in dup_tokens:
                    stripped_masked = stripped_masked.replace(tok, " ")
                remaining_mapping = {
                    tok: raw for tok, raw in p_mask.mapping.items() if tok not in dup_tokens
                }
                residual = unmask_text(stripped_masked, remaining_mapping, strict=False)
                residual = re.sub(r"\s+", " ", residual).strip(" ,;:-")
                if residual and (
                    re.search(r"[A-Za-z]{2,}", residual) or fresh_entities
                ) and not _premise_present_in_chunk(residual, points_text):
                    # Try to fold into the [POINTS] bullet that already holds the entity
                    folded = False
                    for b_idx, b_line in enumerate(points_body):
                        if not _LOCKED_TERMS_BULLET_RE.match(b_line):
                            continue
                        b_keys = _extract_normalized_entity_keys(b_line)
                        if b_keys & dup_entity_keys:
                            points_body[b_idx] = _append_clause_to_bullet(b_line, residual)
                            folded = True
                            break
                    if not folded:
                        new_bullet_items.append(residual)
                    existing_entities.update(fresh_entities)
                    points_text = "".join(points_body)
            else:
                new_bullet_items.append(premise)
                existing_entities.update(fresh_entities)
            handled.add(premise)

        if new_bullet_items:
            clause = _format_inlined_clause(new_bullet_items)
            if clause:
                _insert_points_bullet(clause)

        rendered = _render_sections()
        # Clean up trailing whitespace/blank lines if original had no trailing newline
        if not has_trailing_nl:
            rendered = rendered.rstrip("\r\n")
        else:
            # Avoid leaving extra blank lines at EOF after removing a bottom section
            while rendered.endswith(eol + eol):
                rendered = rendered[: -len(eol)]
        return rendered

    # Fallback when skeleton has NO `[POINTS]` section (plain bullets or plain prose)
    existing_entities = _extract_normalized_entity_keys(skeleton)
    to_add: list[str] = []
    for premise in cleaned_missing:
        if _premise_present_in_chunk(premise, skeleton):
            continue
        p_mask = mask_text(premise, mask_numbers=True, preserve_comments=True)
        dup_tokens = {
            tok
            for tok, raw in p_mask.mapping.items()
            if _normalize_entity_for_dedup(tok, raw) in existing_entities
        }
        fresh_entities = {
            _normalize_entity_for_dedup(tok, raw)
            for tok, raw in p_mask.mapping.items()
            if tok not in dup_tokens
        }
        if dup_tokens:
            stripped_masked = p_mask.masked
            for tok in dup_tokens:
                stripped_masked = stripped_masked.replace(tok, " ")
            remaining_mapping = {
                tok: raw for tok, raw in p_mask.mapping.items() if tok not in dup_tokens
            }
            residual = unmask_text(stripped_masked, remaining_mapping, strict=False)
            residual = re.sub(r"\s+", " ", residual).strip(" ,;:-")
            if residual and (
                re.search(r"[A-Za-z]{2,}", residual) or fresh_entities
            ) and not _premise_present_in_chunk(residual, skeleton):
                to_add.append(residual)
                existing_entities.update(fresh_entities)
        else:
            to_add.append(premise)
            existing_entities.update(fresh_entities)

    if not to_add:
        return skeleton

    clause = _format_inlined_clause(to_add)
    if not clause:
        return skeleton

    is_bullet_list = any(_LOCKED_TERMS_BULLET_RE.match(ln) for ln in lines)
    if is_bullet_list:
        base = skeleton if skeleton.endswith(("\n", "\r")) else skeleton + eol
        out = f"{base}- {clause}"
        return out + eol if has_trailing_nl else out

    stripped = skeleton.rstrip("\r\n")
    out = f"{stripped} {clause}"
    return out + eol if has_trailing_nl else out


def _count_placeholder_error_tokens(hard_errors: list[str]) -> int:
    """Count total individual missing + extra/duplicated placeholder tokens in ``hard_errors``."""
    total = 0
    for err in hard_errors:
        for prefix in _PLACEHOLDER_COUNT_PREFIXES:
            if err.startswith(prefix):
                payload = err[len(prefix) :]
                tokens = [tok.strip() for tok in payload.split(",") if tok.strip()]
                total += len(tokens)
                break
    return total


def _is_catastrophic_error_tag(err: str) -> bool:
    """Return True if a hard-error tag represents a catastrophic structural failure."""
    if err in _CATASTROPHIC_EXACT_ERRORS:
        return True
    return any(err.startswith(prefix) for prefix in _CATASTROPHIC_PREFIX_ERRORS)


def classify_candidate_repairability(
    report: ValidationReport,
    locked_missing: list[str],
    syntax_issues: list[str],
    high_drift_alerts: list[str] | None = None,
    forbidden_hits: list[str] | None = None,
) -> tuple[bool, bool, list[str]]:
    """Classify a candidate into catastrophic, repairable, or completely clean.

    Catastrophic (``is_catastrophic=True``) if ANY of:
    - ``empty_output``, ``multi_paragraph_output`` / ``unexpected_paragraph_split``,
      or ``template_leak`` / ``chat_or_think_leakage`` / ``ir_tag_leakage`` /
      ``markdown_list_or_heading_injection`` in ``report.hard_errors``;
    - ``report.word_ratio`` outside ``[0.40, 3.50]`` (ignoring an unset ``0.0`` default
      when ``source_word_count == 0`` and no empty/too_short error is present);
    - total missing + extra/duplicated placeholder tokens across ``report.hard_errors`` > 3.

    Collects human-actionable non-catastrophic repair tags into ``repair_needed``:
    - non-catastrophic entries from ``report.hard_errors``,
    - ``missing_locked_term:<term>`` for each term in ``locked_missing``,
    - each entry in ``syntax_issues``,
    - ``drift:<code>`` for each alert code in ``high_drift_alerts``,
    - ``forbidden_term:<term>`` for each hit in ``forbidden_hits``.

    Returns ``(is_catastrophic, is_clean, repair_needed)``.
    """
    has_catastrophic_tag = any(_is_catastrophic_error_tag(err) for err in report.hard_errors)

    ratio = report.word_ratio
    ratio_meaningful = (
        ratio != 0.0
        or report.source_word_count > 0
        or any(err.startswith("too_short") for err in report.hard_errors)
    )
    ratio_catastrophic = ratio_meaningful and (
        ratio < MIN_REPAIRABLE_WORD_RATIO or ratio > MAX_REPAIRABLE_WORD_RATIO
    )

    ph_error_count = _count_placeholder_error_tokens(report.hard_errors)
    ph_catastrophic = ph_error_count > MAX_REPAIRABLE_PLACEHOLDER_ERRORS

    is_catastrophic = has_catastrophic_tag or ratio_catastrophic or ph_catastrophic

    repair_needed: list[str] = []
    seen: set[str] = set()

    def _add_repair(tag: str) -> None:
        if tag and tag not in seen:
            seen.add(tag)
            repair_needed.append(tag)

    for err in report.hard_errors:
        if _is_catastrophic_error_tag(err):
            continue
        if ratio_catastrophic and (err.startswith("too_short") or err.startswith("too_long")):
            continue
        if ph_catastrophic and any(err.startswith(p) for p in _PLACEHOLDER_COUNT_PREFIXES):
            continue
        _add_repair(err)

    for term in locked_missing:
        cleaned_term = term.strip()
        if cleaned_term:
            _add_repair(f"missing_locked_term:{cleaned_term}")

    for issue in syntax_issues:
        _add_repair(issue)

    for code in high_drift_alerts or []:
        cleaned_code = code.strip()
        if cleaned_code:
            tag = cleaned_code if cleaned_code.startswith("drift:") else f"drift:{cleaned_code}"
            _add_repair(tag)

    for hit in forbidden_hits or []:
        cleaned_hit = hit.strip()
        if cleaned_hit:
            tag = (
                cleaned_hit
                if cleaned_hit.startswith("forbidden_term:")
                else f"forbidden_term:{cleaned_hit}"
            )
            _add_repair(tag)

    is_clean = (not is_catastrophic) and (len(repair_needed) == 0)
    return is_catastrophic, is_clean, repair_needed
