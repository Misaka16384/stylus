"""Whole-manuscript visibility-lens diagnostic audits (Stylus v5.2.0).

Design contract (Visibility Lens Only — Zero Soft Pass/Fail Verdicts):
- All deterministic helpers in this module act strictly as a diagnostic microscope:
  they report factual observations, distribution counts, exact `file:line` locations,
  and short excerpts (`observations`, `inventory`, `clues`), NEVER soft pass/fail verdicts
  and NEVER soft error blockers.
- Acyclic dependency graph: imports only stdlib + `asr.masker`, `asr.mentor_lint`,
  `asr.pdf_render`, `asr.rules` (NEVER `asr.scanner` or `asr.build_check`).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Protocol

from asr.masker import PLACEHOLDER_RE, _scan_balanced, mask_text
from asr.mentor_lint import split_prose_sentences_for_lint
from asr.pdf_render import expand_symbol_aliases, extract_pdf_text_info
from asr.rules import TRACKED_GREEK_MACROS


class SourceLineLike(Protocol):
    file: str
    line_no: int
    text: str
    region: str
    paragraph_id: int


class SectionNodeLike(Protocol):
    level: int
    title: str
    file: str
    line_no: int
    region: str
    word_count: int
    equation_count: int
    theorem_count: int
    definition_count: int


class FigureFindingLike(Protocol):
    label: str | None
    file: str
    line_no: int
    caption_preview: str
    image_paths: list[str]
    pdf_text_preview: str


class _LocalSourceLine:
    __slots__ = ("file", "line_no", "text", "region", "paragraph_id")

    def __init__(
        self,
        *,
        file: str,
        line_no: int,
        text: str,
        region: str,
        paragraph_id: int = 0,
    ) -> None:
        self.file = file
        self.line_no = line_no
        self.text = text
        self.region = region
        self.paragraph_id = paragraph_id


class _LocalSectionNode:
    __slots__ = ("level", "title", "file", "line_no", "region")

    def __init__(
        self,
        *,
        level: int,
        title: str,
        file: str,
        line_no: int,
        region: str,
    ) -> None:
        self.level = level
        self.title = title
        self.file = file
        self.line_no = line_no
        self.region = region


# ---------------------------------------------------------------------------
# Shared lightweight TeX / Cache helpers (self-contained to avoid scanner import)
# ---------------------------------------------------------------------------

_COMMENT_STRIP_RE = re.compile(r"(?<!\\)%.*$")
_INPUT_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_SECTION_HEAD_RE = re.compile(r"\\(section|subsection|subsubsection|paragraph|letterhead)\*?\s*\{")
_RUNIN_EMPH_HEAD_RE = re.compile(r"^\s*\\(?:emph|textit)\{([^{}]{2,80}?)\}[.:]?\s*(?:---|--|—)")
_DISPLAY_MATH_BEGIN_RE = re.compile(
    r"\\begin\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath)\*?\}"
)
_DISPLAY_MATH_END_RE = re.compile(
    r"\\end\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath)\*?\}"
)
_ANNOTATION_MACRO_RE = re.compile(
    r"\\(?:status|pending|origpending|todo|fixme|note|comment|texttt|path|url|declareexternalref)\*?\s*\{"
)
_PAR_CMD_RE = re.compile(r"\\par(?![A-Za-z])")
_PARA_BOUNDARY_BEGIN_RE = re.compile(
    r"\\begin\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath|"
    r"theorem|proposition|lemma|corollary|claim|mainresult|result|definition|notation|"
    r"convention|example|remark|figure|table|center|abstract)\*?\}|\\\[|\$\$"
)
_PARA_BOUNDARY_END_RE = re.compile(
    r"\\end\{(?:equation|align|alignat|gather|multline|flalign|eqnarray|displaymath|"
    r"theorem|proposition|lemma|corollary|claim|mainresult|result|definition|notation|"
    r"convention|example|remark|figure|table|center|abstract)\*?\}|\\\]|\$\$"
)
_LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
_ANY_REF_RE = re.compile(r"\\(?:ref|eqref|cref|Cref|autoref)\{([^}]+)\}")


def _strip_tex_comment(line: str) -> str:
    return _COMMENT_STRIP_RE.sub("", line)


def _extract_braced_arg(text: str, start_brace: int) -> tuple[str, int] | None:
    end = _scan_balanced(text, start_brace, "{", "}")
    if end is None:
        return None
    return text[start_brace + 1 : end - 1], end


def _strip_draft_annotations(text: str) -> str:
    """Remove balanced-brace draft status/TODO/code-filename macros before prose analysis."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _ANNOTATION_MACRO_RE.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        end = _scan_balanced(text, m.end() - 1, "{", "}")
        if end is None:
            pos = m.end()
        else:
            while end < n and text[end] == "{":
                next_end = _scan_balanced(text, end, "{", "}")
                if next_end is None:
                    break
                end = next_end
            out.append(" ")
            pos = end
    return "".join(out)


def _cached_mask_text(
    text: str,
    *,
    mask_numbers: bool,
    cache: dict[tuple[str, bool], Any] | None,
) -> Any:
    if cache is None:
        return mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
    key = (text, mask_numbers)
    res = cache.get(key)
    if res is None:
        res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=False)
        cache[key] = res
    return res


def _get_cached_pdf_info(
    path: str | Path,
    pdf_cache: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    """Reuse `extract_pdf_text_info` cache keyed by `str(Path(path).resolve())`."""
    key = str(Path(path).resolve())
    if pdf_cache is not None and key in pdf_cache:
        return pdf_cache[key]
    info = extract_pdf_text_info(path)
    if pdf_cache is not None:
        pdf_cache[key] = info
    return info


def _iter_lines_with_math_state(
    lines: list[SourceLineLike],
) -> list[tuple[SourceLineLike, bool]]:
    out: list[tuple[SourceLineLike, bool]] = []
    in_env = False
    in_bracket = False
    prev_file: str | None = None

    for ln in lines:
        if ln.file != prev_file:
            in_env = False
            in_bracket = False
            prev_file = ln.file

        has_env_begin = bool(_DISPLAY_MATH_BEGIN_RE.search(ln.text))
        has_env_end = bool(_DISPLAY_MATH_END_RE.search(ln.text))
        has_brk_begin = r"\[" in ln.text
        has_brk_end = r"\]" in ln.text

        if in_env:
            out.append((ln, True))
            if has_env_end:
                in_env = False
        elif in_bracket:
            out.append((ln, True))
            if has_brk_end:
                in_bracket = False
        elif has_env_begin and not has_env_end:
            out.append((ln, True))
            in_env = True
        elif has_brk_begin and not has_brk_end:
            out.append((ln, True))
            in_bracket = True
        else:
            out.append((ln, False))

    return out


def _unmask_placeholders(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    return PLACEHOLDER_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def _collapse_ws(text: str, *, limit: int = 200) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 3)].rstrip() + "..."


def _iter_main_paragraph_blocks(
    lines: list[SourceLineLike],
    caption_line_keys: set[tuple[str, int]],
    annotated: list[tuple[SourceLineLike, bool]],
    *,
    detected_sections_out: list[_LocalSectionNode] | None = None,
) -> list[dict[str, Any]]:
    """Group non-math, non-float `main` lines into paragraph blocks annotated with section index/title."""
    blocks: list[dict[str, Any]] = []
    cur_sec_title = "(opening)"
    cur_sec_idx = 0
    cur_sec_level = 0
    in_float = False
    float_file = ""

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    order: list[tuple[str, int]] = []

    for ann_idx, (ln, in_dm) in enumerate(annotated):
        if ln.file != float_file:
            in_float = False
            float_file = ln.file

        hm = _SECTION_HEAD_RE.search(ln.text)
        if hm and ln.region == "main":
            cmd = hm.group(1)
            extracted = _extract_braced_arg(ln.text, hm.end() - 1)
            cur_sec_title = extracted[0].strip() if extracted else cur_sec_title
            cur_sec_idx += 1
            cur_sec_level = {"section": 1, "letterhead": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4}[cmd]
            if detected_sections_out is not None:
                detected_sections_out.append(
                    _LocalSectionNode(
                        level=cur_sec_level,
                        title=cur_sec_title,
                        file=ln.file,
                        line_no=ln.line_no,
                        region="main",
                    )
                )

        if re.search(r"\\begin\{(?:figure|table)\*?\}", ln.text):
            in_float = True
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue
        if in_float:
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue

        if ln.region != "main" or in_dm:
            continue
        if (ln.file, ln.line_no) in caption_line_keys:
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text)).strip()
        if not cleaned:
            continue
        if re.fullmatch(
            r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?",
            cleaned,
        ):
            continue
        if re.fullmatch(r"\\(?:begin|end)\{[^}]+\}(?:\[[^\]]*\])?", cleaned):
            continue
        if re.match(
            r"^\\(?:setcounter|renewcommand|newcommand|providecommand|makeatletter|makeatother|"
            r"emergencystretch|tableofcontents|clearpage|newpage|part\*?|begingroup|endgroup|"
            r"squeezetable|maketitle|bibliographystyle|bibliography|input|include|label)\b",
            cleaned,
        ):
            continue
        if cleaned in (r"\[", r"\]", "$$", r"\maketitle"):
            continue

        key = (ln.file, ln.paragraph_id)
        line_to_store: SourceLineLike = ln
        if not hm and key not in grouped:
            rm = _RUNIN_EMPH_HEAD_RE.match(cleaned)
            if rm:
                runin_title = rm.group(1).strip().rstrip(".: ")
                if runin_title:
                    cur_sec_title = runin_title
                cur_sec_idx += 1
                cur_sec_level = 4
                if detected_sections_out is not None:
                    detected_sections_out.append(
                        _LocalSectionNode(
                            level=cur_sec_level,
                            title=cur_sec_title,
                            file=ln.file,
                            line_no=ln.line_no,
                            region="main",
                        )
                    )
                post_prose = cleaned[rm.end() :].lstrip()
                if not post_prose:
                    continue
                line_to_store = _LocalSourceLine(
                    file=ln.file,
                    line_no=ln.line_no,
                    text=post_prose,
                    region=ln.region,
                    paragraph_id=ln.paragraph_id,
                )

        if key not in grouped:
            grouped[key] = {
                "file": ln.file,
                "paragraph_id": ln.paragraph_id,
                "section": cur_sec_title,
                "section_idx": cur_sec_idx,
                "section_level": cur_sec_level,
                "start_line": ln.line_no,
                "start_idx": ann_idx,
                "lines": [],
            }
            order.append(key)
        grouped[key]["lines"].append(line_to_store)

    for key in order:
        blk = grouped[key]
        blk["text"] = "\n".join(_strip_draft_annotations(_strip_tex_comment(x.text)) for x in blk["lines"])
        blocks.append(blk)
    return blocks


# ---------------------------------------------------------------------------
# Module 1: PROGRESSIVE_DISCLOSURE_AUDIT
# ---------------------------------------------------------------------------

_ABSTRACT_MACHINERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("auxiliary chain", re.compile(r"\bauxiliary\s+chains?\b", re.IGNORECASE)),
    ("half-chain", re.compile(r"\bhalf[\s-]+chains?\b", re.IGNORECASE)),
    ("shallow circuit", re.compile(r"\bshallow\s+(?:unitary\s+)?circuits?\b", re.IGNORECASE)),
    ("truncation", re.compile(r"\btruncat(?:e|ed|es|ing|ion|ions)\b", re.IGNORECASE)),
    ("explicit construction", re.compile(r"\bexplicit\s+constructions?\b", re.IGNORECASE)),
    ("by induction", re.compile(r"\bby\s+induction\b", re.IGNORECASE)),
    ("proof sketch", re.compile(r"\bproof\s+sketch(?:es)?\b", re.IGNORECASE)),
    ("construction step", re.compile(r"\bconstruction\s+steps?\b", re.IGNORECASE)),
    ("ancilla", re.compile(r"\bancillas?\b", re.IGNORECASE)),
    ("staggered", re.compile(r"\bstaggered\b", re.IGNORECASE)),
    ("unitary circuit", re.compile(r"\bunitary\s+circuits?\b", re.IGNORECASE)),
    ("gauge fixing", re.compile(r"\bgauge[\s-]+fix(?:ed|ing)\b", re.IGNORECASE)),
    ("subalgebra", re.compile(r"\bsubalgebras?\b", re.IGNORECASE)),
    ("tensor-network bond", re.compile(r"\btensor[\s-]+network\s+bonds?\b", re.IGNORECASE)),
    ("numbered step", re.compile(r"\bstep\s+[1-9]\d*\b", re.IGNORECASE)),
)

_INTRO_TITLE_RE = re.compile(r"\bintro(?:duction)?\b", re.IGNORECASE)
_METHOD_TITLE_RE = re.compile(
    r"\b(?:method|methods|setup|model|construction|framework|protocol|formalism|approach|derivation)\b",
    re.IGNORECASE,
)
_OUTLOOK_IGNORE_RE = re.compile(
    r"\b(?:acknowledgments?|acknowledgements?|conclusion|conclusions|outlook|discussion|summary|references)\b",
    re.IGNORECASE,
)
_THEOREM_START_RE = re.compile(
    r"\\begin\{(?:theorem|proposition|lemma|corollary|claim|mainresult|result)\*?\}",
    re.IGNORECASE,
)

_ZOOM_STOPWORDS: frozenset[str] = frozenset(
    {
        "this", "that", "these", "those", "with", "from", "into", "onto", "upon",
        "over", "under", "between", "among", "through", "across", "around", "about",
        "against", "without", "within", "during", "before", "after", "above", "below",
        "have", "having", "been", "being", "were", "will", "would", "shall", "should",
        "could", "might", "must", "their", "there", "here", "then", "thus", "hence",
        "therefore", "however", "moreover", "where", "when", "while", "whereas",
        "although", "though", "because", "since", "unless", "until", "whether", "which",
        "whom", "whose", "what", "each", "every", "some", "many", "more", "most",
        "less", "least", "several", "various", "certain", "other", "another", "same",
        "different", "similar", "only", "also", "even", "still", "just", "very",
        "well", "none", "such", "both", "either", "neither", "respectively", "specifically",
        "explicitly", "directly", "previously", "similarly", "furthermore", "paper",
        "work", "section", "sections", "figure", "figures", "equation", "equations",
        "theorem", "theorems", "lemma", "proposition", "corollary", "result", "results",
        "show", "shows", "shown", "find", "finds", "found", "consider", "considers",
        "considered", "study", "studies", "studied", "prove", "proves", "proved",
        "proven", "demonstrate", "demonstrates", "demonstrated", "establish",
        "establishes", "established", "using", "used", "uses", "give", "gives", "given",
        "take", "takes", "taken", "make", "makes", "made", "obtain", "obtains", "obtained",
        "define", "defines", "defined", "describe", "describes", "described", "remain",
        "remains", "hold", "holds", "follow", "follows", "following", "first", "second",
        "third", "next", "last", "main", "general", "particular", "example", "case",
        "cases", "form", "type", "kind", "part", "parts", "ways", "they", "them",
        "does", "doing", "done", "than", "that", "very", "such",
    }
)


def _extract_zoom_terms(
    raw_text: str,
    *,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> set[str]:
    """Extract non-stopword content terms (`>= 4` chars) and bigrams for zoom-gradient overlap."""
    if not raw_text.strip():
        return set()
    mres = _cached_mask_text(raw_text, mask_numbers=True, cache=mask_cache)
    prose = PLACEHOLDER_RE.sub(" ", mres.masked)
    prose = re.sub(r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}", r"\1", prose)
    prose = re.sub(r"\\[A-Za-z@]+\*?", " ", prose)
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z-]+", prose)]
    content_words = [
        w.strip("-") for w in words if len(w.strip("-")) >= 4 and w.strip("-") not in _ZOOM_STOPWORDS
    ]
    terms: set[str] = set(content_words)
    for w1, w2 in zip(content_words, content_words[1:]):
        terms.add(f"{w1} {w2}")
    return terms


def audit_progressive_disclosure(
    lines: list[SourceLineLike],
    sections: list[SectionNodeLike],
    *,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> dict[str, Any]:
    """Surface Abstract proof-machinery cues and Abstract -> Intro closing -> Method zoom gradient."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    eff_cap_keys = caption_line_keys if caption_line_keys is not None else set()

    # 1. Collect Abstract lines (preserving exact file:line offsets)
    abs_entries: list[tuple[SourceLineLike, str]] = []
    for ln, in_dm in annotated:
        if ln.region != "abstract" or in_dm:
            continue
        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        cleaned = re.sub(r"\\(?:begin|end)\{abstract\}", "", cleaned).strip()
        if cleaned:
            abs_entries.append((ln, cleaned))

    abstract_loc: str | None = (
        f"{abs_entries[0][0].file}:{abs_entries[0][0].line_no}" if abs_entries else None
    )
    abs_joined = "\n".join(txt for _ln, txt in abs_entries)

    machinery_hits: list[dict[str, Any]] = []
    if abs_entries:
        line_offsets: list[int] = []
        off = 0
        for _ln, txt in abs_entries:
            line_offsets.append(off)
            off += len(txt) + 1

        mres_abs = _cached_mask_text(abs_joined, mask_numbers=False, cache=mask_cache)
        masked_sents = split_prose_sentences_for_lint(mres_abs.masked)
        search_cursor = 0

        for sm in masked_sents:
            # Replace placeholders with space for cue matching, unmask for excerpt & offset lookup
            prose_for_cues = PLACEHOLDER_RE.sub(" ", sm)
            prose_for_cues = re.sub(
                r"\\(?:emph|textbf|textit|textrm|textsl|textsc)\{([^{}]*)\}", r"\1", prose_for_cues
            )
            matched_cues = [
                cue_name
                for cue_name, pat in _ABSTRACT_MACHINERY_PATTERNS
                if pat.search(prose_for_cues)
            ]
            unmasked_sent = _unmask_placeholders(sm, mres_abs.mapping)
            # Track exact file:line of sentence start
            probe_tokens = [tok for tok in re.split(r"\s+", unmasked_sent.strip()) if tok][:3]
            pos_found = -1
            for tok in probe_tokens:
                idx = abs_joined.find(tok, search_cursor)
                if idx != -1:
                    pos_found = idx
                    break
            if pos_found == -1:
                pos_found = search_cursor
            else:
                search_cursor = pos_found + 1

            line_idx = max(0, bisect_right(line_offsets, pos_found) - 1)
            src_ln = abs_entries[line_idx][0]

            if matched_cues:
                machinery_hits.append(
                    {
                        "location": f"{src_ln.file}:{src_ln.line_no}",
                        "cues": matched_cues,
                        "excerpt": _collapse_ws(unmasked_sent, limit=200),
                    }
                )

    # 2. Locate Intro closing & Method sections
    detected_main_secs: list[_LocalSectionNode] = []
    main_blocks = _iter_main_paragraph_blocks(
        lines, eff_cap_keys, annotated, detected_sections_out=detected_main_secs
    )
    ext_main_secs = [s for s in sections if s.region == "main"]
    main_secs: list[Any] = detected_main_secs if detected_main_secs else ext_main_secs

    # Map section_idx (1-based order of _SECTION_HEAD_RE / run-in headings in main) -> blocks
    blocks_by_sec_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for blk in main_blocks:
        blocks_by_sec_idx[int(blk["section_idx"])].append(blk)

    # Find first main section matching Intro
    intro_sec_idx: int | None = None
    for idx_1, sec in enumerate(main_secs, start=1):
        if _INTRO_TITLE_RE.search(sec.title):
            intro_sec_idx = idx_1
            break

    intro_closing_blocks: list[dict[str, Any]] = []
    used_sec1_as_intro = False
    if intro_sec_idx is not None:
        # Include blocks in intro_sec_idx (and any child subsections before next level-1 heading)
        intro_lvl = main_secs[intro_sec_idx - 1].level
        collected: list[dict[str, Any]] = []
        for idx_k in range(intro_sec_idx, len(main_secs) + 1):
            if idx_k > intro_sec_idx and main_secs[idx_k - 1].level <= intro_lvl:
                break
            collected.extend(blocks_by_sec_idx.get(idx_k, []))
        intro_closing_blocks = collected[-2:]
    elif len(main_secs) >= 2 or (len(main_secs) == 1 and blocks_by_sec_idx.get(0)):
        # Untitled opening introduction (section_idx 0) first; only fall back to section 1 if index 0 is empty
        intro_closing_blocks = blocks_by_sec_idx.get(0, [])[-2:]
        if not intro_closing_blocks and len(main_secs) >= 2:
            intro_closing_blocks = blocks_by_sec_idx.get(1, [])[-2:]
            used_sec1_as_intro = bool(intro_closing_blocks)
    else:
        # Sectionless PRL letter: blocks before first theorem environment (or opening blocks)
        first_thm_ann_idx: int | None = None
        for ann_idx, (ln, _in_dm) in enumerate(annotated):
            if ln.region == "main" and _THEOREM_START_RE.search(ln.text):
                first_thm_ann_idx = ann_idx
                break
        if first_thm_ann_idx is not None:
            pre_thm = [b for b in main_blocks if int(b["start_idx"]) < first_thm_ann_idx]
            intro_closing_blocks = pre_thm[-2:] if pre_thm else main_blocks[:2]
        elif main_blocks:
            intro_closing_blocks = main_blocks[:2]

    intro_closing_loc: str | None = (
        f"{intro_closing_blocks[0]['file']}:{intro_closing_blocks[0]['start_line']}"
        if intro_closing_blocks
        else None
    )
    intro_closing_text = "\n".join(b["text"] for b in intro_closing_blocks)

    # Find first Method/Setup/Model/Construction/... section distinct from intro
    method_sec_idx: int | None = None
    for idx_1, sec in enumerate(main_secs, start=1):
        if idx_1 == intro_sec_idx:
            continue
        if _METHOD_TITLE_RE.search(sec.title):
            method_sec_idx = idx_1
            break
    if method_sec_idx is None:
        for idx_1, sec in enumerate(main_secs, start=1):
            if idx_1 == intro_sec_idx or (used_sec1_as_intro and idx_1 == 1):
                continue
            if _OUTLOOK_IGNORE_RE.search(sec.title):
                continue
            method_sec_idx = idx_1
            break

    method_blocks: list[dict[str, Any]] = []
    method_loc: str | None = None
    if method_sec_idx is not None:
        m_sec = main_secs[method_sec_idx - 1]
        method_loc = f"{m_sec.file}:{m_sec.line_no}"
        m_lvl = m_sec.level
        for idx_k in range(method_sec_idx, len(main_secs) + 1):
            if idx_k > method_sec_idx and main_secs[idx_k - 1].level <= m_lvl:
                break
            method_blocks.extend(blocks_by_sec_idx.get(idx_k, []))
    elif not main_secs and main_blocks:
        # Sectionless fallback: blocks starting from first theorem or later half of main
        intro_end = int(intro_closing_blocks[-1]["start_idx"]) if intro_closing_blocks else -1
        later_blocks = [b for b in main_blocks if int(b["start_idx"]) > intro_end]
        if later_blocks:
            method_blocks = later_blocks[:3]
            method_loc = f"{method_blocks[0]['file']}:{method_blocks[0]['start_line']}"

    method_text = "\n".join(b["text"] for b in method_blocks)

    # 3. Term & 2-gram overlaps
    abs_terms = _extract_zoom_terms(abs_joined, mask_cache=mask_cache)
    intro_terms = _extract_zoom_terms(intro_closing_text, mask_cache=mask_cache)
    method_terms = _extract_zoom_terms(method_text, mask_cache=mask_cache)

    abs_intro = sorted(abs_terms & intro_terms)
    intro_method = sorted(intro_terms & method_terms)
    abs_method = sorted(abs_terms & method_terms)

    observations: list[str] = []
    if machinery_hits:
        observations.append(
            f"Abstract contains {len(machinery_hits)} sentence(s) with proof/construction-machinery cues "
            f"(e.g., {', '.join(machinery_hits[0]['cues'][:3])} at {machinery_hits[0]['location']})."
        )
    elif abs_entries:
        observations.append("Abstract contains 0 detected proof/construction-machinery cues.")
    else:
        observations.append("No abstract region detected in manuscript.")

    observations.append(
        "Zoom-gradient term/2-gram overlaps: "
        f"abstract∩intro_closing={len(abs_intro)}, "
        f"intro_closing∩method={len(intro_method)}, "
        f"abstract∩method={len(abs_method)}."
    )
    missing_anchors = [
        name
        for name, loc in (
            ("abstract", abstract_loc),
            ("intro_closing", intro_closing_loc),
            ("method", method_loc),
        )
        if loc is None
    ]
    if missing_anchors:
        observations.append(f"Zoom-gradient section(s) not located: {', '.join(missing_anchors)}.")

    return {
        "rule_id": "PROGRESSIVE_DISCLOSURE_AUDIT",
        "abstract_machinery_sentences": machinery_hits[:15],
        "total_abstract_machinery_sentences": len(machinery_hits),
        "sections_located": {
            "abstract": abstract_loc,
            "intro_closing": intro_closing_loc,
            "method": method_loc,
        },
        "excerpts": {
            "abstract": _collapse_ws(abs_joined, limit=280),
            "intro_closing": _collapse_ws(intro_closing_text, limit=280),
            "method": _collapse_ws(method_text, limit=280),
        },
        "term_overlap": {
            "abstract_intro_terms": abs_intro[:15],
            "intro_method_terms": intro_method[:15],
            "abstract_method_terms": abs_method[:15],
            "abstract_intro_overlap_count": len(abs_intro),
            "intro_method_overlap_count": len(intro_method),
            "abstract_method_overlap_count": len(abs_method),
        },
        "observations": observations,
    }


# ---------------------------------------------------------------------------
# Module 2: NOTATION_ERGONOMICS_AUDIT (Layer A)
# ---------------------------------------------------------------------------

_STD_UPRIGHT_OP_EXEMPTIONS: frozenset[str] = frozenset(
    {
        "id", "re", "im", "tr", "max", "min", "sup", "inf", "exp", "log", "ln",
        "det", "dim", "ker", "mod", "const", "eff", "sin", "cos", "tan", "cot",
        "sec", "csc", "sinh", "cosh", "tanh", "arg", "deg", "gcd", "hom", "rank",
        "sgn", "diag", "lim", "limsup", "liminf", "pr", "span", "vol", "res",
        "ord", "char", "spec", "dom", "cod", "ob", "mor", "end", "aut", "ext", "tor",
    }
)

_PROSE_IN_MATH_WORDS: frozenset[str] = frozenset(
    {
        "if", "for", "and", "or", "where", "when", "all", "with", "to", "in",
        "on", "of", "by", "as", "is", "are", "not", "no", "only", "such", "that",
        "then", "else", "each", "every", "some", "any", "from", "at", "via",
        "otherwise",
    }
)

_PLACEHOLDER_SUBSCRIPTS: frozenset[str] = frozenset(
    {
        "sym", "new", "test", "tmp", "temp", "aux", "foo", "bar", "misc",
        "gen", "custom", "orig",
    }
)

_SYMBOLIC_INDEX_SUBSCRIPTS: frozenset[str] = frozenset(
    {"i", "j", "k", "m", "n", "r", "s", r"\ell"}
)

_DECLARE_OP_FULL_RE = re.compile(r"\\DeclareMathOperator\*?\s*\{(\\[A-Za-z@]+)\}\s*\{")
_UPRIGHT_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|operatorname|text|textrm|textup|mathsf)\s*\{([^{}]+)\}"
)

_TAUTOLOGICAL_MATH_PH_RE = re.compile(r"<MATH_[1-9]\d*>")
_TAUTOLOGICAL_BEFORE_RE = re.compile(
    r"(?:^|[\s(\[~,;:])([A-Za-z][A-Za-z0-9]{1,9})((?:\s+[A-Za-z-]+){0,2})\s*$"
)
_COMMON_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "an", "and", "or", "but", "for", "nor", "in", "on", "at", "to",
        "from", "by", "with", "as", "is", "are", "was", "were", "be", "this",
        "that", "these", "those", "we", "it", "if", "of", "no", "not", "let",
    }
)


def _extract_upright_token_from_body(body: str, *, is_declare_op: bool = False) -> str | None:
    stripped = body.strip()
    if is_declare_op:
        tok = re.sub(r"\\[A-Za-z@]+\s*|\{|\}", "", stripped).strip()
        letters = re.findall(r"[A-Za-z]+", tok)
        if letters and len("".join(letters)) >= 2:
            lead = re.match(r"([A-Za-z]{2,})", tok)
            cand = lead.group(1) if lead else "".join(letters)
            if cand.lower() not in _STD_UPRIGHT_OP_EXEMPTIONS:
                return cand
        return None

    m = _UPRIGHT_WRAPPER_RE.search(stripped)
    if m:
        inner = m.group(1).strip()
        if re.search(r"\s", inner):
            return None
        lead = re.match(r"^([A-Za-z]{2,})", inner)
        if lead:
            cand = lead.group(1)
            if cand.lower() not in _STD_UPRIGHT_OP_EXEMPTIONS and cand.lower() not in _PROSE_IN_MATH_WORDS:
                return cand
    return None


def _build_upright_op_macros(
    lines: list[SourceLineLike],
    custom_macros: dict[str, str],
) -> dict[str, str]:
    upright: dict[str, str] = {}
    for name, body in custom_macros.items():
        tok = _extract_upright_token_from_body(body, is_declare_op=False)
        if tok:
            upright[name] = tok

    preamble_blob = "\n".join(
        _strip_tex_comment(ln.text)
        for ln in lines
        if ln.region == "preamble" or "macro" in ln.file.lower()
    )
    for m in _DECLARE_OP_FULL_RE.finditer(preamble_blob):
        name = m.group(1)
        extracted = _extract_braced_arg(preamble_blob, m.end() - 1)
        if not extracted:
            continue
        tok = _extract_upright_token_from_body(extracted[0], is_declare_op=True)
        if tok:
            upright[name] = tok

    return upright


def _strip_math_delimiters(math_tex: str) -> str:
    s = math_tex.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        return s[2:-2]
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        return s[1:-1]
    if s.startswith(r"\[") and s.endswith(r"\]") and len(s) >= 4:
        return s[2:-2]
    if s.startswith(r"\(") and s.endswith(r"\)") and len(s) >= 4:
        return s[2:-2]
    return re.sub(r"^\\begin\{[^}]+\}|\\end\{[^}]+\}$", "", s).strip()


def _consume_scripts(text: str, pos: int) -> int:
    n = len(text)
    cur = pos
    for _ in range(2):
        probe = cur
        while probe < n and text[probe].isspace():
            probe += 1
        if probe >= n or text[probe] not in ("_", "^"):
            break
        cur = probe + 1
        while cur < n and text[cur].isspace():
            cur += 1
        if cur >= n:
            break
        if text[cur] == "{":
            end = _scan_balanced(text, cur, "{", "}")
            if end is None:
                return cur
            cur = end
        elif text[cur] == "\\":
            m = re.match(r"\\[A-Za-z@]+", text[cur:])
            cur += len(m.group(0)) if m else 1
        else:
            cur += 1
    return cur


def _find_adjacent_upright_runs(
    math_inner: str,
    upright_op_macros: dict[str, str],
) -> list[list[str]]:
    """Find runs of >=2 adjacent upright multi-letter operator expressions separated only by whitespace."""
    n = len(math_inner)
    atoms: list[tuple[int, int, str]] = []
    pos = 0

    while pos < n:
        if math_inner[pos] != "\\":
            pos += 1
            continue

        # Check upright wrapper: \mathrm{...}, \operatorname{...}, \text{...}
        wm = re.match(r"\\(mathrm|operatorname|text|textrm|textup|mathsf)\s*\{", math_inner[pos:])
        if wm:
            cmd_name = wm.group(1)
            brace_start = pos + wm.end() - 1
            brace_end = _scan_balanced(math_inner, brace_start, "{", "}")
            if brace_end is not None:
                content = math_inner[brace_start + 1 : brace_end - 1].strip()
                is_prose_text = False
                if cmd_name in ("text", "textrm", "textup"):
                    stripped_prose = content.lower().strip(".,;:!? ")
                    if re.search(r"\s", content) or stripped_prose in _PROSE_IN_MATH_WORDS:
                        is_prose_text = True
                letters_only = re.findall(r"[A-Za-z]+", content)
                alpha_count = sum(len(x) for x in letters_only)
                is_std_exempt = content.lower() in _STD_UPRIGHT_OP_EXEMPTIONS
                if (
                    not is_prose_text
                    and alpha_count >= 2
                    and not is_std_exempt
                    and content.lower() not in _PROSE_IN_MATH_WORDS
                ):
                    atom_end = _consume_scripts(math_inner, brace_end)
                    atoms.append((pos, atom_end, math_inner[pos:atom_end].strip()))
                    pos = atom_end
                    continue
            pos += 1
            continue

        # Check upright macro from upright_op_macros
        cm = re.match(r"\\[A-Za-z@]+", math_inner[pos:])
        if cm:
            macro_name = cm.group(0)
            if macro_name in upright_op_macros:
                atom_end = _consume_scripts(math_inner, pos + len(macro_name))
                atoms.append((pos, atom_end, math_inner[pos:atom_end].strip()))
                pos = atom_end
                continue
            pos += len(macro_name)
            continue

        pos += 1

    if len(atoms) < 2:
        return []

    runs: list[list[str]] = []
    cur_run = [atoms[0][2]]
    prev_end = atoms[0][1]

    for start, end, expr in atoms[1:]:
        between = math_inner[prev_end:start]
        if between == "" or between.isspace():
            cur_run.append(expr)
        else:
            if len(cur_run) >= 2:
                runs.append(cur_run)
            cur_run = [expr]
        prev_end = end

    if len(cur_run) >= 2:
        runs.append(cur_run)
    return runs


_SUBSCRIPT_BASE_RE = re.compile(
    r"(\\[A-Za-z@]+(?:\s*\{[^{}]*\})?|(?<![A-Za-z0-9\\])[A-Za-z])\s*_"
)


def _iter_subscripts(span: str) -> list[tuple[str, str]]:
    """Extract `(base_symbol, raw_subscript)` pairs with balanced-brace support for nested `_{\\mathrm{...}}`."""
    out: list[tuple[str, str]] = []
    n = len(span)
    for m in _SUBSCRIPT_BASE_RE.finditer(span):
        base = re.sub(r"\s+", "", m.group(1))
        pos = m.end()
        while pos < n and span[pos].isspace():
            pos += 1
        if pos >= n:
            continue
        if span[pos] == "{":
            end = _scan_balanced(span, pos, "{", "}")
            if end is None:
                continue
            raw_sub = span[pos:end]
        elif span[pos] == "\\":
            cm = re.match(r"\\[A-Za-z@]+", span[pos:])
            if not cm:
                continue
            raw_sub = cm.group(0)
        elif span[pos].isalnum():
            raw_sub = span[pos]
        else:
            continue
        out.append((base, raw_sub))
    return out


_SUBSCRIPT_FORMAT_CMD_RE = re.compile(
    r"\\(?:mathrm|text|textrm|textup|mathsf|mathtt|mathbf|textbf|textit|emph|mbox|mathit|it)\*?\s*\{"
)


def _unwrap_subscript_formatting(text: str) -> str:
    """Recursively unwrap LaTeX text/font wrappers like `\\mathrm{...}` and `\\text{...}`."""
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        end = _scan_balanced(s, 0, "{", "}")
        if end == len(s):
            s = s[1:-1].strip()
    for _ in range(5):
        out: list[str] = []
        pos = 0
        changed = False
        n = len(s)
        while pos < n:
            m = _SUBSCRIPT_FORMAT_CMD_RE.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            out.append(s[pos : m.start()])
            brace_start = m.end() - 1
            brace_end = _scan_balanced(s, brace_start, "{", "}")
            if brace_end is None:
                out.append(s[m.start() : m.end()])
                pos = m.end()
            else:
                out.append(s[brace_start + 1 : brace_end - 1])
                pos = brace_end
                changed = True
        s = "".join(out).strip()
        if not changed:
            break
    return s


def _normalize_subscript_content(raw_sub: str) -> str:
    return _unwrap_subscript_formatting(raw_sub)


def _extract_subscript_components(raw_sub: str) -> list[str]:
    """Extract component tokens from possibly compound/nested subscripts like `{\\mathrm{eff}, \\text{new}}`."""
    unwrapped = _unwrap_subscript_formatting(raw_sub)
    if not unwrapped:
        return []
    cleaned = unwrapped.replace("{", " ").replace("}", " ")
    return [tok for tok in re.split(r"[,;/\-_\s]+", cleaned) if tok]


def audit_notation_ergonomics(
    lines: list[SourceLineLike],
    custom_macros: dict[str, str],
    *,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> dict[str, Any]:
    """Emit Layer A `notation_ergonomics_clues` (capped at 60, ordered by clue kind)."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    upright_op_macros = _build_upright_op_macros(lines, custom_macros)

    taut_clues: list[dict[str, Any]] = []
    adj_clues: list[dict[str, Any]] = []
    placeholder_sub_clues: list[dict[str, Any]] = []

    sym_index_counts: Counter[str] = Counter()
    numeric_sub_candidates: list[tuple[str, str, str, str]] = []  # (base, sub, loc, snippet)

    for ln, in_dm in annotated:
        if ln.region == "preamble":
            continue
        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        if not cleaned.strip():
            continue
        loc = f"{ln.file}:{ln.line_no}"
        snippet = _collapse_ws(cleaned, limit=140)

        if in_dm:
            math_spans = [cleaned]
        else:
            mres = _cached_mask_text(cleaned, mask_numbers=False, cache=mask_cache)

            # 1. TAUTOLOGICAL_ACRONYM_SYMBOL
            for pm in _TAUTOLOGICAL_MATH_PH_RE.finditer(mres.masked):
                ph = pm.group(0)
                raw_math = mres.mapping.get(ph, "")
                inner = _strip_math_delimiters(raw_math)
                if len(inner) > 70:
                    continue

                before_window = mres.masked[max(0, pm.start() - 60) : pm.start()]
                # Extract up to 3 preceding words (0..2 role words + candidate acronym)
                word_spans = list(re.finditer(r"\b([A-Za-z][A-Za-z0-9-]{1,19})\b", before_window))
                if not word_spans:
                    continue
                # Ensure only whitespace separates last word from <MATH_k>
                if before_window[word_spans[-1].end() :].strip():
                    continue

                matched_sym: str | None = None
                matched_exp: str | None = None
                matched_phrase_prefix: str | None = None

                # Check 0, 1, 2 role words before <MATH_k> (closest candidate first)
                for offset in range(1, min(3, len(word_spans)) + 1):
                    cand_m = word_spans[-offset]
                    acr = cand_m.group(1)
                    if "-" in acr or acr.lower() in _COMMON_TITLE_STOPWORDS:
                        continue
                    upper_cnt = sum(1 for c in acr if c.isupper())
                    if upper_cnt == 0:
                        continue
                    acr_low = acr.lower()
                    between_words = before_window[cand_m.end() :]
                    if re.search(r"[,.;:!?()\[\]]", between_words):
                        break

                    for mc in re.findall(r"\\[A-Za-z@]+", inner):
                        if mc in upright_op_macros:
                            exp_tok = upright_op_macros[mc]
                            mc_stem = mc[1:].lower()
                            if (
                                (upper_cnt >= 2 and (exp_tok.lower() == acr_low or exp_tok.lower().startswith(acr_low) or mc_stem.startswith(acr_low)))
                                or (upper_cnt == 1 and acr == exp_tok)
                            ):
                                matched_sym = mc
                                matched_exp = exp_tok
                                break

                    if matched_sym is None:
                        for wm in _UPRIGHT_WRAPPER_RE.finditer(inner):
                            tok = wm.group(1).strip()
                            if re.search(r"\s", tok):
                                continue
                            if (
                                (upper_cnt >= 2 and (tok.lower() == acr_low or tok.lower().startswith(acr_low)))
                                or (upper_cnt == 1 and acr == tok)
                            ):
                                matched_sym = wm.group(0)
                                matched_exp = tok
                                break

                    if matched_sym is not None:
                        matched_phrase_prefix = before_window[cand_m.start() :]
                        break

                if matched_sym is not None and matched_exp is not None and matched_phrase_prefix is not None:
                    phrase_raw = f"{matched_phrase_prefix}{raw_math}"
                    taut_clues.append(
                        {
                            "kind": "TAUTOLOGICAL_ACRONYM_SYMBOL",
                            "location": loc,
                            "symbol": matched_sym,
                            "expansion": matched_exp,
                            "matched_phrase": _collapse_ws(phrase_raw, limit=80),
                            "snippet": snippet,
                        }
                    )

            math_spans = [
                _strip_math_delimiters(tex)
                for ph, tex in mres.mapping.items()
                if ph.startswith(("<MATH_", "<DMATH_"))
            ]

        # 2 & 3. ADJACENT_UPRIGHT_OPERATORS and AMBIGUOUS_SUBSCRIPT_HINT
        for span in math_spans:
            if not span.strip():
                continue

            for run in _find_adjacent_upright_runs(span, upright_op_macros):
                adj_clues.append(
                    {
                        "kind": "ADJACENT_UPRIGHT_OPERATORS",
                        "location": loc,
                        "operators": run,
                        "snippet": snippet,
                    }
                )

            for base, raw_sub in _iter_subscripts(span):
                if base.startswith("\\") and (
                    base in (
                        r"\sum", r"\prod", r"\int", r"\lim", r"\max", r"\min",
                        r"\sup", r"\inf", r"\log", r"\exp", r"\det", r"\dim",
                        r"\ker", r"\bigcup", r"\bigcap", r"\bigoplus", r"\bigotimes",
                        r"\mathbb", r"\mathcal", r"\mathfrak",
                    )
                    or base.startswith(r"\mathbb{")
                ):
                    continue
                norm_sub = _normalize_subscript_content(raw_sub)
                if not norm_sub:
                    continue

                comp_tokens = _extract_subscript_components(raw_sub)
                matched_placeholders = [
                    tok for tok in comp_tokens if tok.lower() in _PLACEHOLDER_SUBSCRIPTS
                ]
                if matched_placeholders:
                    for tok in matched_placeholders:
                        placeholder_sub_clues.append(
                            {
                                "kind": "AMBIGUOUS_SUBSCRIPT_HINT",
                                "location": loc,
                                "symbol": f"{base}_{raw_sub}",
                                "subscript": tok,
                                "reason": "generic_placeholder_subscript",
                                "snippet": snippet,
                            }
                        )
                elif norm_sub in _SYMBOLIC_INDEX_SUBSCRIPTS:
                    sym_index_counts[base] += 1
                elif norm_sub.isdigit():
                    val = int(norm_sub)
                    if val >= 3 or (len(norm_sub) >= 2 and norm_sub not in {"0", "1", "2"}):
                        numeric_sub_candidates.append((base, norm_sub, loc, snippet))

    numeric_sub_clues: list[dict[str, Any]] = []
    for base, num_sub, loc, snippet in numeric_sub_candidates:
        if sym_index_counts[base] >= 2:
            numeric_sub_clues.append(
                {
                    "kind": "AMBIGUOUS_SUBSCRIPT_HINT",
                    "location": loc,
                    "symbol": f"{base}_{num_sub}",
                    "subscript": num_sub,
                    "reason": (
                        f"bare numeric subscript '{num_sub}' on '{base}' alongside "
                        f"{sym_index_counts[base]} symbolic index subscripts"
                    ),
                    "snippet": snippet,
                }
            )

    all_clues = taut_clues + adj_clues + placeholder_sub_clues + numeric_sub_clues
    counts = {
        "TAUTOLOGICAL_ACRONYM_SYMBOL": len(taut_clues),
        "ADJACENT_UPRIGHT_OPERATORS": len(adj_clues),
        "AMBIGUOUS_SUBSCRIPT_HINT": len(placeholder_sub_clues) + len(numeric_sub_clues),
    }
    return {
        "rule_id": "NOTATION_ERGONOMICS_AUDIT",
        "clues": all_clues[:60],
        "total_clues": len(all_clues),
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Module 3: FIGURE_FORWARD_SPOILER (Layer C)
# ---------------------------------------------------------------------------

_GENERIC_COORD_LETTERS: frozenset[str] = frozenset(
    {"x", "y", "z", "t", "i", "j", "k", "n", "m", "L", "N"}
)
_FIG_MENTION_NUM_RE = re.compile(
    r"(?<!SM\s)\bFigs?\.?(?:\s|~)+(\d+(?:\s*(?:,|and|&|-|–|—)\s*\d+)*)"
)
_FIG_MENTION_REF_RE = re.compile(
    r"\bFigs?\.?(?:\s|~)+\\(?:ref|cref|Cref|autoref)\{([^}]+)\}"
)
_SPOILER_SUB_RE = re.compile(
    r"(?<![A-Za-z\\])([A-Za-z])_(\{[A-Za-z0-9\\]+\}|[A-Za-z0-9])(?![A-Za-z0-9])"
)
_SPOILER_DECORATED_RE = re.compile(
    r"\\(?:mathbb|mathcal|mathfrak)\s*(?:\{([^{}]{1,12})\}|([A-Za-z]))"
)


def _extract_domain_symbols_for_spoiler(
    math_tex: str,
    custom_macros: dict[str, str],
    defined_sym_set: set[str],
) -> list[str]:
    inner = _strip_math_delimiters(math_tex)
    inner = re.sub(r"\\label\{[^}]*\}", " ", inner)
    inner = re.sub(r"\\(?:text|textrm|textbf|textit|mbox)\{[^{}]*\}", " ", inner)

    syms: list[str] = []
    for mc in re.findall(r"\\[A-Za-z@]+", inner):
        if mc in custom_macros or mc in TRACKED_GREEK_MACROS or mc in defined_sym_set:
            syms.append(mc)
    for fm in _SPOILER_DECORATED_RE.finditer(inner):
        arg = fm.group(1) or fm.group(2)
        cmd = fm.group(0).split("{")[0].strip()
        syms.append(f"{cmd}{{{arg}}}")
    for sm in _SPOILER_SUB_RE.finditer(inner):
        base = sm.group(1)
        raw_sub = sm.group(2)
        sub = raw_sub[1:-1] if raw_sub.startswith("{") and raw_sub.endswith("}") else raw_sub
        if not sub or base in _GENERIC_COORD_LETTERS:
            continue
        term = f"{base}_{sub}" if (len(sub) == 1 and sub.isalnum()) else f"{base}_{{{sub}}}"
        syms.append(term)
    # Also match multi-char or uppercase defined symbols present in inner
    for ds in defined_sym_set:
        if ds in _GENERIC_COORD_LETTERS or ds in syms:
            continue
        if len(ds) == 1 and ds.isalpha():
            if re.search(rf"(?<![A-Za-z\\]){re.escape(ds)}(?![A-Za-z])", inner):
                syms.append(ds)
        elif ds in inner:
            syms.append(ds)

    return list(dict.fromkeys(syms))


def _alias_matches_pdf_text(alias: str, pdf_text: str) -> bool:
    if not alias or alias in {"(", ")", "{", "}"}:
        return False
    if alias[0].isalnum() and alias[-1].isalnum():
        return bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", pdf_text))
    return alias in pdf_text


def audit_figure_forward_spoilers(
    lines: list[SourceLineLike],
    sections: list[SectionNodeLike],
    figures: list[FigureFindingLike],
    custom_macros: dict[str, str],
    defined_symbols: list[str] | set[str],
    *,
    fig_blocks: list[dict[str, Any]] | None = None,
    caption_line_keys: set[tuple[str, int]] | None = None,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
    pdf_cache: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect later-figure mentions and forward symbols inside main-text figure captions/PDFs."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)
    eff_cap_keys = caption_line_keys if caption_line_keys is not None else set()

    # Map every main line coordinate -> (section_idx, section_title)
    line_sec_info: dict[tuple[str, int], tuple[int, str]] = {}
    cur_sec_idx = 0
    cur_sec_title = "(opening)"
    in_float = False
    float_file = ""
    main_line_keys: set[tuple[str, int]] = set()

    for ln, _in_dm in annotated:
        if ln.region != "main":
            continue
        main_line_keys.add((ln.file, ln.line_no))
        hm = _SECTION_HEAD_RE.search(ln.text)
        if hm:
            cur_sec_idx += 1
            extracted = _extract_braced_arg(ln.text, hm.end() - 1)
            if extracted:
                cur_sec_title = extracted[0].strip()
        line_sec_info[(ln.file, ln.line_no)] = (cur_sec_idx, cur_sec_title)

    # Index FigureFinding by (file, line_no) for image_paths lookup
    fig_by_loc: dict[tuple[str, int], FigureFindingLike] = {
        (f.file, f.line_no): f for f in figures
    }

    # Build ordered main-region figure records (1..K) using fig_blocks when available
    main_figs: list[dict[str, Any]] = []
    if fig_blocks is not None:
        for fb in fig_blocks:
            if fb.get("region") != "main":
                continue
            loc_key = (str(fb["file"]), int(fb["line_no"]))
            f_obj = fig_by_loc.get(loc_key)
            main_figs.append(
                {
                    "label": fb.get("label") or (f_obj.label if f_obj else None),
                    "file": loc_key[0],
                    "line_no": loc_key[1],
                    "cap_text": str(fb.get("cap_text") or ""),
                    "image_paths": list(f_obj.image_paths) if f_obj else [],
                    "pdf_text_preview": f_obj.pdf_text_preview if f_obj else "",
                }
            )
    else:
        for f_obj in figures:
            if (f_obj.file, f_obj.line_no) not in main_line_keys:
                continue
            main_figs.append(
                {
                    "label": f_obj.label,
                    "file": f_obj.file,
                    "line_no": f_obj.line_no,
                    "cap_text": f_obj.caption_preview,
                    "image_paths": list(f_obj.image_paths),
                    "pdf_text_preview": f_obj.pdf_text_preview,
                }
            )

    if not main_figs:
        return []

    fig_index_by_label: dict[str, int] = {}
    fig_by_index: dict[int, dict[str, Any]] = {}
    for idx_1, fdict in enumerate(main_figs, start=1):
        fdict["fig_num"] = idx_1
        fig_by_index[idx_1] = fdict
        lbl = fdict["label"]
        if lbl and lbl not in fig_index_by_label:
            fig_index_by_label[lbl] = idx_1

    # Find each figure label's first main-text citation (outside captions)
    first_fig_ref: dict[str, tuple[int, str, str]] = {}
    for ln, _in_dm in annotated:
        if ln.region != "main":
            continue
        if (ln.file, ln.line_no) in eff_cap_keys:
            continue
        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        sec_idx, sec_title = line_sec_info.get((ln.file, ln.line_no), (0, "(opening)"))
        for rm in _ANY_REF_RE.finditer(cleaned):
            for raw_k in rm.group(1).split(","):
                k = raw_k.strip()
                if k in fig_index_by_label and k not in first_fig_ref:
                    first_fig_ref[k] = (sec_idx, sec_title, f"{ln.file}:{ln.line_no}")

    # Build first_main_sym_sec for domain symbols (excluding captions)
    defined_sym_set = {
        s.strip()
        for s in defined_symbols
        if s and s.strip() and s.strip() not in _GENERIC_COORD_LETTERS
    }
    first_main_sym_sec: dict[str, tuple[int, str, str]] = {}
    for ln, in_dm in annotated:
        if ln.region != "main":
            continue
        if ln.file != float_file:
            in_float = False
            float_file = ln.file
        if re.search(r"\\begin\{(?:figure|table)\*?\}", ln.text):
            in_float = True
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue
        if in_float:
            if re.search(r"\\end\{(?:figure|table)\*?\}", ln.text):
                in_float = False
            continue
        if (ln.file, ln.line_no) in eff_cap_keys:
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        if not cleaned.strip():
            continue
        sec_idx, sec_title = line_sec_info.get((ln.file, ln.line_no), (0, "(opening)"))
        loc = f"{ln.file}:{ln.line_no}"

        if in_dm:
            for sym in _extract_domain_symbols_for_spoiler(cleaned, custom_macros, defined_sym_set):
                if sym not in first_main_sym_sec:
                    first_main_sym_sec[sym] = (sec_idx, sec_title, loc)
        else:
            mres = mask_text(cleaned, mask_numbers=False, preserve_comments=False)
            for ph, tex in mres.mapping.items():
                if not ph.startswith(("<MATH_", "<DMATH_")):
                    continue
                for sym in _extract_domain_symbols_for_spoiler(tex, custom_macros, defined_sym_set):
                    if sym not in first_main_sym_sec:
                        first_main_sym_sec[sym] = (sec_idx, sec_title, loc)

    spoilers: list[dict[str, Any]] = []
    total_figs = len(main_figs)

    for fdict in main_figs:
        lbl = fdict["label"]
        if not lbl or lbl not in first_fig_ref:
            continue
        fig_num = int(fdict["fig_num"])
        fig_loc = f"{fdict['file']}:{fdict['line_no']}"
        fig_ref_sec_idx, fig_ref_sec_title, fig_ref_loc = first_fig_ref[lbl]

        # Retrieve embedded PDF text via shared pdf_cache
        pdf_chunks: list[str] = []
        for img_path in fdict["image_paths"]:
            if not str(img_path).lower().endswith(".pdf"):
                continue
            info = _get_cached_pdf_info(img_path, pdf_cache)
            if info.get("available") and info.get("full_text"):
                pdf_chunks.append(str(info["full_text"]))
        pdf_text = "\n".join(pdf_chunks)
        if not pdf_text and fdict.get("pdf_text_preview"):
            pdf_text = str(fdict["pdf_text_preview"])

        # (a) Later Figure Mentions in full caption + embedded PDF text
        mentioned_later: set[int] = set()
        for src_text in (fdict["cap_text"], pdf_text):
            if not src_text:
                continue
            for fm in _FIG_MENTION_NUM_RE.finditer(src_text):
                for num_s in re.findall(r"\d+", fm.group(1)):
                    m_num = int(num_s)
                    if fig_num < m_num <= total_figs:
                        mentioned_later.add(m_num)
            for rm in _FIG_MENTION_REF_RE.finditer(src_text):
                for raw_k in rm.group(1).split(","):
                    m_num = fig_index_by_label.get(raw_k.strip())
                    if m_num is not None and m_num > fig_num:
                        mentioned_later.add(m_num)

        for m_num in sorted(mentioned_later):
            target_fig = fig_by_index[m_num]
            t_lbl = target_fig.get("label")
            if t_lbl and t_lbl in first_fig_ref:
                m_sec_idx, m_sec_title, m_loc = first_fig_ref[t_lbl]
                if m_sec_idx <= fig_ref_sec_idx:
                    continue
                spoilers.append(
                    {
                        "rule_id": "FIGURE_FORWARD_SPOILER",
                        "kind": "later_figure_mention",
                        "figure_label": lbl,
                        "figure_location": fig_loc,
                        "fig_ref_sec": fig_ref_sec_title,
                        "fig_ref_loc": fig_ref_loc,
                        "item": f"Fig. {m_num}",
                        "sym_def_sec": m_sec_title,
                        "sym_def_loc": m_loc,
                        "detail": (
                            f"Fig. {fig_num} ('{lbl}', first cited in '{fig_ref_sec_title}') mentions "
                            f"Fig. {m_num}, whose first main-text citation occurs later in '{m_sec_title}' ({m_loc})."
                        ),
                    }
                )
            else:
                spoilers.append(
                    {
                        "rule_id": "FIGURE_FORWARD_SPOILER",
                        "kind": "later_figure_mention",
                        "figure_label": lbl,
                        "figure_location": fig_loc,
                        "fig_ref_sec": fig_ref_sec_title,
                        "fig_ref_loc": fig_ref_loc,
                        "item": f"Fig. {m_num}",
                        "sym_def_sec": None,
                        "sym_def_loc": None,
                        "detail": (
                            f"Fig. {fig_num} ('{lbl}', first cited in '{fig_ref_sec_title}') mentions "
                            f"Fig. {m_num}, which is not cited in main text."
                        ),
                    }
                )

        # (b) Forward Symbols in Figure PDF Text
        if pdf_text:
            seen_fwd_syms: set[str] = set()
            for sym, (sym_sec_idx, sym_sec_title, sym_loc) in sorted(first_main_sym_sec.items()):
                if sym_sec_idx <= fig_ref_sec_idx or sym in seen_fwd_syms:
                    continue
                aliases = set(expand_symbol_aliases(sym))
                if sym in custom_macros:
                    aliases |= expand_symbol_aliases(custom_macros[sym])
                # Also allow flattened subscript form (e.g., B_m -> Bm) for subscripted domain symbols
                if "_" in sym:
                    aliases.add(re.sub(r"_\{?([A-Za-z0-9]+)\}?", r"\1", sym))
                if any(_alias_matches_pdf_text(a, pdf_text) for a in aliases):
                    seen_fwd_syms.add(sym)
                    spoilers.append(
                        {
                            "rule_id": "FIGURE_FORWARD_SPOILER",
                            "kind": "forward_symbol",
                            "figure_label": lbl,
                            "figure_location": fig_loc,
                            "fig_ref_sec": fig_ref_sec_title,
                            "fig_ref_loc": fig_ref_loc,
                            "item": sym,
                            "sym_def_sec": sym_sec_title,
                            "sym_def_loc": sym_loc,
                            "detail": (
                                f"Fig. {fig_num} ('{lbl}', first cited in '{fig_ref_sec_title}' at {fig_ref_loc}) "
                                f"displays symbol '{sym}', first introduced in main text in '{sym_sec_title}' ({sym_loc})."
                            ),
                        }
                    )

    return spoilers


# ---------------------------------------------------------------------------
# Module 4: CROSSREF_STYLE_UNIFORMITY
# ---------------------------------------------------------------------------

_FIG_CROSSREF_RE = re.compile(
    r"\b(Figures?|Figs?\.)(?:\s|~)+(?:\d+|S\d+|\\(?:ref|eqref|extref|cref|Cref)\{)"
)
_SENT_ABBR_END_RE = re.compile(
    r"(?:^|[\s(\[~])(?:e\.g|i\.e|et\s+al|cf|vs|resp|approx|secs?|eqs?|refs?|figs?|tabs?|apps?|thms?|props?|defs?|lems?|cors?|no|vol|dr|prof|mr|ms)\.$",
    re.IGNORECASE,
)
_EQREF_RE = re.compile(r"\\eqref\{[^}]*\}")


def _is_sentence_initial(prefix_before_hit: str) -> bool:
    stripped = prefix_before_hit.rstrip()
    if not stripped:
        return True
    if stripped[-1] in ("!", "?"):
        return True
    if stripped[-1] == ".":
        if _SENT_ABBR_END_RE.search(stripped):
            return False
        return True
    return False


def _classify_eqref_wrapper(line_text: str, start: int, end: int) -> str:
    before = line_text[:start]
    after = line_text[end:]

    # Check enclosing [...] or (...) containing Eq./Eqs./Equation before \eqref
    last_open_brk = before.rfind("[")
    last_close_brk = before.rfind("]")
    if last_open_brk > last_close_brk:
        between_brk = before[last_open_brk + 1 :]
        if re.match(r"^\s*(?:Eqs?\.?|Equations?)(?:\s|~)+", between_brk, re.IGNORECASE):
            if "]" in after:
                return "bracketed_eq"

    last_open_par = before.rfind("(")
    last_close_par = before.rfind(")")
    if last_open_par > last_close_par:
        between_par = before[last_open_par + 1 :]
        if re.match(r"^\s*(?:Eqs?\.?|Equations?)(?:\s|~)+", between_par, re.IGNORECASE):
            if ")" in after:
                return "paren_eq"

    if re.search(
        r"(?:Eqs?\.?|Equations?)(?:\s|~)+$",
        before,
        re.IGNORECASE,
    ) or re.search(
        r"(?:Eqs\.?|Equations)(?:\s|~)+(?:\\eqref\{[^}]*\}(?:\s*[,;&-–—]+\s*|\s+and\s+))+$",
        before,
        re.IGNORECASE,
    ):
        return "plain_eq"

    return "bare_eqref"


def audit_crossref_style_uniformity(
    lines: list[SourceLineLike],
    *,
    annotated_lines: list[tuple[SourceLineLike, bool]] | None = None,
) -> dict[str, Any]:
    """Inventory `Figure` vs `Fig.` (sentence-initial vs mid-sentence) and `\\eqref` wrapper variants."""
    annotated = annotated_lines if annotated_lines is not None else _iter_lines_with_math_state(lines)

    fig_counts: dict[str, dict[str, int]] = {
        "sentence_initial": {"Figure": 0, "Fig.": 0},
        "mid_sentence": {"Figure": 0, "Fig.": 0},
    }
    fig_hits: list[dict[str, str]] = []

    eqref_counts: dict[str, int] = {
        "bracketed_eq": 0,
        "paren_eq": 0,
        "plain_eq": 0,
        "bare_eqref": 0,
    }
    eqref_hits: list[dict[str, str]] = []

    prev_file: str | None = None
    prev_para: int | None = None
    prev_text = ""

    for ln, in_dm in annotated:
        if ln.region == "preamble" or in_dm:
            if ln.file != prev_file or ln.paragraph_id != prev_para:
                prev_text = ""
                prev_file = ln.file
                prev_para = ln.paragraph_id
            continue

        cleaned = _strip_draft_annotations(_strip_tex_comment(ln.text))
        if not cleaned.strip():
            if ln.file != prev_file or ln.paragraph_id != prev_para:
                prev_text = ""
                prev_file = ln.file
                prev_para = ln.paragraph_id
            elif not ln.text.strip():
                # Only blank non-comment lines reset sentence context; `%` comments inside a wrapped paragraph preserve prev_text
                prev_text = ""
            continue

        if ln.file != prev_file or ln.paragraph_id != prev_para:
            prev_text = ""
            prev_file = ln.file
            prev_para = ln.paragraph_id

        loc = f"{ln.file}:{ln.line_no}"
        snippet = _collapse_ws(cleaned, limit=140)

        for fm in _FIG_CROSSREF_RE.finditer(cleaned):
            raw_prefix = cleaned[: fm.start()]
            eff_prefix = prev_text if not raw_prefix.strip() else raw_prefix
            pos_bucket = "sentence_initial" if _is_sentence_initial(eff_prefix) else "mid_sentence"
            variant = "Figure" if fm.group(1).lower().startswith("figure") else "Fig."
            fig_counts[pos_bucket][variant] += 1
            fig_hits.append(
                {
                    "position": pos_bucket,
                    "variant": variant,
                    "location": loc,
                    "snippet": snippet,
                }
            )

        for em in _EQREF_RE.finditer(cleaned):
            variant = _classify_eqref_wrapper(cleaned, em.start(), em.end())
            eqref_counts[variant] += 1
            eqref_hits.append(
                {
                    "variant": variant,
                    "location": loc,
                    "snippet": snippet,
                }
            )

        prev_text = cleaned

    # Minority locations for Figure vs Fig. (per bucket where both variants appear)
    fig_minority: list[dict[str, str]] = []
    for bucket, default_minority in (("sentence_initial", "Fig."), ("mid_sentence", "Figure")):
        c_fig = fig_counts[bucket]["Figure"]
        c_abb = fig_counts[bucket]["Fig."]
        if c_fig > 0 and c_abb > 0:
            if c_fig < c_abb:
                minority_var = "Figure"
            elif c_abb < c_fig:
                minority_var = "Fig."
            else:
                minority_var = default_minority
            for hit in fig_hits:
                if hit["position"] == bucket and hit["variant"] == minority_var:
                    fig_minority.append(hit)

    # Dominant & minority locations for \eqref
    non_zero_eq = [(k, v) for k, v in eqref_counts.items() if v > 0]
    dominant_eq: str | None = None
    eq_minority: list[dict[str, str]] = []
    if non_zero_eq:
        dominant_eq = max(non_zero_eq, key=lambda kv: kv[1])[0]
        if len(non_zero_eq) >= 2:
            eq_minority = [h for h in eqref_hits if h["variant"] != dominant_eq]

    observations: list[str] = []
    si = fig_counts["sentence_initial"]
    ms = fig_counts["mid_sentence"]
    observations.append(
        f"Figure label counts — sentence_initial: Figure={si['Figure']}, Fig.={si['Fig.']}; "
        f"mid_sentence: Figure={ms['Figure']}, Fig.={ms['Fig.']}."
    )
    if fig_minority:
        observations.append(
            f"Mixed Figure/Fig. style detected in {len(fig_minority)} minority occurrence(s)."
        )
    observations.append(
        "\\eqref wrapper counts — "
        + ", ".join(f"{k}={eqref_counts[k]}" for k in ("bracketed_eq", "paren_eq", "plain_eq", "bare_eqref"))
        + (f" (dominant: {dominant_eq})." if dominant_eq else ".")
    )

    return {
        "rule_id": "CROSSREF_STYLE_UNIFORMITY",
        "figure_style": {
            "sentence_initial": fig_counts["sentence_initial"],
            "mid_sentence": fig_counts["mid_sentence"],
            "minority_locations": fig_minority[:30],
            "total_minority_locations": len(fig_minority),
        },
        "eqref_style": {
            "counts": eqref_counts,
            "dominant_variant": dominant_eq,
            "minority_locations": eq_minority[:30],
            "total_minority_locations": len(eq_minority),
        },
        "observations": observations,
    }


# ---------------------------------------------------------------------------
# Module 5a: SM_STRUCTURE_AND_COMPARISON_TABLES
# ---------------------------------------------------------------------------

_TABLE_ENV_RE = re.compile(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", re.DOTALL)
_COMPARISON_CUE_RE = re.compile(
    r"\b(?:compar[a-z]*|prior|previous|existing|literature|summary|overview|"
    r"benchmark(?:s|ed|ing)?|relation|versus|vs\.?|classification|survey)\b|tab:comp",
    re.IGNORECASE,
)
_TABULAR_BEGIN_RE = re.compile(r"\\begin\{(tabularx|tabular|longtable)\}")


def _expand_colspec_repeats(colspec: str) -> str:
    s = colspec
    for _ in range(6):
        m = re.search(r"\*\s*\{\s*(\d+)\s*\}\s*\{", s)
        if not m:
            break
        end = _scan_balanced(s, m.end() - 1, "{", "}")
        if end is None:
            break
        count = min(int(m.group(1)), 50)
        inner = s[m.end() : end - 1]
        s = s[: m.start()] + (inner * count) + s[end:]
    return s


def _count_tabular_cols(colspec: str) -> int:
    s = _expand_colspec_repeats(colspec)
    # Remove @{...}, !{...}, >{...}, <{...}
    out_chars: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ("@", "!", ">", "<"):
            j = i + 1
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "{":
                end = _scan_balanced(s, j, "{", "}")
                if end is not None:
                    i = end
                    continue
        if ch == "|":
            i += 1
            continue
        out_chars.append(ch)
        i += 1

    cleaned = "".join(out_chars)
    cols = 0
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("p", "m", "b"):
            j = i + 1
            while j < n and cleaned[j].isspace():
                j += 1
            if j < n and cleaned[j] == "{":
                end = _scan_balanced(cleaned, j, "{", "}")
                if end is not None:
                    cols += 1
                    i = end
                    continue
        if ch == "{":
            end = _scan_balanced(cleaned, i, "{", "}")
            i = end if end is not None else i + 1
            continue
        if ch.isalpha():
            cols += 1
        i += 1
    return cols


def _count_tabular_rows(tabular_body: str) -> int:
    # Remove rule commands before counting \\-terminated non-empty rows
    cleaned = re.sub(
        r"\\(?:hline|toprule|midrule|bottomrule)\b|\\(?:cline|cmidrule)(?:\([^)]*\))?\{[^}]*\}",
        " ",
        tabular_body,
    )
    parts = re.split(r"\\\\(?:\s*\[[^\]]*\])?", cleaned)
    rows = 0
    for seg in parts:
        # Check if segment has cell content (non-empty after stripping trailing whitespace/comments)
        if re.search(r"[^\s]", seg):
            rows += 1
    return rows


def audit_sm_structure(
    lines: list[SourceLineLike],
    sections: list[SectionNodeLike],
    *,
    sm_regions: tuple[str, ...] = ("appendix", "supplement"),
    active: bool = True,
    mask_cache: dict[tuple[str, bool], Any] | None = None,
) -> dict[str, Any]:
    """Emit SM heading fragmentation & comparison-table inventory (`SM_STRUCTURE_AND_COMPARISON_TABLES`)."""
    has_sm_content = any(ln.region in sm_regions for ln in lines) or any(
        s.region in sm_regions for s in sections
    )
    if not active or not has_sm_content:
        return {
            "rule_id": "SM_STRUCTURE_AND_COMPARISON_TABLES",
            "checked": False,
            "heading_counts_by_level": {"level_1": 0, "level_2": 0, "level_3": 0, "level_4": 0},
            "subsubsection_count": 0,
            "micro_sections": [],
            "total_micro_sections": 0,
            "comparison_tables": [],
            "total_comparison_tables": 0,
            "observations": [],
        }

    sm_secs = [s for s in sections if s.region in sm_regions]
    level_counts = {"level_1": 0, "level_2": 0, "level_3": 0, "level_4": 0}
    for sec in sm_secs:
        key = f"level_{sec.level}"
        if key in level_counts:
            level_counts[key] += 1
    subsubsection_count = level_counts["level_3"]

    line_idx_map: dict[tuple[str, int], int] = {
        (ln.file, ln.line_no): i for i, ln in enumerate(lines)
    }

    def _span_has_no_prose(sec: SectionNodeLike, next_sec: SectionNodeLike) -> bool:
        start_i = line_idx_map.get((sec.file, sec.line_no))
        end_i = line_idx_map.get((next_sec.file, next_sec.line_no))
        if start_i is None or end_i is None or end_i <= start_i:
            return False
        for i in range(start_i, end_i):
            txt = _strip_draft_annotations(_strip_tex_comment(lines[i].text)).strip()
            if not txt:
                continue
            if i == start_i:
                hm = _SECTION_HEAD_RE.search(txt)
                if hm:
                    after_pos = hm.end() - 1
                    extracted = _extract_braced_arg(txt, after_pos)
                    if extracted is not None:
                        end_pos = extracted[1]
                        # Handle two-arg \letterhead{title}{label}
                        if end_pos < len(txt) and txt[end_pos] == "{":
                            ext2 = _extract_braced_arg(txt, end_pos)
                            if ext2 is not None:
                                end_pos = ext2[1]
                        txt = (txt[: hm.start()] + " " + txt[end_pos:]).strip()
            # Ignore pure structural / label / indexing commands between parent and child headings
            txt = re.sub(r"\\(?:label|index)\s*\{[^{}]*\}", " ", txt)
            txt = re.sub(r"\\(?:phantomsection|noindent|par|clearpage|newpage)\b", " ", txt)
            if re.search(r"[A-Za-z0-9]", txt):
                return False
        return True

    micro_sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(sm_secs):
        has_deeper_child = (idx + 1 < len(sm_secs)) and (sm_secs[idx + 1].level > sec.level)
        is_leaf = not has_deeper_child
        if has_deeper_child and (sec.word_count == 0 or _span_has_no_prose(sec, sm_secs[idx + 1])):
            continue
        if sec.word_count < 150:
            micro_sections.append(
                {
                    "level": sec.level,
                    "title": sec.title,
                    "word_count": sec.word_count,
                    "location": f"{sec.file}:{sec.line_no}",
                    "is_leaf": is_leaf,
                }
            )

    # Scan table/table* environments across non-preamble lines
    by_file: dict[str, list[SourceLineLike]] = defaultdict(list)
    for ln in lines:
        if ln.region != "preamble":
            by_file[ln.file].append(ln)

    comparison_tables: list[dict[str, Any]] = []
    for fname, flines in by_file.items():
        joined = "\n".join(_strip_tex_comment(ln.text) for ln in flines)
        line_starts: list[tuple[int, int, str]] = []
        off = 0
        for ln in flines:
            txt = _strip_tex_comment(ln.text)
            line_starts.append((off, ln.line_no, ln.region))
            off += len(txt) + 1
        starts_only = [s for s, _, _ in line_starts]

        for tm in _TABLE_ENV_RE.finditer(joined):
            body = tm.group(2)
            idx_pos = max(0, bisect_right(starts_only, tm.start()) - 1)
            _, tbl_lineno, tbl_region = line_starts[idx_pos]

            lbl_m = _LABEL_RE.search(body)
            label = lbl_m.group(1).strip() if lbl_m else None

            cap_text = ""
            cap_m = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", body)
            if cap_m:
                extracted = _extract_braced_arg(body, cap_m.end() - 1)
                if extracted:
                    cap_text = extracted[0].strip()

            cue_target = f"{label or ''}\n{cap_text}"
            if not _COMPARISON_CUE_RE.search(cue_target):
                continue

            cols = 0
            rows = 0
            tab_m = _TABULAR_BEGIN_RE.search(body)
            if tab_m:
                tab_env = tab_m.group(1)
                pos = tab_m.end()
                while pos < len(body) and body[pos].isspace():
                    pos += 1
                # Optional [pos]
                if pos < len(body) and body[pos] == "[":
                    brk_end = _scan_balanced(body, pos, "[", "]")
                    if brk_end is not None:
                        pos = brk_end
                        while pos < len(body) and body[pos].isspace():
                            pos += 1
                if tab_env == "tabularx" and pos < len(body) and body[pos] == "{":
                    w_end = _scan_balanced(body, pos, "{", "}")
                    if w_end is not None:
                        pos = w_end
                        while pos < len(body) and body[pos].isspace():
                            pos += 1
                if pos < len(body) and body[pos] == "{":
                    col_end = _scan_balanced(body, pos, "{", "}")
                    if col_end is not None:
                        colspec = body[pos + 1 : col_end - 1]
                        cols = _count_tabular_cols(colspec)
                        end_tok = f"\\end{{{tab_env}}}"
                        end_idx = body.find(end_tok, col_end)
                        if end_idx != -1:
                            rows = _count_tabular_rows(body[col_end:end_idx])

            comparison_tables.append(
                {
                    "label": label,
                    "caption": _collapse_ws(cap_text, limit=160),
                    "cols": cols,
                    "rows": rows,
                    "location": f"{fname}:{tbl_lineno}",
                    "region": tbl_region,
                }
            )

    observations: list[str] = [
        f"SM/Appendix headings by level: L1={level_counts['level_1']}, L2={level_counts['level_2']}, "
        f"L3={level_counts['level_3']}, L4={level_counts['level_4']}.",
        f"Detected {len(micro_sections)} micro-section(s) (<150 words) and "
        f"{len(comparison_tables)} candidate comparison/summary table(s).",
    ]

    return {
        "rule_id": "SM_STRUCTURE_AND_COMPARISON_TABLES",
        "checked": True,
        "heading_counts_by_level": level_counts,
        "subsubsection_count": subsubsection_count,
        "micro_sections": micro_sections[:40],
        "total_micro_sections": len(micro_sections),
        "comparison_tables": comparison_tables[:20],
        "total_comparison_tables": len(comparison_tables),
        "observations": observations,
    }


# ---------------------------------------------------------------------------
# Module 5b: PLACEHOLDER_AND_DANGLING_PROSE_REF
# ---------------------------------------------------------------------------

_DRAFT_PLACEHOLDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bracket_placeholder",
        re.compile(r"\[(?:Authors?|Grants?|Affiliations?|Ref|Citation|Insert[^\]]*)\]", re.IGNORECASE),
    ),
    (
        "todo_marker",
        re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b"),
    ),
    (
        "todo_macro",
        re.compile(r"\\(?:todo|fixme)\*?\{[^}]*\}"),
    ),
    (
        "deferred_release_phrase",
        re.compile(
            r"\b(?:will\s+be\s+released\s+upon\s+publication|to\s+be\s+added|to\s+be\s+determined)\b",
            re.IGNORECASE,
        ),
    ),
)

_CROSS_DOC_PROSE_TARGETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Data Availability", re.compile(r"\bData\s+Availability\b", re.IGNORECASE)),
    ("Code Availability", re.compile(r"\bCode\s+Availability\b", re.IGNORECASE)),
    ("Acknowledgments", re.compile(r"\bAcknowledg(?:e)?ments\b", re.IGNORECASE)),
    ("End Matter", re.compile(r"\bEnd\s+Matter\b", re.IGNORECASE)),
    ("Author Contributions", re.compile(r"\bAuthor\s+Contributions\b", re.IGNORECASE)),
    ("Competing Interests", re.compile(r"\bCompeting\s+Interests\b", re.IGNORECASE)),
)


def _normalize_heading_for_match(title: str) -> str:
    s = re.sub(r"\\(?:emph|textbf|textit|textrm|textsc|text)\{([^{}]*)\}", r"\1", title)
    s = re.sub(r"\\[A-Za-z@]+\*?", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s.replace("acknowledgements", "acknowledgments")


def audit_hygiene_observations(
    lines: list[SourceLineLike],
    *,
    sm_regions: tuple[str, ...] = ("appendix", "supplement"),
) -> dict[str, Any]:
    """Emit `hygiene_observations` (`PLACEHOLDER_AND_DANGLING_PROSE_REF`) — strictly Visibility Lens."""
    # Collect normalized main headings (including \begin{acknowledgments})
    main_heading_norms: list[str] = []
    for ln in lines:
        if ln.region != "main":
            continue
        clean = _strip_tex_comment(ln.text)
        hm = _SECTION_HEAD_RE.search(clean)
        if hm:
            extracted = _extract_braced_arg(clean, hm.end() - 1)
            if extracted:
                norm = _normalize_heading_for_match(extracted[0])
                if norm:
                    main_heading_norms.append(norm)
        if re.search(r"\\begin\{acknowledg(?:e)?ments\*?\}", clean, re.IGNORECASE):
            main_heading_norms.append("acknowledgments")

    draft_placeholders: list[dict[str, str]] = []
    cross_doc_refs: list[dict[str, Any]] = []

    for ln in lines:
        if ln.region == "preamble":
            continue
        clean = _strip_tex_comment(ln.text)
        if not clean.strip():
            continue
        loc = f"{ln.file}:{ln.line_no}"
        excerpt = _collapse_ws(clean, limit=140)

        # 1. Draft placeholders
        for pat_name, pat in _DRAFT_PLACEHOLDER_PATTERNS:
            for m in pat.finditer(clean):
                draft_placeholders.append(
                    {
                        "kind": "draft_placeholder",
                        "pattern": f"{pat_name}:{m.group(0)}",
                        "location": loc,
                        "excerpt": excerpt,
                    }
                )

        # 2. Cross-doc plain-text prose refs inside SM/Appendix (skip pure heading lines)
        if ln.region in sm_regions and not re.fullmatch(
            r"\\(?:letterhead|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}(?:\{[^{}]*\})?",
            clean.strip(),
        ):
            for canonical_name, pat in _CROSS_DOC_PROSE_TARGETS:
                if pat.search(clean):
                    norm_target = _normalize_heading_for_match(canonical_name)
                    found = any(norm_target in mh for mh in main_heading_norms)
                    cross_doc_refs.append(
                        {
                            "kind": "cross_doc_prose_ref",
                            "target_section": canonical_name,
                            "target_heading_found": found,
                            "location": loc,
                            "excerpt": excerpt,
                        }
                    )

    dangling_count = sum(1 for r in cross_doc_refs if not r["target_heading_found"])
    observations: list[str] = []
    if draft_placeholders:
        observations.append(
            f"Found {len(draft_placeholders)} unrendered draft placeholder(s) outside comments "
            f"(first at {draft_placeholders[0]['location']})."
        )
    if cross_doc_refs:
        observations.append(
            f"Found {len(cross_doc_refs)} SM plain-text section reference(s) to main-text sections "
            f"({dangling_count} without a matching main-text heading)."
        )
    if not draft_placeholders and not cross_doc_refs:
        observations.append("No draft placeholders or SM cross-doc prose section mentions detected.")

    return {
        "rule_id": "PLACEHOLDER_AND_DANGLING_PROSE_REF",
        "draft_placeholders": draft_placeholders[:30],
        "total_draft_placeholders": len(draft_placeholders),
        "cross_doc_prose_refs": cross_doc_refs[:30],
        "total_cross_doc_prose_refs": len(cross_doc_refs),
        "dangling_cross_doc_refs": dangling_count,
        "observations": observations,
    }


def _resolve_include_path_local(ref: str, root_dir: Path, current_dir: Path) -> Path | None:
    clean = ref.strip().strip('"').strip("'")
    if not clean:
        return None
    candidates: list[Path] = []
    for base in (root_dir, current_dir):
        p = base / clean
        candidates.append(p)
        if p.suffix == "":
            candidates.append(p.with_suffix(".tex"))
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return None


def _expand_tex_tree_local(
    tex_path: Path,
    *,
    root_dir: Path,
    default_region: str,
    visited: set[Path],
    state: dict[str, Any],
) -> list[_LocalSourceLine]:
    resolved = tex_path.resolve()
    if resolved in visited:
        return []
    visited.add(resolved)
    try:
        rel_name = resolved.relative_to(root_dir).as_posix()
    except ValueError:
        rel_name = resolved.as_posix()

    raw_text = resolved.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    out: list[_LocalSourceLine] = []

    for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = _strip_tex_comment(raw_line)
        if not line.strip():
            continue

        if default_region != "supplement":
            if r"\begin{document}" in line and state["region"] == "preamble":
                state["region"] = "main"
            if r"\begin{abstract}" in line:
                state["region"] = "abstract"
            if r"\appendix" in line and not re.search(r"\\appendix[a-zA-Z]", line):
                state["region"] = "appendix"
            cur_region = state["region"]
            if r"\end{abstract}" in line:
                state["region"] = "main"
        else:
            if r"\begin{document}" in line and state["region"] == "preamble":
                state["region"] = "supplement"
            cur_region = state["region"]

        inputs = list(_INPUT_RE.finditer(line))
        if inputs:
            non_input = _INPUT_RE.sub("", line).strip()
            if non_input:
                out.append(
                    _LocalSourceLine(
                        file=rel_name,
                        line_no=lineno,
                        text=non_input,
                        region=cur_region,
                    )
                )
            for m in inputs:
                target = _resolve_include_path_local(m.group(1), root_dir, resolved.parent)
                if target is None:
                    continue
                child_region = "supplement" if default_region == "supplement" else state["region"]
                out.extend(
                    _expand_tex_tree_local(
                        target,
                        root_dir=root_dir,
                        default_region=child_region,
                        visited=visited,
                        state=state,
                    )
                )
        else:
            out.append(
                _LocalSourceLine(
                    file=rel_name,
                    line_no=lineno,
                    text=line,
                    region=cur_region,
                )
            )

    return out


def audit_hygiene_for_build(tex_path: Path) -> dict[str, Any]:
    """Cycle-safe build-time wrapper around `audit_hygiene_observations` with partner SM discovery."""
    main_path = Path(tex_path).resolve()
    if not main_path.is_file():
        return audit_hygiene_observations([])

    raw_head = main_path.read_text(encoding="utf-8-sig", errors="replace")
    is_standalone_sm = bool(
        re.search(
            r"\\renewcommand\{\\thesection\}\{S|\\begin\{appendix\}|Supplemental\s+Material\s+for:",
            raw_head,
        )
        or re.match(r"^(?:supplement|supp|sm)(?:[_.-].*)?\.tex$", main_path.name, re.IGNORECASE)
    )
    visited: set[Path] = set()
    lines: list[_LocalSourceLine] = []

    if is_standalone_sm:
        state = {"region": "preamble" if r"\begin{document}" in raw_head else "supplement"}
        lines.extend(
            _expand_tex_tree_local(
                main_path,
                root_dir=main_path.parent,
                default_region="supplement",
                visited=visited,
                state=state,
            )
        )
    else:
        state = {"region": "preamble" if r"\begin{document}" in raw_head else "main"}
        lines.extend(
            _expand_tex_tree_local(
                main_path,
                root_dir=main_path.parent,
                default_region="main",
                visited=visited,
                state=state,
            )
        )
        # Discover partner SM files deduplicated by Path.resolve() against visited tree
        partner_candidates: list[Path] = []
        seen_cand: set[Path] = set()
        for pat in ("supplement*.tex", "supp*.tex", "sm*.tex"):
            for p in sorted(main_path.parent.glob(pat)):
                rp = p.resolve()
                if rp not in visited and rp not in seen_cand and rp.is_file():
                    seen_cand.add(rp)
                    partner_candidates.append(rp)
        for sm_p in partner_candidates:
            sm_raw = sm_p.read_text(encoding="utf-8-sig", errors="replace")
            sm_state = {"region": "preamble" if r"\begin{document}" in sm_raw else "supplement"}
            lines.extend(
                _expand_tex_tree_local(
                    sm_p,
                    root_dir=sm_p.parent,
                    default_region="supplement",
                    visited=visited,
                    state=sm_state,
                )
            )

    return audit_hygiene_observations(lines)
