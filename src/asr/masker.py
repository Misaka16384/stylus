"""Deterministic LaTeX / Markdown Masker & Byte-Lossless Unmasker.

Training preprocessing and inference MUST use this exact module so placeholder syntax
and boundary rules never drift between training and serving.

Placeholder classes:
- `<DMATH_k>`   : display math environments (equation/align/gather/multline/eqnarray/subequations, `\\[...\\]`, `$$...$$`)
- `<MATH_k>`    : inline math (`$...$`, `\\(...\\)`)
- `<CITE_k>`    : citation macros (`\\cite`, `\\citep`, `\\citet`, `\\onlinecite`, ...) with optional `[...]` args
- `<REF_k>`     : cross-reference macros (`\\ref`, `\\eqref`, `\\extref`, `\\cref`, `\\Cref`, `\\autoref`, ...)
- `<LABEL_k>`   : `\\label{...}`
- `<MACRO_k>`   : protected structural macros (`\\url`, `\\href`, `\\texttt`, `\\footnote`, `\\verb`, inline Markdown code)
- `<NUM_k>`     : precise standalone quantitative values / units / uncertainties outside math
- `<COMMENT_k>` : LaTeX `%` comments when `preserve_comments=True`
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field


DISPLAY_MATH_ENVS: frozenset[str] = frozenset(
    {
        "equation",
        "equation*",
        "align",
        "align*",
        "alignat",
        "alignat*",
        "flalign",
        "flalign*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "subequations",
    }
)

CITE_COMMANDS: frozenset[str] = frozenset(
    {
        "cite",
        "cite*",
        "citep",
        "citep*",
        "citet",
        "citet*",
        "citealt",
        "citealp",
        "citeauthor",
        "citeyear",
        "citeonline",
        "onlinecite",
        "citenum",
        "autocite",
        "textcite",
        "parencite",
        "nocite",
        "Cite",
        "Citep",
        "Citet",
        "Autocite",
    }
)

REF_COMMANDS: frozenset[str] = frozenset(
    {
        "ref",
        "eqref",
        "extref",
        "Extref",
        "autoref",
        "cref",
        "Cref",
        "cpageref",
        "pageref",
        "nameref",
        "vref",
        "fref",
        "Fref",
    }
)

PROTECTED_SINGLE_ARG_MACROS: frozenset[str] = frozenset(
    {
        "url",
        "texttt",
        "footnote",
        "footnotetext",
        "doi",
        "email",
    }
)

PROTECTED_TWO_ARG_MACROS: frozenset[str] = frozenset({"href"})

PLACEHOLDER_RE = re.compile(
    r"<(?P<kind>DMATH|MATH|CITE|REF|LABEL|MACRO|NUM|COMMENT)_(?P<idx>[1-9]\d*)>"
)

# Standalone quantitative values outside math:
# 1) Number + unit (with optional thin space \, or ~ or regular space), e.g. 1.5 meV, 300 K, 4.2\,T
# 2) Percentage, e.g. 99.7%, 12\%
# 3) Number with uncertainty, e.g. 1.23(4), 0.95 +/- 0.02
# 4) Scientific notation or decimal number, e.g. 1.5e-4, -0.023, 3.1415
# 5) Large exact integers (>= 4 digits, avoiding 4-digit years only? Keep >= 4 digits or signed ints
#    except plain 4-digit years in prose? Actually years like 1998 are facts too, keep exact!).
_UNITS = (
    r"(?:meV|keV|MeV|GeV|TeV|eV|mK|uK|nK|K|GHz|MHz|kHz|THz|Hz|"
    r"nm|um|mm|cm|km|pm|fm|fs|ps|ns|us|ms|s|mT|uT|T|mA|uA|nA|A|"
    r"mV|uV|V|mW|uW|kW|MW|W|GPa|MPa|kPa|Pa|Oe|kOe|mol|amu|Ry|Ha)"
)

_NUM_CORE = r"[+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?"
_UNIT_OPT = rf"(?:\s*(?:\\,|~)?\s*{_UNITS}\b)?"
_POW10_OPT = r"(?:\s*(?:×|\\times|\*|x)\s*10\s*\^\s*\{?[+-]?\d+\}?)?"
_STAT_LABEL_OPT = r"(?:\s*\(\s*[A-Za-z][A-Za-z. ]{0,11}\))?"
_PM_OP = r"(?:\+/-|\+-|±|\\pm)"

NUMERIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Parenthesized uncertainty with optional power of 10 / unit: (1.23 ± 0.05) × 10^-4 meV
    re.compile(
        rf"(?<![\w.\\])(\(\s*{_NUM_CORE}\s*{_PM_OP}\s*{_NUM_CORE}\s*\){_POW10_OPT}{_UNIT_OPT})"
    ),
    # Compound/single uncertainty with +/- or ± (incl. stat/sys labels, %): 3.0 ± 0.1 (stat) ± 0.2 (sys)
    re.compile(
        rf"(?<![\w.\\])({_NUM_CORE}(?:\s*%)?(?:\s*{_PM_OP}\s*{_NUM_CORE}(?:\s*%)?{_POW10_OPT}{_STAT_LABEL_OPT})+{_UNIT_OPT})"
    ),
    # Parenthetical concise uncertainty: 0.630(2), 0.630(1)(3), 1.23(5)e-4, 1.23(4) meV
    re.compile(
        rf"(?<![\w.\\])([+-]?\d+\.\d+(?:\(\d+(?:\.\d+)?\))+(?:[eE][+-]?\d+)?{_POW10_OPT}{_UNIT_OPT})"
    ),
    # Number + physical unit
    re.compile(rf"(?<![\w.\\])({_NUM_CORE}(?:\s+|\\,|~){_UNITS}\b)"),
    # Percentage (99.7% or 12\%)
    re.compile(rf"(?<![\w.\\])({_NUM_CORE}\s*(?:\\)?%)"),
    # Scientific notation (1.5e-4 or 2e10)
    re.compile(r"(?<![\w.\\])([+-]?(?:\d+\.\d+|\d+)[eE][+-]?\d+)\b"),
    # Explicit decimal (0.001, -3.14) — exclude section numbers like 2.1.3 via negative lookahead
    re.compile(r"(?<![\w.\\])([+-]?\d+\.\d+)(?!\.\d)\b"),
)


@dataclass
class MaskResult:
    original: str
    masked: str
    mapping: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total_placeholders(self) -> int:
        return len(self.mapping)


def _is_escaped(text: str, pos: int) -> bool:
    """Return True if character at `pos` is preceded by an odd number of backslashes."""
    backslashes = 0
    i = pos - 1
    while i >= 0 and text[i] == "\\":
        backslashes += 1
        i -= 1
    return (backslashes % 2) == 1


def _scan_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int | None:
    """Scan a balanced delimiter group starting at `start`; return end index (exclusive) or None."""
    if start >= len(text) or text[start] != open_ch:
        return None
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _scan_macro_with_args(
    text: str,
    start: int,
    cmd_end: int,
    *,
    optional_brackets: int = 0,
    required_braces: int = 1,
) -> int | None:
    """Scan LaTeX command starting at `start` (command name ends at `cmd_end`) with args."""
    pos = cmd_end
    for _ in range(optional_brackets):
        probe = _skip_ws(text, pos)
        if probe < len(text) and text[probe] == "[":
            end = _scan_balanced(text, probe, "[", "]")
            if end is None:
                return None
            pos = end
        else:
            break

    for _ in range(required_braces):
        probe = _skip_ws(text, pos)
        if probe >= len(text) or text[probe] != "{":
            return None
        end = _scan_balanced(text, probe, "{", "}")
        if end is None:
            return None
        pos = end
    return pos


def _scan_display_env(text: str, start: int) -> int | None:
    """If `start` begins a display math `\\begin{env}`, return end index after matching `\\end{env}`."""
    if not text.startswith("\\begin{", start):
        return None
    brace_end = _scan_balanced(text, start + len("\\begin"), "{", "}")
    if brace_end is None:
        return None
    env_name = text[start + len("\\begin{") : brace_end - 1].strip()
    if env_name not in DISPLAY_MATH_ENVS:
        return None

    # Find matching \end{env_name} respecting nested environments of the same name
    begin_tok = f"\\begin{{{env_name}}}"
    end_tok = f"\\end{{{env_name}}}"
    depth = 1
    pos = brace_end
    n = len(text)
    while pos < n and depth > 0:
        next_begin = text.find(begin_tok, pos)
        next_end = text.find(end_tok, pos)
        if next_end == -1:
            return None
        if next_begin != -1 and next_begin < next_end:
            if not _is_escaped(text, next_begin):
                depth += 1
            pos = next_begin + len(begin_tok)
        else:
            if not _is_escaped(text, next_end):
                depth -= 1
            pos = next_end + len(end_tok)
    return pos if depth == 0 else None


def _scan_verb(text: str, start: int) -> int | None:
    """Scan `\\verb|...|` or `\\verb*|...|`."""
    if not text.startswith("\\verb", start):
        return None
    pos = start + 5
    if pos < len(text) and text[pos] == "*":
        pos += 1
    if pos >= len(text) or text[pos].isalpha() or text[pos].isspace():
        return None
    delim = text[pos]
    end = text.find(delim, pos + 1)
    if end == -1:
        return None
    return end + 1


def _scan_inline_dollar_math(text: str, start: int) -> int | None:
    """Scan single-dollar `$ ... $` inline math starting at `start`."""
    n = len(text)
    if start >= n or text[start] != "$" or _is_escaped(text, start):
        return None
    if start + 1 < n and text[start + 1] == "$":
        return None
    i = start + 1
    brace_depth = 0
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
        elif ch == "$" and brace_depth == 0:
            # Avoid empty `$$` or blank paragraph break inside single-dollar math
            return i + 1
        elif ch == "\n" and i + 1 < n and text[i + 1] == "\n":
            # Unclosed `$` should not swallow across paragraph boundary
            return None
        i += 1
    return None


def _scan_double_dollar_math(text: str, start: int) -> int | None:
    """Scan `$$ ... $$` display math starting at `start`."""
    n = len(text)
    if start + 1 >= n or text[start : start + 2] != "$$" or _is_escaped(text, start):
        return None
    i = start + 2
    while i + 1 < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i : i + 2] == "$$":
            return i + 2
        i += 1
    return None


def _scan_delimited_pair(text: str, start: int, open_seq: str, close_seq: str) -> int | None:
    """Scan `\\[...\\]` or `\\(...\\)`."""
    if not text.startswith(open_seq, start) or _is_escaped(text, start):
        return None
    pos = start + len(open_seq)
    n = len(text)
    while pos < n:
        idx = text.find(close_seq, pos)
        if idx == -1:
            return None
        if not _is_escaped(text, idx):
            return idx + len(close_seq)
        pos = idx + len(close_seq)
    return None


def _scan_markdown_inline_code(text: str, start: int) -> int | None:
    """Scan Markdown inline backtick span `` `code` `` while ignoring LaTeX ``...'' and `...' quotes."""
    n = len(text)
    if text[start] != "`":
        return None
    # Part of a double/triple backtick sequence (LaTeX `` quote or Markdown ``` fence)
    if (start > 0 and text[start - 1] == "`") or (start + 1 < n and text[start + 1] == "`"):
        return None
    end = text.find("`", start + 1)
    if end == -1 or end == start + 1:
        return None
    # Closing backtick must not belong to a LaTeX `` quote
    if (end + 1 < n and text[end + 1] == "`") or text[end - 1] == "`":
        return None
    inner = text[start + 1 : end]
    if "\n" in inner or len(inner) > 80:
        return None
    # If inner contains a LaTeX closing single quote like `foo' and `bar', it is LaTeX prose, not code
    if re.search(r"'(?:\s|[.,;:!?\)\]]|$)", inner):
        return None
    return end + 1


def _try_match_number(text: str, start: int) -> int | None:
    """If `start` begins a protected quantitative value outside math, return end index."""
    # Quick first-char filter
    ch = text[start]
    if not (ch.isdigit() or ch in "+-("):
        return None
    for pat in NUMERIC_PATTERNS:
        m = pat.match(text, start)
        if m:
            return m.end(1)
    return None


def mask_text(
    text: str,
    *,
    mask_numbers: bool = True,
    preserve_comments: bool = True,
) -> MaskResult:
    """Deterministically mask LaTeX/Markdown formulas, citations, refs, macros, and numbers.

    Guarantees `unmask_text(res.masked, res.mapping) == text` whenever `preserve_comments=True`.
    """
    counters: dict[str, int] = {}
    mapping: dict[str, str] = {}
    out: list[str] = []

    def emit(kind: str, raw: str) -> None:
        idx = counters.get(kind, 0) + 1
        counters[kind] = idx
        tok = f"<{kind}_{idx}>"
        mapping[tok] = raw
        out.append(tok)

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]

        # 1. LaTeX comments (% to end of line, excluding escaped \%)
        if ch == "%" and not _is_escaped(text, i):
            nl = text.find("\n", i)
            end = n if nl == -1 else nl
            if preserve_comments:
                emit("COMMENT", text[i:end])
            i = end
            continue

        # 2. Display math: $$...$$
        if ch == "$" and i + 1 < n and text[i + 1] == "$" and not _is_escaped(text, i):
            end = _scan_double_dollar_math(text, i)
            if end is not None:
                emit("DMATH", text[i:end])
                i = end
                continue

        # 3. Inline math: $...$
        if ch == "$" and not _is_escaped(text, i):
            end = _scan_inline_dollar_math(text, i)
            if end is not None:
                emit("MATH", text[i:end])
                i = end
                continue

        # 4. Backslash constructs: \[...\], \(...\), \begin{env}, \verb, \cite, \ref, \label, macros
        if ch == "\\" and not _is_escaped(text, i):
            # 4a. \[...\]
            if text.startswith("\\[", i):
                end = _scan_delimited_pair(text, i, "\\[", "\\]")
                if end is not None:
                    emit("DMATH", text[i:end])
                    i = end
                    continue

            # 4b. \(...\)
            if text.startswith("\\(", i):
                end = _scan_delimited_pair(text, i, "\\(", "\\)")
                if end is not None:
                    emit("MATH", text[i:end])
                    i = end
                    continue

            # 4c. \begin{equation|align|...}
            if text.startswith("\\begin{", i):
                end = _scan_display_env(text, i)
                if end is not None:
                    emit("DMATH", text[i:end])
                    i = end
                    continue

            # 4d. \verb|...|
            if text.startswith("\\verb", i):
                end = _scan_verb(text, i)
                if end is not None:
                    emit("MACRO", text[i:end])
                    i = end
                    continue

            # 4e. Named commands (\cite, \ref, \label, \url, \href, \texttt, \footnote)
            j = i + 1
            while j < n and text[j].isalpha():
                j += 1
            if j < n and text[j] == "*":
                j += 1
            cmd = text[i + 1 : j]
            if cmd:
                if cmd in CITE_COMMANDS:
                    end = _scan_macro_with_args(text, i, j, optional_brackets=2, required_braces=1)
                    if end is not None:
                        emit("CITE", text[i:end])
                        i = end
                        continue
                elif cmd in REF_COMMANDS:
                    end = _scan_macro_with_args(text, i, j, optional_brackets=0, required_braces=1)
                    if end is not None:
                        emit("REF", text[i:end])
                        i = end
                        continue
                elif cmd == "label":
                    end = _scan_macro_with_args(text, i, j, optional_brackets=0, required_braces=1)
                    if end is not None:
                        emit("LABEL", text[i:end])
                        i = end
                        continue
                elif cmd in PROTECTED_SINGLE_ARG_MACROS:
                    end = _scan_macro_with_args(text, i, j, optional_brackets=1, required_braces=1)
                    if end is not None:
                        emit("MACRO", text[i:end])
                        i = end
                        continue
                elif cmd in PROTECTED_TWO_ARG_MACROS:
                    end = _scan_macro_with_args(text, i, j, optional_brackets=0, required_braces=2)
                    if end is not None:
                        emit("MACRO", text[i:end])
                        i = end
                        continue

        # 5. Markdown inline code `...`
        if ch == "`":
            end = _scan_markdown_inline_code(text, i)
            if end is not None:
                emit("MACRO", text[i:end])
                i = end
                continue

        # 6. Quantitative numbers/units outside math
        if mask_numbers and (ch.isdigit() or ch in "+-("):
            # Do not mask numeric parts inside identifiers (e.g. `SU(2)`, `Z_2`, `L4`)
            prev_ch = text[i - 1] if i > 0 else " "
            if not (prev_ch.isalnum() or prev_ch in "_\\"):
                end = _try_match_number(text, i)
                if end is not None:
                    emit("NUM", text[i:end])
                    i = end
                    continue

        out.append(ch)
        i += 1

    return MaskResult(
        original=text,
        masked="".join(out),
        mapping=mapping,
        counts=counters,
    )


def unmask_text(masked: str, mapping: dict[str, str], *, strict: bool = True) -> str:
    """Restore placeholders back into raw LaTeX/Markdown in a single non-recursive pass."""
    if strict:
        found = set(extract_placeholders(masked))
        expected = set(mapping.keys())
        missing = expected - found
        extra = found - expected
        if missing or extra:
            raise ValueError(
                f"Placeholder mismatch on unmask: missing={sorted(missing)}, extra={sorted(extra)}"
            )

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok in mapping:
            return mapping[tok]
        if strict:
            raise ValueError(f"Unknown placeholder encountered during unmask: {tok}")
        return tok

    return PLACEHOLDER_RE.sub(_replace, masked)


def extract_placeholders(text: str) -> list[str]:
    """Return ordered list of all placeholder tokens appearing in `text`."""
    return [m.group(0) for m in PLACEHOLDER_RE.finditer(text)]


_SKELETON_POINTS_HEADER_RE = re.compile(r"^\s*\[POINTS\]", re.IGNORECASE | re.MULTILINE)
_SKELETON_SECTION_HEADER_RE = re.compile(
    r"^\s*\[(ROLE|TRANSITION|POINTS|CONDITIONS|CAVEATS)\](.*)$",
    re.IGNORECASE,
)


def split_skeleton_sections(text: str) -> tuple[str, str] | None:
    """Split a Paragraph Skeleton IR string into `(points_text, aux_text)`.

    Returns `None` when `text` is not a Paragraph Skeleton IR (no `[POINTS]` header).
    Otherwise `points_text` contains the `[POINTS]` block (plus any pre-header text) and
    `aux_text` contains `[ROLE]`, `[TRANSITION]`, `[CONDITIONS]`, and `[CAVEATS]` lines.
    """
    if not _SKELETON_POINTS_HEADER_RE.search(text):
        return None

    points_lines: list[str] = []
    aux_lines: list[str] = []
    current = "POINTS"
    for line in text.splitlines():
        m = _SKELETON_SECTION_HEADER_RE.match(line)
        if m:
            current = m.group(1).upper()
            rest = m.group(2)
            if rest.strip():
                if current == "POINTS":
                    points_lines.append(rest)
                else:
                    aux_lines.append(rest)
            continue
        if current == "POINTS":
            points_lines.append(line)
        else:
            aux_lines.append(line)
    return "\n".join(points_lines), "\n".join(aux_lines)


def expected_placeholder_bounds(source_text: str) -> tuple[Counter[str], Counter[str]]:
    """Compute `(min_counts, max_counts)` for placeholder conservation from `source_text`.

    - For non-skeleton prose (`split_skeleton_sections` is `None`), returns exact counts
      (`min_counts == max_counts == Counter(extract_placeholders(source_text))`).
    - For Paragraph Skeleton IR (with `[POINTS]`):
      - Any placeholder present in `[POINTS]` (`p` times) and echoed in `[CONDITIONS]` /
        `[CAVEATS]` / `[TRANSITION]` (`a` times) has bounds `(p, p + a)`, so naturally
        merging the echoed reference into prose (`p` occurrences) does not falsely trigger
        `missing_placeholders`, while explicitly restating it (`p + a` occurrences) also
        does not falsely trigger `extra_or_duplicated_placeholders`.
      - Any placeholder exclusive to auxiliary sections (`p == 0`, `a >= 1`) has bounds
        `(1, a)` so it must still be preserved at least once.
    """
    split = split_skeleton_sections(source_text)
    if split is None:
        raw = Counter(extract_placeholders(source_text))
        return raw, Counter(raw)

    points_text, aux_text = split
    points_ph = Counter(extract_placeholders(points_text))
    aux_ph = Counter(extract_placeholders(aux_text))

    min_counts: Counter[str] = Counter()
    max_counts: Counter[str] = Counter()
    for tok in set(points_ph) | set(aux_ph):
        p = points_ph.get(tok, 0)
        a = aux_ph.get(tok, 0)
        if p > 0:
            min_counts[tok] = p
            max_counts[tok] = p + a
        elif a > 0:
            min_counts[tok] = 1
            max_counts[tok] = a
    return min_counts, max_counts


def diff_placeholder_bounds(
    cand_counts: Counter[str],
    min_counts: Counter[str],
    max_counts: Counter[str],
) -> tuple[list[str], list[str]]:
    """Return sorted `(missing, extra)` token lists relative to `[min_counts, max_counts]`."""
    missing_ctr: Counter[str] = Counter()
    extra_ctr: Counter[str] = Counter()
    for tok in set(min_counts) | set(max_counts) | set(cand_counts):
        c = cand_counts.get(tok, 0)
        lo = min_counts.get(tok, 0)
        hi = max_counts.get(tok, 0)
        if c < lo:
            missing_ctr[tok] = lo - c
        elif c > hi:
            extra_ctr[tok] = c - hi
    return sorted(missing_ctr.elements()), sorted(extra_ctr.elements())
