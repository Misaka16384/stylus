"""Cross-platform deterministic LaTeX compilation & `.log` regression checker (`asr check-build`).

Zero required third-party dependencies: parses TeX/LaTeX/REVTeX/natbib `.log` files
deterministically and optionally invokes a locally installed TeX engine (`latexmk`,
`pdflatex`, `xelatex`, or `lualatex`) via `shutil.which` and `subprocess.run`.

Designed to catch typesetting & build regressions after rewriting:
- Fatal / TeX errors (`! ...`, `-file-line-error`, `Emergency stop`, `Fatal error occurred`)
- Undefined references & citations (standard LaTeX, `hyperref`, `natbib`, `biblatex`)
- Multiply-defined labels
- Overfull `\\hbox` warnings above a configurable point threshold (plus `Underfull \\hbox` counts)
- Page-count extraction (including TeX 79-column wrapped `Output written on ...` lines)
- Journal page-limit enforcement (e.g., PRL 4-page limit) with `suggested_render_pages` for
  targeted multimodal visual review via `asr render-pages`.
"""

from __future__ import annotations

import importlib
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from asr.manuscript_audits import audit_hygiene_for_build
from asr.masker import _scan_balanced

SUPPORTED_ENGINES: tuple[str, ...] = ("latexmk", "pdflatex", "xelatex", "lualatex")

_OUTPUT_PAGES_RE = re.compile(r"\(\s*(\d+)\s*pages?(?:\s*,|\s*\))", re.IGNORECASE)

_WARNING_START_RE = re.compile(
    r"^(?:"
    r"LaTeX(?: Font)? Warning:"
    r"|Package\s+(?P<pkg>[^\s:]+)\s+Warning:"
    r"|Class\s+(?P<cls>[^\s:]+)\s+Warning:"
    r"|pdfTeX warning\b"
    r"|LuaTeX warning\b"
    r"|xdvipdfmx:warning\b"
    r")"
)

_UNDEF_REF_RE = re.compile(
    r"(?:Hyper\s+)?Reference\s+[`']([^`']+)'\s+(?:on\s+page\s+(\S+)\s+)?undefined\b",
    re.IGNORECASE,
)

_UNDEF_CITE_RE = re.compile(
    r"Citation\s+[`']([^`']+)'\s+(?:on\s+page\s+(\S+)\s+)?undefined\b",
    re.IGNORECASE,
)

_MULTIDEF_LABEL_RE = re.compile(
    r"Label\s+[`']([^`']+)'\s+multiply\s+defined\b",
    re.IGNORECASE,
)

_OVERFULL_HBOX_RE = re.compile(
    r"Overfull \\hbox \((?P<pt>\d+(?:\.\d+)?)pt too wide\)"
    r"(?:.*?(?:at lines (?P<lstart>\d+)--(?P<lend>\d+)|at line (?P<line>\d+)))?"
)

_UNDERFULL_HBOX_RE = re.compile(r"Underfull \\hbox\b")

_TEX_BANG_ERROR_RE = re.compile(r"^!\s+(.+)$")

_FILE_LINE_ERROR_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:[\\/])?[^:\r\n]+\.(?:tex|ltx|sty|cls|bbl|aux|bib|def|clo|inc|tikz))"
    r":(?P<line>\d+):\s+(?P<msg>.+)$"
)

_ERROR_LINE_CTX_RE = re.compile(r"^l\.(\d+)\s*(.*)$")

_FATAL_LINE_RE = re.compile(
    r"^(?:(?:==>\s*)?Fatal error occurred\b.*|Emergency stop\b.*)$"
)

_SHIPOUT_PAGE_RE = re.compile(r"(?:^|[\s\)\]])\[(\d+)(?=\s*[\]\{<]|\s*$|\s+\[)")

_PURE_SHIPOUT_START_RE = re.compile(r"^\s*\[\d+(?:\s*[\]\{<]|\s*$)")
_SHIPOUT_FOLLOWED_BY_PROSE_RE = re.compile(r"\]\s*[A-Za-z\\]")

_FILE_GROUP_START_RE = re.compile(r"^\s*(?:\((?:\./|/|\\|[A-Za-z]:\\)|\)\s*$)")

_TEX_WRAP_COL = 75


@dataclass
class OverfullBox:
    pt: float
    line_start: int | None = None
    line_end: int | None = None
    page: int | None = None
    excerpt: str = ""


@dataclass
class BuildCheckReport:
    tex_path: str
    log_path: str | None
    engine: str  # "log_only" | "latexmk" | "pdflatex" | "xelatex" | "lualatex" | "unavailable"
    compiled_ok: bool
    return_code: int | None = None
    page_count: int | None = None
    page_limit: int | None = None
    page_limit_exceeded: bool = False
    errors: list[str] = field(default_factory=list)
    undefined_refs: list[str] = field(default_factory=list)
    undefined_citations: list[str] = field(default_factory=list)
    multiply_defined_labels: list[str] = field(default_factory=list)
    overfull_hboxes: list[OverfullBox] = field(default_factory=list)
    overfull_threshold_pt: float = 5.0
    underfull_hbox_count: int = 0
    warning_count: int = 0
    affected_pages: list[int] = field(default_factory=list)
    suggested_render_pages: list[int] = field(default_factory=list)
    external_ref_issues: list[dict[str, Any]] = field(default_factory=list)
    stale_submission_bundles: list[dict[str, Any]] = field(default_factory=list)
    hygiene_observations: dict[str, Any] | None = None
    combined_pdf_navigation: dict[str, Any] | None = None
    status: str = "ok"  # "ok" | "warnings" | "failed" | "log_missing" | "engine_missing"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _dedupe_boxes(boxes: list[OverfullBox]) -> list[OverfullBox]:
    seen: set[tuple[float, int | None, int | None, int | None, str]] = set()
    out: list[OverfullBox] = []
    for box in boxes:
        key = (box.pt, box.line_start, box.line_end, box.page, box.excerpt)
        if key not in seen:
            seen.add(key)
            out.append(box)
    return out


def _extract_page_count(lines: list[str]) -> int | None:
    """Extract final page count from `Output written on ... (N pages, ...)` (including wrapped lines)."""
    page_count: int | None = None
    n = len(lines)
    for idx, line in enumerate(lines):
        pos = line.find("Output written on")
        if pos == -1:
            continue
        chunks: list[str] = []
        for j in range(idx, min(idx + 6, n)):
            segment = lines[j][pos:] if j == idx else lines[j]
            segment = segment.rstrip("\r\n")
            if j > idx and not segment.strip():
                break
            chunks.append(segment)
            matches = _OUTPUT_PAGES_RE.findall("".join(chunks))
            if matches:
                page_count = int(matches[-1])
                break
    return page_count


def _is_non_excerpt_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    is_pure_shipout = (
        _PURE_SHIPOUT_START_RE.match(line) is not None
        and _SHIPOUT_FOLLOWED_BY_PROSE_RE.search(line) is None
    )
    if (
        stripped.startswith(("Overfull \\", "Underfull \\", "Output written on", "No pages of output", "Transcript written on"))
        or _WARNING_START_RE.match(stripped) is not None
        or _TEX_BANG_ERROR_RE.match(line) is not None
        or _FILE_LINE_ERROR_RE.match(line) is not None
        or _ERROR_LINE_CTX_RE.match(line) is not None
        or _FATAL_LINE_RE.match(stripped) is not None
        or is_pure_shipout
        or _FILE_GROUP_START_RE.match(line) is not None
    ):
        return True
    return False


def _read_warning_block(lines: list[str], start_idx: int, match: re.Match[str]) -> tuple[str, int]:
    """Assemble a possibly multi-line LaTeX/Package/Class warning starting at `start_idx`."""
    pkg_or_cls = match.group("pkg") or match.group("cls")
    first_raw = lines[start_idx].rstrip("\r\n")
    if pkg_or_cls:
        cont_prefix: str | None = f"({pkg_or_cls})"
    elif first_raw.startswith("LaTeX Font Warning:"):
        cont_prefix = "(Font)"
    else:
        cont_prefix = None
    parts: list[str] = [first_raw.strip()]
    prev_raw = first_raw
    end_idx = start_idx

    n = len(lines)
    for j in range(start_idx + 1, min(start_idx + 6, n)):
        nxt_raw = lines[j].rstrip("\r\n")
        nxt_stripped = nxt_raw.strip()
        if not nxt_stripped:
            break

        # Explicit `(pkg)` continuation line emitted by `\PackageWarning` / `\ClassWarning`
        if cont_prefix and nxt_raw.startswith(cont_prefix):
            rest = nxt_raw[len(cont_prefix) :].strip()
            if rest:
                parts.append(" " + rest)
            prev_raw = nxt_raw
            end_idx = j
            if rest.endswith("."):
                break
            continue

        # Stop if current logical warning already ended with sentence punctuation
        if "".join(parts).rstrip().endswith("."):
            break

        # Never merge into structural log lines
        if _is_non_excerpt_line(nxt_raw):
            break

        if nxt_raw[0].isspace():
            parts.append(" " + nxt_stripped)
        elif len(prev_raw) >= _TEX_WRAP_COL:
            # TeX hard-wrapped mid-line at ~79 columns
            parts.append(nxt_raw)
        elif prev_raw.endswith(" "):
            parts.append(nxt_stripped)
        else:
            parts.append(" " + nxt_stripped)

        prev_raw = nxt_raw
        end_idx = j
        if nxt_stripped.endswith("."):
            break

    joined = re.sub(r"\s+", " ", "".join(parts)).strip()
    return joined, end_idx


def _scan_shipout_pages(line: str, last_shipped_page: int, current_page: int) -> tuple[int, int]:
    """Update `(last_shipped_page, current_page)` from TeX `[N]` shipout markers on `line`."""
    for m in _SHIPOUT_PAGE_RE.finditer(line):
        num = int(m.group(1))
        # Guard against non-page bracketed numbers like PIDs while allowing frontmatter resets
        if 1 <= num <= max(last_shipped_page + 50, 50):
            last_shipped_page = num
            current_page = num + 1
    return last_shipped_page, current_page


def parse_latex_log(
    log_text: str,
    *,
    tex_path: str = "",
    log_path: str | None = None,
    overfull_threshold_pt: float = 5.0,
    page_limit: int | None = None,
    engine: str = "log_only",
    return_code: int | None = 0,
) -> BuildCheckReport:
    """Parse a TeX/LaTeX `.log` string into a structured `BuildCheckReport`."""
    lines = log_text.splitlines()
    page_count = _extract_page_count(lines)

    errors_raw: list[str] = []
    undef_refs_raw: list[str] = []
    undef_cites_raw: list[str] = []
    multidef_labels_raw: list[str] = []
    overfull_boxes_raw: list[OverfullBox] = []
    inferred_box_indices: set[int] = set()

    explicit_affected_pages: set[int] = set()
    inferred_affected_pages: set[int] = set()

    underfull_hbox_count = 0
    warning_count = 0

    last_shipped_page = 0
    current_page = 1

    # Track an active error so we can attach a nearby `l.<num> ...` context line
    pending_error_idx: int | None = None
    pending_error_lines_left = 0

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if pending_error_idx is not None:
            pending_error_lines_left -= 1
            if pending_error_lines_left < 0:
                pending_error_idx = None

        # 1. Attach `l.<num> ...` context to active TeX error
        lctx_match = _ERROR_LINE_CTX_RE.match(line)
        if lctx_match is not None and pending_error_idx is not None:
            ctx = f"l.{lctx_match.group(1)}"
            tail = lctx_match.group(2).strip()
            if tail:
                ctx = f"{ctx} {tail}"
            errors_raw[pending_error_idx] = f"{errors_raw[pending_error_idx]} ({ctx})"
            pending_error_idx = None
            pending_error_lines_left = 0
            i += 1
            continue

        # 2. Fatal / TeX errors (`! ...`, `-file-line-error`, `Emergency stop`, `Fatal error occurred`)
        bang_match = _TEX_BANG_ERROR_RE.match(line)
        file_line_match = None if bang_match else _FILE_LINE_ERROR_RE.match(line)
        fatal_match = None if (bang_match or file_line_match) else _FATAL_LINE_RE.match(stripped)

        if bang_match is not None or file_line_match is not None or fatal_match is not None:
            err_text = stripped
            errors_raw.append(err_text)
            inferred_affected_pages.add(current_page)
            if fatal_match is not None or "Fatal error occurred" in err_text or "Emergency stop" in err_text:
                pending_error_idx = None
                pending_error_lines_left = 0
            else:
                pending_error_idx = len(errors_raw) - 1
                pending_error_lines_left = 12
            i += 1
            continue

        # 3. Overfull \hbox
        overfull_match = _OVERFULL_HBOX_RE.search(line)
        if overfull_match is not None:
            pending_error_idx = None
            pt = float(overfull_match.group("pt"))
            if overfull_match.group("lstart") is not None:
                line_start: int | None = int(overfull_match.group("lstart"))
                line_end: int | None = int(overfull_match.group("lend"))
            elif overfull_match.group("line") is not None:
                line_start = int(overfull_match.group("line"))
                line_end = line_start
            else:
                line_start = None
                line_end = None

            excerpt_parts: list[str] = []
            consumed_until = i
            if i + 1 < n and not _is_non_excerpt_line(lines[i + 1]):
                first_ex = lines[i + 1].rstrip("\r\n")
                excerpt_parts.append(first_ex.strip())
                consumed_until = i + 1
                # If TeX wrapped the excerpt at ~79 cols, consume one continuation line
                if len(first_ex) >= _TEX_WRAP_COL and i + 2 < n and not _is_non_excerpt_line(lines[i + 2]):
                    excerpt_parts.append(lines[i + 2].strip())
                    consumed_until = i + 2

            if pt >= overfull_threshold_pt:
                box = OverfullBox(
                    pt=pt,
                    line_start=line_start,
                    line_end=line_end,
                    page=current_page,
                    excerpt=" ".join(p for p in excerpt_parts if p),
                )
                inferred_box_indices.add(len(overfull_boxes_raw))
                overfull_boxes_raw.append(box)
                inferred_affected_pages.add(current_page)

            i = consumed_until + 1
            continue

        # 4. Underfull \hbox
        if _UNDERFULL_HBOX_RE.search(line) is not None:
            pending_error_idx = None
            underfull_hbox_count += 1
            i += 1
            continue

        # 5. LaTeX / Package / Class warnings
        warn_match = _WARNING_START_RE.match(line)
        if warn_match is not None:
            pending_error_idx = None
            warning_count += 1
            warn_text, end_idx = _read_warning_block(lines, i, warn_match)

            ref_match = _UNDEF_REF_RE.search(warn_text)
            if ref_match is not None:
                undef_refs_raw.append(ref_match.group(1))
                pg_tok = ref_match.group(2)
                if pg_tok is not None and pg_tok.isdigit():
                    pg = int(pg_tok)
                    if pg >= 1:
                        explicit_affected_pages.add(pg)
                        current_page = pg
                elif pg_tok is None:
                    inferred_affected_pages.add(current_page)

            cite_match = _UNDEF_CITE_RE.search(warn_text)
            if cite_match is not None:
                undef_cites_raw.append(cite_match.group(1))
                pg_tok = cite_match.group(2)
                if pg_tok is not None and pg_tok.isdigit():
                    pg = int(pg_tok)
                    if pg >= 1:
                        explicit_affected_pages.add(pg)
                        current_page = pg
                elif pg_tok is None:
                    inferred_affected_pages.add(current_page)

            multi_match = _MULTIDEF_LABEL_RE.search(warn_text)
            if multi_match is not None:
                multidef_labels_raw.append(multi_match.group(1))

            i = end_idx + 1
            continue

        # 6. Track TeX `[N]` page shipout markers
        if "[" in line and not line.lstrip().startswith(("l.", "<")):
            new_shipped, new_cur = _scan_shipout_pages(line, last_shipped_page, current_page)
            if new_shipped != last_shipped_page:
                last_shipped_page = new_shipped
                current_page = new_cur
                pending_error_idx = None

        i += 1

    # Clamp inferred pages to actual `page_count` when known (e.g., content trailing last shipout)
    if page_count is not None and page_count >= 1:
        for idx in inferred_box_indices:
            box = overfull_boxes_raw[idx]
            if box.page is not None and box.page > page_count:
                box.page = page_count
        clamped_inferred = {min(p, page_count) for p in inferred_affected_pages if p >= 1}
    else:
        clamped_inferred = {p for p in inferred_affected_pages if p >= 1}

    errors = _dedupe_preserve_order(errors_raw)
    undefined_refs = _dedupe_preserve_order(undef_refs_raw)
    undefined_citations = _dedupe_preserve_order(undef_cites_raw)
    multiply_defined_labels = _dedupe_preserve_order(multidef_labels_raw)
    overfull_hboxes = _dedupe_boxes(overfull_boxes_raw)

    page_limit_exceeded = (
        page_limit is not None and page_count is not None and page_count > page_limit
    )

    affected_set: set[int] = set(explicit_affected_pages) | clamped_inferred
    if page_limit_exceeded and page_limit is not None and page_count is not None:
        affected_set.update(range(page_limit + 1, page_count + 1))

    affected_pages = sorted(p for p in affected_set if p >= 1)

    if page_limit_exceeded and page_limit is not None:
        suggested_set = set(affected_pages)
        if page_limit >= 1:
            suggested_set.add(page_limit)
        suggested_set.add(page_limit + 1)
        suggested_render_pages = sorted(p for p in suggested_set if p >= 1)
    else:
        suggested_render_pages = list(affected_pages)

    compiled_ok = (len(errors) == 0) and (return_code is None or return_code == 0)
    if not compiled_ok or page_limit_exceeded:
        status = "failed"
    elif (
        undefined_refs
        or undefined_citations
        or multiply_defined_labels
        or overfull_hboxes
    ):
        status = "warnings"
    else:
        status = "ok"

    return BuildCheckReport(
        tex_path=tex_path,
        log_path=log_path,
        engine=engine,
        compiled_ok=compiled_ok,
        return_code=return_code,
        page_count=page_count,
        page_limit=page_limit,
        page_limit_exceeded=page_limit_exceeded,
        errors=errors,
        undefined_refs=undefined_refs,
        undefined_citations=undefined_citations,
        multiply_defined_labels=multiply_defined_labels,
        overfull_hboxes=overfull_hboxes,
        overfull_threshold_pt=overfull_threshold_pt,
        underfull_hbox_count=underfull_hbox_count,
        warning_count=warning_count,
        affected_pages=affected_pages,
        suggested_render_pages=suggested_render_pages,
        status=status,
    )


def detect_latex_engine(preferred: str = "auto") -> str | None:
    """Return the first available TeX engine name (`latexmk`, `pdflatex`, `xelatex`, `lualatex`) or `None`."""
    pref = (preferred or "auto").strip().lower()
    if pref == "auto":
        for eng in SUPPORTED_ENGINES:
            if shutil.which(eng):
                return eng
        return None
    if pref not in SUPPORTED_ENGINES:
        raise ValueError(
            f"Unsupported LaTeX engine {preferred!r}; expected 'auto' or one of {', '.join(SUPPORTED_ENGINES)}."
        )
    return pref if shutil.which(pref) else None


def _read_log_text(log_path: Path) -> str:
    """Read a TeX `.log` file tolerating UTF-8 and Latin-1 encodings without raising."""
    raw = log_path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _build_engine_command(engine: str, tex_filename: str) -> list[str]:
    """Construct the cross-platform CLI invocation for the selected LaTeX engine."""
    resolved = shutil.which(engine)
    cmd_exe = (
        resolved
        if (
            resolved
            and platform.system().lower() == "windows"
            and resolved.lower().endswith((".bat", ".cmd"))
        )
        else engine
    )
    if engine == "latexmk":
        return [cmd_exe, "-pdf", "-interaction=nonstopmode", "-file-line-error", tex_filename]
    return [cmd_exe, "-interaction=nonstopmode", "-file-line-error", tex_filename]


_INPUT_INCLUDE_RE = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\s*\[[^\]]*\])?\s*\{([^}]+)\}")
_CMD_DEF_PREFIX_RE = re.compile(
    r"\\(?:re|provide)?newcommand\*?\s*\{\s*$"
    r"|\\def\s*$"
)
_MACRO_PARAM_RE = re.compile(r"#\d+")
_PARTNER_STEMS: frozenset[str] = frozenset(
    {"supplement", "supp", "sm", "main", "letter", "paper", "manuscript", "appendix"}
)


def _is_escaped_char(text: str, pos: int) -> bool:
    backslashes = 0
    i = pos - 1
    while i >= 0 and text[i] == "\\":
        backslashes += 1
        i -= 1
    return (backslashes % 2) == 1


def _strip_tex_comments(text: str) -> str:
    """Strip unescaped `%` comments line-by-line while preserving line breaks."""
    out_lines: list[str] = []
    for line in text.splitlines():
        cut = len(line)
        for idx, ch in enumerate(line):
            if ch == "%" and not _is_escaped_char(line, idx):
                cut = idx
                break
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _read_tex_text_safe(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _rel_posix(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _resolve_tex_target(target: str, root_dir: Path, current_dir: Path) -> Path | None:
    """Resolve an `\\input`/`\\include` target relative to both `root_dir` and `current_dir`."""
    cleaned = target.strip().strip('"').strip("'")
    if not cleaned or "#" in cleaned:
        return None
    for base in (root_dir, current_dir):
        cand = base / cleaned
        if cand.is_file():
            return cand.resolve()
        if not cand.name.lower().endswith(".tex"):
            cand_tex = Path(f"{cand}.tex")
            if cand_tex.is_file():
                return cand_tex.resolve()
    return None


def _resolve_figure_target(target: str, root_dir: Path, current_dir: Path) -> Path | None:
    cleaned = target.strip().strip('"').strip("'")
    if not cleaned or "#" in cleaned:
        return None
    for base in (root_dir, current_dir):
        cand = base / cleaned
        if cand.is_file():
            return cand.resolve()
        if not cand.suffix:
            for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps"):
                cand_ext = Path(f"{cand}{ext}")
                if cand_ext.is_file():
                    return cand_ext.resolve()
    return None


def _collect_tex_tree(entry_tex: Path, root_dir: Path) -> list[Path]:
    """Recursively collect `entry_tex` and its `\\input`/`\\include` targets (cycle-safe)."""
    if not entry_tex.is_file():
        return []
    visited: set[Path] = set()
    ordered: list[Path] = []
    stack: list[Path] = [entry_tex.resolve()]
    while stack:
        cur = stack.pop()
        if cur in visited or not cur.is_file():
            continue
        visited.add(cur)
        ordered.append(cur)
        stripped = _strip_tex_comments(_read_tex_text_safe(cur))
        children: list[Path] = []
        for match in _INPUT_INCLUDE_RE.finditer(stripped):
            resolved = _resolve_tex_target(match.group(1), root_dir, cur.parent)
            if resolved is not None and resolved not in visited:
                children.append(resolved)
        # Push in reverse so DFS visits in source order
        for child in reversed(children):
            stack.append(child)
    return ordered


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _scan_braced_arg(text: str, pos: int) -> tuple[str, int] | None:
    pos = _skip_ws(text, pos)
    if pos >= len(text) or text[pos] != "{":
        return None
    end = _scan_balanced(text, pos, "{", "}")
    if end is None:
        return None
    return text[pos + 1 : end - 1], end


def _is_macro_definition_site(text: str, cmd_start: int) -> bool:
    prefix = text[max(0, cmd_start - 48) : cmd_start]
    return _CMD_DEF_PREFIX_RE.search(prefix) is not None


def _iter_command_positions(text: str, cmd: str) -> list[int]:
    positions: list[int] = []
    start = 0
    cmd_len = len(cmd)
    n = len(text)
    while True:
        idx = text.find(cmd, start)
        if idx == -1:
            break
        after = idx + cmd_len
        if after >= n or not (text[after].isalpha() or text[after] == "@"):
            if not _is_escaped_char(text, idx):
                positions.append(idx)
        start = after
    return positions


def _line_no_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _scan_tex_directives(
    tex_files: list[Path],
    root_dir: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], set[str], list[Path]]:
    """Scan TeX files for `\\declareexternalref`, `\\extref`, `\\label`, and `\\includegraphics`."""
    declared_refs: list[dict[str, str]] = []
    extrefs: list[dict[str, str]] = []
    local_labels: set[str] = set()
    figure_paths: list[Path] = []
    seen_figs: set[Path] = set()

    for tex_file in tex_files:
        stripped = _strip_tex_comments(_read_tex_text_safe(tex_file))
        rel_file = _rel_posix(tex_file, root_dir)

        for pos in _iter_command_positions(stripped, "\\declareexternalref"):
            if _is_macro_definition_site(stripped, pos):
                continue
            arg1 = _scan_braced_arg(stripped, pos + len("\\declareexternalref"))
            if arg1 is None:
                continue
            label_raw, next_pos = arg1
            arg2 = _scan_braced_arg(stripped, next_pos)
            if arg2 is None:
                continue
            val_raw, _ = arg2
            label = label_raw.strip()
            val = re.sub(r"\s+", " ", val_raw.strip())
            if not label or _MACRO_PARAM_RE.search(label) or _MACRO_PARAM_RE.search(val):
                continue
            declared_refs.append(
                {
                    "label": label,
                    "value": val,
                    "location": f"{rel_file}:{_line_no_at(stripped, pos)}",
                }
            )

        for pos in _iter_command_positions(stripped, "\\extref"):
            if _is_macro_definition_site(stripped, pos):
                continue
            arg1 = _scan_braced_arg(stripped, pos + len("\\extref"))
            if arg1 is None:
                continue
            label = arg1[0].strip()
            if not label or _MACRO_PARAM_RE.search(label):
                continue
            extrefs.append(
                {
                    "label": label,
                    "location": f"{rel_file}:{_line_no_at(stripped, pos)}",
                }
            )

        for pos in _iter_command_positions(stripped, "\\label"):
            if _is_macro_definition_site(stripped, pos):
                continue
            arg1 = _scan_braced_arg(stripped, pos + len("\\label"))
            if arg1 is None:
                continue
            label = arg1[0].strip()
            if label and not _MACRO_PARAM_RE.search(label):
                local_labels.add(label)

        for match in _INCLUDEGRAPHICS_RE.finditer(stripped):
            fig_path = _resolve_figure_target(match.group(1), root_dir, tex_file.parent)
            if fig_path is not None and fig_path not in seen_figs:
                seen_figs.add(fig_path)
                figure_paths.append(fig_path)

    return declared_refs, extrefs, local_labels, figure_paths


def _parse_aux_newlabels(aux_files: list[Path]) -> dict[str, list[tuple[str, str]]]:
    """Parse `\\newlabel{label}{{num}...}` entries from `.aux` files using balanced-brace scanning."""
    labels: dict[str, list[tuple[str, str]]] = {}
    for aux_path in aux_files:
        text = _read_tex_text_safe(aux_path)
        for pos in _iter_command_positions(text, "\\newlabel"):
            arg1 = _scan_braced_arg(text, pos + len("\\newlabel"))
            if arg1 is None:
                continue
            label_raw, next_pos = arg1
            arg2 = _scan_braced_arg(text, next_pos)
            if arg2 is None:
                continue
            group2_raw, _ = arg2
            label = label_raw.strip()
            if not label:
                continue
            inner = group2_raw.lstrip()
            if inner.startswith("{"):
                end_inner = _scan_balanced(inner, 0, "{", "}")
                if end_inner is None:
                    continue
                num_val = re.sub(r"\s+", " ", inner[1 : end_inner - 1].strip())
            else:
                num_val = re.sub(r"\s+", " ", group2_raw.strip())
            labels.setdefault(label, []).append((num_val, aux_path.name))
    return labels


def _discover_missing_partner_aux(
    tex_path: Path,
    visited_tex: set[Path],
) -> list[tuple[Path, set[str]]]:
    """Find partner document `.tex` files in `tex_path.parent` whose `.aux` is missing."""
    root_dir = tex_path.parent
    resolved_main = tex_path.resolve()
    missing: list[tuple[Path, set[str]]] = []

    for cand in sorted(root_dir.glob("*.tex")):
        resolved_cand = cand.resolve()
        if resolved_cand == resolved_main:
            continue
        if cand.with_suffix(".aux").is_file():
            continue
        raw = _read_tex_text_safe(cand)
        is_doc = ("\\documentclass" in raw) or ("\\begin{document}" in raw)
        stem_l = cand.stem.lower()
        is_partner_name = stem_l in _PARTNER_STEMS or stem_l.startswith(("supp", "main"))
        if resolved_cand in visited_tex and not is_doc:
            continue
        if not (is_doc or is_partner_name):
            continue
        partner_tree = _collect_tex_tree(cand, root_dir)
        _, _, partner_labels, _ = _scan_tex_directives(partner_tree, root_dir)
        missing.append((cand, partner_labels))
    return missing


def _check_external_refs(tex_path: Path) -> list[dict[str, Any]]:
    """Validate `\\declareexternalref` and `\\extref` against compiled `*.aux` files."""
    if not tex_path.is_file():
        return []
    root_dir = tex_path.parent
    tex_tree = _collect_tex_tree(tex_path, root_dir)
    declared_refs, extrefs, local_labels, _ = _scan_tex_directives(tex_tree, root_dir)
    if not declared_refs and not extrefs:
        return []

    aux_files = sorted(root_dir.glob("*.aux"))
    aux_labels = _parse_aux_newlabels(aux_files)
    visited_set = {p.resolve() for p in tex_tree}
    missing_partners = _discover_missing_partner_aux(tex_path, visited_set)

    issues: list[dict[str, Any]] = []
    declared_label_set = {item["label"] for item in declared_refs}

    # Group unresolved external declarations for missing partner .aux guardrail
    partner_missing_buckets: dict[Path, list[str]] = {p: [] for p, _ in missing_partners}
    has_any_aux = len(aux_files) > 0

    for item in declared_refs:
        label = item["label"]
        declared_val = item["value"]
        location = item["location"]

        if label in aux_labels:
            entries = aux_labels[label]
            if not any(num == declared_val for num, _ in entries):
                aux_val, aux_file = entries[0]
                issues.append(
                    {
                        "kind": "external_ref_value_mismatch",
                        "label": label,
                        "declared_value": declared_val,
                        "aux_value": aux_val,
                        "aux_file": aux_file,
                        "location": location,
                    }
                )
            continue

        # Not present in any compiled .aux
        if missing_partners:
            # If the label is defined locally in main/tex_tree and main's own .aux is missing,
            # don't blame a partner .aux for it.
            main_aux_exists = tex_path.with_suffix(".aux").is_file()
            if (not main_aux_exists) and (label in local_labels):
                continue
            matched_partner: Path | None = None
            for p_path, p_labels in missing_partners:
                if label in p_labels:
                    matched_partner = p_path
                    break
            if matched_partner is None:
                matched_partner = missing_partners[0][0]
            if label not in partner_missing_buckets[matched_partner]:
                partner_missing_buckets[matched_partner].append(label)
        elif has_any_aux:
            issues.append(
                {
                    "kind": "orphan_external_ref",
                    "label": label,
                    "declared_value": declared_val,
                    "location": location,
                }
            )

    for partner_path, labels in partner_missing_buckets.items():
        if labels:
            issues.append(
                {
                    "kind": "partner_aux_missing",
                    "partner_tex": _rel_posix(partner_path, root_dir),
                    "labels": labels,
                }
            )

    for ext in extrefs:
        label = ext["label"]
        if label not in declared_label_set and label not in aux_labels:
            issues.append(
                {
                    "kind": "undeclared_extref",
                    "label": label,
                    "location": ext["location"],
                }
            )

    return issues


def _collect_bundle_source_deps(prefix: str, root_dir: Path) -> list[Path]:
    """Collect root `.tex`, `\\input` dependencies, and referenced figures for `submission/<prefix>_arxiv.tex`."""
    deps: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and p.is_file():
            seen.add(rp)
            deps.append(rp)

    root_tex = root_dir / f"{prefix}.tex"
    if root_tex.is_file():
        tex_tree = _collect_tex_tree(root_tex, root_dir)
        for p in tex_tree:
            _add(p)
        _, _, _, figs = _scan_tex_directives(tex_tree, root_dir)
        for fp in figs:
            _add(fp)

    macros_tex = root_dir / "macros.tex"
    if macros_tex.is_file():
        _add(macros_tex)

    # Fallback when root_tex has no \input/sections deps (e.g. minimal layout)
    sections_dir = root_dir / "sections"
    if sections_dir.is_dir() and not any(sections_dir.resolve() in p.parents for p in deps):
        if prefix.lower().startswith(("supp", "sm")):
            for sec in sorted(sections_dir.glob("supp*.tex")):
                _add(sec)
        else:
            for sec in sorted(sections_dir.glob("*.tex")):
                if not sec.name.lower().startswith("supp"):
                    _add(sec)

    return deps


def _check_submission_freshness(tex_path: Path) -> list[dict[str, Any]]:
    """Check whether `submission/*_arxiv.tex` and `submission/figures/*` lag behind sources."""
    if not tex_path.is_file():
        return []
    root_dir = tex_path.parent
    submission_dir = root_dir / "submission"
    if not submission_dir.is_dir():
        return []

    stale: list[dict[str, Any]] = []

    for bundle_tex in sorted(submission_dir.glob("*_arxiv.tex")):
        if not bundle_tex.is_file():
            continue
        try:
            bundle_mtime = bundle_tex.stat().st_mtime
        except OSError:
            continue
        prefix = bundle_tex.name[: -len("_arxiv.tex")]
        sources = _collect_bundle_source_deps(prefix, root_dir)

        newest_src: Path | None = None
        newest_mtime = bundle_mtime
        for src in sources:
            try:
                src_mtime = src.stat().st_mtime
            except OSError:
                continue
            if src_mtime > newest_mtime:
                newest_mtime = src_mtime
                newest_src = src

        if newest_src is not None:
            stale.append(
                {
                    "bundle_file": _rel_posix(bundle_tex, root_dir),
                    "newer_source": _rel_posix(newest_src, root_dir),
                    "lag_seconds": round(newest_mtime - bundle_mtime, 2),
                }
            )

    sub_figs_dir = submission_dir / "figures"
    src_figs_dir = root_dir / "figures"
    if sub_figs_dir.is_dir() and src_figs_dir.is_dir():
        for sub_fig in sorted(sub_figs_dir.rglob("*")):
            if not sub_fig.is_file():
                continue
            try:
                sub_mtime = sub_fig.stat().st_mtime
            except OSError:
                continue
            rel_sub = sub_fig.relative_to(sub_figs_dir)
            src_fig = src_figs_dir / rel_sub
            if not src_fig.is_file():
                alt_fig = src_figs_dir / sub_fig.name
                src_fig = alt_fig if alt_fig.is_file() else src_fig
            if not src_fig.is_file():
                continue
            try:
                src_mtime = src_fig.stat().st_mtime
            except OSError:
                continue
            if src_mtime > sub_mtime:
                stale.append(
                    {
                        "bundle_file": _rel_posix(sub_fig, root_dir),
                        "newer_source": _rel_posix(src_fig, root_dir),
                        "lag_seconds": round(src_mtime - sub_mtime, 2),
                    }
                )

    return stale


def _import_pymupdf() -> Any | None:
    """Lazily import `pymupdf` (preferred, warning-free) with `fitz` fallback."""
    for mod_name in ("pymupdf", "fitz"):
        try:
            return importlib.import_module(mod_name)
        except Exception:
            continue
    return None


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def inspect_combined_pdf_navigation(pdf_path: str | Path) -> dict[str, Any]:
    """Inspect a combined PDF's TOC bookmarks and internal/external links (Visibility Lens only).

    Gracefully handles missing files, directories, missing PyMuPDF, and corrupt PDFs without raising.
    Never emits pass/fail verdicts.
    """
    p = Path(pdf_path)
    base: dict[str, Any] = {
        "path": str(p),
        "exists": False,
        "page_count": 0,
        "bookmark_count": 0,
        "toc_max_depth": 0,
        "invalid_toc_entries": 0,
        "valid_goto_links": 0,
        "named_links": 0,
        "uri_links": 0,
        "out_of_range_links": {
            "count": 0,
            "samples": [],
        },
        "observations": [],
    }
    if not p.is_file():
        base["observations"] = [f"Combined PDF file not found: {p}"]
        return base

    base["exists"] = True
    pymupdf_mod = _import_pymupdf()
    if pymupdf_mod is None:
        base["observations"] = [
            "PyMuPDF (`pymupdf` / `fitz`) is not installed; combined PDF navigation check skipped."
        ]
        return base

    doc = None
    try:
        doc = pymupdf_mod.open(str(p))
        page_count = len(doc)
        base["page_count"] = page_count

        toc_raw = doc.get_toc(simple=True)
        toc = toc_raw if isinstance(toc_raw, list) else []
        bookmark_count = len(toc)
        toc_max_depth = 0
        invalid_toc_entries = 0

        for entry in toc:
            if not isinstance(entry, (list, tuple)):
                invalid_toc_entries += 1
                continue
            if len(entry) >= 1 and _is_strict_int(entry[0]) and entry[0] > toc_max_depth:
                toc_max_depth = entry[0]
            if len(entry) < 3:
                invalid_toc_entries += 1
                continue
            toc_pg = entry[2]
            if not _is_strict_int(toc_pg) or not (1 <= toc_pg <= page_count):
                invalid_toc_entries += 1

        link_goto = getattr(pymupdf_mod, "LINK_GOTO", 1)
        link_uri = getattr(pymupdf_mod, "LINK_URI", 2)
        link_named = getattr(pymupdf_mod, "LINK_NAMED", 4)

        valid_goto_links = 0
        named_links = 0
        uri_links = 0
        out_of_range_count = 0
        out_of_range_samples: list[dict[str, Any]] = []

        for page_idx in range(1, page_count + 1):
            page = doc[page_idx - 1]
            links_raw = page.get_links()
            links = links_raw if isinstance(links_raw, list) else []
            for lnk in links:
                if not isinstance(lnk, dict):
                    continue
                kind = lnk.get("kind")
                if kind == link_goto:
                    pg = lnk.get("page")
                    if _is_strict_int(pg) and 0 <= pg < page_count:
                        valid_goto_links += 1
                    else:
                        out_of_range_count += 1
                        if len(out_of_range_samples) < 10:
                            target_page = (pg + 1) if _is_strict_int(pg) else None
                            detail = (
                                f"LINK_GOTO target page {target_page} out of bounds for 1..{page_count}."
                                if target_page is not None
                                else f"LINK_GOTO missing/non-integer target page ({pg!r})."
                            )
                            out_of_range_samples.append(
                                {
                                    "source_page": page_idx,
                                    "kind": "LINK_GOTO",
                                    "target_page": target_page,
                                    "detail": detail,
                                }
                            )
                elif kind == link_named:
                    named_links += 1
                elif kind == link_uri:
                    uri_links += 1

        observations: list[str] = []
        if bookmark_count == 0:
            observations.append(
                "Combined PDF has 0 bookmarks/outline entries (characteristic of naive insert_pdf() "
                "concatenation stripping the document outline)."
            )
        if invalid_toc_entries > 0:
            observations.append(
                f"Combined PDF has {invalid_toc_entries} invalid/out-of-range TOC bookmark entry(ies)."
            )
        if valid_goto_links == 0:
            observations.append(
                "Combined PDF has 0 valid internal LINK_GOTO links (internal cross-references/hyperlinks "
                "may have been stripped or flattened)."
            )
        if out_of_range_count > 0:
            observations.append(
                f"Combined PDF has {out_of_range_count} out-of-range LINK_GOTO link(s)."
            )
        if not observations:
            observations.append(
                f"Combined PDF navigation intact: {page_count} page(s), {bookmark_count} bookmark(s) "
                f"(max depth {toc_max_depth}), {valid_goto_links} valid LINK_GOTO link(s)."
            )

        base["bookmark_count"] = bookmark_count
        base["toc_max_depth"] = toc_max_depth
        base["invalid_toc_entries"] = invalid_toc_entries
        base["valid_goto_links"] = valid_goto_links
        base["named_links"] = named_links
        base["uri_links"] = uri_links
        base["out_of_range_links"] = {
            "count": out_of_range_count,
            "samples": out_of_range_samples,
        }
        base["observations"] = observations
        return base
    except Exception as exc:
        base["observations"] = [f"Failed to inspect combined PDF navigation: {exc}"]
        return base
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _attach_project_checks(
    report: BuildCheckReport,
    tex: Path,
    *,
    combined_pdf: str | Path | None = None,
) -> BuildCheckReport:
    """Populate external-ref, submission-freshness, hygiene, and combined PDF navigation checks."""
    if tex.is_file():
        report.external_ref_issues = _check_external_refs(tex)
        report.stale_submission_bundles = _check_submission_freshness(tex)
        if report.status == "ok" and (
            report.external_ref_issues or report.stale_submission_bundles
        ):
            report.status = "warnings"
        # Visibility Lens only: NEVER degrades `compiled_ok` or `status`.
        report.hygiene_observations = audit_hygiene_for_build(tex)
    if combined_pdf is not None:
        # Visibility Lens only: NEVER degrades `compiled_ok` or `status`.
        report.combined_pdf_navigation = inspect_combined_pdf_navigation(combined_pdf)
    return report


def check_latex_build(
    tex_path: str | Path,
    *,
    run_build: bool = False,
    engine: str = "auto",
    overfull_threshold_pt: float = 5.0,
    page_limit: int | None = None,
    timeout_seconds: int = 120,
    combined_pdf: str | Path | None = None,
) -> BuildCheckReport:
    """Check a LaTeX `.log` file directly or compile `tex_path` first and analyze its `.log`."""
    tex = Path(tex_path).resolve()
    log = tex.with_suffix(".log")

    if not run_build:
        if not log.is_file():
            return _attach_project_checks(
                BuildCheckReport(
                    tex_path=str(tex),
                    log_path=None,
                    engine="log_only",
                    compiled_ok=False,
                    return_code=None,
                    page_count=None,
                    page_limit=page_limit,
                    page_limit_exceeded=False,
                    overfull_threshold_pt=overfull_threshold_pt,
                    status="log_missing",
                ),
                tex,
                combined_pdf=combined_pdf,
            )
        log_text = _read_log_text(log)
        return _attach_project_checks(
            parse_latex_log(
                log_text,
                tex_path=str(tex),
                log_path=str(log),
                overfull_threshold_pt=overfull_threshold_pt,
                page_limit=page_limit,
                engine="log_only",
                return_code=None,
            ),
            tex,
            combined_pdf=combined_pdf,
        )

    selected_engine = detect_latex_engine(engine)
    if selected_engine is None:
        return _attach_project_checks(
            BuildCheckReport(
                tex_path=str(tex),
                log_path=str(log) if log.is_file() else None,
                engine="unavailable",
                compiled_ok=False,
                return_code=None,
                page_count=None,
                page_limit=page_limit,
                page_limit_exceeded=False,
                overfull_threshold_pt=overfull_threshold_pt,
                status="engine_missing",
            ),
            tex,
            combined_pdf=combined_pdf,
        )

    cmd = _build_engine_command(selected_engine, tex.name)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(tex.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        timeout_msg = (
            f"LaTeX build timed out after {timeout_seconds}s ({selected_engine} {tex.name})."
        )
        if log.is_file():
            report = parse_latex_log(
                _read_log_text(log),
                tex_path=str(tex),
                log_path=str(log),
                overfull_threshold_pt=overfull_threshold_pt,
                page_limit=page_limit,
                engine=selected_engine,
                return_code=None,
            )
            if timeout_msg not in report.errors:
                report.errors.append(timeout_msg)
            report.compiled_ok = False
            report.status = "failed"
            return _attach_project_checks(report, tex, combined_pdf=combined_pdf)
        return _attach_project_checks(
            BuildCheckReport(
                tex_path=str(tex),
                log_path=None,
                engine=selected_engine,
                compiled_ok=False,
                return_code=None,
                page_count=None,
                page_limit=page_limit,
                page_limit_exceeded=False,
                errors=[timeout_msg],
                overfull_threshold_pt=overfull_threshold_pt,
                status="failed",
            ),
            tex,
            combined_pdf=combined_pdf,
        )
    except OSError as exc:
        return _attach_project_checks(
            BuildCheckReport(
                tex_path=str(tex),
                log_path=str(log) if log.is_file() else None,
                engine=selected_engine,
                compiled_ok=False,
                return_code=None,
                page_count=None,
                page_limit=page_limit,
                page_limit_exceeded=False,
                errors=[f"Failed to execute {selected_engine}: {exc}"],
                overfull_threshold_pt=overfull_threshold_pt,
                status="failed",
            ),
            tex,
            combined_pdf=combined_pdf,
        )

    if log.is_file():
        return _attach_project_checks(
            parse_latex_log(
                _read_log_text(log),
                tex_path=str(tex),
                log_path=str(log),
                overfull_threshold_pt=overfull_threshold_pt,
                page_limit=page_limit,
                engine=selected_engine,
                return_code=proc.returncode,
            ),
            tex,
            combined_pdf=combined_pdf,
        )

    if proc.returncode == 0:
        return _attach_project_checks(
            BuildCheckReport(
                tex_path=str(tex),
                log_path=None,
                engine=selected_engine,
                compiled_ok=False,
                return_code=proc.returncode,
                page_count=None,
                page_limit=page_limit,
                page_limit_exceeded=False,
                overfull_threshold_pt=overfull_threshold_pt,
                status="log_missing",
            ),
            tex,
            combined_pdf=combined_pdf,
        )

    combined_output = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if combined_output:
        report = parse_latex_log(
            combined_output,
            tex_path=str(tex),
            log_path=None,
            overfull_threshold_pt=overfull_threshold_pt,
            page_limit=page_limit,
            engine=selected_engine,
            return_code=proc.returncode,
        )
        if not report.errors:
            last_line = next(
                (ln.strip() for ln in reversed(combined_output.splitlines()) if ln.strip()),
                f"{selected_engine} exited with code {proc.returncode} and produced no .log file.",
            )
            report.errors.append(last_line)
        report.compiled_ok = False
        report.status = "failed"
        return _attach_project_checks(report, tex, combined_pdf=combined_pdf)

    return _attach_project_checks(
        BuildCheckReport(
            tex_path=str(tex),
            log_path=None,
            engine=selected_engine,
            compiled_ok=False,
            return_code=proc.returncode,
            page_count=None,
            page_limit=page_limit,
            page_limit_exceeded=False,
            errors=[f"{selected_engine} exited with code {proc.returncode} and produced no .log file."],
            overfull_threshold_pt=overfull_threshold_pt,
            status="failed",
        ),
        tex,
        combined_pdf=combined_pdf,
    )
