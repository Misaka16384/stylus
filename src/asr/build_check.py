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

import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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


def check_latex_build(
    tex_path: str | Path,
    *,
    run_build: bool = False,
    engine: str = "auto",
    overfull_threshold_pt: float = 5.0,
    page_limit: int | None = None,
    timeout_seconds: int = 120,
) -> BuildCheckReport:
    """Check a LaTeX `.log` file directly or compile `tex_path` first and analyze its `.log`."""
    tex = Path(tex_path).resolve()
    log = tex.with_suffix(".log")

    if not run_build:
        if not log.is_file():
            return BuildCheckReport(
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
            )
        log_text = _read_log_text(log)
        return parse_latex_log(
            log_text,
            tex_path=str(tex),
            log_path=str(log),
            overfull_threshold_pt=overfull_threshold_pt,
            page_limit=page_limit,
            engine="log_only",
            return_code=None,
        )

    selected_engine = detect_latex_engine(engine)
    if selected_engine is None:
        return BuildCheckReport(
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
            return report
        return BuildCheckReport(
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
        )
    except OSError as exc:
        return BuildCheckReport(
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
        )

    if log.is_file():
        return parse_latex_log(
            _read_log_text(log),
            tex_path=str(tex),
            log_path=str(log),
            overfull_threshold_pt=overfull_threshold_pt,
            page_limit=page_limit,
            engine=selected_engine,
            return_code=proc.returncode,
        )

    if proc.returncode == 0:
        return BuildCheckReport(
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
        return report

    return BuildCheckReport(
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
    )
