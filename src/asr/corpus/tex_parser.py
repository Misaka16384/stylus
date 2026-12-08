"""Deterministic `.tex` archive reader & body paragraph extractor for arXiv & group papers.

Uses the exact same `asr.masker.mask_text` as inference so training preprocessing and
serving never drift. Excludes preambles, abstracts, appendices, acknowledgments,
bibliographies, figures, tables, tikz pictures, and equation-dominated fragments.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import tarfile
from dataclasses import dataclass
from pathlib import PurePosixPath

from asr.masker import PLACEHOLDER_RE, mask_text, unmask_text
from asr.validator import prose_word_count

EXCLUDED_ENVS: tuple[str, ...] = (
    "abstract",
    "acknowledgments",
    "acknowledgements",
    "figure",
    "figure*",
    "table",
    "table*",
    "tabular",
    "tabular*",
    "tikzpicture",
    "thebibliography",
    "verbatim",
    "lstlisting",
    "algorithm",
    "algorithmic",
    "widetext_unused",
)

UNWRAP_ENV_TAGS_RE = re.compile(r"\\(?:begin|end)\{(?:widetext|minipage|center|flushleft|flushright)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?")
SECTION_CMD_RE = re.compile(
    r"\\(?:part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
EXCLUDED_SECTION_HEAD_RE = re.compile(
    r"\\(?:section|subsection|paragraph)\*?\s*\{\s*(?:acknowledg?ments?|references|bibliography|funding|data\s+availability|author\s+contributions|supplemental\s+material|supplementary\s+material)\s*\}",
    re.IGNORECASE,
)
STRIP_STANDALONE_CMD_RE = re.compile(
    r"\\(?:maketitle|tableofcontents|clearpage|newpage|onecolumngrid|twocolumngrid|"
    r"bibliography\{[^}]*\}|bibliographystyle\{[^}]*\}|vspace\*?\{[^}]*\}|"
    r"hspace\*?\{[^}]*\}|noindent|centering|medskip|bigskip|smallskip|hfill|vfill)\b"
)
INPUT_CMD_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")
SUPP_NAME_RE = re.compile(r"(?:supp|sm|appendix|si|reply|response|cover|letter_to|diff|old)", re.IGNORECASE)
SENTENCE_END_RE = re.compile(r"""(?:[.?!]|[.?!]["')\]]|''|[.?!]\s*<(?:CITE|REF|MACRO)_[1-9]\d*>)\s*$""")
VALID_START_RE = re.compile(r"""^(?:[A-Z`"'(\[]|\\(?:emph|textit|textbf|textrm)|<(?:MATH|CITE|REF|NUM|MACRO)_[1-9]\d*>)""")


@dataclass
class ExtractedParagraph:
    paragraph_id: str
    paper_id: str
    style: str
    source_type: str  # "curated" | "broad_topic" | "group"
    year: int | None
    raw_tex: str
    masked_text: str
    mapping: dict[str, str]
    word_count: int
    math_token_ratio: float
    section_role: str = "body"  # "abstract" | "intro" | "body"


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _resolve_inputs(tex: str, files_map: dict[str, str], base_dir: PurePosixPath, depth: int = 0) -> str:
    """Resolve simple local `\\input{...}` / `\\include{...}` inside an arXiv tarball."""
    if depth >= 4:
        return tex

    def _sub(m: re.Match[str]) -> str:
        ref = m.group(1).strip()
        candidates = [
            str((base_dir / ref).as_posix()).lstrip("./"),
            str((base_dir / f"{ref}.tex").as_posix()).lstrip("./"),
            ref.lstrip("./"),
            f"{ref}.tex".lstrip("./"),
        ]
        for cand in candidates:
            if cand in files_map:
                if SUPP_NAME_RE.search(PurePosixPath(cand).name):
                    return "\n\n"
                return "\n" + _resolve_inputs(
                    files_map[cand], files_map, PurePosixPath(cand).parent, depth + 1
                ) + "\n"
        return ""

    return INPUT_CMD_RE.sub(_sub, tex)


def extract_main_tex_from_eprint(raw_bytes: bytes) -> str | None:
    """Extract and assemble the main manuscript `.tex` from an arXiv e-print payload.

    Supports `.tar.gz`/`.tar`, single `.gz`-compressed `.tex`, or plain `.tex`.
    Returns None for PDF-only or unreadable payloads.
    """
    if raw_bytes.startswith(b"%PDF"):
        return None

    # 1. Try tar archive (gzip/bz2/xz/uncompressed)
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
            tex_files: dict[str, str] = {}
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                lower = member.name.lower()
                if not (lower.endswith(".tex") or lower.endswith(".ltx")):
                    continue
                if member.size > 8_000_000:
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                norm_name = member.name.lstrip("./")
                tex_files[norm_name] = _decode_bytes(fh.read())

            if not tex_files:
                return None

            # Pick main .tex containing \begin{document}, preferring non-supplemental & largest body
            doc_candidates = [
                (name, content)
                for name, content in tex_files.items()
                if "\\begin{document}" in content
            ]
            if not doc_candidates:
                # Fallback: largest .tex file
                best_name, best_content = max(tex_files.items(), key=lambda kv: len(kv[1]))
                return best_content

            non_supp = [
                (n, c) for n, c in doc_candidates if not SUPP_NAME_RE.search(PurePosixPath(n).name)
            ]
            pool = non_supp or doc_candidates
            main_name, main_content = max(pool, key=lambda kv: len(kv[1]))
            return _resolve_inputs(main_content, tex_files, PurePosixPath(main_name).parent)
    except (tarfile.TarError, EOFError, OSError):
        pass

    # 2. Try single gzipped .tex file
    if raw_bytes[:2] == b"\x1f\x8b":
        try:
            decoded = _decode_bytes(gzip.decompress(raw_bytes))
            if decoded.startswith("%PDF"):
                return None
            return decoded
        except OSError:
            return None

    # 3. Plain text .tex fallback
    decoded = _decode_bytes(raw_bytes)
    if "\\documentclass" in decoded or "\\begin{document}" in decoded or "\\section" in decoded:
        return decoded
    return None


def _strip_comments(tex: str) -> str:
    """Remove unescaped LaTeX `%` comments line-by-line."""
    lines: list[str] = []
    for line in tex.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                i += 2
                continue
            if line[i] == "%":
                cut = i
                break
            i += 1
        lines.append(line[:cut])
    return "\n".join(lines)


def _extract_document_body(tex: str) -> str:
    begin = tex.find("\\begin{document}")
    if begin != -1:
        tex = tex[begin + len("\\begin{document}") :]
    end = tex.find("\\end{document}")
    if end != -1:
        tex = tex[:end]
    return tex


def _strip_excluded_envs(tex: str) -> str:
    for env in EXCLUDED_ENVS:
        pat = re.compile(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}",
            re.DOTALL,
        )
        tex = pat.sub("\n\n", tex)
    return tex


def _cut_trailing_backmatter(tex: str, *, drop_appendix: bool = True) -> str:
    """Truncate bibliography, acknowledgments, and (optionally) trailing appendices."""
    cut_positions: list[int] = []
    m = EXCLUDED_SECTION_HEAD_RE.search(tex)
    if m:
        cut_positions.append(m.start())
    markers = [
        "\\begin{acknowledgments}",
        "\\begin{acknowledgements}",
        "\\acknowledgments",
        "\\bibliography{",
        "\\begin{thebibliography}",
    ]
    if drop_appendix:
        markers.extend(["\\appendix\n", "\\appendix ", "\\appendix%", "\\begin{appendix}"])
    for marker in markers:
        idx = tex.find(marker)
        if idx != -1:
            cut_positions.append(idx)
    if cut_positions:
        tex = tex[: min(cut_positions)]
    return tex


def _has_balanced_braces(text: str) -> bool:
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    return depth == 0


PRL_LEADIN_RE = re.compile(
    r"^(?:\\(?:textit|emph|textbf)\{([A-Za-z][^{}]{1,45}\.?)\}|"
    r"\{\\(?:it|em|bf)\s+([A-Za-z][^{}]{1,45}\.?)\})\s*(?:---|--|—)\s*"
)
SECTION_TITLE_CAPTURE_RE = re.compile(
    r"\\(?:part|chapter|section)\*?(?:\[[^\]]*\])?\{([^{}]*)\}"
)
SUBSECTION_CMD_RE = re.compile(
    r"\\(?:subsection|subsubsection|paragraph|subparagraph)\*?(?:\[[^\]]*\])?\{[^{}]*\}"
)
ABSTRACT_ENV_RE = re.compile(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", re.DOTALL)
_SEC_SENTINEL = "__ASR_SEC__:"


def _clean_and_validate_chunk(
    chunk: str,
    *,
    paper_id: str,
    style: str,
    source_type: str,
    year: int | None,
    section_role: str,
    idx_tag: str,
    min_words: int,
    max_words: int,
    max_math_ratio: float,
    mask_numbers: bool,
    min_chars: int = 250,
) -> ExtractedParagraph | None:
    """Normalize, mask, filter, and roundtrip-verify a single LaTeX prose chunk."""
    normalized = re.sub(r"[ \t]+", " ", chunk)
    normalized = re.sub(r"\n+", " ", normalized).strip()
    normalized = PRL_LEADIN_RE.sub("", normalized).strip()

    if not normalized or len(normalized) < min_chars:
        return None
    if normalized.startswith("\\begin{") and normalized.endswith("}"):
        return None
    if any(
        bad in normalized
        for bad in (
            "\\documentclass",
            "\\newcommand",
            "\\renewcommand",
            "\\def\\",
            "\\begin{itemize}",
            "\\begin{enumerate}",
            "\\begin{description}",
            "\\includegraphics",
            "\\caption{",
            "\\title{",
            "\\author{",
            "\\affiliation{",
            "\\email{",
            "\\pacs{",
        )
    ):
        return None

    mask_res = mask_text(normalized, mask_numbers=mask_numbers, preserve_comments=False)
    masked = mask_res.masked.strip()

    masked_no_ph = PLACEHOLDER_RE.sub(" ", masked)
    if "\\begin{" in masked_no_ph or "\\end{" in masked_no_ph:
        return None
    if re.search(r"(?<!\\)\$", masked_no_ph):
        return None
    if not _has_balanced_braces(masked_no_ph):
        return None

    if not VALID_START_RE.match(masked):
        return None
    if not SENTENCE_END_RE.search(masked):
        return None

    wc = prose_word_count(masked)
    if wc < min_words or wc > max_words:
        return None

    math_count = mask_res.counts.get("MATH", 0) + mask_res.counts.get("DMATH", 0)
    total_units = wc + len(list(PLACEHOLDER_RE.finditer(masked)))
    math_ratio = (math_count / total_units) if total_units > 0 else 1.0
    if math_ratio > max_math_ratio:
        return None

    residual_cmds = re.findall(r"\\[A-Za-z]+", masked_no_ph)
    non_inline_cmds = [
        c
        for c in residual_cmds
        if c not in ("\\emph", "\\textit", "\\textbf", "\\textrm", "\\text", "\\sc", "\\it", "\\bf")
    ]
    if len(non_inline_cmds) > max(3, wc // 35):
        return None

    try:
        restored = unmask_text(masked, mask_res.mapping, strict=True)
    except ValueError:
        return None
    if restored != normalized:
        return None

    digest = hashlib.sha256(f"{paper_id}:{idx_tag}:{normalized}".encode("utf-8")).hexdigest()[:12]
    return ExtractedParagraph(
        paragraph_id=f"{style}_{digest}",
        paper_id=paper_id,
        style=style,
        source_type=source_type,
        year=year,
        raw_tex=normalized,
        masked_text=masked,
        mapping=mask_res.mapping,
        word_count=wc,
        math_token_ratio=round(math_ratio, 3),
        section_role=section_role,
    )


def extract_abstract_from_tex(
    tex_source: str,
    *,
    paper_id: str,
    style: str,
    source_type: str = "curated",
    year: int | None = None,
    min_words: int = 55,
    max_words: int = 320,
    max_math_ratio: float = 0.25,
    mask_numbers: bool = True,
) -> ExtractedParagraph | None:
    """Extract and deterministically mask the single-paragraph `\\begin{abstract}` of a `.tex` paper."""
    body = _extract_document_body(tex_source)
    body = _strip_comments(body)
    m = ABSTRACT_ENV_RE.search(body)
    if not m:
        return None
    raw_abs = STRIP_STANDALONE_CMD_RE.sub("", m.group(1)).strip()
    return _clean_and_validate_chunk(
        raw_abs,
        paper_id=paper_id,
        style=style,
        source_type=source_type,
        year=year,
        section_role="abstract",
        idx_tag="abstract",
        min_words=min_words,
        max_words=max_words,
        max_math_ratio=max_math_ratio,
        mask_numbers=mask_numbers,
        min_chars=180,
    )


def extract_paragraphs_from_tex(
    tex_source: str,
    *,
    paper_id: str,
    style: str,
    source_type: str = "curated",
    year: int | None = None,
    min_words: int = 85,
    max_words: int = 380,
    max_math_ratio: float = 0.30,
    mask_numbers: bool = True,
    drop_appendix: bool = True,
) -> list[ExtractedParagraph]:
    """Extract clean, single-paragraph theoretical physics prose chunks tagged with `intro` vs `body`."""
    body = _extract_document_body(tex_source)
    body = _strip_comments(body)
    body = _cut_trailing_backmatter(body, drop_appendix=drop_appendix)
    body = _strip_excluded_envs(body)
    body = UNWRAP_ENV_TAGS_RE.sub("\n\n", body)
    body = SECTION_TITLE_CAPTURE_RE.sub(lambda m: f"\n\n{_SEC_SENTINEL}{m.group(1).strip()}\n\n", body)
    body = SUBSECTION_CMD_RE.sub("\n\n", body)
    body = STRIP_STANDALONE_CMD_RE.sub("", body)

    raw_chunks = [c.strip() for c in re.split(r"\n\s*\n+", body) if c.strip()]
    results: list[ExtractedParagraph] = []
    current_section: str = ""
    seen_any_section = False
    prl_left_intro = False

    for idx, chunk in enumerate(raw_chunks):
        if chunk.startswith(_SEC_SENTINEL):
            current_section = chunk[len(_SEC_SENTINEL) :].strip().lower()
            seen_any_section = True
            continue

        lead_m = PRL_LEADIN_RE.match(re.sub(r"\s+", " ", chunk).strip())
        if lead_m and not seen_any_section:
            lead_title = (lead_m.group(1) or lead_m.group(2) or "").strip().lower()
            if "intro" not in lead_title:
                prl_left_intro = True

        if seen_any_section:
            sec_role = "intro" if ("intro" in current_section) else "body"
        else:
            # PRL-style letters without \section{}: opening paragraphs before first non-intro lead-in
            sec_role = "intro" if (not prl_left_intro and len(results) < 4) else "body"

        ep = _clean_and_validate_chunk(
            chunk,
            paper_id=paper_id,
            style=style,
            source_type=source_type,
            year=year,
            section_role=sec_role,
            idx_tag=str(idx),
            min_words=min_words,
            max_words=max_words,
            max_math_ratio=max_math_ratio,
            mask_numbers=mask_numbers,
        )
        if ep is not None:
            results.append(ep)

    return results
