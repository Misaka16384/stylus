"""Cross-platform PDF page rendering helper for multimodal visual & typesetting review.

Zero required dependencies: auto-detects the first available backend on the host:
1. `pdftoppm` (Poppler — Linux `apt install poppler-utils`, macOS `brew install poppler`, Windows `winget install oschwartz10612.Poppler`)
2. `mutool` (MuPDF CLI)
3. `pypdfium2` (Python wheel, `pip install pypdfium2`)
4. `fitz` (PyMuPDF Python wheel, `pip install pymupdf`)

Rendered PNGs allow a multimodal Brain Agent to audit purely scientific readability &
typesetting hygiene (equation margin overflows, clipped tables/floats, illegible small
labels, overlapping legends, broken aspect ratios, awkward page breaks) — NEVER aesthetic
color-palette policing.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RenderResult:
    pdf_path: str
    out_dir: str
    backend: str | None
    dpi: int
    pages_rendered: list[int] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_pdf_renderer() -> tuple[str | None, str | None]:
    """Return `(backend_name, executable_or_module)` for the best available PDF renderer."""
    for exe in ("pdftoppm", "mutool"):
        found = shutil.which(exe)
        if found:
            return exe, found
    for mod in ("pypdfium2", "fitz"):
        if importlib.util.find_spec(mod) is not None:
            return mod, mod
    return None, None


def _install_hint() -> str:
    os_name = platform.system().lower()
    if os_name == "darwin":
        return "Install Poppler (`brew install poppler`) or Python renderer (`uv pip install pypdfium2`)."
    if os_name == "windows":
        return "Install Poppler (`winget install oschwartz10612.Poppler`) or Python renderer (`uv pip install pypdfium2`)."
    return "Install Poppler (`sudo apt-get install poppler-utils`) or Python renderer (`uv pip install pypdfium2`)."


def parse_page_spec(spec: str | None) -> list[int] | None:
    """Parse 1-indexed page ranges like `'1-3,5,8-10'` into a sorted unique list of page ints."""
    if spec is None or not spec.strip():
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            try:
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid page range '{tok}'; expected e.g. '1-4,7'.") from exc
            if lo < 1 or hi < lo:
                raise ValueError(f"Invalid page range '{tok}'; start must be >= 1 and <= end.")
            pages.update(range(lo, hi + 1))
        else:
            try:
                pg = int(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid page number '{tok}'.") from exc
            if pg < 1:
                raise ValueError(f"Page number must be >= 1 (got {pg}).")
            pages.add(pg)
    return sorted(pages)


def _render_via_pdftoppm(
    exe: str,
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    prefix = out_dir / "page"
    results: list[tuple[int, Path]] = []
    if pages is None:
        proc = subprocess.run(
            [exe, "-png", "-r", str(dpi), str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed (exit {proc.returncode}): {proc.stderr.strip()}")
        for img in sorted(out_dir.glob("page-*.png")):
            suffix = img.stem.rsplit("-", 1)[-1]
            if suffix.isdigit():
                results.append((int(suffix), img))
        return sorted(results, key=lambda x: x[0])

    # Render specific pages cleanly
    for pg in pages:
        proc = subprocess.run(
            [exe, "-png", "-r", str(dpi), "-f", str(pg), "-l", str(pg), str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed on page {pg} (exit {proc.returncode}): {proc.stderr.strip()}")
    for img in sorted(out_dir.glob("page-*.png")):
        suffix = img.stem.rsplit("-", 1)[-1]
        if suffix.isdigit() and int(suffix) in set(pages):
            results.append((int(suffix), img))
    return sorted(results, key=lambda x: x[0])


def _render_via_mutool(
    exe: str,
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    out_pat = str(out_dir / "page-%03d.png")
    cmd = [exe, "draw", "-r", str(dpi), "-o", out_pat, str(pdf_path)]
    if pages is not None:
        cmd.append(",".join(str(p) for p in pages))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"mutool failed (exit {proc.returncode}): {proc.stderr.strip()}")
    results: list[tuple[int, Path]] = []
    for idx, img in enumerate(sorted(out_dir.glob("page-*.png")), start=1):
        pg = pages[idx - 1] if (pages is not None and idx - 1 < len(pages)) else idx
        results.append((pg, img))
    return results


def _render_via_pypdfium2(
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    doc = pdfium.PdfDocument(str(pdf_path))
    n_pages = len(doc)
    target_pages = [p for p in pages if 1 <= p <= n_pages] if pages is not None else list(range(1, n_pages + 1))
    scale = dpi / 72.0
    results: list[tuple[int, Path]] = []
    for pg in target_pages:
        page = doc[pg - 1]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil()
        out_file = out_dir / f"page-{pg:03d}.png"
        pil_img.save(out_file)
        results.append((pg, out_file))
    return results


def _render_via_fitz(
    pdf_path: Path,
    out_dir: Path,
    pages: list[int] | None,
    dpi: int,
) -> list[tuple[int, Path]]:
    import fitz  # type: ignore[import-not-found]

    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    target_pages = [p for p in pages if 1 <= p <= n_pages] if pages is not None else list(range(1, n_pages + 1))
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    results: list[tuple[int, Path]] = []
    for pg in target_pages:
        pix = doc[pg - 1].get_pixmap(matrix=mat)
        out_file = out_dir / f"page-{pg:03d}.png"
        pix.save(str(out_file))
        results.append((pg, out_file))
    return results


def render_pdf_pages(
    pdf_path: Path | str,
    out_dir: Path | str,
    *,
    pages: str | list[int] | None = None,
    dpi: int = 150,
    max_pages: int = 20,
) -> RenderResult:
    """Render PDF pages to PNGs for multimodal layout & figure readability review."""
    pdf = Path(pdf_path).resolve()
    if not pdf.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf}")
    if dpi < 72 or dpi > 400:
        raise ValueError(f"DPI must be between 72 and 400 (got {dpi}).")

    parsed_pages = parse_page_spec(pages) if isinstance(pages, str) else pages
    notes: list[str] = []
    if parsed_pages is not None and len(parsed_pages) > max_pages:
        notes.append(f"Capped requested pages to first {max_pages} pages (pass --max-pages to increase).")
        parsed_pages = parsed_pages[:max_pages]

    backend, target = detect_pdf_renderer()
    out = Path(out_dir).resolve()
    if backend is None or target is None:
        raise RuntimeError(
            "No PDF renderer found (`pdftoppm`, `mutool`, `pypdfium2`, or `fitz`). "
            + _install_hint()
        )

    out.mkdir(parents=True, exist_ok=True)
    if backend == "pdftoppm":
        rendered = _render_via_pdftoppm(target, pdf, out, parsed_pages, dpi)
    elif backend == "mutool":
        rendered = _render_via_mutool(target, pdf, out, parsed_pages, dpi)
    elif backend == "pypdfium2":
        rendered = _render_via_pypdfium2(pdf, out, parsed_pages, dpi)
    else:
        rendered = _render_via_fitz(pdf, out, parsed_pages, dpi)

    if len(rendered) > max_pages:
        notes.append(f"PDF has {len(rendered)} pages; returning first {max_pages} rendered paths.")
        rendered = rendered[:max_pages]

    return RenderResult(
        pdf_path=str(pdf),
        out_dir=str(out),
        backend=backend,
        dpi=dpi,
        pages_rendered=[pg for pg, _ in rendered],
        image_paths=[str(path) for _, path in rendered],
        notes=notes,
    )
