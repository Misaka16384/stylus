"""Pure-Python cross-platform model downloader for Stylus (`stylus download-models`).

Streams Comet-4.1-Prelude (PRL) and Comet-4.1-Fugue (PRB/PRX) LoRA GGUF adapters from
GitHub Releases `v5.5.0` plus the matching `google/gemma-4-12B` Base GGUF (never `-it`!)
from Hugging Face using `httpx.stream`, writing atomically to `<target>.part` and
computing SHA-256 on the fly.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from asr import __version__
from asr.colab import (
    DEFAULT_BASE_GGUF_REPO,
    DEFAULT_PRB_LORA_URL,
    DEFAULT_PRL_LORA_URL,
    QUANT_GGUF_FILES,
)
from asr.env import EnvReport, detect_environment

PRL_LORA_FILENAME = "comet-4.1-prelude-f16.gguf"
PRL_LORA_SHA256 = "3bc6727ba1c83d7b8b692484ec65a217d0bc8fefc2897fe78cc680aa964062d9"

PRB_LORA_FILENAME = "comet-4.1-fugue-f16.gguf"
PRB_LORA_SHA256 = "2091670f024f72249e70de2499cb8fcb51f793580b2736e16bd144f3cc912c07"

BASE_MODEL_FILENAME = "base.gguf"

VALID_QUANTS: tuple[str, ...] = ("auto", *QUANT_GGUF_FILES.keys())
_QUANT_CANONICAL_LOOKUP: dict[str, str] = {k.upper(): k for k in QUANT_GGUF_FILES}

LORA_ASSETS: tuple[dict[str, str], ...] = (
    {
        "asset": "prl",
        "filename": PRL_LORA_FILENAME,
        "url": DEFAULT_PRL_LORA_URL,
        "sha256": PRL_LORA_SHA256,
    },
    {
        "asset": "prb_prx",
        "filename": PRB_LORA_FILENAME,
        "url": DEFAULT_PRB_LORA_URL,
        "sha256": PRB_LORA_SHA256,
    },
)

ProgressCallback = Callable[[str, int, int | None], None]


@dataclass
class ModelDownloadItem:
    asset: str  # "prl" | "prb_prx" | "base"
    url: str
    target_path: str
    status: str  # "downloaded" | "already_verified" | "already_exists" | "dry_run"
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    bytes_downloaded: int = 0
    quant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelDownloadReport:
    models_dir: str
    resolved_quant: str
    base_repo: str
    include_loras: bool
    include_base: bool
    force: bool
    dry_run: bool
    items: list[ModelDownloadItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_dir": self.models_dir,
            "resolved_quant": self.resolved_quant,
            "base_repo": self.base_repo,
            "include_loras": self.include_loras,
            "include_base": self.include_base,
            "force": self.force,
            "dry_run": self.dry_run,
            "items": [item.to_dict() for item in self.items],
        }


def resolve_quant_choice(quant: str, *, env_report: EnvReport | None = None) -> str:
    """Resolve `quant` (`auto` | `Q4_K_M` | `IQ4_XS` | `Q3_K_M`) into a canonical GGUF quant key."""
    raw = quant.strip()
    if not raw:
        raise ValueError(f"Empty --quant value. Expected one of: {', '.join(VALID_QUANTS)}.")
    if raw.lower() == "auto":
        env = env_report if env_report is not None else detect_environment(check_server=False)
        rec = (env.recommended_quant or "Q4_K_M").strip().upper()
        return _QUANT_CANONICAL_LOOKUP.get(rec, "Q4_K_M")

    canonical = _QUANT_CANONICAL_LOOKUP.get(raw.upper())
    if canonical is None:
        raise ValueError(f"Invalid quant '{quant}'. Expected one of: {', '.join(VALID_QUANTS)}.")
    return canonical


def compute_file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute lowercase SHA-256 hex digest of an existing file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_headers_for_url(url: str) -> dict[str, str]:
    headers = {"User-Agent": f"stylus-asr/{__version__}"}
    if "huggingface.co/" in url:
        token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def _stream_download_atomic(
    client: httpx.Client,
    *,
    asset: str,
    url: str,
    target: Path,
    expected_sha256: str | None = None,
    progress_cb: ProgressCallback | None = None,
) -> tuple[str, int]:
    """Stream `url` to `<target>.part`, verify SHA-256 on the fly, and atomically replace `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.name}.part")
    hasher = hashlib.sha256()
    total_written = 0

    try:
        with client.stream("GET", url, headers=_download_headers_for_url(url)) as resp:
            resp.raise_for_status()
            raw_cl = resp.headers.get("Content-Length")
            total_bytes: int | None = None
            if raw_cl:
                try:
                    parsed_cl = int(raw_cl)
                    if parsed_cl > 0:
                        total_bytes = parsed_cl
                except ValueError:
                    total_bytes = None

            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    hasher.update(chunk)
                    total_written += len(chunk)
                    if progress_cb is not None:
                        progress_cb(asset, total_written, total_bytes)

        if total_written == 0:
            raise ValueError(f"Downloaded 0 bytes for '{asset}' from {url}.")

        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for '{asset}' ({target.name}): "
                f"expected {expected_sha256.lower()}, got {digest}."
            )

        os.replace(part_path, target)
        return digest, total_written
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


def download_models(
    models_dir: Path | str = Path("models"),
    *,
    include_loras: bool = True,
    include_base: bool = True,
    quant: str = "auto",
    base_repo: str = DEFAULT_BASE_GGUF_REPO,
    force: bool = False,
    dry_run: bool = False,
    env_report: EnvReport | None = None,
    progress_cb: ProgressCallback | None = None,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 600.0,
) -> ModelDownloadReport:
    """Download and verify Stylus v5.5.0 Comet 4.1 LoRAs and `google/gemma-4-12B` Base GGUF.

    - Saves LoRAs to `<models_dir>/loras/comet-4.1-prelude-f16.gguf` and
      `<models_dir>/loras/comet-4.1-fugue-f16.gguf` and verifies their SHA-256 digests.
    - Saves the selected Base GGUF quant directly to `<models_dir>/base.gguf` so
      `configs/styles.yaml` works identically across Windows, macOS, and Linux with
      zero symlinks and zero duplicate multi-GB copies.
    - In `dry_run=True`, touches zero files or directories and returns planned targets.
    """
    repo_clean = base_repo.strip().strip("/")
    if include_base and not repo_clean:
        raise ValueError("base_repo must be a non-empty Hugging Face repository id (e.g. Xylolabs/gemma-4-12B-GGUF).")

    resolved_quant = resolve_quant_choice(quant, env_report=env_report)
    models_path = Path(models_dir)
    loras_dir = models_path / "loras"

    planned: list[tuple[str, str, Path, str | None, str | None]] = []
    if include_loras:
        for spec in LORA_ASSETS:
            planned.append(
                (
                    spec["asset"],
                    spec["url"],
                    loras_dir / spec["filename"],
                    spec["sha256"],
                    None,
                )
            )
    if include_base:
        base_gguf_name = QUANT_GGUF_FILES[resolved_quant]
        base_url = f"https://huggingface.co/{repo_clean}/resolve/main/{base_gguf_name}"
        planned.append(
            (
                "base",
                base_url,
                models_path / BASE_MODEL_FILENAME,
                None,
                resolved_quant,
            )
        )

    items: list[ModelDownloadItem] = []
    if dry_run:
        for asset, url, target, expected_sha, item_quant in planned:
            items.append(
                ModelDownloadItem(
                    asset=asset,
                    url=url,
                    target_path=str(target),
                    status="dry_run",
                    expected_sha256=expected_sha,
                    actual_sha256=None,
                    bytes_downloaded=0,
                    quant=item_quant,
                )
            )
        return ModelDownloadReport(
            models_dir=str(models_path),
            resolved_quant=resolved_quant,
            base_repo=repo_clean,
            include_loras=include_loras,
            include_base=include_base,
            force=force,
            dry_run=True,
            items=items,
        )

    client_kwargs: dict[str, Any] = {
        "follow_redirects": True,
        "timeout": httpx.Timeout(timeout, connect=30.0),
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    with httpx.Client(**client_kwargs) as client:
        for asset, url, target, expected_sha, item_quant in planned:
            if not force and target.is_file():
                if expected_sha is not None:
                    existing_sha = compute_file_sha256(target)
                    if existing_sha == expected_sha.lower():
                        items.append(
                            ModelDownloadItem(
                                asset=asset,
                                url=url,
                                target_path=str(target),
                                status="already_verified",
                                expected_sha256=expected_sha,
                                actual_sha256=existing_sha,
                                bytes_downloaded=target.stat().st_size,
                                quant=item_quant,
                            )
                        )
                        continue
                elif target.stat().st_size > 0:
                    items.append(
                        ModelDownloadItem(
                            asset=asset,
                            url=url,
                            target_path=str(target),
                            status="already_exists",
                            expected_sha256=None,
                            actual_sha256=None,
                            bytes_downloaded=target.stat().st_size,
                            quant=item_quant,
                        )
                    )
                    continue

            digest, written = _stream_download_atomic(
                client,
                asset=asset,
                url=url,
                target=target,
                expected_sha256=expected_sha,
                progress_cb=progress_cb,
            )
            items.append(
                ModelDownloadItem(
                    asset=asset,
                    url=url,
                    target_path=str(target),
                    status="downloaded",
                    expected_sha256=expected_sha,
                    actual_sha256=digest,
                    bytes_downloaded=written,
                    quant=item_quant,
                )
            )

    return ModelDownloadReport(
        models_dir=str(models_path),
        resolved_quant=resolved_quant,
        base_repo=repo_clean,
        include_loras=include_loras,
        include_base=include_base,
        force=force,
        dry_run=False,
        items=items,
    )


def format_download_report_human(report: ModelDownloadReport) -> str:
    """Format `ModelDownloadReport` concisely for interactive CLI users (`--no-json`)."""
    lines: list[str] = []
    prefix = "DRY RUN — " if report.dry_run else ""
    lines.append(
        f"{prefix}Stylus v{__version__} model downloader "
        f"(models_dir={report.models_dir}, quant={report.resolved_quant})"
    )
    if not report.items:
        lines.append("  No assets selected (both --no-loras and --no-base were passed).")
        return "\n".join(lines)

    for item in report.items:
        quant_tag = f", {item.quant}" if item.quant else ""
        size_tag = f", {item.bytes_downloaded / (1024 * 1024):.1f} MiB" if item.bytes_downloaded > 0 else ""
        sha_tag = ""
        if item.expected_sha256:
            sha_tag = f", sha256={item.expected_sha256[:12]}..."
        lines.append(f"  [{item.asset}] {item.status}{quant_tag}{size_tag}{sha_tag}")
        lines.append(f"    target: {item.target_path}")
        lines.append(f"    url:    {item.url}")
    return "\n".join(lines)
