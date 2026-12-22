"""Stylus CLI (`stylus`, legacy alias `asr`) — deterministic LaTeX review, Style-First drafting, and audit layer."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import httpx
import typer
import yaml
from pydantic import ValidationError

from asr import __version__
from asr import colab as asr_colab
from asr.audit import audit_draft, check_skeleton_drift, inspect_text_locks
from asr.backend import (
    SERVE_PRESETS,
    SERVE_SHELLS,
    build_llama_server_command,
    format_llama_server_shell,
)
from asr.build_check import SUPPORTED_ENGINES, BuildCheckReport, check_latex_build
from asr.colab import (
    DEFAULT_BASE_GGUF_REPO,
    DEFAULT_COLAB_GPU,
    DEFAULT_COLAB_SESSION,
    DEFAULT_LOCAL_PORT,
    DEFAULT_REMOTE_PORT,
    build_colab_tunnel_command,
    detect_colab_cli,
    format_colab_tunnel_shell,
    start_colab_server,
    status_colab_server,
    stop_colab_server,
)
from asr.config import AppConfig, StyleProfile, load_config, resolve_default_config_path
from asr.corpus.aiize_io import export_aiize_pack, gate_aiized_jsonl
from asr.corpus.arxiv_harvester import harvest_corpus
from asr.env import detect_environment, format_environment_human
from asr.installer import (
    VALID_AGENTS,
    VALID_SCOPES,
    format_install_report_human,
    install_agent_integrations,
)
from asr.masker import mask_text, unmask_text
from asr.mentor_lint import VALID_LINT_PROFILES, lint_physics_prose
from asr.models_dl import (
    VALID_QUANTS,
    download_models,
    format_download_report_human,
)
from asr.pdf_render import render_pdf_pages
from asr.physanchor import RefutedNodeError, export_physanchor_skeleton, list_physanchor_nodes
from asr.pipeline import (
    BatchDraftItem,
    BatchDraftResponse,
    DraftResponse,
    draft_batch,
    draft_paragraph,
    redraft_paragraph,
)
from asr.postprocess import extract_skeleton_weights
from asr.rules import (
    PaperContext,
    ProjectRules,
    find_project_rules,
    load_paper_context,
    load_project_rules,
    merge_rules_and_context,
    save_paper_context,
)
from asr.scanner import scan_paper
from asr.setup_wizard import (
    VALID_SETUP_AGENTS,
    VALID_SETUP_BACKENDS,
    format_setup_report_human,
    run_setup_wizard,
)
from asr.updater import (
    VALID_UPGRADE_CHANNELS,
    format_upgrade_report_human,
    run_upgrade,
)
from asr.user_config import load_user_config
from asr.validator import validate_candidate

PANEL_REVIEW = "Manuscript Review (Phase 1)"
PANEL_DRAFT = "Style-First Drafting & Audit (Phase 2)"
PANEL_SERVING = "Model Serving & Styles"
PANEL_UTILS = "LaTeX & PhysAnchor Utilities"
PANEL_CORPUS = "Corpus & Training Tools"

app = typer.Typer(
    name="stylus",
    help=(
        "Stylus — Deterministic whole-manuscript LaTeX readability reviewer and Fidelity-Tiered "
        "Style-First drafting engine for theoretical physics, powered by Comet-4.1-Prelude (PRL) and "
        "Comet-4.1-Fugue (PRB/PRX). Run Phase 1 Main+Appendix+SM review (`scan-paper`, "
        "`render-pages`, `check-build`) and Phase 2 Best-of-N drafting, guided redraft, batch SM "
        "drafting, and cross-step drift audit (`check-skeleton`, `draft`, `redraft`, `draft-batch`, "
        "`audit`; legacy alias: `asr`)."
    ),
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"Stylus {__version__} (Comet-4.1-Prelude / Comet-4.1-Fugue)")
        raise typer.Exit(code=0)


@app.callback()
def _root_options(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show Stylus version and Comet model info, then exit.",
        ),
    ] = False,
) -> None:
    return


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text(input_path: Optional[Path]) -> str:
    if input_path is None or str(input_path) == "-":
        raw = sys.stdin.read()
        if raw.startswith("\ufeff"):
            raw = raw[1:]
        return _normalize_newlines(raw)
    if not input_path.exists():
        typer.echo(f"Error: file not found: {input_path}", err=True)
        raise typer.Exit(code=1)
    if input_path.is_dir():
        typer.echo(f"Error: expected a file but got a directory: {input_path}", err=True)
        raise typer.Exit(code=1)
    try:
        raw = input_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        typer.echo(f"Error: file is not valid UTF-8 ({input_path}): {exc}", err=True)
        raise typer.Exit(code=1)
    return _normalize_newlines(raw)


def _load_cfg(config_path: Optional[Path]) -> AppConfig:
    path = config_path or resolve_default_config_path()
    if not path.exists():
        typer.echo(f"Error: config file not found: {path}", err=True)
        raise typer.Exit(code=1)
    if path.is_dir():
        typer.echo(f"Error: expected a config file but got a directory: {path}", err=True)
        raise typer.Exit(code=1)
    try:
        return load_config(config_path)
    except (yaml.YAMLError, ValidationError, ValueError, OSError) as exc:
        typer.echo(f"Error: invalid config file ({path}): {exc}", err=True)
        raise typer.Exit(code=1)


def _resolve_style(cfg: AppConfig, style: str) -> StyleProfile:
    try:
        return cfg.get_style(style)
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        typer.echo(f"Error: {msg}", err=True)
        raise typer.Exit(code=1)


def _load_optional_rules_and_context(
    rules_path: Optional[Path],
    context_path: Optional[Path],
    *,
    auto_discover_from: Optional[Path] = None,
) -> tuple[Optional[ProjectRules], Optional[PaperContext]]:
    """Load explicit `--rules` / `--context`, or auto-discover `.asr-rules.yaml` upward."""
    loaded_rules: Optional[ProjectRules] = None
    loaded_ctx: Optional[PaperContext] = None

    if context_path is not None:
        if not context_path.exists():
            typer.echo(f"Error: paper context file not found: {context_path}", err=True)
            raise typer.Exit(code=1)
        if context_path.is_dir():
            typer.echo(f"Error: expected a context JSON file but got a directory: {context_path}", err=True)
            raise typer.Exit(code=1)
        try:
            loaded_ctx = load_paper_context(context_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            typer.echo(f"Error: invalid paper context file ({context_path}): {exc}", err=True)
            raise typer.Exit(code=1)

    if rules_path is not None:
        if not rules_path.exists():
            typer.echo(f"Error: project rules file not found: {rules_path}", err=True)
            raise typer.Exit(code=1)
        if rules_path.is_dir():
            typer.echo(f"Error: expected a rules YAML file but got a directory: {rules_path}", err=True)
            raise typer.Exit(code=1)
        try:
            loaded_rules = load_project_rules(rules_path)
        except (OSError, yaml.YAMLError, ValueError) as exc:
            typer.echo(f"Error: invalid project rules file ({rules_path}): {exc}", err=True)
            raise typer.Exit(code=1)
    elif loaded_ctx is None and auto_discover_from is not None and str(auto_discover_from) != "-":
        if auto_discover_from.exists():
            discovered = find_project_rules(auto_discover_from)
            if discovered is not None:
                try:
                    loaded_rules = load_project_rules(discovered)
                except (OSError, yaml.YAMLError, ValueError) as exc:
                    typer.echo(f"Error: invalid auto-discovered rules file ({discovered}): {exc}", err=True)
                    raise typer.Exit(code=1)

    return loaded_rules, loaded_ctx


def _split_lint_symbols(
    loaded_rules: Optional[ProjectRules],
    loaded_ctx: Optional[PaperContext],
) -> tuple[Optional[set[str]], Optional[set[str]]]:
    """Separate manuscript `defined_symbols` (`prior_symbols`) from static whitelist `known_symbols` (`exempt_symbols`)."""
    prior_syms = (
        {s.strip() for s in loaded_ctx.defined_symbols if s and s.strip()}
        if loaded_ctx is not None and loaded_ctx.defined_symbols
        else None
    )
    if loaded_rules is not None:
        exempt_syms: Optional[set[str]] = {
            s.strip() for s in loaded_rules.known_symbols if s and s.strip()
        }
    elif loaded_ctx is not None:
        exempt_syms = set()
    else:
        exempt_syms = None
    return prior_syms, exempt_syms


def _merge_forbidden_terms(
    explicit: Optional[list[str]],
    loaded_rules: Optional[ProjectRules],
    loaded_ctx: Optional[PaperContext],
) -> Optional[list[str]]:
    """Merge explicit `--forbidden-term` values with `banned_phrases` and deprecated/rephrase keys."""
    merged: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = term.strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)

    for item in explicit or ():
        if isinstance(item, str):
            _add(item)

    if loaded_rules is not None or loaded_ctx is not None:
        eff_rules, _, eff_approved = merge_rules_and_context(
            rules=loaded_rules,
            context=loaded_ctx,
        )
        if eff_rules is not None:
            for phrase in eff_rules.banned_phrases:
                _add(phrase)
        for deprecated_key in eff_approved.keys():
            _add(deprecated_key)

    return merged or None


def _parse_batch_items_file(input_path: Path, cfg: AppConfig) -> list[BatchDraftItem]:
    """Read a JSON array, `{\"items\": [...]}` object, or JSONL file into `BatchDraftItem` objects."""
    raw_text = _read_text(input_path).strip()
    if not raw_text:
        typer.echo(f"Error: batch input file is empty: {input_path}", err=True)
        raise typer.Exit(code=2)

    raw_items: list[object]
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            raw_items = parsed["items"]
        else:
            typer.echo(
                f"Error: batch input ({input_path}) must be a JSON array, "
                'an object with an "items" array, or JSONL.',
                err=True,
            )
            raise typer.Exit(code=2)
    except json.JSONDecodeError as exc:
        # Try JSONL (one JSON object per non-empty line)
        raw_items = []
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        for lineno, line in enumerate(lines, start=1):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                typer.echo(
                    f"Error: invalid JSON/JSONL in batch input ({input_path}, line {lineno}): {exc}",
                    err=True,
                )
                raise typer.Exit(code=1)
            raw_items.append(obj)

    if not raw_items:
        typer.echo(f"Error: batch input contains zero items: {input_path}", err=True)
        raise typer.Exit(code=2)

    items: list[BatchDraftItem] = []
    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            typer.echo(
                f"Error: batch item #{idx + 1} must be a JSON object with a 'skeleton' string.",
                err=True,
            )
            raise typer.Exit(code=2)
        raw_skel = raw.get("skeleton")
        if not isinstance(raw_skel, str) or not raw_skel.strip():
            typer.echo(
                f"Error: batch item #{idx + 1} is missing a non-empty 'skeleton' string.",
                err=True,
            )
            raise typer.Exit(code=2)
        item_id = str(raw.get("item_id") or f"item_{idx + 1}")
        item_style = raw.get("style")
        if item_style is not None:
            if not isinstance(item_style, str) or not item_style.strip():
                typer.echo(
                    f"Error: batch item '{item_id}' has invalid 'style' (expected non-empty string).",
                    err=True,
                )
                raise typer.Exit(code=2)
            _resolve_style(cfg, item_style)
        item_orig = raw.get("original")
        if item_orig is not None and not isinstance(item_orig, str):
            typer.echo(
                f"Error: batch item '{item_id}' field 'original' must be a string.",
                err=True,
            )
            raise typer.Exit(code=2)
        item_prev = raw.get("prev_paragraph")
        if item_prev is not None and not isinstance(item_prev, str):
            typer.echo(
                f"Error: batch item '{item_id}' field 'prev_paragraph' must be a string.",
                err=True,
            )
            raise typer.Exit(code=2)
        item_max_words = raw.get("max_words")
        if item_max_words is not None:
            if isinstance(item_max_words, bool) or not isinstance(item_max_words, int) or item_max_words < 1:
                typer.echo(
                    f"Error: batch item '{item_id}' field 'max_words' must be a positive integer.",
                    err=True,
                )
                raise typer.Exit(code=2)

        def _opt_str_list(field_name: str) -> Optional[list[str]]:
            val = raw.get(field_name)
            if val is None:
                return None
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                typer.echo(
                    f"Error: batch item '{item_id}' field '{field_name}' must be a list of strings.",
                    err=True,
                )
                raise typer.Exit(code=2)
            return [x for x in val if x.strip()] or None

        clean_batch_skel, _ = extract_skeleton_weights(
            _normalize_newlines(raw_skel),
            drop_cut_candidates=False,
        )
        items.append(
            BatchDraftItem(
                item_id=item_id,
                skeleton=clean_batch_skel,
                original=_normalize_newlines(item_orig) if item_orig is not None else None,
                style=item_style,
                locked_terms=_opt_str_list("locked_terms"),
                must_preserve=_opt_str_list("must_preserve"),
                forbidden_terms=_opt_str_list("forbidden_terms"),
                max_words=item_max_words,
                prev_paragraph=_normalize_newlines(item_prev) if item_prev else None,
            )
        )
    return items


def _format_draft_human(result: DraftResponse, context_lint: dict | None = None) -> str:
    """Format a `DraftResponse` for human inspection (`stylus draft --no-json`)."""
    lines: list[str] = []
    mix_str = (
        ", ".join(f"{sname}:{cnt}" for sname, cnt in result.mix_plan)
        if result.mix_plan
        else "single"
    )
    lines.append(
        f"style: {result.style} | selection_mode: {result.selection_mode} | mix: {mix_str}"
    )
    lines.append(
        f"candidates: {len(result.candidates)} returned "
        f"(passed={result.passed_count}, clean_count={result.clean_count}, "
        f"repairable_count={result.repairable_count}, rejected={result.rejected_count}, "
        f"requested_n={result.requested_n})"
    )
    lines.append(
        f"fidelity: tier0_count={result.tier0_count} | early_stopped={result.early_stopped} | "
        f"redraft_rounds_run={result.redraft_rounds_run}"
        + (f" ({result.redraft_reason})" if result.redraft_reason else "")
    )
    best_style_str = (
        str(result.best_style_index) if result.best_style_index is not None else "none"
    )
    best_clean_str = (
        str(result.best_clean_index) if result.best_clean_index is not None else "none"
    )
    lines.append(
        f"best_style_index: {best_style_str} | best_clean_index: {best_clean_str}"
    )
    locked_str = ", ".join(result.locked_terms) if result.locked_terms else "none"
    lines.append(f"locked_terms: {locked_str}")
    if result.auto_locked_premises:
        lines.append(f"auto_locked_premises: {', '.join(result.auto_locked_premises)}")
    if result.missing_premises_summary:
        lines.append(
            f"missing_premises_summary: {', '.join(result.missing_premises_summary)}"
        )

    if not result.candidates:
        lines.append("no passing candidates.")
    for rank_idx, cand in enumerate(result.candidates):
        status_tag = "CLEAN" if cand.is_clean else "NEEDS_REPAIR"
        adapter = cand.adapter_label or result.style
        round_suffix = f" | round={cand.round_index}" if cand.round_index > 1 else ""
        lines.append(
            f"\n[{rank_idx}] {status_tag} (is_clean={cand.is_clean}) | "
            f"fidelity_tier={cand.fidelity_tier} | high_drift_count={cand.high_drift_count} | "
            f"adapter_label={adapter} | seed={cand.seed} | "
            f"style_penalty={cand.style_penalty:.3f} | "
            f"adjacent_4gram_repeats={cand.adjacent_4gram_repeats} | "
            f"word_ratio={cand.word_ratio:.2f} | max_sw={cand.max_sentence_words}w{round_suffix}"
        )
        if cand.needs_redraft:
            lines.append("  needs_redraft: True (run `stylus redraft` instead of manual `(...)` patches)")
        if cand.auto_repairs_applied:
            lines.append(
                f"  auto_repairs_applied: {', '.join(cand.auto_repairs_applied)}"
            )
        if cand.canonical_restorations:
            lines.append(
                f"  canonical_restorations: {', '.join(cand.canonical_restorations)}"
            )
        if cand.drift_alerts:
            lines.append(f"  drift_alerts ({len(cand.drift_alerts)}):")
            for al in cand.drift_alerts:
                sev = str(al.get("severity", "")).upper()
                code = al.get("code", "")
                detail = al.get("detail", "")
                lines.append(f"    - [{sev}] {code}: {detail}")
        if cand.repair_needed:
            lines.append("  repair_needed:")
            for item in cand.repair_needed:
                lines.append(f"    - {item}")
        if cand.warnings:
            lines.append(f"  warnings: {', '.join(cand.warnings)}")
        lines.append(f"  text: {cand.unmasked_text}")

    if result.rejected:
        lines.append(f"\nrejected ({len(result.rejected)}):")
        for rej in result.rejected:
            adapter = rej.adapter_label or result.style
            errs = ", ".join(rej.hard_errors) if rej.hard_errors else "unknown"
            lines.append(
                f"  - idx={rej.candidate_index} adapter_label={adapter} seed={rej.seed}: {errs}"
            )

    if context_lint is not None:
        issues = context_lint.get("issues", []) if isinstance(context_lint, dict) else []
        lines.append(f"\ncontext_lint (advisory): {len(issues)} finding(s)")
    return "\n".join(lines)


def _format_batch_draft_human(
    result: BatchDraftResponse,
    *,
    out_path: Optional[Path] = None,
) -> str:
    """Format a `BatchDraftResponse` for human inspection (`stylus draft-batch --no-json`)."""
    lines: list[str] = []
    lines.append(
        f"batch style: {result.style} | concurrency={result.concurrency} | "
        f"elapsed={result.elapsed_seconds:.2f}s"
    )
    lines.append(
        f"items: {result.total_items} total | tier0_items={result.tier0_items} | "
        f"early_stopped_items={result.early_stopped_items} | "
        f"redrafted_items={result.redrafted_items} | failed_items={result.failed_items}"
    )
    for item in result.results:
        if item.error:
            lines.append(
                f"  - [{item.item_id}] ERROR ({item.style}, {item.elapsed_seconds:.2f}s): {item.error}"
            )
            continue
        resp = item.response
        if resp is None:
            lines.append(f"  - [{item.item_id}] EMPTY ({item.style})")
            continue
        top_tier = resp.candidates[0].fidelity_tier if resp.candidates else None
        top_drift = resp.candidates[0].high_drift_count if resp.candidates else None
        lines.append(
            f"  - [{item.item_id}] style={item.style} | passed={resp.passed_count} | "
            f"tier0_count={resp.tier0_count} | top_fidelity_tier={top_tier} | "
            f"high_drift_count={top_drift} | early_stopped={resp.early_stopped} | "
            f"redraft_rounds_run={resp.redraft_rounds_run} | elapsed={item.elapsed_seconds:.2f}s"
        )
    if out_path is not None:
        lines.append(f"saved batch JSON: {out_path}")
    return "\n".join(lines)


def _format_build_check_human(report: BuildCheckReport) -> str:
    """Format a `BuildCheckReport` for human inspection (`stylus check-build --no-json`)."""
    lines: list[str] = []
    lines.append(
        f"status: {report.status} | engine: {report.engine} | compiled_ok: {report.compiled_ok}"
    )
    lines.append(f"tex: {report.tex_path}")
    lines.append(f"log: {report.log_path or 'missing'}")

    if report.page_count is not None and report.page_limit is not None:
        limit_flag = " (EXCEEDED)" if report.page_limit_exceeded else " (within limit)"
        lines.append(f"pages: {report.page_count}/{report.page_limit}{limit_flag}")
    elif report.page_count is not None:
        lines.append(f"pages: {report.page_count}")
    elif report.page_limit is not None:
        lines.append(f"pages: unknown (limit={report.page_limit})")

    if report.errors:
        lines.append(f"errors ({len(report.errors)}):")
        for err in report.errors:
            lines.append(f"  - {err}")
    else:
        lines.append("errors: none")

    if report.undefined_refs:
        lines.append(
            f"undefined_refs ({len(report.undefined_refs)}): {', '.join(report.undefined_refs)}"
        )
    if report.undefined_citations:
        lines.append(
            f"undefined_citations ({len(report.undefined_citations)}): "
            f"{', '.join(report.undefined_citations)}"
        )
    if report.multiply_defined_labels:
        lines.append(
            f"multiply_defined_labels ({len(report.multiply_defined_labels)}): "
            f"{', '.join(report.multiply_defined_labels)}"
        )
    if report.overfull_hboxes:
        lines.append(
            f"overfull_hboxes (>= {report.overfull_threshold_pt:g}pt, "
            f"{len(report.overfull_hboxes)}):"
        )
        for box in report.overfull_hboxes:
            loc_parts: list[str] = []
            if box.page is not None:
                loc_parts.append(f"p.{box.page}")
            if box.line_start is not None:
                if box.line_end is not None and box.line_end != box.line_start:
                    loc_parts.append(f"L{box.line_start}-{box.line_end}")
                else:
                    loc_parts.append(f"L{box.line_start}")
            loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
            excerpt = f" | {box.excerpt}" if box.excerpt else ""
            lines.append(f"  - {box.pt:g}pt{loc}{excerpt}")
    if report.underfull_hbox_count or report.warning_count:
        lines.append(
            f"warnings: {report.warning_count} | underfull_hboxes: {report.underfull_hbox_count}"
        )
    if report.external_ref_issues:
        lines.append(f"external_ref_issues ({len(report.external_ref_issues)}):")
        for issue in report.external_ref_issues[:10]:
            kind = issue.get("kind", "issue")
            lbl = issue.get("label") or issue.get("partner_tex") or ""
            loc = f" ({issue['location']})" if issue.get("location") else ""
            lines.append(f"  - [{kind}] {lbl}{loc}")
    if report.stale_submission_bundles:
        lines.append(f"stale_submission_bundles ({len(report.stale_submission_bundles)}):")
        for item in report.stale_submission_bundles[:10]:
            lines.append(
                f"  - {item.get('bundle_file')} older than {item.get('newer_source')} "
                f"(lag={item.get('lag_seconds')}s)"
            )
    hyg = report.hygiene_observations
    if isinstance(hyg, dict) and (
        hyg.get("total_draft_placeholders", 0) or hyg.get("total_cross_doc_prose_refs", 0)
    ):
        lines.append(
            f"hygiene_observations (visibility lens): "
            f"draft_placeholders={hyg.get('total_draft_placeholders', 0)} | "
            f"cross_doc_prose_refs={hyg.get('total_cross_doc_prose_refs', 0)} "
            f"(dangling={hyg.get('dangling_cross_doc_refs', 0)})"
        )
        for ph in (hyg.get("draft_placeholders") or ())[:5]:
            lines.append(
                f"  - [placeholder] {ph.get('pattern', '?')} ({ph.get('location', '?')})"
            )
        for cr in (hyg.get("cross_doc_prose_refs") or ())[:5]:
            state = "found" if cr.get("target_heading_found") else "dangling"
            lines.append(
                f"  - [cross_doc_ref:{state}] {cr.get('target_section', '?')} ({cr.get('location', '?')})"
            )
    nav = report.combined_pdf_navigation
    if isinstance(nav, dict):
        oor = nav.get("out_of_range_links") or {}
        oor_count = int(oor.get("count", 0)) if isinstance(oor, dict) else 0
        lines.append(
            f"combined_pdf_navigation (visibility lens): path={nav.get('path')} | "
            f"exists={nav.get('exists')} | pages={nav.get('page_count', 0)} | "
            f"bookmarks={nav.get('bookmark_count', 0)} "
            f"(max_depth={nav.get('toc_max_depth', 0)}, invalid_toc={nav.get('invalid_toc_entries', 0)}) | "
            f"goto={nav.get('valid_goto_links', 0)} | named={nav.get('named_links', 0)} | "
            f"uri={nav.get('uri_links', 0)} | out_of_range={oor_count}"
        )
        for obs in nav.get("observations") or ():
            lines.append(f"  - {obs}")
        if isinstance(oor, dict):
            for samp in (oor.get("samples") or ())[:5]:
                lines.append(
                    f"  - [out_of_range p.{samp.get('source_page', '?')}] {samp.get('detail', '')}"
                )
    if report.suggested_render_pages:
        pages_str = ",".join(str(p) for p in report.suggested_render_pages)
        lines.append(f"suggested_render_pages: {pages_str}")
    return "\n".join(lines)


def _run_draft(
    style: str,
    input_file: Optional[Path],
    n: Optional[int],
    seed: int,
    base_url: Optional[str],
    backend_type: Optional[str],
    mask_numbers: bool,
    config_path: Optional[Path],
    context_path: Optional[Path] = None,
    rules_path: Optional[Path] = None,
    selection_mode: str = "style_first",
    mix: Optional[str] = None,
    locked_terms: Optional[list[str]] = None,
    top_k: Optional[int] = None,
    original_file: Optional[Path] = None,
    must_preserve: Optional[list[str]] = None,
    forbidden_terms: Optional[list[str]] = None,
    max_words: Optional[int] = None,
    adaptive_waves: bool = False,
    auto_redraft: bool = True,
    auto_lock_premises: bool = True,
    prev_paragraph: Optional[str] = None,
    prev_file: Optional[Path] = None,
    as_json: bool = True,
) -> None:
    if selection_mode not in {"style_first", "clean_first"}:
        typer.echo(
            f"Error: invalid --selection-mode '{selection_mode}'. "
            "Expected one of: style_first, clean_first.",
            err=True,
        )
        raise typer.Exit(code=2)
    if top_k is not None and top_k < 1:
        typer.echo(f"Error: --top-k must be >= 1, got {top_k}.", err=True)
        raise typer.Exit(code=2)
    if max_words is not None and max_words < 1:
        typer.echo(f"Error: --max-words must be >= 1, got {max_words}.", err=True)
        raise typer.Exit(code=2)
    if prev_paragraph is not None and prev_file is not None:
        typer.echo("Error: specify at most one of --prev-paragraph or --prev-file.", err=True)
        raise typer.Exit(code=2)
    resolved_prev: Optional[str] = prev_paragraph
    if prev_file is not None:
        resolved_prev = _read_text(prev_file)
    cfg = _load_cfg(config_path)
    _resolve_style(cfg, style)
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=input_file or original_file,
    )
    if base_url:
        cfg.serving.base_url = base_url
    if backend_type:
        if backend_type not in {"llama_server", "openai_compat", "hf_space"}:
            typer.echo(
                f"Error: invalid --backend '{backend_type}'. "
                "Expected 'llama_server', 'openai_compat', or 'hf_space'.",
                err=True,
            )
            raise typer.Exit(code=2)
        cfg.serving.backend = backend_type  # type: ignore[assignment]
    skeleton_raw = _read_text(input_file)
    skeleton, _ = extract_skeleton_weights(skeleton_raw, drop_cut_candidates=False)
    original_text = _read_text(original_file) if original_file is not None else None
    eff_forbidden = _merge_forbidden_terms(forbidden_terms, loaded_rules, loaded_ctx)
    eff_rules_for_draft: Optional[ProjectRules] = None
    if loaded_rules is not None or loaded_ctx is not None:
        eff_rules_for_draft, _, _ = merge_rules_and_context(
            rules=loaded_rules,
            context=loaded_ctx,
        )
    try:
        result = asyncio.run(
            draft_paragraph(
                skeleton,
                style,
                cfg,
                n=n,
                base_seed=seed,
                mask_numbers=mask_numbers,
                locked_terms=locked_terms,
                selection_mode=selection_mode,
                mix=mix,
                top_k=top_k,
                original=original_text,
                must_preserve=must_preserve,
                auto_lock_premises=auto_lock_premises,
                forbidden_terms=eff_forbidden,
                max_words=max_words,
                adaptive_waves=adaptive_waves,
                auto_redraft=auto_redraft,
                prev_paragraph=resolved_prev,
                rules=eff_rules_for_draft,
            )
        )
    except httpx.ConnectError:
        typer.echo(
            f"Error: could not connect to inference server at {cfg.serving.base_url}.\n"
            "Start llama-server first (run `stylus serve-cmd` or legacy `asr serve-cmd` to print the launch command) "
            "or pass `--base-url http://<host>:<port>`.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.TimeoutException:
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} timed out after "
            f"{cfg.serving.timeout_seconds:g}s.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()[:240]
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} returned HTTP "
            f"{exc.response.status_code}" + (f": {detail}" if detail else "."),
            err=True,
        )
        raise typer.Exit(code=1)
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        typer.echo(f"Error: {msg}", err=True)
        raise typer.Exit(code=1)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    context_lint: dict | None = None
    if (loaded_rules is not None or loaded_ctx is not None) and result.best_text:
        eff_rules, eff_acronyms, _ = merge_rules_and_context(rules=loaded_rules, context=loaded_ctx)
        prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
        context_lint = lint_physics_prose(
            result.best_text,
            is_raw_latex=True,
            known_acronyms=eff_acronyms or None,
            rules=eff_rules,
            prior_symbols=prior_syms,
            exempt_symbols=exempt_syms,
        ).to_dict()

    if as_json:
        payload = result.to_dict()
        if context_lint is not None:
            payload["context_lint"] = context_lint
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        typer.echo(_format_draft_human(result, context_lint=context_lint))

    if result.passed_count == 0:
        raise typer.Exit(code=3)


# ---------------------------------------------------------------------------
# Panel 1: Manuscript Review (Phase 1)
# ---------------------------------------------------------------------------


@app.command("detect-env", rich_help_panel=PANEL_REVIEW)
def detect_env_cmd(
    workspace: Annotated[
        Path,
        typer.Argument(
            help="Workspace directory to inspect for optional physanchor.toml and .asr-rules.yaml (default: '.')."
        ),
    ] = Path("."),
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    check_server: Annotated[
        bool,
        typer.Option(
            "--check-server/--no-check-server",
            help="Probe configured inference server health and loaded Comet LoRA adapters.",
        ),
    ] = True,
    check_updates: Annotated[
        Optional[bool],
        typer.Option(
            "--check-updates/--no-check-updates",
            help="Check GitHub Releases for newer Stylus versions (24h cached; set STYLUS_NO_UPDATE_CHECK=1 to disable).",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Detect workspace mode (`draft_only` | `physanchor_static` | `physanchor_full`), `.asr-rules.yaml`, PDF renderer, and Comet server status."""
    if not workspace.exists():
        typer.echo(f"Error: workspace path not found: {workspace}", err=True)
        raise typer.Exit(code=1)
    if config_path is not None:
        _load_cfg(config_path)
    report = detect_environment(
        workspace,
        config_path=config_path,
        check_server=check_server,
        check_updates=check_updates,
    )
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return

    typer.echo(format_environment_human(report, check_server=check_server))


@app.command("scan-paper", rich_help_panel=PANEL_REVIEW)
def scan_paper_cmd(
    main_tex: Annotated[Path, typer.Argument(help="Path to main LaTeX manuscript (e.g. main.tex).")],
    sm_tex: Annotated[
        Optional[Path],
        typer.Option("--sm", help="Optional path to Supplemental Material LaTeX file."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook (auto-discovered upward if omitted)."),
    ] = None,
    export_context: Annotated[
        Optional[Path],
        typer.Option("--export-context", help="Export cross-paragraph paper_context.json for `stylus audit`/`draft`/`lint`."),
    ] = None,
    profile: Annotated[
        str,
        typer.Option("--profile", help="Scan profile: auto | prl_main | sm_appendix (default: auto)."),
    ] = "auto",
    main_decay_words: Annotated[
        Optional[int],
        typer.Option(
            "--main-decay-words",
            help="Main-text symbol decay word gap threshold (>= 1; overrides rules).",
        ),
    ] = None,
    main_decay_sections: Annotated[
        Optional[int],
        typer.Option(
            "--main-decay-sections",
            help="Main-text symbol decay top-level section gap threshold (>= 1; overrides rules).",
        ),
    ] = None,
    sm_decay_words: Annotated[
        Optional[int],
        typer.Option(
            "--sm-decay-words",
            help="SM/Appendix symbol decay word gap threshold (>= 1; overrides rules).",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise executive summary."),
    ] = True,
) -> None:
    """Run a deterministic whole-manuscript X-ray across Layers A (symbols/acronyms/jargon), B (structure/SM), and C (figures/captions/visual readiness)."""
    if profile.strip().lower() not in VALID_LINT_PROFILES:
        typer.echo(
            f"Error: invalid --profile '{profile}'. Expected one of: auto, prl_main, sm_appendix.",
            err=True,
        )
        raise typer.Exit(code=2)
    for opt_name, opt_val in (
        ("--main-decay-words", main_decay_words),
        ("--main-decay-sections", main_decay_sections),
        ("--sm-decay-words", sm_decay_words),
    ):
        if opt_val is not None and opt_val < 1:
            typer.echo(f"Error: {opt_name} must be >= 1, got {opt_val}.", err=True)
            raise typer.Exit(code=2)
    if not main_tex.exists() or main_tex.is_dir():
        typer.echo(f"Error: main LaTeX file not found: {main_tex}", err=True)
        raise typer.Exit(code=1)
    if sm_tex is not None and (not sm_tex.exists() or sm_tex.is_dir()):
        typer.echo(f"Error: Supplemental Material file not found: {sm_tex}", err=True)
        raise typer.Exit(code=1)
    if rules_path is not None and (not rules_path.exists() or rules_path.is_dir()):
        typer.echo(f"Error: project rules file not found: {rules_path}", err=True)
        raise typer.Exit(code=1)

    try:
        report, effective_rules = scan_paper(
            main_tex,
            sm_tex=sm_tex,
            rules_path=rules_path,
            profile=profile,
            main_symbol_decay_words=main_decay_words,
            main_symbol_decay_sections=main_decay_sections,
            sm_symbol_decay_words=sm_decay_words,
        )
    except (FileNotFoundError, OSError, yaml.YAMLError, ValueError) as exc:
        typer.echo(f"Error: scan-paper failed: {exc}", err=True)
        raise typer.Exit(code=1)

    exported_path: str | None = None
    if export_context is not None:
        try:
            ctx = report.build_paper_context(effective_rules)
            saved = save_paper_context(ctx, export_context)
            exported_path = str(saved.resolve())
        except OSError as exc:
            typer.echo(f"Error: failed to export paper context ({export_context}): {exc}", err=True)
            raise typer.Exit(code=1)

    if as_json:
        payload = report.to_dict()
        if exported_path is not None:
            payload["exported_context_path"] = exported_path
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    typer.echo(f"paper: {report.main_tex} (profile={report.profile})")
    if report.sm_tex:
        typer.echo(f"supplement: {report.sm_tex}")
    typer.echo(f"rules: {report.rules_path or 'universal defaults only'}")
    typer.echo(f"files scanned: {len(report.files_scanned)} (missing includes: {len(report.missing_includes)})")
    if report.total_word_counts:
        wc_str = ", ".join(f"{k}={v}" for k, v in sorted(report.total_word_counts.items()))
        typer.echo(f"word counts: {wc_str}")

    non_acad = [jf for jf in report.jargon_findings if jf.category == "non_academic_jargon"]
    shorthands = [jf for jf in report.jargon_findings if jf.category == "internal_shorthand"]
    coined_terms = [jf for jf in report.jargon_findings if jf.category == "coined_physics_term"]
    other_jargon = [
        jf
        for jf in report.jargon_findings
        if jf.category not in {"non_academic_jargon", "internal_shorthand", "coined_physics_term"}
    ]
    total_jargon = int(
        report.structure_summary.get("total_jargon_findings", len(report.jargon_findings))
    )
    jargon_cnt_str = (
        f"{len(report.jargon_findings)}/{total_jargon}"
        if total_jargon > len(report.jargon_findings)
        else f"{total_jargon}"
    )
    typer.echo(
        f"Layer A — symbols: {len(report.suspect_undefined_symbols)} suspect / {len(report.defined_symbols)} defined | "
        f"acronyms: {len(report.acronym_issues)} issue(s) | jargon/rules: {jargon_cnt_str} finding(s) "
        f"(non_academic_jargon={len(non_acad)}, internal_shorthand={len(shorthands)}, coined_physics_term={len(coined_terms)}) | "
        f"once_used={len(report.once_used_symbols_or_terms)} | sm_notation_divergences: {len(report.sm_notation_divergences)}"
    )
    if report.abstract_symbol_budget.get("checked"):
        ab = report.abstract_symbol_budget
        typer.echo(
            f"  abstract_symbol_budget: passed={ab.get('passed')} "
            f"(disallowed={ab.get('count', 0)})"
        )
    for sym in report.suspect_undefined_symbols[:8]:
        typer.echo(
            f"  [SYM] {sym.symbol} ({sym.suspect_reason}) "
            f"first={sym.first_main or sym.first_abstract} count={sym.occurrences_main}"
        )
    for ou in report.once_used_symbols_or_terms[:8]:
        typer.echo(f"  [ONCE:{ou.kind}] {ou.term} ({ou.location})")
    for acr in report.acronym_issues[:8]:
        first_loc = acr.first_main or getattr(acr, "first_sm", None)
        typer.echo(
            f"  [ACR] {acr.acronym} ({acr.issue}) first={first_loc} abs_exp={acr.expanded_in_abstract}"
        )
    for jf in other_jargon[:10]:
        locs = ", ".join(jf.locations[:3])
        typer.echo(f"  [JARGON:{jf.category}] '{jf.term}' x{jf.count} ({locs})")
    if coined_terms:
        typer.echo(f"  coined_physics_term ({len(coined_terms)}):")
        for jf in coined_terms[:8]:
            locs = ", ".join(jf.locations[:3])
            typer.echo(f"    [JARGON:coined_physics_term] '{jf.term}' x{jf.count} ({locs})")
    if non_acad:
        typer.echo(f"  non_academic_jargon ({len(non_acad)}):")
        for jf in non_acad[:10]:
            locs = ", ".join(jf.locations[:3])
            typer.echo(f"    [JARGON:non_academic_jargon] '{jf.term}' x{jf.count} ({locs})")
    if shorthands:
        typer.echo(f"  internal_shorthand ({len(shorthands)}):")
        for jf in shorthands[:10]:
            locs = ", ".join(jf.locations[:3])
            typer.echo(f"    [JARGON:internal_shorthand] '{jf.term}' x{jf.count} ({locs})")
    if report.sm_notation_divergences:
        typer.echo(f"  sm_notation_divergences ({len(report.sm_notation_divergences)}):")
        for div in report.sm_notation_divergences[:10]:
            locs = ", ".join(div.locations[:3])
            typer.echo(
                f"    [SM_NOTATION] {div.term} sm=x{div.count_sm} main={div.count_main} "
                f"defined_in_sm={div.defined_in_sm} ({locs})"
            )

    ss = report.structure_summary
    total_para_alerts = int(ss.get("total_paragraph_load_alerts", len(report.paragraph_load_alerts)))
    total_sent_alerts = int(ss.get("total_sentence_load_alerts", len(report.sentence_load_alerts)))
    total_sm_alerts = int(ss.get("total_sm_readability_alerts", len(report.sm_readability_alerts)))
    typer.echo(
        f"Layer B — main sections: {ss.get('main_section_count', 0)}, "
        f"SM/appendix headings: {ss.get('sm_and_appendix_heading_count', 0)} (depth {ss.get('sm_max_nesting_depth', 0)}), "
        f"words before 1st theorem: {ss.get('words_before_first_theorem')} | "
        f"concept_density_alerts={total_para_alerts} | "
        f"sentence_load_alerts={total_sent_alerts} | "
        f"cohesion_alerts={len(report.cohesion_alerts)} | sm_alerts={total_sm_alerts}"
    )
    for item in report.core_symbol_audit:
        tag = "BURIED" if item.buried else (item.anchor_type or "unanchored")
        typer.echo(
            f"  [CORE_SYM] {item.symbol} x{item.occurrences_main} ({item.first_main}, {item.paragraph_word_count}w) -> {tag}"
        )
    for al in report.structure_alerts:
        typer.echo(f"  [STRUCT] {al}")
    if report.paragraph_load_alerts:
        shown_p = report.paragraph_load_alerts[:5]
        cap_lbl = f"{len(shown_p)}/{total_para_alerts} shown" if total_para_alerts > len(shown_p) else f"{total_para_alerts}"
        typer.echo(f"  paragraph_load_alerts ({cap_lbl}):")
        for pa in shown_p:
            reasons = ",".join(pa.get("trigger_reasons") or ())
            reason_part = f", {reasons}" if reasons else ""
            rem = pa.get("remediation") if isinstance(pa.get("remediation"), dict) else None
            rem_parts: list[str] = []
            if rem:
                cl = rem.get("culprit_load") or {}
                rem_parts.append(f"culprit=S{rem.get('culprit_sentence_index', 0)}({cl.get('words', 0)}w)")
                sk = rem.get("suggested_split_after_sentence")
                if sk is not None:
                    rem_parts.append(f"split=after_S{sk}({rem.get('split_confidence', '')})")
                else:
                    rem_parts.append("split=none")
                acts = rem.get("recommended_actions") or []
                if acts:
                    rem_parts.append(f"actions={','.join(str(a) for a in acts[:3])}")
            rem_suffix = f" | {' | '.join(rem_parts)}" if rem_parts else ""
            typer.echo(
                f"    [DENSITY] {pa.get('location', '?')} "
                f"({pa.get('word_count', 0)}w, load={pa.get('concept_load', 0)} "
                f"[{pa.get('concept_density_per_100w', 0)}/100w]{reason_part}){rem_suffix}"
            )
    if report.sentence_load_alerts:
        shown_s = report.sentence_load_alerts[:5]
        cap_lbl = f"{len(shown_s)}/{total_sent_alerts} shown" if total_sent_alerts > len(shown_s) else f"{total_sent_alerts}"
        typer.echo(f"  sentence_load_alerts ({cap_lbl}):")
        for sa in shown_s:
            culp_part = (
                f", culprit=S{sa['culprit_sentence_index']}"
                if "culprit_sentence_index" in sa
                else ""
            )
            typer.echo(
                f"    [SENT_LOAD] {sa.get('location', '?')} "
                f"({sa.get('rule_id', 'SENTENCE_LOAD')}: max={sa.get('max_sentence_words', 0)}w, "
                f"parens={sa.get('prose_paren_count', 0)} [max {sa.get('max_sentence_parens', 0)}/sent]{culp_part})"
            )
    if report.cohesion_alerts:
        shown_c = report.cohesion_alerts[:5]
        cap_lbl = f"{len(shown_c)}/{len(report.cohesion_alerts)} shown" if len(report.cohesion_alerts) > len(shown_c) else f"{len(report.cohesion_alerts)}"
        typer.echo(f"  cohesion_alerts ({cap_lbl}):")
        for ca in shown_c:
            typer.echo(f"    [COHESION] {ca.kind}: {ca.target} ({ca.location})")
    if report.sm_readability_alerts:
        shown_sm = report.sm_readability_alerts[:5]
        cap_lbl = f"{len(shown_sm)}/{total_sm_alerts} shown" if total_sm_alerts > len(shown_sm) else f"{total_sm_alerts}"
        typer.echo(f"  sm_readability_alerts ({cap_lbl}):")
        for sma in shown_sm:
            kind = sma.get("kind", "SM_ALERT")
            loc = sma.get("location", "?")
            if kind == "SM_PARAGRAPH_WALL":
                info = f"{sma.get('word_count', 0)}w"
            elif kind == "SM_SYMBOL_REANCHOR_REMINDER":
                info = f"{sma.get('symbol', '?')}, gap={sma.get('gap_words', 0)}w"
            else:
                info = str(sma.get("title") or sma.get("label") or sma.get("section") or "")
            typer.echo(f"    [SM_READ] {kind} at {loc}" + (f" ({info})" if info else ""))

    vr = report.visual_review_readiness
    typer.echo(
        f"Layer C — figures: {len(report.figures)}, compiled PDFs: {len(vr.get('compiled_pdfs', []))}, "
        f"pdf renderer: {vr.get('pdf_renderer_backend') or 'none'}, "
        f"pdf_sync_issues: {vr.get('pdf_sync_issue_count', 0)}"
    )
    for fig in report.figures[:8]:
        if fig.caption_issues:
            typer.echo(f"  [FIG {fig.label or fig.line_no}] {'; '.join(fig.caption_issues)}")
        if fig.pdf_sync_issues:
            typer.echo(f"  [FIG_SYNC {fig.label or fig.line_no}] {'; '.join(fig.pdf_sync_issues[:3])}")
    if report.figure_forward_spoilers:
        total_ffs = int(ss.get("total_figure_forward_spoilers", len(report.figure_forward_spoilers)))
        typer.echo(f"  [VIS:FIGURE_FORWARD_SPOILERS] {total_ffs} clue(s):")
        for sp in report.figure_forward_spoilers[:5]:
            typer.echo(
                f"    - {sp.get('figure_label', '?')} ({sp.get('kind', '?')}): "
                f"{sp.get('item', '?')} (fig_ref={sp.get('fig_ref_sec', '?')}, def={sp.get('sym_def_sec', '?')})"
            )
    pd_clues = report.progressive_disclosure_clues
    if isinstance(pd_clues, dict) and pd_clues:
        total_mach = int(
            pd_clues.get(
                "total_abstract_machinery_sentences",
                len(pd_clues.get("abstract_machinery_sentences") or ()),
            )
        )
        ov = pd_clues.get("term_overlap") or {}
        if total_mach or any(ov.get(k, 0) for k in ("abstract_intro_overlap_count", "intro_method_overlap_count", "abstract_method_overlap_count")):
            typer.echo(
                f"  [VIS:PROGRESSIVE_DISCLOSURE] abstract_machinery={total_mach}, "
                f"overlap(abs∩intro={ov.get('abstract_intro_overlap_count', 0)}, "
                f"intro∩method={ov.get('intro_method_overlap_count', 0)}, "
                f"abs∩method={ov.get('abstract_method_overlap_count', 0)})"
            )
            for hit in (pd_clues.get("abstract_machinery_sentences") or ())[:3]:
                cues = ", ".join(hit.get("cues") or ())
                typer.echo(f"    - {hit.get('location', '?')} [{cues}]: {hit.get('excerpt', '')}")
    if report.notation_ergonomics_clues:
        total_ne = int(ss.get("total_notation_ergonomics_clues", len(report.notation_ergonomics_clues)))
        counts_ne = ss.get("notation_ergonomics_counts") or {}
        counts_str = ", ".join(f"{k}={v}" for k, v in sorted(counts_ne.items()) if v)
        typer.echo(
            f"  [VIS:NOTATION_ERGONOMICS] {total_ne} clue(s)"
            + (f" ({counts_str})" if counts_str else "")
        )
        for clue in report.notation_ergonomics_clues[:5]:
            typer.echo(
                f"    - {clue.get('kind', '?')} at {clue.get('location', '?')}: {clue.get('snippet', '')}"
            )
    cs_inv = report.crossref_style_inventory
    if isinstance(cs_inv, dict) and cs_inv:
        fs = cs_inv.get("figure_style") or {}
        es = cs_inv.get("eqref_style") or {}
        si = fs.get("sentence_initial") or {}
        ms = fs.get("mid_sentence") or {}
        eq_counts = es.get("counts") or {}
        if any(si.values()) or any(ms.values()) or any(eq_counts.values()):
            typer.echo(
                f"  [VIS:CROSSREF_STYLE] Fig(init: Figure={si.get('Figure', 0)}/Fig.={si.get('Fig.', 0)}, "
                f"mid: Figure={ms.get('Figure', 0)}/Fig.={ms.get('Fig.', 0)}, "
                f"minority={fs.get('total_minority_locations', 0)}) | "
                f"eqref(dominant={es.get('dominant_variant') or 'none'}, "
                f"minority={es.get('total_minority_locations', 0)})"
            )
    smc = report.sm_structure_clues
    if isinstance(smc, dict) and smc.get("checked"):
        typer.echo(
            f"  [VIS:SM_STRUCTURE] subsubsections={smc.get('subsubsection_count', 0)}, "
            f"micro_sections(<150w)={smc.get('total_micro_sections', 0)}, "
            f"comparison_tables={smc.get('total_comparison_tables', 0)}"
        )
    hyg = report.hygiene_observations
    if isinstance(hyg, dict) and (
        hyg.get("total_draft_placeholders", 0) or hyg.get("total_cross_doc_prose_refs", 0)
    ):
        typer.echo(
            f"  [VIS:HYGIENE] draft_placeholders={hyg.get('total_draft_placeholders', 0)}, "
            f"cross_doc_prose_refs={hyg.get('total_cross_doc_prose_refs', 0)} "
            f"(dangling={hyg.get('dangling_cross_doc_refs', 0)})"
        )
        for ph in (hyg.get("draft_placeholders") or ())[:3]:
            typer.echo(f"    - placeholder {ph.get('pattern', '?')} at {ph.get('location', '?')}")
        for cr in (hyg.get("cross_doc_prose_refs") or ())[:3]:
            st = "found" if cr.get("target_heading_found") else "dangling"
            typer.echo(f"    - prose_ref '{cr.get('target_section', '?')}' ({st}) at {cr.get('location', '?')}")
    if (
        "total_terminology_inventory" in ss
        or report.terminology_inventory
        or report.non_physics_domain_clues
        or report.unexplained_specialist_terms
    ):
        total_inv = int(ss.get("total_terminology_inventory", len(report.terminology_inventory)))
        total_srv = int(ss.get("total_symbol_role_variants", len(report.symbol_role_variants)))
        total_dups = int(ss.get("total_terminology_duplicate_clues", len(report.terminology_duplicate_clues)))
        total_ns = int(ss.get("total_non_standard_glossary", len(report.non_standard_glossary)))
        total_dom = int(ss.get("total_non_physics_domain_clues", len(report.non_physics_domain_clues)))
        total_spec = int(ss.get("total_unexplained_specialist_terms", len(report.unexplained_specialist_terms)))
        dom_counts = ss.get("non_physics_domain_counts") or {}
        typer.echo(
            f"  [VIS:GLOSSARY] inventory={total_inv}, symbol_role_variants={total_srv}, "
            f"duplicates={total_dups}, non_standard={total_ns}, "
            f"domain_clues={total_dom} (cs_import={dom_counts.get('cs_engineering_import', 0)}, "
            f"cs_adjacent={dom_counts.get('context_sensitive_cs_adjacent', 0)}), "
            f"unexplained_specialist={total_spec}"
        )
        for sv_item in report.symbol_role_variants[:3]:
            terms_str = ", ".join(str(v.get("term", "?")) for v in (sv_item.get("variants") or ())[:3])
            typer.echo(
                f"    - symbol_role {sv_item.get('symbol', '?')} ({sv_item.get('clue_kind', '?')}): {terms_str}"
            )
        for dc in report.non_physics_domain_clues[:3]:
            typer.echo(
                f"    - domain [{dc.get('tier', '?')}] '{dc.get('term', '?')}' "
                f"(stem={dc.get('matched_stem', '?')}) at {dc.get('first_location', '?')}"
            )
        for sp in report.unexplained_specialist_terms[:3]:
            typer.echo(
                f"    - specialist [{sp.get('domain', '?')}] '{sp.get('term', '?')}' "
                f"at {sp.get('first_location', '?')} ({sp.get('region', '?')})"
            )
    rp = report.reader_path_clues
    sv_data = report.skim_view
    if isinstance(rp, dict) and rp:
        rp_counts = rp.get("counts") or ss.get("reader_path_counts") or {}
        dcfg = rp.get("decay_config") or {}
        mta = rp.get("main_theorem_arrival") or {}
        skim_total = int(
            sv_data.get("total_entries", ss.get("total_skim_view_entries", 0))
            if isinstance(sv_data, dict)
            else ss.get("total_skim_view_entries", 0)
        )
        thm_str = (
            f"{mta.get('location')} (~p.{mta.get('estimated_page')})"
            if mta.get("location")
            else "none"
        )
        typer.echo(
            f"  [VIS:READER_PATH] skim_entries={skim_total}, "
            f"decay(main={dcfg.get('main_decay_words', 250)}w/{dcfg.get('main_decay_sections', 2)}sec, "
            f"sm={dcfg.get('sm_decay_words', 500)}w), "
            f"main_decay={rp_counts.get('main_symbol_decay_clues', 0)}, "
            f"heavy_stretches={rp_counts.get('symbol_heavy_stretches', 0)}, "
            f"questions={rp_counts.get('tone_and_question_clues', 0)}, "
            f"narrative={rp_counts.get('narrative_and_lexical_clues', 0)}, "
            f"subscripts={rp_counts.get('subscript_proliferation_clues', 0)}, "
            f"first_theorem={thm_str}"
        )
    if exported_path:
        typer.echo(f"exported context: {exported_path}")


@app.command("render-pages", rich_help_panel=PANEL_REVIEW)
def render_pages_cmd(
    pdf_path: Annotated[Path, typer.Argument(help="Path to compiled manuscript PDF.")],
    out_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory for rendered PNG pages.")],
    pages: Annotated[
        Optional[str],
        typer.Option("--pages", "-p", help="1-indexed page selection, e.g. '1-4,7' (default: all up to --max-pages)."),
    ] = None,
    dpi: Annotated[int, typer.Option("--dpi", help="Render resolution in DPI (72-400).")] = 150,
    max_pages: Annotated[int, typer.Option("--max-pages", help="Maximum number of pages to render.")] = 20,
    extract_text: Annotated[
        bool,
        typer.Option(
            "--extract-text/--no-extract-text",
            help="Extract per-page PDF text via PyMuPDF alongside PNG rendering (default: on).",
        ),
    ] = True,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise summary."),
    ] = True,
) -> None:
    """Render compiled PDF pages to PNGs for multimodal layout, Layer V1/V2, and figure readability review."""
    if not pdf_path.exists() or pdf_path.is_dir():
        typer.echo(f"Error: PDF file not found: {pdf_path}", err=True)
        raise typer.Exit(code=1)
    try:
        res = render_pdf_pages(
            pdf_path,
            out_dir,
            pages=pages,
            dpi=dpi,
            max_pages=max_pages,
            extract_text=extract_text,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return
    typer.echo(
        f"rendered {len(res.pages_rendered)} page(s) via {res.backend} ({res.dpi} DPI) -> {res.out_dir}"
    )
    if res.extracted_page_texts:
        typer.echo(f"extracted text pages: {len(res.extracted_page_texts)}")
    for img in res.image_paths:
        typer.echo(f"  - {img}")
    for note in res.notes:
        typer.echo(f"note: {note}")


@app.command("check-build", rich_help_panel=PANEL_REVIEW)
def check_build_cmd(
    tex_path: Annotated[
        Path,
        typer.Argument(help="Path to main LaTeX manuscript file (e.g. main.tex)."),
    ],
    run_build: Annotated[
        bool,
        typer.Option(
            "--run-build/--log-only",
            help="Compile via local TeX engine first, or inspect existing .log only (default: --log-only).",
        ),
    ] = False,
    engine: Annotated[
        str,
        typer.Option(
            "--engine",
            help="LaTeX engine when --run-build is set: auto | latexmk | pdflatex | xelatex | lualatex.",
        ),
    ] = "auto",
    overfull_pt: Annotated[
        float,
        typer.Option(
            "--overfull-pt",
            help="Minimum Overfull \\hbox protrusion (in pt) to flag.",
        ),
    ] = 5.0,
    page_limit: Annotated[
        Optional[int],
        typer.Option(
            "--page-limit",
            help="Optional maximum page count (e.g. 4 for PRL) to enforce.",
        ),
    ] = None,
    timeout: Annotated[
        int,
        typer.Option(
            "--timeout",
            help="Maximum compilation timeout in seconds when --run-build is set.",
        ),
    ] = 120,
    combined_pdf: Annotated[
        Optional[Path],
        typer.Option(
            "--combined-pdf",
            help="Optional path to a combined Main+SM PDF to inspect bookmarks and internal links (Visibility Lens only).",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit JSON report (default) or concise human-readable summary.",
        ),
    ] = True,
) -> None:
    """Inspect a LaTeX `.log` (or compile via `--run-build`) for build errors, undefined refs/citations, overfull hboxes, and page-limit regressions."""
    if engine.strip().lower() not in {"auto", *SUPPORTED_ENGINES}:
        valid = ", ".join(("auto", *SUPPORTED_ENGINES))
        typer.echo(f"Error: invalid --engine '{engine}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)
    if overfull_pt < 0:
        typer.echo(f"Error: --overfull-pt must be >= 0, got {overfull_pt}.", err=True)
        raise typer.Exit(code=2)
    if page_limit is not None and page_limit < 1:
        typer.echo(f"Error: --page-limit must be >= 1, got {page_limit}.", err=True)
        raise typer.Exit(code=2)
    if timeout < 1:
        typer.echo(f"Error: --timeout must be >= 1, got {timeout}.", err=True)
        raise typer.Exit(code=2)
    if tex_path.is_dir():
        typer.echo(f"Error: expected a LaTeX file but got a directory: {tex_path}", err=True)
        raise typer.Exit(code=1)
    if run_build and not tex_path.is_file():
        typer.echo(f"Error: LaTeX file not found: {tex_path}", err=True)
        raise typer.Exit(code=1)

    try:
        report = check_latex_build(
            tex_path,
            run_build=run_build,
            engine=engine,
            overfull_threshold_pt=overfull_pt,
            page_limit=page_limit,
            timeout_seconds=timeout,
            combined_pdf=combined_pdf,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2)
    except (FileNotFoundError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: check-build failed: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(_format_build_check_human(report))

    if report.status in {"failed", "log_missing", "engine_missing"}:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Panel 2: Style-First Drafting & Audit (Phase 2)
# ---------------------------------------------------------------------------


@app.command("check-skeleton", rich_help_panel=PANEL_DRAFT)
def check_skeleton_cmd(
    original: Annotated[
        Path,
        typer.Option("--original", "-o", help="Path to original draft paragraph (raw LaTeX or masked)."),
    ],
    skeleton: Annotated[
        Path,
        typer.Option("--skeleton", "-s", help="Path to extracted Paragraph Skeleton IR or plain bullet notes."),
    ],
    variant: Annotated[
        str,
        typer.Option("--variant", "-v", help="Skeleton variant: auto | physanchor_ir | plain_bullets."),
    ] = "auto",
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Enforce numeric and unit entity conservation."),
    ] = True,
    profile: Annotated[
        str,
        typer.Option("--profile", help="Density gate profile: auto | prl_main | sm_appendix (default: prl_main)."),
    ] = "prl_main",
    strict_density: Annotated[
        bool,
        typer.Option(
            "--strict-density/--no-strict-density",
            help="Escalate unprunable skeleton cognitive overload into a hard error (exit 2).",
        ),
    ] = False,
    strict_alerts: Annotated[
        bool,
        typer.Option(
            "--strict-alerts/--no-strict-alerts",
            help="Escalate high-severity drift alerts (modality shift, precision-verb swap, citation/ref misbinding, missing project locks) into hard errors (exit 2).",
        ),
    ] = False,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Deterministically verify Step-1 drift & pre-draft skeleton density (Original Draft -> Paragraph Skeleton IR)."""
    if variant not in {"auto", "physanchor_ir", "plain_bullets"}:
        typer.echo(
            f"Error: invalid --variant '{variant}'. Expected one of: auto, physanchor_ir, plain_bullets.",
            err=True,
        )
        raise typer.Exit(code=2)
    if profile.strip().lower() not in VALID_LINT_PROFILES:
        typer.echo(
            f"Error: invalid --profile '{profile}'. Expected one of: auto, prl_main, sm_appendix.",
            err=True,
        )
        raise typer.Exit(code=2)
    orig_text = _read_text(original)
    skel_text = _read_text(skeleton)
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=original,
    )
    report = check_skeleton_drift(
        orig_text,
        skel_text,
        variant=variant,
        mask_numbers=mask_numbers,
        rules=loaded_rules,
        context=loaded_ctx,
        profile=profile,
        strict_density=strict_density,
        strict_alerts=strict_alerts,
    )
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        verdict = "PASS" if report.passed else "FAIL"
        typer.echo(
            f"check-skeleton: {verdict} (variant={report.detected_variant} | "
            f"word_ratio={report.word_ratio:.2f} | orig={report.original_word_count}w | "
            f"skel={report.skeleton_word_count}w)"
        )
        if report.hard_errors:
            typer.echo("hard errors:")
            for err in report.hard_errors:
                typer.echo(f"  - {err}")
        if report.locked_terms:
            typer.echo(f"locked_terms: {', '.join(report.locked_terms)}")
        if report.warnings:
            typer.echo(f"warnings: {', '.join(report.warnings)}")
        if report.drift_alerts:
            typer.echo(f"drift alerts ({len(report.drift_alerts)}):")
            for alert in report.drift_alerts:
                typer.echo(f"  - [{alert.severity.upper()}] {alert.code}: {alert.detail}")
                if alert.original_matches or alert.candidate_matches:
                    orig_s = ", ".join(alert.original_matches[:6]) or "none"
                    cand_s = ", ".join(alert.candidate_matches[:6]) or "none"
                    typer.echo(f"      orig=[{orig_s}] -> cand=[{cand_s}]")
        da = report.density_assessment
        if da:
            reasons = da.get("overload_reasons") or []
            reason_str = f" | overload_reasons={', '.join(reasons)}" if reasons else ""
            typer.echo(
                f"density_assessment: profile={da.get('profile')} | overloaded={da.get('overloaded')} | "
                f"recommended_action={da.get('recommended_action')}{reason_str}"
            )
            split = da.get("suggested_split")
            if isinstance(split, dict):
                p1 = split.get("paragraph_1_bullets") or []
                p2 = split.get("paragraph_2_bullets") or []
                shared = split.get("shared_conditions_or_caveats") or []
                p1_ids = ", ".join(f"#{b['bullet_index']}({b['section']})" for b in p1)
                p2_ids = ", ".join(f"#{b['bullet_index']}({b['section']})" for b in p2)
                typer.echo(
                    f"  suggested_split: P1 (~{split.get('estimated_words_p1', 0)}w): [{p1_ids}] "
                    f"vs P2 (~{split.get('estimated_words_p2', 0)}w): [{p2_ids}]"
                )
                if shared:
                    sh_ids = ", ".join(f"#{b['bullet_index']}({b['section']})" for b in shared)
                    typer.echo(f"  shared_conditions_or_caveats: [{sh_ids}]")
    if not report.passed:
        raise typer.Exit(code=2)


@app.command(rich_help_panel=PANEL_DRAFT)
def draft(
    style: Annotated[
        str,
        typer.Option("--style", "-s", help="Target journal style profile: prl (Comet-4.1-Prelude) or prb_prx (Comet-4.1-Fugue)."),
    ] = "prl",
    input_file: Annotated[
        Optional[Path],
        typer.Option("--input", "-i", help="Input Paragraph Skeleton IR file (default: stdin)."),
    ] = None,
    original_file: Annotated[
        Optional[Path],
        typer.Option("--original", help="Optional original raw LaTeX draft file for candidate drift evaluation."),
    ] = None,
    n: Annotated[
        Optional[int],
        typer.Option("--n", "-n", help="Best-of-N candidate count (default: profile value in styles.yaml)."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base random seed for deterministic candidate sampling."),
    ] = 42,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Override inference server endpoint URL."),
    ] = None,
    backend_type: Annotated[
        Optional[str],
        typer.Option("--backend", help="Override serving backend: llama_server | openai_compat | hf_space."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Mask numbers and units alongside LaTeX math/citations."),
    ] = True,
    selection_mode: Annotated[
        str,
        typer.Option(
            "--selection-mode",
            help="Candidate ranking/filtering mode: style_first (default) | clean_first.",
        ),
    ] = "style_first",
    mix: Annotated[
        Optional[str],
        typer.Option(
            "--mix",
            help="Optional multi-adapter mix spec, e.g. 'prb_prx:2,prl:2' or 'prb_prx,prl'.",
        ),
    ] = None,
    locked_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--locked-term",
            help="Terminology preserved verbatim (repeatable; also supports inline [[...]] syntax).",
        ),
    ] = None,
    must_preserve: Annotated[
        Optional[list[str]],
        typer.Option(
            "--must-preserve",
            help="Mandatory premise, math condition, or qualifier that must be preserved (repeatable).",
        ),
    ] = None,
    forbidden_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--forbidden-term",
            help="Deprecated or forbidden term that demotes candidates to Tier 2 (repeatable; auto-merged with rules/context).",
        ),
    ] = None,
    max_words: Annotated[
        Optional[int],
        typer.Option(
            "--max-words",
            help="Optional maximum prose word budget for candidates.",
        ),
    ] = None,
    adaptive_waves: Annotated[
        bool,
        typer.Option(
            "--adaptive-waves/--no-adaptive-waves",
            help="Sample wave_size=2 first and early-stop before wave 2 if a clean Tier-0 candidate lands.",
        ),
    ] = False,
    auto_redraft: Annotated[
        bool,
        typer.Option(
            "--auto-redraft/--no-auto-redraft",
            help="Automatically run 1 guided premise-inlining redraft round if wave 1 produces 0 Tier-0 candidates (default: on).",
        ),
    ] = True,
    auto_lock_premises: Annotated[
        bool,
        typer.Option(
            "--auto-lock-premises/--no-auto-lock-premises",
            help="Automatically lock mandatory high-precision qualifiers extracted from skeleton/original (default: on).",
        ),
    ] = True,
    top_k: Annotated[
        Optional[int],
        typer.Option(
            "--top-k",
            help="Optional maximum number of ranked candidates to return.",
        ),
    ] = None,
    prev_paragraph: Annotated[
        Optional[str],
        typer.Option(
            "--prev-paragraph",
            help="Optional preceding paragraph text (inert-masked trailing 1–2 sentences injected as ### PREV_END for Comet 4.0 continuity).",
        ),
    ] = None,
    prev_file: Annotated[
        Optional[Path],
        typer.Option(
            "--prev-file",
            help="Optional file containing the preceding paragraph text (mutually exclusive with --prev-paragraph).",
        ),
    ] = None,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context` (feeds forbidden_terms & advisory lint)."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook (feeds forbidden_terms & advisory lint)."),
    ] = None,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Draft a journal-style LaTeX paragraph with Comet-4.1-Prelude (PRL) or Comet-4.1-Fugue (PRB/PRX) via Fidelity-Tiered Best-of-N."""
    _run_draft(
        style,
        input_file,
        n,
        seed,
        base_url,
        backend_type,
        mask_numbers,
        config_path,
        context_path=context_path,
        rules_path=rules_path,
        selection_mode=selection_mode,
        mix=mix,
        locked_terms=locked_terms,
        top_k=top_k,
        original_file=original_file,
        must_preserve=must_preserve,
        forbidden_terms=forbidden_terms,
        max_words=max_words,
        adaptive_waves=adaptive_waves,
        auto_redraft=auto_redraft,
        auto_lock_premises=auto_lock_premises,
        prev_paragraph=prev_paragraph,
        prev_file=prev_file,
        as_json=as_json,
    )


@app.command("redraft", rich_help_panel=PANEL_DRAFT)
def redraft_cmd(
    input_file: Annotated[
        Optional[Path],
        typer.Option("--input", "-i", help="Input Paragraph Skeleton IR file (default: stdin)."),
    ] = None,
    missing_premises: Annotated[
        Optional[list[str]],
        typer.Option(
            "--missing-premise",
            help="Dropped premise, math condition, or qualifier to inline into [POINTS] (repeatable, required).",
        ),
    ] = None,
    original_file: Annotated[
        Optional[Path],
        typer.Option("--original", help="Optional original raw LaTeX draft file for drift evaluation."),
    ] = None,
    forbidden_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--forbidden-term",
            help="Deprecated or forbidden term that demotes candidates to Tier 2 (repeatable; auto-merged with rules/context).",
        ),
    ] = None,
    locked_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--locked-term",
            help="Terminology preserved verbatim (repeatable; also supports inline [[...]] syntax).",
        ),
    ] = None,
    max_words: Annotated[
        Optional[int],
        typer.Option("--max-words", help="Optional maximum prose word budget for redrafted candidates."),
    ] = None,
    style: Annotated[
        str,
        typer.Option("--style", "-s", help="Target journal style profile: prl (Comet-4.1-Prelude) or prb_prx (Comet-4.1-Fugue)."),
    ] = "prl",
    n: Annotated[
        Optional[int],
        typer.Option("--n", "-n", help="Best-of-N candidate count (default: profile value in styles.yaml)."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base random seed for guided redraft sampling (default: 1042)."),
    ] = 1042,
    mix: Annotated[
        Optional[str],
        typer.Option("--mix", help="Optional multi-adapter mix spec, e.g. 'prb_prx:2,prl:2'."),
    ] = None,
    top_k: Annotated[
        Optional[int],
        typer.Option("--top-k", help="Optional maximum number of ranked candidates to return."),
    ] = None,
    prev_paragraph: Annotated[
        Optional[str],
        typer.Option(
            "--prev-paragraph",
            help="Optional preceding paragraph text (inert-masked trailing 1–2 sentences injected as ### PREV_END for Comet 4.0 continuity).",
        ),
    ] = None,
    prev_file: Annotated[
        Optional[Path],
        typer.Option(
            "--prev-file",
            help="Optional file containing the preceding paragraph text (mutually exclusive with --prev-paragraph).",
        ),
    ] = None,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Override inference server endpoint URL."),
    ] = None,
    backend_type: Annotated[
        Optional[str],
        typer.Option("--backend", help="Override serving backend: llama_server | openai_compat | hf_space."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Mask numbers and units alongside LaTeX math/citations."),
    ] = True,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Guided premise-preserving redraft (回炉重排) — inline missing premises into `[POINTS]` and re-flow natively through Comet 4.0 instead of manual `(...)` patches."""
    clean_missing = [p.strip() for p in (missing_premises or []) if p and p.strip()]
    if not clean_missing:
        typer.echo("Error: at least one non-empty --missing-premise is required.", err=True)
        raise typer.Exit(code=2)
    if top_k is not None and top_k < 1:
        typer.echo(f"Error: --top-k must be >= 1, got {top_k}.", err=True)
        raise typer.Exit(code=2)
    if max_words is not None and max_words < 1:
        typer.echo(f"Error: --max-words must be >= 1, got {max_words}.", err=True)
        raise typer.Exit(code=2)
    if n is not None and n < 1:
        typer.echo(f"Error: --n must be >= 1, got {n}.", err=True)
        raise typer.Exit(code=2)
    if prev_paragraph is not None and prev_file is not None:
        typer.echo("Error: specify at most one of --prev-paragraph or --prev-file.", err=True)
        raise typer.Exit(code=2)
    resolved_prev: Optional[str] = prev_paragraph
    if prev_file is not None:
        resolved_prev = _read_text(prev_file)

    cfg = _load_cfg(config_path)
    _resolve_style(cfg, style)
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=input_file or original_file,
    )
    if base_url:
        cfg.serving.base_url = base_url
    if backend_type:
        if backend_type not in {"llama_server", "openai_compat", "hf_space"}:
            typer.echo(
                f"Error: invalid --backend '{backend_type}'. "
                "Expected 'llama_server', 'openai_compat', or 'hf_space'.",
                err=True,
            )
            raise typer.Exit(code=2)
        cfg.serving.backend = backend_type  # type: ignore[assignment]

    skeleton_raw = _read_text(input_file)
    skeleton, _ = extract_skeleton_weights(skeleton_raw, drop_cut_candidates=False)
    original_text = _read_text(original_file) if original_file is not None else None
    eff_forbidden = _merge_forbidden_terms(forbidden_terms, loaded_rules, loaded_ctx)
    eff_rules_for_redraft: Optional[ProjectRules] = None
    if loaded_rules is not None or loaded_ctx is not None:
        eff_rules_for_redraft, _, _ = merge_rules_and_context(
            rules=loaded_rules,
            context=loaded_ctx,
        )
    try:
        result = asyncio.run(
            redraft_paragraph(
                skeleton,
                style,
                cfg,
                missing_premises=clean_missing,
                original=original_text,
                forbidden_terms=eff_forbidden,
                locked_terms=locked_terms,
                max_words=max_words,
                n=n,
                base_seed=seed,
                mask_numbers=mask_numbers,
                mix=mix,
                top_k=top_k,
                prev_paragraph=resolved_prev,
                rules=eff_rules_for_redraft,
            )
        )
    except httpx.ConnectError:
        typer.echo(
            f"Error: could not connect to inference server at {cfg.serving.base_url}.\n"
            "Start llama-server first (run `stylus serve-cmd` or legacy `asr serve-cmd` to print the launch command) "
            "or pass `--base-url http://<host>:<port>`.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.TimeoutException:
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} timed out after "
            f"{cfg.serving.timeout_seconds:g}s.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()[:240]
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} returned HTTP "
            f"{exc.response.status_code}" + (f": {detail}" if detail else "."),
            err=True,
        )
        raise typer.Exit(code=1)
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        typer.echo(f"Error: {msg}", err=True)
        raise typer.Exit(code=1)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    context_lint: dict | None = None
    if (loaded_rules is not None or loaded_ctx is not None) and result.best_text:
        eff_rules, eff_acronyms, _ = merge_rules_and_context(rules=loaded_rules, context=loaded_ctx)
        prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
        context_lint = lint_physics_prose(
            result.best_text,
            is_raw_latex=True,
            known_acronyms=eff_acronyms or None,
            rules=eff_rules,
            prior_symbols=prior_syms,
            exempt_symbols=exempt_syms,
        ).to_dict()

    if as_json:
        payload = result.to_dict()
        if context_lint is not None:
            payload["context_lint"] = context_lint
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        typer.echo(_format_draft_human(result, context_lint=context_lint))

    if result.passed_count == 0:
        raise typer.Exit(code=3)


@app.command("draft-batch", rich_help_panel=PANEL_DRAFT)
def draft_batch_cmd(
    input_file: Annotated[
        Path,
        typer.Option("--input", "-i", help="JSON array, {\"items\": [...]}, or JSONL file of batch draft items."),
    ],
    style: Annotated[
        str,
        typer.Option("--style", "-s", help="Default journal style profile for items omitting `style` (default: prb_prx)."),
    ] = "prb_prx",
    n: Annotated[
        Optional[int],
        typer.Option("--n", "-n", help="Best-of-N candidate count per item (default: profile value in styles.yaml)."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base random seed for deterministic batch sampling."),
    ] = 42,
    concurrency: Annotated[
        Optional[int],
        typer.Option("--concurrency", help="Maximum concurrent paragraph jobs (default: max(1, parallel_slots // wave_size))."),
    ] = None,
    adaptive_waves: Annotated[
        bool,
        typer.Option(
            "--adaptive-waves/--no-adaptive-waves",
            help="Enable 2 -> 4 adaptive wave early-stop per item (default: on).",
        ),
    ] = True,
    wave_size: Annotated[
        int,
        typer.Option("--wave-size", help="Wave-1 candidate count when adaptive waves are enabled (default: 2)."),
    ] = 2,
    auto_redraft: Annotated[
        bool,
        typer.Option(
            "--auto-redraft/--no-auto-redraft",
            help="Automatically run 1 guided redraft round per item when wave 1 yields 0 Tier-0 candidates (default: on).",
        ),
    ] = True,
    out_path: Annotated[
        Optional[Path],
        typer.Option("--out", "-o", help="Optional output file path to write the full batch JSON report."),
    ] = None,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Override inference server endpoint URL."),
    ] = None,
    backend_type: Annotated[
        Optional[str],
        typer.Option("--backend", help="Override serving backend: llama_server | openai_compat | hf_space."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Mask numbers and units alongside LaTeX math/citations."),
    ] = True,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Bounded-concurrency batch drafting for multi-paragraph sections / SM on 8 GB GPUs with adaptive waves and dynamic `n_predict`."""
    if n is not None and n < 1:
        typer.echo(f"Error: --n must be >= 1, got {n}.", err=True)
        raise typer.Exit(code=2)
    if concurrency is not None and concurrency < 1:
        typer.echo(f"Error: --concurrency must be >= 1, got {concurrency}.", err=True)
        raise typer.Exit(code=2)
    if wave_size < 1:
        typer.echo(f"Error: --wave-size must be >= 1, got {wave_size}.", err=True)
        raise typer.Exit(code=2)

    cfg = _load_cfg(config_path)
    _resolve_style(cfg, style)
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=input_file,
    )
    if base_url:
        cfg.serving.base_url = base_url
    if backend_type:
        if backend_type not in {"llama_server", "openai_compat", "hf_space"}:
            typer.echo(
                f"Error: invalid --backend '{backend_type}'. "
                "Expected 'llama_server', 'openai_compat', or 'hf_space'.",
                err=True,
            )
            raise typer.Exit(code=2)
        cfg.serving.backend = backend_type  # type: ignore[assignment]

    items = _parse_batch_items_file(input_file, cfg)
    eff_forbidden = _merge_forbidden_terms(None, loaded_rules, loaded_ctx)
    eff_rules_for_batch: Optional[ProjectRules] = None
    if loaded_rules is not None or loaded_ctx is not None:
        eff_rules_for_batch, _, _ = merge_rules_and_context(
            rules=loaded_rules,
            context=loaded_ctx,
        )

    try:
        result = asyncio.run(
            draft_batch(
                items,
                style,
                cfg,
                n=n,
                base_seed=seed,
                concurrency=concurrency,
                adaptive_waves=adaptive_waves,
                wave_size=wave_size,
                auto_redraft=auto_redraft,
                mask_numbers=mask_numbers,
                forbidden_terms=eff_forbidden,
                rules=eff_rules_for_batch,
            )
        )
    except httpx.ConnectError:
        typer.echo(
            f"Error: could not connect to inference server at {cfg.serving.base_url}.\n"
            "Start llama-server first (run `stylus serve-cmd` or legacy `asr serve-cmd` to print the launch command) "
            "or pass `--base-url http://<host>:<port>`.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.TimeoutException:
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} timed out after "
            f"{cfg.serving.timeout_seconds:g}s.",
            err=True,
        )
        raise typer.Exit(code=1)
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()[:240]
        typer.echo(
            f"Error: inference server at {cfg.serving.base_url} returned HTTP "
            f"{exc.response.status_code}" + (f": {detail}" if detail else "."),
            err=True,
        )
        raise typer.Exit(code=1)
    except KeyError as exc:
        msg = exc.args[0] if exc.args else str(exc)
        typer.echo(f"Error: {msg}", err=True)
        raise typer.Exit(code=1)
    except (RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    payload_text = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    if out_path is not None:
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload_text + "\n", encoding="utf-8")
        except OSError as exc:
            typer.echo(f"Error: failed to write batch output ({out_path}): {exc}", err=True)
            raise typer.Exit(code=1)

    if as_json:
        typer.echo(payload_text)
    else:
        typer.echo(_format_batch_draft_human(result, out_path=out_path))

    if result.total_items > 0 and result.failed_items == result.total_items:
        raise typer.Exit(code=1)


@app.command("audit", rich_help_panel=PANEL_DRAFT)
def audit_cmd(
    original: Annotated[
        Path,
        typer.Option("--original", "-o", help="Path to original draft paragraph."),
    ],
    candidate: Annotated[
        Path,
        typer.Option("--candidate", "-t", help="Path to drafted/rewritten candidate paragraph."),
    ],
    skeleton: Annotated[
        Optional[Path],
        typer.Option("--skeleton", "-s", help="Optional path to intermediate Paragraph Skeleton IR."),
    ] = None,
    style: Annotated[
        str,
        typer.Option("--style", help="Target journal style profile (e.g. prl, prb_prx)."),
    ] = "prl",
    physanchor: Annotated[
        Optional[Path],
        typer.Option("--physanchor", "-p", help="Optional path to physanchor.toml for dynamic lint."),
    ] = None,
    known_acronyms: Annotated[
        Optional[str],
        typer.Option("--known-acronyms", help="Comma-separated acronyms already defined earlier in main text."),
    ] = None,
    locked_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--locked-term",
            help="Terminology that must appear verbatim in the candidate paragraph (repeatable).",
        ),
    ] = None,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Enforce numeric and unit entity conservation."),
    ] = True,
    strict_alerts: Annotated[
        bool,
        typer.Option("--strict-alerts", help="Also fail hard_passed and exit with code 2 if any high-severity drift alerts exist."),
    ] = False,
    profile: Annotated[
        str,
        typer.Option("--profile", help="Density comparison profile: auto | prl_main | sm_appendix (default: auto)."),
    ] = "auto",
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or compact human-readable summary."),
    ] = True,
) -> None:
    """Run deterministic cross-step audit (Original <-> Candidate) with entity conservation, locked terms, 15 drift alert classes (incl. weak/strong modality, precision-verb conservation, citation/ref binding, and DROPPED_TERM_GLOSS), density comparison, fidelity_passed, mentor lint, and claim checklist."""
    if profile.strip().lower() not in VALID_LINT_PROFILES:
        typer.echo(
            f"Error: invalid --profile '{profile}'. Expected one of: auto, prl_main, sm_appendix.",
            err=True,
        )
        raise typer.Exit(code=2)
    cfg = _load_cfg(config_path)
    style_profile = _resolve_style(cfg, style)
    orig_text = _read_text(original)
    cand_text = _read_text(candidate)
    skel_text = _read_text(skeleton) if skeleton is not None else None
    known = {x.strip() for x in known_acronyms.split(",") if x.strip()} if known_acronyms else None
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=original,
    )

    report = audit_draft(
        orig_text,
        cand_text,
        skeleton_text=skel_text,
        validation_config=style_profile.validation,
        physanchor_toml=physanchor,
        known_acronyms=known,
        mask_numbers=mask_numbers,
        rules=loaded_rules,
        context=loaded_ctx,
        locked_terms=locked_terms,
        strict_alerts=strict_alerts,
        profile=profile,
    )
    has_high_alert = any(a.severity == "high" for a in report.drift_alerts)
    non_strict_hard_errors = [
        err for err in report.hard_errors if not err.startswith("high_drift_alert:")
    ]
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        if non_strict_hard_errors or (not report.hard_passed and not (strict_alerts and has_high_alert)):
            verdict = "FAIL"
        elif strict_alerts and has_high_alert:
            verdict = "FAIL (strict-alerts)"
        else:
            verdict = "PASS"
        typer.echo(
            f"audit verdict: {verdict} (word_ratio={report.word_ratio:.2f} | "
            f"fidelity_passed={report.fidelity_passed} | high_alert_count={report.high_alert_count})"
        )
        if report.hard_errors:
            typer.echo("hard errors:")
            for err in report.hard_errors:
                typer.echo(f"  - {err}")
        if report.locked_terms:
            typer.echo(f"locked_terms: {', '.join(report.locked_terms)}")
        if report.missing_locked_terms:
            typer.echo(f"missing_locked_terms: {', '.join(report.missing_locked_terms)}")
        if report.missing_premises:
            typer.echo(
                f"missing_premises ({len(report.missing_premises)}): "
                f"{', '.join(report.missing_premises)}"
            )
        if not report.fidelity_passed:
            typer.echo(
                "next action: fidelity_passed is False — run `stylus redraft` with "
                "`--missing-premise` (NEVER stuff dropped premises into manual `(...)` parentheses)."
            )
        if report.drift_alerts:
            typer.echo(f"drift alerts ({len(report.drift_alerts)}):")
            for alert in report.drift_alerts:
                typer.echo(f"  - [{alert.severity.upper()}] {alert.code}: {alert.detail}")
                if alert.original_matches or alert.candidate_matches:
                    orig_s = ", ".join(alert.original_matches[:6]) or "none"
                    cand_s = ", ".join(alert.candidate_matches[:6]) or "none"
                    typer.echo(f"      orig=[{orig_s}] -> cand=[{cand_s}]")
        else:
            typer.echo("drift alerts: none")
        ent_parts = [
            f"{cls}={counts.get('original_count', 0)}->{counts.get('candidate_count', 0)}"
            + (
                f" (miss={counts.get('missing', 0)}, extra={counts.get('extra', 0)})"
                if counts.get("missing", 0) or counts.get("extra", 0)
                else ""
            )
            for cls, counts in report.entity_summary.items()
            if counts.get("original_count", 0) or counts.get("candidate_count", 0)
        ]
        if ent_parts:
            typer.echo(f"entities: {', '.join(ent_parts)}")
        dc = report.density_comparison
        if isinstance(dc, dict) and isinstance(dc.get("original"), dict) and isinstance(dc.get("candidate"), dict):
            o_dc, c_dc = dc["original"], dc["candidate"]
            typer.echo(
                f"density: load {o_dc.get('concept_load', 0)}->{c_dc.get('concept_load', 0)}, "
                f"max_sent {o_dc.get('max_sentence_words', 0)}->{c_dc.get('max_sentence_words', 0)}w, "
                f"parens {o_dc.get('prose_paren_count', 0)}->{c_dc.get('prose_paren_count', 0)} "
                f"[{dc.get('verdict', 'neutral')}]"
            )
        mentor_issues = report.mentor_lint.get("issues", []) if isinstance(report.mentor_lint, dict) else []
        if mentor_issues:
            rule_ids = ", ".join(
                sorted(
                    {
                        str(i.get("rule_id") or i.get("rule") or "")
                        for i in mentor_issues
                        if i.get("rule_id") or i.get("rule")
                    }
                )
            )
            typer.echo(
                f"mentor lint (advisory): {len(mentor_issues)} finding(s)"
                + (f" [{rule_ids}]" if rule_ids else "")
            )
        else:
            typer.echo("mentor lint (advisory): 0 findings")
        if report.physanchor_lint is not None:
            pa = report.physanchor_lint
            pa_status = (
                f"ran (rc={pa.get('returncode')})"
                if pa.get("ran")
                else f"skipped ({pa.get('note', 'unavailable')})"
            )
            typer.echo(f"physanchor lint: {pa_status}")
        if report.claim_checklist:
            typer.echo(f"claim checklist ({len(report.claim_checklist)} items):")
            for item in report.claim_checklist:
                tags = f" [alerts: {', '.join(item.related_alerts)}]" if item.related_alerts else ""
                snippet = item.text if len(item.text) <= 110 else item.text[:107] + "..."
                typer.echo(f"  {item.id} ({item.source}): {snippet}{tags}")

    if not report.hard_passed or (strict_alerts and has_high_alert):
        raise typer.Exit(code=2)


@app.command("inspect-locks", rich_help_panel=PANEL_DRAFT)
def inspect_locks_cmd(
    input_file: Annotated[
        Optional[Path],
        typer.Argument(help="Input LaTeX paragraph or Skeleton IR file (omit or '-' for stdin)."),
    ] = None,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook (auto-discovered upward if omitted)."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Include numeric anchors when tracking citation/ref claim bindings."),
    ] = True,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Inspect active explicit locks (`[[...]]`/`[LOCKED_TERMS]`), `.asr-rules.yaml` `locked_terms`/`locked_predicates`, auto-locked mandatory premises (modality & algebraic qualifiers), and tracked citation/ref claim bindings."""
    text = _read_text(input_file)
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=input_file,
    )
    info = inspect_text_locks(
        text,
        rules=loaded_rules,
        context=loaded_ctx,
        mask_numbers=mask_numbers,
    )
    if as_json:
        typer.echo(json.dumps(info, indent=2, ensure_ascii=False))
        return

    typer.echo(f"rules: {info.get('rules_path') or 'universal defaults only'}")
    exp_terms = info.get("explicit_locked_terms") or []
    proj_terms = info.get("project_locked_terms") or []
    proj_preds = info.get("project_locked_predicates") or []
    typer.echo(f"explicit_locked_terms: {', '.join(exp_terms) if exp_terms else 'none'}")
    typer.echo(f"project_locked_terms (active): {', '.join(proj_terms) if proj_terms else 'none'}")
    if proj_preds:
        typer.echo(f"project_locked_predicates (active, {len(proj_preds)}):")
        for pred in proj_preds:
            term = pred.get("term", "")
            forbid = pred.get("forbid_substitutes") or []
            forbid_s = f" | forbid=[{', '.join(forbid)}]" if forbid else ""
            typer.echo(f"  - {term}{forbid_s}")
    else:
        typer.echo("project_locked_predicates (active): none")
    builtin_preds = info.get("builtin_guarded_predicates") or []
    if builtin_preds:
        typer.echo(f"builtin_guarded_predicates ({len(builtin_preds)}):")
        for bp in builtin_preds:
            matches = ", ".join(bp.get("matches") or [])
            typer.echo(f"  - {bp.get('rule', '')}: {matches}")
    else:
        typer.echo("builtin_guarded_predicates: none")
    mp = info.get("mandatory_premises") or {}
    for key in ("prose_qualifiers", "math_conditions", "math_qualifiers"):
        vals = mp.get(key) or []
        typer.echo(f"mandatory.{key} ({len(vals)}): {', '.join(vals) if vals else 'none'}")
    glosses = info.get("author_term_glosses") or []
    if glosses:
        typer.echo(f"author_term_glosses ({len(glosses)}):")
        for g in glosses:
            typer.echo(f"  - [{g.get('pattern', '')}] {g.get('term', '')}: {g.get('gloss', '')}")
    else:
        typer.echo("author_term_glosses: none")
    refs = info.get("tracked_citations_and_refs") or []
    if refs:
        typer.echo(f"tracked_citations_and_refs ({len(refs)}):")
        for r in refs:
            anchors = ", ".join(r.get("clause_math_anchors") or []) or "prose-only"
            typer.echo(
                f"  - clause #{r.get('clause_index')}: {r.get('id')} ({r.get('surface')}) | math=[{anchors}]"
            )
    else:
        typer.echo("tracked_citations_and_refs: none")


@app.command("lint", rich_help_panel=PANEL_DRAFT)
def lint_cmd(
    input_file: Annotated[
        Optional[Path],
        typer.Argument(help="Input LaTeX or prose file (omit or '-' for stdin)."),
    ] = None,
    masked: Annotated[
        bool,
        typer.Option("--masked", help="Treat input as already placeholder-masked."),
    ] = False,
    known_acronyms: Annotated[
        Optional[str],
        typer.Option("--known-acronyms", help="Comma-separated acronyms already defined earlier in main text."),
    ] = None,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    profile: Annotated[
        str,
        typer.Option("--profile", help="Lint profile: auto | prl_main | sm_appendix (default: prl_main)."),
    ] = "prl_main",
    role: Annotated[
        Optional[str],
        typer.Option("--role", help="Optional paragraph role: abstract | intro | setup | derivation | result | discussion."),
    ] = None,
    is_abstract: Annotated[
        bool,
        typer.Option("--abstract/--no-abstract", help="Evaluate paragraph as a PRL abstract (enforces ABSTRACT_SYMBOL_BUDGET)."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Run purely advisory universal readability lints and optional `.asr-rules.yaml` checks on a LaTeX paragraph."""
    if profile.strip().lower() not in VALID_LINT_PROFILES:
        typer.echo(
            f"Error: invalid --profile '{profile}'. Expected one of: auto, prl_main, sm_appendix.",
            err=True,
        )
        raise typer.Exit(code=2)
    text = _read_text(input_file)
    known = {x.strip() for x in known_acronyms.split(",") if x.strip()} if known_acronyms else None
    loaded_rules, loaded_ctx = _load_optional_rules_and_context(
        rules_path,
        context_path,
        auto_discover_from=input_file,
    )
    eff_rules, eff_acronyms, _ = merge_rules_and_context(
        rules=loaded_rules,
        context=loaded_ctx,
        extra_known_acronyms=known,
    )
    prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
    eff_is_abstract = is_abstract or ((role or "").strip().lower() == "abstract")
    rep = lint_physics_prose(
        text,
        is_raw_latex=(not masked),
        known_acronyms=eff_acronyms or None,
        rules=eff_rules,
        profile=profile,
        role=role,
        is_abstract=eff_is_abstract,
        prior_symbols=prior_syms,
        exempt_symbols=exempt_syms,
    )
    if as_json:
        typer.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return

    m = rep.metrics
    typer.echo(
        f"lint: {rep.issue_count} issue(s) (profile={m.get('profile', profile)}, "
        f"words={m.get('word_count', 0)}, concept_load={m.get('concept_load', 0)} "
        f"[{m.get('concept_density_per_100w', 0)}/100w], "
        f"prose_load={m.get('prose_cognitive_load', 0)} [{m.get('prose_density_per_100w', 0)}/100w], "
        f"max_sent={m.get('max_sentence_words', 0)}w, parens={m.get('prose_paren_count', 0)})"
    )
    for issue in rep.issues:
        span_part = f" ({issue.span})" if issue.span else ""
        typer.echo(f"  - [{issue.severity.upper()}] {issue.rule_id}: {issue.message}{span_part}")
    if rep.remediation:
        rem = rep.remediation
        cl = rem.get("culprit_load") or {}
        sk = rem.get("suggested_split_after_sentence")
        split_str = (
            f"after_S{sk} ({rem.get('split_confidence', '')})"
            if sk is not None
            else f"none ({rem.get('split_rationale', '')})"
        )
        typer.echo(
            f"remediation: culprit=S{rem.get('culprit_sentence_index', 0)} "
            f"({cl.get('words', 0)}w, {cl.get('symbols', 0)}sym, {cl.get('parens', 0)}paren, "
            f"score={cl.get('load_score', 0)}) | split={split_str}"
        )
        acts = rem.get("recommended_actions") or []
        if acts:
            typer.echo(f"  actions: {', '.join(str(a) for a in acts)}")


@app.command(rich_help_panel=PANEL_DRAFT)
def validate(
    source_masked: Annotated[Path, typer.Option("--source", "-s", help="Path to masked skeleton/source text.")],
    candidate_masked: Annotated[Path, typer.Option("--candidate", "-t", help="Path to masked candidate paragraph.")],
    style: Annotated[str, typer.Option("--style", help="Target journal style profile (e.g. prl, prb_prx).")] = "prl",
    config_path: Annotated[Optional[Path], typer.Option("--config", "-c", help="Path to styles.yaml config.")] = None,
) -> None:
    """Run deterministic hard-gate validation and epistemic redline checks on a masked source/candidate pair."""
    cfg = _load_cfg(config_path)
    profile = _resolve_style(cfg, style)
    src_text, _ = extract_skeleton_weights(_read_text(source_masked), drop_cut_candidates=False)
    report = validate_candidate(
        src_text,
        _read_text(candidate_masked),
        config=profile.validation,
    )
    typer.echo(json.dumps(report.__dict__, indent=2, ensure_ascii=False))
    if not report.passed:
        raise typer.Exit(code=2)


@app.command(rich_help_panel=PANEL_DRAFT)
def rewrite(
    style: Annotated[
        str,
        typer.Option("--style", "-s", help="Target journal style profile: prl (Comet-4.1-Prelude) or prb_prx (Comet-4.1-Fugue)."),
    ] = "prl",
    input_file: Annotated[
        Optional[Path],
        typer.Option("--input", "-i", help="Input Paragraph Skeleton IR file (default: stdin)."),
    ] = None,
    original_file: Annotated[
        Optional[Path],
        typer.Option("--original", help="Optional original raw LaTeX draft file for candidate drift evaluation."),
    ] = None,
    n: Annotated[
        Optional[int],
        typer.Option("--n", "-n", help="Best-of-N candidate count (default: profile value in styles.yaml)."),
    ] = None,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Base random seed for deterministic candidate sampling."),
    ] = 42,
    base_url: Annotated[
        Optional[str],
        typer.Option("--base-url", help="Override inference server endpoint URL."),
    ] = None,
    backend_type: Annotated[
        Optional[str],
        typer.Option("--backend", help="Override serving backend: llama_server | openai_compat | hf_space."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Mask numbers and units alongside LaTeX math/citations."),
    ] = True,
    selection_mode: Annotated[
        str,
        typer.Option(
            "--selection-mode",
            help="Candidate ranking/filtering mode: style_first (default) | clean_first.",
        ),
    ] = "style_first",
    mix: Annotated[
        Optional[str],
        typer.Option(
            "--mix",
            help="Optional multi-adapter mix spec, e.g. 'prb_prx:2,prl:2' or 'prb_prx,prl'.",
        ),
    ] = None,
    locked_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--locked-term",
            help="Terminology preserved verbatim (repeatable; also supports inline [[...]] syntax).",
        ),
    ] = None,
    must_preserve: Annotated[
        Optional[list[str]],
        typer.Option(
            "--must-preserve",
            help="Mandatory premise, math condition, or qualifier that must be preserved (repeatable).",
        ),
    ] = None,
    forbidden_terms: Annotated[
        Optional[list[str]],
        typer.Option(
            "--forbidden-term",
            help="Deprecated or forbidden term that demotes candidates to Tier 2 (repeatable; auto-merged with rules/context).",
        ),
    ] = None,
    max_words: Annotated[
        Optional[int],
        typer.Option("--max-words", help="Optional maximum prose word budget for candidates."),
    ] = None,
    adaptive_waves: Annotated[
        bool,
        typer.Option(
            "--adaptive-waves/--no-adaptive-waves",
            help="Sample wave_size=2 first and early-stop before wave 2 if a clean Tier-0 candidate lands.",
        ),
    ] = False,
    auto_redraft: Annotated[
        bool,
        typer.Option(
            "--auto-redraft/--no-auto-redraft",
            help="Automatically run 1 guided premise-inlining redraft round if wave 1 produces 0 Tier-0 candidates (default: on).",
        ),
    ] = True,
    auto_lock_premises: Annotated[
        bool,
        typer.Option(
            "--auto-lock-premises/--no-auto-lock-premises",
            help="Automatically lock mandatory high-precision qualifiers extracted from skeleton/original (default: on).",
        ),
    ] = True,
    top_k: Annotated[
        Optional[int],
        typer.Option(
            "--top-k",
            help="Optional maximum number of ranked candidates to return.",
        ),
    ] = None,
    prev_paragraph: Annotated[
        Optional[str],
        typer.Option(
            "--prev-paragraph",
            help="Optional preceding paragraph text (inert-masked trailing 1–2 sentences injected as ### PREV_END for Comet 4.0 continuity).",
        ),
    ] = None,
    prev_file: Annotated[
        Optional[Path],
        typer.Option(
            "--prev-file",
            help="Optional file containing the preceding paragraph text (mutually exclusive with --prev-paragraph).",
        ),
    ] = None,
    context_path: Annotated[
        Optional[Path],
        typer.Option("--context", help="Optional paper_context.json from `stylus scan-paper --export-context`."),
    ] = None,
    rules_path: Annotated[
        Optional[Path],
        typer.Option("--rules", help="Optional .asr-rules.yaml project rulebook."),
    ] = None,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary."),
    ] = True,
) -> None:
    """Backward-compatible alias for `stylus draft` (legacy `asr rewrite`)."""
    _run_draft(
        style,
        input_file,
        n,
        seed,
        base_url,
        backend_type,
        mask_numbers,
        config_path,
        context_path=context_path,
        rules_path=rules_path,
        selection_mode=selection_mode,
        mix=mix,
        locked_terms=locked_terms,
        top_k=top_k,
        original_file=original_file,
        must_preserve=must_preserve,
        forbidden_terms=forbidden_terms,
        max_words=max_words,
        adaptive_waves=adaptive_waves,
        auto_redraft=auto_redraft,
        auto_lock_premises=auto_lock_premises,
        prev_paragraph=prev_paragraph,
        prev_file=prev_file,
        as_json=as_json,
    )


# ---------------------------------------------------------------------------
# Panel 3: Model Serving & Styles
# ---------------------------------------------------------------------------


@app.command(rich_help_panel=PANEL_SERVING)
def styles(
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON instead of a summary table."),
    ] = False,
) -> None:
    """List configured journal style profiles and Comet LoRA adapter metadata (`Comet-4.1-Prelude`, `Comet-4.1-Fugue`)."""
    cfg = _load_cfg(config_path)
    if as_json:
        payload = {
            name: {
                "display_name": p.display_name,
                "description": p.description,
                "lora_id": p.lora_id,
                "lora_path": p.lora_path,
                "default_n": p.sampling.n,
            }
            for name, p in cfg.styles.items()
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    for name, p in cfg.styles.items():
        typer.echo(f"{name:10s}  [lora_id={p.lora_id}]  {p.display_name} — {p.description}")


@app.command("serve", rich_help_panel=PANEL_SERVING)
def serve_launcher_cmd(
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    preset: Annotated[
        Optional[str],
        typer.Option(
            "--preset",
            "-p",
            help="Optional hardware preset override: default | 8gb | 12gb | apple-16gb | cpu.",
        ),
    ] = None,
    device: Annotated[
        Optional[str],
        typer.Option(
            "--device",
            help="Optional explicit llama-server --device override (e.g. Vulkan0, CUDA0).",
        ),
    ] = None,
    n_gpu_layers: Annotated[
        Optional[int],
        typer.Option(
            "--n-gpu-layers",
            "--ngl",
            help="Optional explicit --n-gpu-layers override (e.g. 36 for 8 GB Windows GPUs).",
        ),
    ] = None,
    model_path: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Optional google/gemma-4-12B Base GGUF path override."),
    ] = None,
    host: Annotated[
        Optional[str],
        typer.Option("--host", help="Optional bind host override (default: calibrated config or 127.0.0.1)."),
    ] = None,
    port: Annotated[
        Optional[int],
        typer.Option("--port", help="Optional bind port override (default: calibrated config or 8080)."),
    ] = None,
    shell: Annotated[
        str,
        typer.Option(
            "--shell",
            help="Shell syntax for printing the resolved command: auto | posix | powershell.",
        ),
    ] = "auto",
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print the resolved calibrated `llama-server` command without launching it.",
        ),
    ] = False,
) -> None:
    """Launch local multi-LoRA `llama-server` in 1 command using saved calibrated config (`stylus setup`)."""
    if preset is not None and preset not in SERVE_PRESETS:
        valid = ", ".join(SERVE_PRESETS.keys())
        typer.echo(f"Error: invalid --preset '{preset}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)
    if shell not in SERVE_SHELLS:
        valid = ", ".join(SERVE_SHELLS)
        typer.echo(f"Error: invalid --shell '{shell}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)
    if n_gpu_layers is not None and n_gpu_layers < 0:
        typer.echo(f"Error: --n-gpu-layers must be >= 0, got {n_gpu_layers}.", err=True)
        raise typer.Exit(code=2)
    if port is not None and not (1 <= port <= 65535):
        typer.echo(f"Error: --port must be between 1 and 65535, got {port}.", err=True)
        raise typer.Exit(code=2)

    cfg = _load_cfg(config_path)
    user_cfg = load_user_config() if config_path is None else None

    cmd = build_llama_server_command(
        cfg,
        preset=preset,
        model_path=model_path,
        device=device,
        n_gpu_layers=n_gpu_layers,
        host=host,
        port=port,
        user_config=user_cfg,
    )
    formatted = format_llama_server_shell(
        cfg,
        preset=preset,
        shell=shell,
        model_path=model_path,
        device=device,
        n_gpu_layers=n_gpu_layers,
        host=host,
        port=port,
        user_config=user_cfg,
    )

    if dry_run:
        typer.echo(formatted)
        return

    raw_bin = cmd[0]
    bin_path = Path(raw_bin).expanduser()
    resolved_bin = str(bin_path) if bin_path.is_file() else shutil.which(raw_bin)
    if not resolved_bin:
        typer.echo(
            f"Error: `llama-server` binary not found ({raw_bin}). "
            "Run `stylus setup` or `stylus download-models` first (and install llama.cpp).",
            err=True,
        )
        raise typer.Exit(code=1)

    model_idx = cmd.index("--model") + 1 if "--model" in cmd else -1
    resolved_model = cmd[model_idx] if 0 <= model_idx < len(cmd) else cfg.serving.base_model_gguf
    if not Path(resolved_model).expanduser().is_file():
        typer.echo(
            f"Error: base model GGUF not found at '{resolved_model}'. "
            "Run `stylus setup` or `stylus download-models` first.",
            err=True,
        )
        raise typer.Exit(code=1)

    launch_cmd = [resolved_bin, *cmd[1:]]
    typer.echo(formatted)
    try:
        proc = subprocess.run(launch_cmd, check=False)
    except KeyboardInterrupt:
        return
    except OSError as exc:
        typer.echo(f"Error: failed to launch llama-server: {exc}", err=True)
        raise typer.Exit(code=1)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@app.command("serve-cmd", rich_help_panel=PANEL_SERVING)
def serve_cmd(
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to styles.yaml config."),
    ] = None,
    preset: Annotated[
        Optional[str],
        typer.Option(
            "--preset",
            "-p",
            help="Hardware preset: default | 8gb | 12gb | apple-16gb | cpu (default: calibrated config or 'default').",
        ),
    ] = None,
    device: Annotated[
        Optional[str],
        typer.Option(
            "--device",
            help="Optional llama-server --device pin (e.g. Vulkan0, CUDA0).",
        ),
    ] = None,
    n_gpu_layers: Annotated[
        Optional[int],
        typer.Option(
            "--n-gpu-layers",
            "--ngl",
            help="Optional explicit --n-gpu-layers override (e.g. 36 for 8 GB Windows GPUs).",
        ),
    ] = None,
    shell: Annotated[
        str,
        typer.Option(
            "--shell",
            help="Shell syntax for quoting and line continuation: auto | posix | powershell.",
        ),
    ] = "auto",
    model_path: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Optional google/gemma-4-12B Base GGUF path override."),
    ] = None,
) -> None:
    """Print the recommended `llama-server` multi-LoRA launch command for Comet-4.1-Prelude and Comet-4.1-Fugue."""
    if preset is not None and preset not in SERVE_PRESETS:
        valid = ", ".join(SERVE_PRESETS.keys())
        typer.echo(f"Error: invalid --preset '{preset}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)
    if shell not in SERVE_SHELLS:
        valid = ", ".join(SERVE_SHELLS)
        typer.echo(f"Error: invalid --shell '{shell}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)
    if n_gpu_layers is not None and n_gpu_layers < 0:
        typer.echo(f"Error: --n-gpu-layers must be >= 0, got {n_gpu_layers}.", err=True)
        raise typer.Exit(code=2)
    cfg = _load_cfg(config_path)
    user_cfg = load_user_config() if config_path is None else None
    typer.echo(
        format_llama_server_shell(
            cfg,
            preset=preset,
            shell=shell,
            model_path=model_path,
            device=device,
            n_gpu_layers=n_gpu_layers,
            user_config=user_cfg,
        )
    )


@app.command("install-agent", rich_help_panel=PANEL_SERVING)
def install_agent_cmd(
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help=(
                "Target agent(s): auto | claude | antigravity | codex | cursor | copilot | "
                "windsurf | opencode | generic | all (comma-separated supported)."
            ),
        ),
    ] = "auto",
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            "-s",
            help="Installation scope: user (default, home config) | project (inside --workspace).",
        ),
    ] = "user",
    workspace: Annotated[
        Path,
        typer.Option(
            "--workspace",
            "-w",
            help="Project workspace directory when --scope project is used (default: '.').",
        ),
    ] = Path("."),
    with_mcp: Annotated[
        bool,
        typer.Option(
            "--with-mcp/--no-mcp",
            help="Also non-destructively merge mcpServers.stylus into the agent's MCP JSON config.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned skill and MCP config paths without writing any files.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Install loose skill and MCP files even when a native plugin installation is already detected.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit structured JSON report, or human-readable summary with native plugin hints (default: --no-json).",
        ),
    ] = False,
) -> None:
    """Install the Stylus agent skill (`SKILL.md`) and optional MCP server entry across coding agents (zero Node.js required)."""
    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        valid = ", ".join(VALID_SCOPES)
        typer.echo(f"Error: invalid --scope '{scope}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    tokens = [tok.strip().lower() for tok in agent.split(",") if tok.strip()]
    invalid_agents = [tok for tok in tokens if tok not in VALID_AGENTS]
    if not tokens or invalid_agents:
        valid = ", ".join(VALID_AGENTS)
        bad = ", ".join(invalid_agents) if invalid_agents else repr(agent)
        typer.echo(f"Error: invalid --agent {bad}. Expected one or more of: {valid}.", err=True)
        raise typer.Exit(code=2)

    if scope_norm == "project" and workspace.exists() and not workspace.is_dir():
        typer.echo(f"Error: expected a workspace directory but got a file: {workspace}", err=True)
        raise typer.Exit(code=1)

    try:
        report = install_agent_integrations(
            agent=agent,
            scope=scope_norm,
            workspace=workspace,
            with_mcp=with_mcp,
            dry_run=dry_run,
            force=force,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        typer.echo(f"Error: install-agent failed: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(format_install_report_human(report))


@app.command("upgrade", rich_help_panel=PANEL_SERVING)
def upgrade_cmd(
    check_only: Annotated[
        bool,
        typer.Option(
            "--check",
            help="Check GitHub Releases for a newer Stylus version without modifying anything.",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned CLI, native plugin, and loose-skill upgrade steps without executing them.",
        ),
    ] = False,
    channel: Annotated[
        str,
        typer.Option(
            "--channel",
            help="Release channel: stable (latest GitHub Release tag, default) | main (bleeding-edge main branch).",
        ),
    ] = "stable",
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help=(
                "Agents/plugins to refresh: auto (only already-installed plugins/skills, default) | "
                "none | antigravity | claude | gemini | codex | cursor | copilot | windsurf | opencode | generic | all."
            ),
        ),
    ] = "auto",
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            "-s",
            help="Plugin/skill scope: user (default) | project (inside --workspace).",
        ),
    ] = "user",
    workspace: Annotated[
        Path,
        typer.Option(
            "--workspace",
            "-w",
            help="Workspace directory when --scope project is used (default: '.').",
        ),
    ] = Path("."),
    skip_cli: Annotated[
        bool,
        typer.Option(
            "--skip-cli",
            help="Skip upgrading the global `uv tool` CLI / `uvx` cache (refresh plugins/skills only).",
        ),
    ] = False,
    skip_plugins: Annotated[
        bool,
        typer.Option(
            "--skip-plugins",
            help="Skip refreshing native agent plugins and loose skills (upgrade CLI/runtime only).",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Run upgrade/re-sync steps even when already on the latest release (never clobbers dirty git checkouts).",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json/--no-json", help="Emit structured JSON report or concise human-readable summary."),
    ] = False,
) -> None:
    """Check for updates and upgrade Stylus CLI, native agent plugins, and loose skills (preserves Comet weights & GPU config)."""
    chan_norm = channel.strip().lower()
    if chan_norm not in VALID_UPGRADE_CHANNELS:
        valid = ", ".join(VALID_UPGRADE_CHANNELS)
        typer.echo(f"Error: invalid --channel '{channel}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        valid = ", ".join(VALID_SCOPES)
        typer.echo(f"Error: invalid --scope '{scope}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    try:
        report = run_upgrade(
            channel=chan_norm,
            agent=agent,
            scope=scope_norm,
            workspace=workspace,
            check_only=check_only,
            dry_run=dry_run,
            force=force,
            skip_cli=skip_cli,
            skip_plugins=skip_plugins,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2)
    except OSError as exc:
        typer.echo(f"Error: upgrade failed: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(format_upgrade_report_human(report))

    if not report.ok:
        raise typer.Exit(code=1)


@app.command("download-models", rich_help_panel=PANEL_SERVING)
def download_models_cmd(
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            "-d",
            help="Target directory for base.gguf and loras/*.gguf (default: 'models').",
        ),
    ] = Path("models"),
    quant: Annotated[
        str,
        typer.Option(
            "--quant",
            "-q",
            help="google/gemma-4-12B Base GGUF quant: auto | Q4_K_M | IQ4_XS | Q3_K_M.",
        ),
    ] = "auto",
    base_repo: Annotated[
        str,
        typer.Option(
            "--base-repo",
            help="Hugging Face repo for google/gemma-4-12B Base GGUF (never -it!).",
        ),
    ] = DEFAULT_BASE_GGUF_REPO,
    include_loras: Annotated[
        bool,
        typer.Option(
            "--loras/--no-loras",
            help="Download and SHA-256-verify Comet-4.1-Prelude (PRL) and Comet-4.1-Fugue (PRB/PRX) LoRAs.",
        ),
    ] = True,
    include_base: Annotated[
        bool,
        typer.Option(
            "--base/--no-base",
            help="Download google/gemma-4-12B Base GGUF directly to <models-dir>/base.gguf.",
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download files even if already present and verified."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview planned download URLs, paths, and SHA-256 checks without writing files."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit structured JSON report, or concise human-readable summary (default: --no-json).",
        ),
    ] = False,
) -> None:
    """Download & SHA-256-verify Comet-4.1-Prelude / Comet-4.1-Fugue LoRAs and `google/gemma-4-12B` Base GGUF (pure Python)."""
    valid_q_upper = {q.upper() for q in VALID_QUANTS}
    if quant.strip().upper() not in valid_q_upper:
        valid = ", ".join(VALID_QUANTS)
        typer.echo(f"Error: invalid --quant '{quant}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    last_reported: dict[str, int] = {}

    def _progress(asset: str, written: int, total: int | None) -> None:
        if as_json or dry_run:
            return
        step_bytes = 50 * 1024 * 1024
        prev = last_reported.get(asset, -step_bytes)
        if written - prev >= step_bytes or (total is not None and written >= total):
            last_reported[asset] = written
            mb = written / (1024 * 1024)
            if total:
                total_mb = total / (1024 * 1024)
                pct = min(100.0, (written / total) * 100.0)
                typer.echo(f"  [{asset}] {mb:.1f} / {total_mb:.1f} MiB ({pct:.0f}%)", err=True)
            else:
                typer.echo(f"  [{asset}] {mb:.1f} MiB downloaded...", err=True)

    try:
        report = download_models(
            models_dir=models_dir,
            include_loras=include_loras,
            include_base=include_base,
            quant=quant,
            base_repo=base_repo,
            force=force,
            dry_run=dry_run,
            progress_cb=_progress if (not as_json and not dry_run) else None,
        )
    except httpx.HTTPStatusError as exc:
        typer.echo(
            f"Error: model download failed with HTTP {exc.response.status_code} for {exc.request.url}.",
            err=True,
        )
        raise typer.Exit(code=1)
    except (httpx.HTTPError, ValueError, OSError) as exc:
        typer.echo(f"Error: download-models failed: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        typer.echo(format_download_report_human(report))


@app.command("setup", rich_help_panel=PANEL_SERVING)
def setup_cmd(
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help=(
                "Target agent(s): auto | claude | antigravity | codex | cursor | copilot | "
                "windsurf | opencode | generic | all | skip (comma-separated supported)."
            ),
        ),
    ] = "auto",
    scope: Annotated[
        str,
        typer.Option(
            "--scope",
            "-s",
            help="Agent install scope: user (default) | project (inside --workspace).",
        ),
    ] = "user",
    workspace: Annotated[
        Path,
        typer.Option(
            "--workspace",
            "-w",
            help="Project workspace directory when --scope project is used (default: '.').",
        ),
    ] = Path("."),
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            "-b",
            help="Phase-2 compute path: auto | local | colab | hf_space | phase1_only.",
        ),
    ] = "auto",
    quant: Annotated[
        str,
        typer.Option(
            "--quant",
            "-q",
            help="Base GGUF quantization for local/colab: auto | Q4_K_M | IQ4_XS | Q3_K_M.",
        ),
    ] = "auto",
    models_dir: Annotated[
        Path,
        typer.Option(
            "--models-dir",
            "-d",
            help="Directory for local GGUF weights when downloading (default: 'models').",
        ),
    ] = Path("models"),
    base_repo: Annotated[
        str,
        typer.Option(
            "--base-repo",
            help="Hugging Face repo for google/gemma-4-12B Base GGUF.",
        ),
    ] = DEFAULT_BASE_GGUF_REPO,
    with_mcp: Annotated[
        bool,
        typer.Option(
            "--with-mcp/--no-mcp",
            help="Non-destructively wire mcpServers.stylus into target agent MCP config (default: --with-mcp).",
        ),
    ] = True,
    download: Annotated[
        bool,
        typer.Option(
            "--download/--no-download",
            help="Download Comet LoRAs + Base GGUF when backend is local (default: --no-download in non-interactive mode).",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Preview planned agent installs and model downloads without writing any files.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Install loose skill and MCP files even when a native plugin installation is already detected.",
        ),
    ] = False,
    native_plugin: Annotated[
        Optional[bool],
        typer.Option(
            "--native-plugin/--no-native-plugin",
            help="Invoke available native plugin CLIs (`agy`, `claude`, `codex`) directly for user-scope installs instead of writing loose skill/MCP files (interactive mode prompts by default when available).",
        ),
    ] = None,
    calibrate: Annotated[
        bool,
        typer.Option(
            "--calibrate/--no-calibrate",
            help="Run active llama-server device enumeration and fast llama-bench micro-calibration for local GPU setup.",
        ),
    ] = True,
    non_interactive: Annotated[
        bool,
        typer.Option(
            "--non-interactive",
            help="Run with zero interactive prompts using CLI flags and hardware auto-detection.",
        ),
    ] = False,
    config_path: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Optional path to styles.yaml config."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json/--no-json",
            help="Emit structured JSON report (implies --non-interactive) or human-readable output.",
        ),
    ] = False,
) -> None:
    """Interactive or scripted first-time setup wizard for agents, MCP, GPU/Colab triage, and Comet-12B weights."""
    scope_norm = scope.strip().lower()
    if scope_norm not in VALID_SCOPES:
        valid = ", ".join(VALID_SCOPES)
        typer.echo(f"Error: invalid --scope '{scope}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    backend_norm = backend.strip().lower()
    if backend_norm not in VALID_SETUP_BACKENDS:
        valid = ", ".join(VALID_SETUP_BACKENDS)
        typer.echo(f"Error: invalid --backend '{backend}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    if quant.strip().upper() not in {q.upper() for q in VALID_QUANTS}:
        valid = ", ".join(VALID_QUANTS)
        typer.echo(f"Error: invalid --quant '{quant}'. Expected one of: {valid}.", err=True)
        raise typer.Exit(code=2)

    tokens = [tok.strip().lower() for tok in agent.split(",") if tok.strip()]
    invalid_agents = [tok for tok in tokens if tok not in VALID_SETUP_AGENTS]
    if not tokens or invalid_agents or ("skip" in tokens and len(tokens) > 1):
        valid = ", ".join(VALID_SETUP_AGENTS)
        bad = ", ".join(invalid_agents) if invalid_agents else repr(agent)
        typer.echo(f"Error: invalid --agent {bad}. Expected one or more of: {valid}.", err=True)
        raise typer.Exit(code=2)

    if scope_norm == "project" and workspace.exists() and not workspace.is_dir():
        typer.echo(f"Error: expected a workspace directory but got a file: {workspace}", err=True)
        raise typer.Exit(code=1)

    if config_path is not None:
        _load_cfg(config_path)

    interactive = (not non_interactive) and (not as_json)

    def _prompt(msg: str) -> str:
        typer.echo(msg, nl=False)
        return input()

    try:
        report = run_setup_wizard(
            interactive=interactive,
            agent=agent,
            scope=scope_norm,
            workspace=workspace,
            backend=backend_norm,
            quant=quant,
            with_mcp=with_mcp,
            download=download,
            dry_run=dry_run,
            force=force,
            prefer_native_plugin=native_plugin,
            calibrate=calibrate,
            models_dir=models_dir,
            base_repo=base_repo,
            config_path=config_path,
            prompt_fn=_prompt if interactive else None,
            echo_fn=typer.echo if interactive else None,
        )
    except httpx.HTTPStatusError as exc:
        typer.echo(
            f"Error: setup download failed with HTTP {exc.response.status_code} for {exc.request.url}.",
            err=True,
        )
        raise typer.Exit(code=1)
    except (FileNotFoundError, httpx.HTTPError, OSError, ValueError) as exc:
        typer.echo(f"Error: setup failed: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    elif not interactive:
        typer.echo(format_setup_report_human(report))


colab_app = typer.Typer(
    name="colab-serve",
    help=(
        "On-demand Google Colab GPU serving via `google-colab-cli` for Comet-4.1-Prelude (PRL) and "
        "Comet-4.1-Fugue (PRB/PRX) — zero local GPU or local weights required (downloads Stylus "
        "v5.5.0 GitHub Release GGUFs directly on Colab by default)."
    ),
    no_args_is_help=True,
)
app.add_typer(colab_app, name="colab-serve", rich_help_panel=PANEL_SERVING)


@colab_app.command("start")
def colab_serve_start_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = DEFAULT_COLAB_SESSION,
    gpu: Annotated[str, typer.Option("--gpu", "-g", help="Colab GPU: T4 (~1.3 CU/hr) | L4 (~2.7 CU/hr) | A100 | G4.")] = DEFAULT_COLAB_GPU,
    quant: Annotated[str, typer.Option("--quant", "-q", help="Base GGUF quantization: Q4_K_M | IQ4_XS | Q3_K_M.")] = "Q4_K_M",
    base_repo: Annotated[str, typer.Option("--base-repo", help="Hugging Face repo for google/gemma-4-12B Base GGUF.")] = DEFAULT_BASE_GGUF_REPO,
    local_port: Annotated[int, typer.Option("--local-port", help="Local port for SSH / exec_bridge tunnel (8080 matches styles.yaml).")] = DEFAULT_LOCAL_PORT,
    remote_port: Annotated[int, typer.Option("--remote-port", help="Remote port on Colab (18080 avoids Colab proxy on 8080).")] = DEFAULT_REMOTE_PORT,
    ctx_size: Annotated[int, typer.Option("--ctx-size", help="Total context size across parallel slots.")] = 4096,
    parallel: Annotated[int, typer.Option("--parallel", help="Concurrent Best-of-N slots.")] = 4,
    prl_lora: Annotated[Optional[Path], typer.Option("--prl-lora", help="Custom local PRL LoRA GGUF to upload (omit to download official Comet-4.1-Prelude Release GGUF directly on Colab).")] = None,
    prb_lora: Annotated[Optional[Path], typer.Option("--prb-lora", help="Custom local PRB/PRX LoRA GGUF to upload (omit to download official Comet-4.1-Fugue Release GGUF directly on Colab).")] = None,
    prl_url: Annotated[Optional[str], typer.Option("--prl-url", help="Direct URL to fetch PRL LoRA on Colab (defaults to Stylus v5.5.0 GitHub Release unless --prl-lora is passed).")] = None,
    prb_url: Annotated[Optional[str], typer.Option("--prb-url", help="Direct URL to fetch PRB/PRX LoRA on Colab (defaults to Stylus v5.5.0 GitHub Release unless --prb-lora is passed).")] = None,
    shell: Annotated[str, typer.Option("--shell", help="Shell syntax for tunnel command: auto | posix | powershell.")] = "auto",
    config_path: Annotated[Optional[Path], typer.Option("--config", "-c", help="Path to styles.yaml config.")] = None,
    as_json: Annotated[bool, typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary.")] = True,
) -> None:
    """Start or reuse a Colab GPU runtime and boot multi-LoRA `llama-server` (Comet-4.1-Prelude + Comet-4.1-Fugue; downloads v5.5.0 Release GGUFs directly on Colab by default)."""
    cfg = _load_cfg(config_path)
    try:
        res = start_colab_server(
            cfg,
            session=session,
            gpu=gpu,
            quant=quant,
            base_repo=base_repo,
            remote_port=remote_port,
            local_port=local_port,
            ctx_size=ctx_size,
            parallel=parallel,
            prl_lora_path=prl_lora,
            prb_lora_path=prb_lora,
            prl_url=prl_url,
            prb_url=prb_url,
            shell=shell,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    if as_json:
        typer.echo(json.dumps(res, indent=2, ensure_ascii=False))
        return
    typer.echo(f"Colab session '{res['session']}' ({res['gpu']}, {res['quant']}) READY on remote :{res['remote_port']}")
    if res.get("usage"):
        typer.echo(res["usage"])
    typer.echo(f"tunnel command:\n  {res['tunnel_command']}")
    for step in res.get("next_steps", []):
        typer.echo(f"  {step}")


@colab_app.command("cmd")
def colab_serve_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = DEFAULT_COLAB_SESSION,
    local_port: Annotated[int, typer.Option("--local-port", help="Local bind port.")] = DEFAULT_LOCAL_PORT,
    remote_port: Annotated[int, typer.Option("--remote-port", help="Remote llama-server port on Colab.")] = DEFAULT_REMOTE_PORT,
    identity: Annotated[Optional[str], typer.Option("--identity", "-i", help="Optional SSH key path.")] = None,
    shell: Annotated[str, typer.Option("--shell", help="Shell syntax: auto | posix | powershell.")] = "auto",
) -> None:
    """Print the cross-platform OpenSSH port-forward command (`colab ssh --proxy-mode`) without running it."""
    try:
        cmd_str = format_colab_tunnel_shell(
            session=session,
            local_port=local_port,
            remote_port=remote_port,
            identity=identity,
            shell=shell,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2)
    typer.echo(cmd_str)


@colab_app.command("tunnel")
def colab_serve_tunnel_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = DEFAULT_COLAB_SESSION,
    local_port: Annotated[int, typer.Option("--local-port", help="Local bind port (8080 matches styles.yaml).")] = DEFAULT_LOCAL_PORT,
    remote_port: Annotated[int, typer.Option("--remote-port", help="Remote llama-server port on Colab.")] = DEFAULT_REMOTE_PORT,
    transport: Annotated[
        str,
        typer.Option(
            "--transport",
            "-t",
            help="Tunnel transport: auto (SSH with exec_bridge fallback) | ssh | exec_bridge.",
        ),
    ] = "auto",
    identity: Annotated[Optional[str], typer.Option("--identity", "-i", help="Optional SSH key path.")] = None,
) -> None:
    """Open the private foreground tunnel forwarding Colab `127.0.0.1:18080` to local `http://127.0.0.1:8080`."""
    transport_norm = transport.strip().lower()
    if transport_norm not in ("auto", "ssh", "exec_bridge"):
        typer.echo(
            f"Error: invalid --transport '{transport}'. Expected one of: auto, ssh, exec_bridge.",
            err=True,
        )
        raise typer.Exit(code=2)

    run_tunnel = getattr(asr_colab, "run_colab_tunnel", None)
    if callable(run_tunnel):
        typer.echo(
            f"Forwarding Colab session '{session}' (127.0.0.1:{remote_port}) -> "
            f"http://127.0.0.1:{local_port} [transport={transport_norm}] (Ctrl+C to close tunnel)..."
        )
        try:
            rc = run_tunnel(
                session=session,
                local_port=local_port,
                remote_port=remote_port,
                transport=transport_norm,
                identity=identity,
            )
        except KeyboardInterrupt:
            return
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2)
        except (RuntimeError, OSError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1)
        if rc != 0:
            raise typer.Exit(code=rc)
        return

    colab_bin = detect_colab_cli()
    if colab_bin is None:
        typer.echo(
            "Error: `colab` CLI not found on PATH. Install with `uv tool install --with keyrings.alt google-colab-cli`.",
            err=True,
        )
        raise typer.Exit(code=1)
    cmd = build_colab_tunnel_command(
        session=session,
        local_port=local_port,
        remote_port=remote_port,
        colab_bin=colab_bin,
        identity=identity,
        shell="auto",
    )
    typer.echo(
        f"Forwarding Colab session '{session}' (127.0.0.1:{remote_port}) -> http://127.0.0.1:{local_port} (Ctrl+C to close tunnel)..."
    )
    try:
        proc = subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        return
    except OSError as exc:
        typer.echo(f"Error: failed to launch ssh tunnel: {exc}", err=True)
        raise typer.Exit(code=1)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@colab_app.command("status")
def colab_serve_status_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name.")] = DEFAULT_COLAB_SESSION,
    local_port: Annotated[int, typer.Option("--local-port", help="Local forwarded tunnel port to probe.")] = DEFAULT_LOCAL_PORT,
    remote_port: Annotated[int, typer.Option("--remote-port", help="Remote llama-server port on Colab.")] = DEFAULT_REMOTE_PORT,
    as_json: Annotated[bool, typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary.")] = True,
) -> None:
    """Inspect Colab session state, compute-unit burn rate, remote `llama-server` health/LoRAs, and local tunnel reachability."""
    st = status_colab_server(session=session, remote_port=remote_port, local_port=local_port)
    if as_json:
        typer.echo(json.dumps(st.to_dict(), indent=2, ensure_ascii=False))
        return
    typer.echo(f"session: {st.session} ({'active' if st.session_active else 'stopped'})")
    typer.echo(f"remote llama-server (:{st.remote_port}): {'healthy' if st.remote_healthy else 'not ready'} ({len(st.remote_lora_adapters)} LoRA(s))")
    typer.echo(f"local tunnel (http://127.0.0.1:{st.local_port}): {'reachable' if st.local_tunnel_reachable else 'closed'}")
    if st.usage_summary:
        typer.echo(st.usage_summary)
    for note in st.notes:
        typer.echo(f"  - {note}")


@colab_app.command("stop")
def colab_serve_stop_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name to stop.")] = DEFAULT_COLAB_SESSION,
    as_json: Annotated[bool, typer.Option("--json/--no-json", help="Emit JSON report (default) or concise human-readable summary.")] = True,
) -> None:
    """Stop the Colab GPU session immediately (0.00 CU/hr) so no compute units are wasted."""
    try:
        res = stop_colab_server(session=session)
    except (RuntimeError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps(res, indent=2, ensure_ascii=False))
        return
    typer.echo(f"session '{res['session']}': {'stopped' if res['stopped'] else 'stop failed'}")
    if res.get("stop_output"):
        typer.echo(res["stop_output"])
    if res.get("usage"):
        typer.echo(res["usage"])


# ---------------------------------------------------------------------------
# Panel 4: LaTeX & PhysAnchor Utilities
# ---------------------------------------------------------------------------


@app.command(rich_help_panel=PANEL_UTILS)
def mask(
    input_file: Annotated[
        Optional[Path],
        typer.Argument(help="Input skeleton or .tex/Markdown file (omit or '-' for stdin)."),
    ] = None,
    mask_numbers: Annotated[
        bool,
        typer.Option("--mask-numbers/--no-mask-numbers", help="Replace numbers and units with <NUM_k> placeholders."),
    ] = True,
    preserve_comments: Annotated[
        bool,
        typer.Option("--preserve-comments/--strip-comments", help="Preserve LaTeX % comments as placeholders instead of stripping."),
    ] = True,
) -> None:
    """Mask LaTeX math, citations, references, macros, and numbers into deterministic placeholders."""
    text, _ = extract_skeleton_weights(_read_text(input_file), drop_cut_candidates=False)
    res = mask_text(text, mask_numbers=mask_numbers, preserve_comments=preserve_comments)
    typer.echo(
        json.dumps(
            {
                "masked": res.masked,
                "mapping": res.mapping,
                "counts": res.counts,
                "total_placeholders": res.total_placeholders,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


@app.command(rich_help_panel=PANEL_UTILS)
def unmask(
    payload_file: Annotated[
        Optional[Path],
        typer.Argument(help="JSON file with 'masked' and 'mapping' from `stylus mask` (omit or '-' for stdin)."),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option("--strict/--no-strict", help="Fail if any placeholder is missing or unknown."),
    ] = True,
) -> None:
    """Losslessly restore placeholders back to LaTeX/Markdown from a `stylus mask` JSON payload."""
    raw = _read_text(payload_file)
    try:
        data = json.loads(raw)
        restored = unmask_text(data["masked"], data["mapping"], strict=strict)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        typer.echo(f"Unmask failed: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(restored, nl=False)


@app.command("from-physanchor", rich_help_panel=PANEL_UTILS)
def from_physanchor_cmd(
    toml_path: Annotated[Path, typer.Argument(help="Path to physanchor.toml deductive ledger.")],
    nodes: Annotated[
        Optional[str],
        typer.Option("--nodes", "-n", help="Comma-separated PhysAnchor node IDs (default: core claims)."),
    ] = None,
    role: Annotated[
        str,
        typer.Option("--role", "-r", help="Paragraph role: abstract | intro | setup | derivation | result | discussion."),
    ] = "derivation",
    transition: Annotated[
        str,
        typer.Option("--transition", "-t", help="Optional 1-line transition link from the previous paragraph."),
    ] = "",
    closure: Annotated[
        bool,
        typer.Option("--closure/--no-closure", help="Include deductive dependency closure."),
    ] = True,
    eval_json: Annotated[
        Optional[Path],
        typer.Option("--eval-json", "-e", help="Authoritative JSON from `physanchor frontier --json` or `physanchor report --json`."),
    ] = None,
    allow_refuted: Annotated[
        bool,
        typer.Option("--allow-refuted", help="Permit exporting refuted nodes with an explicit DO-NOT-DRAFT caveat."),
    ] = False,
    list_nodes: Annotated[
        bool,
        typer.Option("--list-nodes", help="List available node IDs in physanchor.toml and exit."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON metadata + skeleton instead of plain skeleton text."),
    ] = False,
) -> None:
    """Deterministically project a PhysAnchor (`physanchor.toml`) deductive subgraph into Paragraph Skeleton IR."""
    if not toml_path.exists():
        typer.echo(f"Error: physanchor manifest not found: {toml_path}", err=True)
        raise typer.Exit(code=1)
    if eval_json is not None and not eval_json.exists():
        typer.echo(f"Error: eval JSON file not found: {eval_json}", err=True)
        raise typer.Exit(code=1)
    if list_nodes:
        try:
            items = list_physanchor_nodes(toml_path)
        except (OSError, ValueError, KeyError) as exc:
            typer.echo(f"Error: failed to read physanchor manifest ({toml_path}): {exc}", err=True)
            raise typer.Exit(code=1)
        if as_json:
            typer.echo(json.dumps(items, indent=2, ensure_ascii=False))
        else:
            for it in items:
                lbl = f" [{it['label']}]" if it["label"] else ""
                typer.echo(f"{it['id']:16s} ({it['type']:10s}){lbl}  {it['preview']}")
        return

    node_list = [x.strip() for x in nodes.split(",") if x.strip()] if nodes else None
    try:
        res = export_physanchor_skeleton(
            toml_path,
            node_ids=node_list,
            include_closure=closure,
            role=role,
            transition=transition,
            eval_json=eval_json,
            allow_refuted=allow_refuted,
        )
    except RefutedNodeError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=4)
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        typer.echo(f"Error: failed to export physanchor skeleton: {exc}", err=True)
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps(res.__dict__, indent=2, ensure_ascii=False))
    else:
        typer.echo(res.skeleton_text)


# ---------------------------------------------------------------------------
# Panel 5: Corpus & Training Tools
# ---------------------------------------------------------------------------


@app.command("harvest", rich_help_panel=PANEL_CORPUS)
def harvest_cmd(
    recipe_path: Annotated[
        Path,
        typer.Option("--recipe", "-r", help="Path to corpus_recipe.yaml."),
    ] = Path("configs/corpus_recipe.yaml"),
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", "-w", help="Project root directory containing data/."),
    ] = Path("."),
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for deterministic corpus sampling and train/eval splits."),
    ] = 42,
) -> None:
    """Harvest clean published PRL and PRB/PRX `.tex` paragraphs from arXiv + local pool and export `01_to_aiize`."""
    if not recipe_path.exists():
        typer.echo(f"Error: recipe file not found: {recipe_path}", err=True)
        raise typer.Exit(code=1)
    if recipe_path.is_dir():
        typer.echo(f"Error: expected a recipe file but got a directory: {recipe_path}", err=True)
        raise typer.Exit(code=1)
    try:
        stats = harvest_corpus(recipe_path, work_dir, seed=seed)
    except (FileNotFoundError, OSError, yaml.YAMLError, ValueError) as exc:
        typer.echo(f"Error: harvest failed: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(stats, indent=2, ensure_ascii=False))


@app.command("export-aiize", rich_help_panel=PANEL_CORPUS)
def export_aiize_cmd(
    human_jsonl: Annotated[Path, typer.Argument(help="Clean masked human paragraphs JSONL.")],
    out_dir: Annotated[Path, typer.Argument(help="Output directory for 01_to_aiize handoff pack.")],
) -> None:
    """Package masked human paragraphs and lossless skeleton extraction templates for corpus handoff."""
    if not human_jsonl.exists():
        typer.echo(f"Error: file not found: {human_jsonl}", err=True)
        raise typer.Exit(code=1)
    if human_jsonl.is_dir():
        typer.echo(f"Error: expected a JSONL file but got a directory: {human_jsonl}", err=True)
        raise typer.Exit(code=1)
    try:
        summary = export_aiize_pack(human_jsonl, out_dir)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as exc:
        typer.echo(f"Error: export-aiize failed: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@app.command("gate-aiized", rich_help_panel=PANEL_CORPUS)
def gate_aiized_cmd(
    aiized_jsonl: Annotated[Path, typer.Argument(help="Extracted skeleton pairs JSONL from 02_aiized_raw.")],
    out_dir: Annotated[Path, typer.Argument(help="Output directory for gated SFT-ready JSONL.")],
    config_path: Annotated[Optional[Path], typer.Option("--config", "-c", help="Path to styles.yaml config.")] = None,
) -> None:
    """Run deterministic admission gate on `(skeleton_masked, human_masked)` pairs and emit SFT-ready JSONL."""
    if not aiized_jsonl.exists():
        typer.echo(f"Error: file not found: {aiized_jsonl}", err=True)
        raise typer.Exit(code=1)
    if aiized_jsonl.is_dir():
        typer.echo(f"Error: expected a JSONL file but got a directory: {aiized_jsonl}", err=True)
        raise typer.Exit(code=1)
    cfg = _load_cfg(config_path)
    try:
        summary = gate_aiized_jsonl(aiized_jsonl, out_dir, cfg)
    except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError) as exc:
        typer.echo(f"Error: gate-aiized failed: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
