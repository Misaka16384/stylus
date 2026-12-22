"""Thin MCP server shell (`stylus-mcp`, alias `asr-mcp`) wrapping the deterministic Stylus pipeline.

Zero duplicated business logic: delegates directly to `asr.env`, `asr.audit`,
`asr.build_check`, `asr.physanchor`, `asr.pipeline`, `asr.masker`, `asr.validator`,
`asr.mentor_lint`, `asr.scanner`, `asr.pdf_render`, and `asr.config`, powered by
Comet-4.1-Prelude (PRL) and Comet-4.1-Fugue (PRB/PRX). Requires optional dependency
group `.[mcp]`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
import os
from pathlib import Path
from typing import NoReturn

import httpx
import yaml

from asr import __version__
from asr.audit import (
    _canonicalize_masked_pair,
    _compare_entities,
    _extract_entities_from_mask,
    _extract_entity_bounds_from_raw,
    audit_draft,
    check_skeleton_drift,
)
from asr.build_check import SUPPORTED_ENGINES, check_latex_build as _check_latex_build
from asr.config import load_config, resolve_default_config_path
from asr.env import detect_environment as _detect_environment
from asr.masker import extract_placeholders, mask_text
from asr.mentor_lint import VALID_LINT_PROFILES, lint_physics_prose
from asr.pdf_render import render_pdf_pages
from asr.physanchor import RefutedNodeError, export_physanchor_skeleton
from asr.pipeline import BatchDraftItem, draft_batch, draft_paragraph, redraft_paragraph
from asr.postprocess import extract_skeleton_weights
from asr.rules import (
    PaperContext,
    ProjectRules,
    load_paper_context,
    load_project_rules,
    merge_rules_and_context,
    save_paper_context,
)
from asr.scanner import scan_paper
from asr.validator import validate_candidate


def _normalize_text_input(text: str) -> str:
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _split_lint_symbols(
    loaded_rules: ProjectRules | None,
    loaded_ctx: PaperContext | None,
) -> tuple[set[str] | None, set[str] | None]:
    """Separate manuscript `defined_symbols` (`prior_symbols`) from static whitelist `known_symbols` (`exempt_symbols`)."""
    prior_syms = (
        {s.strip() for s in loaded_ctx.defined_symbols if s and s.strip()}
        if loaded_ctx is not None and loaded_ctx.defined_symbols
        else None
    )
    if loaded_rules is not None:
        exempt_syms: set[str] | None = {
            s.strip() for s in loaded_rules.known_symbols if s and s.strip()
        }
    elif loaded_ctx is not None:
        exempt_syms = set()
    else:
        exempt_syms = None
    return prior_syms, exempt_syms


def _merge_forbidden_terms(
    explicit: list[str] | None,
    loaded_rules: ProjectRules | None,
    loaded_ctx: PaperContext | None,
) -> list[str] | None:
    """Merge explicit `forbidden_terms` with `banned_phrases` and deprecated/rephrase keys from rules/context."""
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


def _resolve_tool_error_cls() -> type[Exception]:
    """Resolve `ToolError` on mcp 2.x / 1.x so MCP clients receive actionable messages."""
    for mod_name in ("mcp.server.mcpserver.exceptions", "mcp.server.fastmcp.exceptions"):
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, "ToolError", None)
            if isinstance(cls, type) and issubclass(cls, Exception):
                return cls
        except ImportError:
            continue
    return RuntimeError


def build_mcp_server(config_path: Path | None = None):
    """Instantiate the Stylus MCP server exposing all 13 tools (supports mcp 2.x MCPServer and 1.x FastMCP)."""
    resolved_config_path = config_path or resolve_default_config_path()
    cfg = load_config(resolved_config_path)

    try:
        from mcp.server.mcpserver import MCPServer as _ServerCls  # mcp >= 2.0
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as _ServerCls  # mcp 1.x
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'mcp' is not installed. Run `uv sync --extra mcp`."
            ) from exc

    tool_error_cls = _resolve_tool_error_cls()

    def _fail(message: str) -> NoReturn:
        raise tool_error_cls(message)

    def _get_style(style: str):
        try:
            return cfg.get_style(style)
        except KeyError as exc:
            msg = exc.args[0] if exc.args else str(exc)
            _fail(msg)

    def _load_rules_ctx(
        rules_path: str | None,
        context_path: str | None,
    ) -> tuple[ProjectRules | None, PaperContext | None]:
        loaded_rules: ProjectRules | None = None
        loaded_ctx: PaperContext | None = None
        if context_path:
            p_ctx = Path(context_path)
            if not p_ctx.is_file():
                _fail(f"Paper context JSON not found: {context_path}")
            try:
                loaded_ctx = load_paper_context(p_ctx)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                _fail(f"Invalid paper context file ({context_path}): {exc}")
        if rules_path:
            p_rules = Path(rules_path)
            if not p_rules.is_file():
                _fail(f"Project rules YAML not found: {rules_path}")
            try:
                loaded_rules = load_project_rules(p_rules)
            except (OSError, yaml.YAMLError, ValueError) as exc:
                _fail(f"Invalid project rules file ({rules_path}): {exc}")
        return loaded_rules, loaded_ctx

    server_kwargs: dict[str, str] = {}
    init_params = inspect.signature(_ServerCls.__init__).parameters
    if "instructions" in init_params:
        server_kwargs["instructions"] = (
            f"Stylus v{__version__} MCP server (13 deterministic tools) powered by Comet-4.1-Prelude (PRL) and "
            "Comet-4.1-Fugue (PRB/PRX). Run Phase 1 whole-manuscript review across Main+Appendix+SM "
            "(detect_environment, list_styles, scan_latex_paper, render_pdf_for_visual_review, "
            "check_latex_build) and Phase 1.5 physics causality/register cleanup before Phase 2 "
            "Fidelity-Tiered Style-First drafting (physanchor_to_skeleton, check_skeleton_draft, "
            "draft_latex_paragraph, redraft_latex_paragraph, draft_latex_batch, validate_latex_draft, "
            "audit_latex_rewrite, mentor_lint_draft). Pick strictly from Tier-0 zero-drift candidates; "
            "NEVER stuff dropped premises into manual (...) parentheses—call redraft_latex_paragraph "
            "with missing_premises and forbidden_terms instead, or use draft_latex_batch with "
            "adaptive_waves=True for multi-paragraph sections and Supplemental Material."
        )
    if "version" in init_params:
        server_kwargs["version"] = __version__
    mcp = _ServerCls("stylus", **server_kwargs)

    @mcp.tool()
    async def detect_environment(
        workspace_dir: str = ".",
        check_server: bool = True,
        check_updates: bool | None = None,
    ) -> str:
        """Detect Stylus workspace mode (`draft_only` | `physanchor_static` | `physanchor_full`), `.asr-rules.yaml`, PDF renderer, Comet inference server status, and 24h-cached Stylus release updates."""
        ws = Path(workspace_dir)
        if not ws.exists():
            _fail(f"Workspace path not found: {workspace_dir}")
        try:
            report = await asyncio.to_thread(
                _detect_environment,
                workspace_dir,
                config_path=resolved_config_path,
                check_server=check_server,
                check_updates=check_updates,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            _fail(f"Failed to detect environment: {exc}")
        return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def list_styles() -> str:
        """List configured Stylus journal style profiles (`prl` / Comet-4.1-Prelude, `prb_prx` / Comet-4.1-Fugue) and LoRA metadata."""
        return json.dumps(
            {
                name: {
                    "display_name": p.display_name,
                    "description": p.description,
                    "lora_id": p.lora_id,
                    "default_n": p.sampling.n,
                }
                for name, p in cfg.styles.items()
            },
            indent=2,
            ensure_ascii=False,
        )

    @mcp.tool()
    async def scan_latex_paper(
        main_tex: str,
        sm_tex: str | None = None,
        rules_path: str | None = None,
        export_context: str | None = None,
        profile: str = "auto",
        main_symbol_decay_words: int | None = None,
        main_symbol_decay_sections: int | None = None,
        sm_symbol_decay_words: int | None = None,
    ) -> str:
        """Deterministically scan a multi-file LaTeX manuscript across Layers A (symbols/acronyms/jargon), B (narrative structure & SM), and C (figure captions & visual review readiness)."""
        if (profile or "").strip().lower() not in VALID_LINT_PROFILES:
            _fail(
                f"Invalid profile '{profile}'. Expected one of: auto, prl_main, sm_appendix."
            )
        for param_name, param_val in (
            ("main_symbol_decay_words", main_symbol_decay_words),
            ("main_symbol_decay_sections", main_symbol_decay_sections),
            ("sm_symbol_decay_words", sm_symbol_decay_words),
        ):
            if param_val is not None:
                if isinstance(param_val, bool) or not isinstance(param_val, int) or param_val < 1:
                    _fail(f"{param_name} must be an integer >= 1, got {param_val!r}.")
        p_main = Path(main_tex)
        if not p_main.is_file():
            _fail(f"Main LaTeX file not found: {main_tex}")
        if sm_tex and not Path(sm_tex).is_file():
            _fail(f"Supplemental Material LaTeX file not found: {sm_tex}")
        if rules_path and not Path(rules_path).is_file():
            _fail(f"Project rules YAML not found: {rules_path}")
        try:
            report, effective_rules = await asyncio.to_thread(
                scan_paper,
                p_main,
                sm_tex=sm_tex,
                rules_path=rules_path,
                profile=profile,
                main_symbol_decay_words=main_symbol_decay_words,
                main_symbol_decay_sections=main_symbol_decay_sections,
                sm_symbol_decay_words=sm_symbol_decay_words,
            )
            payload = report.to_dict()
            if export_context:
                ctx = report.build_paper_context(effective_rules)
                saved = await asyncio.to_thread(save_paper_context, ctx, export_context)
                payload["exported_context_path"] = str(saved.resolve())
        except (FileNotFoundError, OSError, yaml.YAMLError, ValueError, RuntimeError) as exc:
            _fail(f"Failed to scan LaTeX paper: {exc}")
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def render_pdf_for_visual_review(
        pdf_path: str,
        out_dir: str,
        pages: str | None = None,
        dpi: int = 150,
        max_pages: int = 20,
        extract_text: bool = True,
    ) -> str:
        """Render compiled PDF pages to PNG images for multimodal layout, Layer V1/V2 visual architecture, and figure readability review (pure scientific readability only)."""
        p_pdf = Path(pdf_path)
        if not p_pdf.is_file():
            _fail(f"PDF file not found: {pdf_path}")
        try:
            res = await asyncio.to_thread(
                render_pdf_pages,
                p_pdf,
                out_dir,
                pages=pages,
                dpi=dpi,
                max_pages=max_pages,
                extract_text=extract_text,
            )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            _fail(f"Failed to render PDF pages: {exc}")
        return json.dumps(res.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def physanchor_to_skeleton(
        toml_path: str,
        node_ids: list[str] | None = None,
        role: str = "derivation",
        transition: str = "",
        include_closure: bool = True,
        eval_json: str | None = None,
        allow_refuted: bool = False,
    ) -> str:
        """Deterministically project a PhysAnchor (`physanchor.toml`) deductive subgraph into Paragraph Skeleton IR."""
        p_toml = Path(toml_path)
        if not p_toml.exists():
            _fail(f"PhysAnchor manifest not found: {toml_path}")
        p_eval = Path(eval_json) if eval_json else None
        if p_eval is not None and not p_eval.exists():
            _fail(f"PhysAnchor eval JSON not found: {eval_json}")
        try:
            res = export_physanchor_skeleton(
                p_toml,
                node_ids=node_ids,
                include_closure=include_closure,
                role=role,
                transition=_normalize_text_input(transition),
                eval_json=p_eval,
                allow_refuted=allow_refuted,
            )
        except RefutedNodeError as exc:
            _fail(f"Blocked REFUTED PhysAnchor node: {exc}")
        except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
            _fail(f"Failed to export PhysAnchor skeleton: {exc}")
        return json.dumps(res.__dict__, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def check_skeleton_draft(
        original: str,
        skeleton: str,
        variant: str = "auto",
        context_path: str | None = None,
        rules_path: str | None = None,
        profile: str = "prl_main",
        strict_density: bool = False,
        strict_alerts: bool = False,
    ) -> str:
        """Deterministically check Step-1 drift (Original Draft -> Paragraph Skeleton IR), pre-draft density overload, citation/ref binding, and vague input phrases before drafting."""
        if variant not in {"auto", "physanchor_ir", "plain_bullets"}:
            _fail(
                f"Invalid variant '{variant}'. Expected one of: auto, physanchor_ir, plain_bullets."
            )
        if (profile or "").strip().lower() not in VALID_LINT_PROFILES:
            _fail(
                f"Invalid profile '{profile}'. Expected one of: auto, prl_main, sm_appendix."
            )
        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        report = check_skeleton_drift(
            _normalize_text_input(original),
            _normalize_text_input(skeleton),
            variant=variant,
            rules=loaded_rules,
            context=loaded_ctx,
            profile=profile,
            strict_density=strict_density,
            strict_alerts=strict_alerts,
        )
        return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def draft_latex_paragraph(
        skeleton: str,
        style: str = "prl",
        n: int = 4,
        seed: int = 42,
        context_path: str | None = None,
        rules_path: str | None = None,
        selection_mode: str = "style_first",
        mix: str | None = None,
        locked_terms: list[str] | None = None,
        top_k: int | None = None,
        original: str | None = None,
        must_preserve: list[str] | None = None,
        forbidden_terms: list[str] | None = None,
        max_words: int | None = None,
        adaptive_waves: bool = False,
        auto_redraft: bool = True,
        auto_lock_premises: bool = True,
        prev_paragraph: str | None = None,
    ) -> str:
        """Draft one journal-style LaTeX paragraph with Comet-4.1-Prelude (PRL) or Comet-4.1-Fugue (PRB/PRX) from Paragraph Skeleton IR.

        Returns structured JSON with fidelity-tiered (`fidelity_tier` 0/1/2), losslessly unmasked
        candidates ranked by `(fidelity_tier, style_penalty, ...)`, drift alerts, repairability
        metadata, and epistemic warnings. Supports optional `prev_paragraph` (inert-masked trailing
        1–2 sentences injected as `### PREV_END` for Comet 4.0 cross-paragraph continuity, guarded
        against inert token leaks and verbatim 5-gram `prev_bleed`). Automatically forwards
        `banned_phrases` and `approved_rephrases` keys from `context_path`/`rules_path` into
        `forbidden_terms`, locks mandatory premises (`auto_lock_premises=True`), and triggers 1
        guided premise-inlining redraft (`auto_redraft=True`) if round 1 yields zero Tier-0
        candidates. Pick strictly from Tier-0 candidates and NEVER stuff dropped premises into
        manual `(...)` parentheses.
        """
        _get_style(style)
        if top_k is not None and top_k < 1:
            _fail(f"top_k must be >= 1, got {top_k}.")
        if max_words is not None and max_words < 1:
            _fail(f"max_words must be >= 1, got {max_words}.")
        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        norm_skel, _ = extract_skeleton_weights(
            _normalize_text_input(skeleton), drop_cut_candidates=False
        )
        norm_orig = _normalize_text_input(original) if original is not None else None
        norm_prev = _normalize_text_input(prev_paragraph) if prev_paragraph else None
        eff_forbidden = _merge_forbidden_terms(forbidden_terms, loaded_rules, loaded_ctx)
        eff_rules_for_draft: ProjectRules | None = None
        if loaded_rules is not None or loaded_ctx is not None:
            eff_rules_for_draft, _, _ = merge_rules_and_context(
                rules=loaded_rules,
                context=loaded_ctx,
            )
        try:
            resp = await draft_paragraph(
                norm_skel,
                style,
                cfg,
                n=n,
                base_seed=seed,
                locked_terms=locked_terms,
                selection_mode=selection_mode,
                mix=mix,
                top_k=top_k,
                original=norm_orig,
                must_preserve=must_preserve,
                auto_lock_premises=auto_lock_premises,
                forbidden_terms=eff_forbidden,
                max_words=max_words,
                adaptive_waves=adaptive_waves,
                auto_redraft=auto_redraft,
                prev_paragraph=norm_prev,
                rules=eff_rules_for_draft,
            )
        except httpx.ConnectError:
            _fail(
                f"Could not connect to inference server at {cfg.serving.base_url}. "
                "Start llama-server (`stylus serve-cmd` / `asr serve-cmd`) or check serving.base_url in styles.yaml."
            )
        except httpx.TimeoutException:
            _fail(
                f"Inference server at {cfg.serving.base_url} timed out after "
                f"{cfg.serving.timeout_seconds:g}s."
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:240]
            _fail(
                f"Inference server at {cfg.serving.base_url} returned HTTP "
                f"{exc.response.status_code}" + (f": {detail}" if detail else ".")
            )
        except KeyError as exc:
            msg = exc.args[0] if exc.args else str(exc)
            _fail(msg)
        except (RuntimeError, ValueError) as exc:
            _fail(str(exc))
        payload = resp.to_dict()
        if (loaded_rules is not None or loaded_ctx is not None) and resp.best_text:
            eff_rules, eff_acronyms, _ = merge_rules_and_context(rules=loaded_rules, context=loaded_ctx)
            prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
            payload["context_lint"] = lint_physics_prose(
                resp.best_text,
                is_raw_latex=True,
                known_acronyms=eff_acronyms or None,
                rules=eff_rules,
                prior_symbols=prior_syms,
                exempt_symbols=exempt_syms,
            ).to_dict()
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def redraft_latex_paragraph(
        skeleton: str,
        missing_premises: list[str],
        style: str = "prl",
        original: str | None = None,
        forbidden_terms: list[str] | None = None,
        locked_terms: list[str] | None = None,
        max_words: int | None = None,
        n: int = 4,
        seed: int = 1042,
        mix: str | None = None,
        top_k: int | None = None,
        context_path: str | None = None,
        rules_path: str | None = None,
        prev_paragraph: str | None = None,
    ) -> str:
        """Guided premise-preserving redraft (回炉重排) — re-flows a paragraph natively through Comet 4.0 with missing premises inlined into `[POINTS]` (and optional `### PREV_END` continuity) instead of stuffing manual `(...)` parenthetical patches."""
        _get_style(style)
        if n < 1:
            _fail(f"n must be >= 1, got {n}.")
        if top_k is not None and top_k < 1:
            _fail(f"top_k must be >= 1, got {top_k}.")
        if max_words is not None and max_words < 1:
            _fail(f"max_words must be >= 1, got {max_words}.")
        clean_missing = [p.strip() for p in (missing_premises or []) if isinstance(p, str) and p.strip()]
        if not clean_missing:
            _fail("missing_premises must contain at least one non-empty premise.")
        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        norm_skel, _ = extract_skeleton_weights(
            _normalize_text_input(skeleton), drop_cut_candidates=False
        )
        norm_orig = _normalize_text_input(original) if original is not None else None
        norm_prev = _normalize_text_input(prev_paragraph) if prev_paragraph else None
        eff_forbidden = _merge_forbidden_terms(forbidden_terms, loaded_rules, loaded_ctx)
        eff_rules_for_redraft: ProjectRules | None = None
        if loaded_rules is not None or loaded_ctx is not None:
            eff_rules_for_redraft, _, _ = merge_rules_and_context(
                rules=loaded_rules,
                context=loaded_ctx,
            )
        try:
            resp = await redraft_paragraph(
                norm_skel,
                style,
                cfg,
                missing_premises=clean_missing,
                original=norm_orig,
                forbidden_terms=eff_forbidden,
                locked_terms=locked_terms,
                max_words=max_words,
                n=n,
                base_seed=seed,
                mix=mix,
                top_k=top_k,
                prev_paragraph=norm_prev,
                rules=eff_rules_for_redraft,
            )
        except httpx.ConnectError:
            _fail(
                f"Could not connect to inference server at {cfg.serving.base_url}. "
                "Start llama-server (`stylus serve-cmd` / `asr serve-cmd`) or check serving.base_url in styles.yaml."
            )
        except httpx.TimeoutException:
            _fail(
                f"Inference server at {cfg.serving.base_url} timed out after "
                f"{cfg.serving.timeout_seconds:g}s."
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:240]
            _fail(
                f"Inference server at {cfg.serving.base_url} returned HTTP "
                f"{exc.response.status_code}" + (f": {detail}" if detail else ".")
            )
        except KeyError as exc:
            msg = exc.args[0] if exc.args else str(exc)
            _fail(msg)
        except (RuntimeError, ValueError) as exc:
            _fail(str(exc))
        payload = resp.to_dict()
        if (loaded_rules is not None or loaded_ctx is not None) and resp.best_text:
            eff_rules, eff_acronyms, _ = merge_rules_and_context(rules=loaded_rules, context=loaded_ctx)
            prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
            payload["context_lint"] = lint_physics_prose(
                resp.best_text,
                is_raw_latex=True,
                known_acronyms=eff_acronyms or None,
                rules=eff_rules,
                prior_symbols=prior_syms,
                exempt_symbols=exempt_syms,
            ).to_dict()
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def draft_latex_batch(
        items: list[dict],
        style: str = "prb_prx",
        n: int = 4,
        seed: int = 42,
        concurrency: int | None = None,
        adaptive_waves: bool = True,
        wave_size: int = 2,
        auto_redraft: bool = True,
        context_path: str | None = None,
        rules_path: str | None = None,
    ) -> str:
        """Bounded-concurrency batch drafting for multi-paragraph sections / SM on 8 GB single GPUs with adaptive wave early-stop and dynamic `n_predict`."""
        _get_style(style)
        if n < 1:
            _fail(f"n must be >= 1, got {n}.")
        if wave_size < 1:
            _fail(f"wave_size must be >= 1, got {wave_size}.")
        if concurrency is not None and concurrency < 1:
            _fail(f"concurrency must be >= 1, got {concurrency}.")
        if not isinstance(items, list) or not items:
            _fail("items must be a non-empty list of batch item objects.")

        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        eff_forbidden = _merge_forbidden_terms(None, loaded_rules, loaded_ctx)
        eff_rules_for_batch: ProjectRules | None = None
        if loaded_rules is not None or loaded_ctx is not None:
            eff_rules_for_batch, _, _ = merge_rules_and_context(
                rules=loaded_rules,
                context=loaded_ctx,
            )

        batch_items: list[BatchDraftItem] = []
        for idx, raw in enumerate(items):
            if not isinstance(raw, dict):
                _fail(f"items[{idx}] must be a JSON object with a 'skeleton' field.")
            raw_skel = raw.get("skeleton")
            if not isinstance(raw_skel, str) or not raw_skel.strip():
                _fail(f"items[{idx}] is missing a non-empty 'skeleton' string.")
            item_id = str(raw.get("item_id") or f"item_{idx + 1}")
            item_style = raw.get("style")
            if item_style is not None:
                if not isinstance(item_style, str) or not item_style.strip():
                    _fail(f"items[{idx}].style must be a non-empty string if provided.")
                _get_style(item_style)
            item_orig = raw.get("original")
            if item_orig is not None and not isinstance(item_orig, str):
                _fail(f"items[{idx}].original must be a string if provided.")
            item_prev = raw.get("prev_paragraph")
            if item_prev is not None and not isinstance(item_prev, str):
                _fail(f"items[{idx}].prev_paragraph must be a string if provided.")
            item_max_words = raw.get("max_words")
            if item_max_words is not None:
                if isinstance(item_max_words, bool) or not isinstance(item_max_words, int) or item_max_words < 1:
                    _fail(f"items[{idx}].max_words must be a positive integer if provided.")

            def _opt_str_list(field_name: str) -> list[str] | None:
                val = raw.get(field_name)
                if val is None:
                    return None
                if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                    _fail(f"items[{idx}].{field_name} must be a list of strings if provided.")
                return [x for x in val if x.strip()] or None

            batch_items.append(
                BatchDraftItem(
                    item_id=item_id,
                    skeleton=extract_skeleton_weights(
                        _normalize_text_input(raw_skel), drop_cut_candidates=False
                    )[0],
                    original=_normalize_text_input(item_orig) if item_orig is not None else None,
                    style=item_style,
                    locked_terms=_opt_str_list("locked_terms"),
                    must_preserve=_opt_str_list("must_preserve"),
                    forbidden_terms=_opt_str_list("forbidden_terms"),
                    max_words=item_max_words,
                    prev_paragraph=_normalize_text_input(item_prev) if item_prev else None,
                )
            )

        try:
            resp = await draft_batch(
                batch_items,
                style,
                cfg,
                n=n,
                base_seed=seed,
                concurrency=concurrency,
                adaptive_waves=adaptive_waves,
                wave_size=wave_size,
                auto_redraft=auto_redraft,
                forbidden_terms=eff_forbidden,
                rules=eff_rules_for_batch,
            )
        except httpx.ConnectError:
            _fail(
                f"Could not connect to inference server at {cfg.serving.base_url}. "
                "Start llama-server (`stylus serve-cmd` / `asr serve-cmd`) or check serving.base_url in styles.yaml."
            )
        except httpx.TimeoutException:
            _fail(
                f"Inference server at {cfg.serving.base_url} timed out after "
                f"{cfg.serving.timeout_seconds:g}s."
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:240]
            _fail(
                f"Inference server at {cfg.serving.base_url} returned HTTP "
                f"{exc.response.status_code}" + (f": {detail}" if detail else ".")
            )
        except KeyError as exc:
            msg = exc.args[0] if exc.args else str(exc)
            _fail(msg)
        except (RuntimeError, ValueError) as exc:
            _fail(str(exc))

        return json.dumps(resp.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def validate_latex_draft(
        skeleton: str,
        candidate: str,
        style: str = "prl",
    ) -> str:
        """Deterministically verify LaTeX entity/placeholder conservation and epistemic redline flags."""
        profile = _get_style(style)
        norm_skel, _ = extract_skeleton_weights(
            _normalize_text_input(skeleton), drop_cut_candidates=False
        )
        norm_cand = _normalize_text_input(candidate)
        skel_m = mask_text(norm_skel, mask_numbers=True, preserve_comments=True)
        cand_m = mask_text(norm_cand, mask_numbers=True, preserve_comments=True)

        if skel_m.mapping or cand_m.mapping:
            canon_skel, canon_cand = _canonicalize_masked_pair(skel_m, cand_m)
            report = validate_candidate(canon_skel, canon_cand, config=profile.validation)
            raw_bounds = _extract_entity_bounds_from_raw(
                norm_skel,
                mask_numbers=True,
                preserve_comments=True,
            )
            if raw_bounds is not None:
                _, entity_errors = _compare_entities(
                    raw_bounds[0],
                    _extract_entities_from_mask(cand_m),
                    orig_max=raw_bounds[1],
                )
            else:
                _, entity_errors = _compare_entities(
                    _extract_entities_from_mask(skel_m),
                    _extract_entities_from_mask(cand_m),
                )
            skel_has_premasked = any(
                tok not in skel_m.mapping for tok in extract_placeholders(skel_m.masked)
            )
            cand_has_premasked = any(
                tok not in cand_m.mapping for tok in extract_placeholders(cand_m.masked)
            )
            if not skel_has_premasked and not cand_has_premasked:
                report.hard_errors = [
                    err
                    for err in report.hard_errors
                    if not err.startswith(
                        ("missing_placeholders:", "extra_or_duplicated_placeholders:")
                    )
                ]
            for err in entity_errors:
                if err not in report.hard_errors:
                    report.hard_errors.append(err)
            report.passed = len(report.hard_errors) == 0
        else:
            report = validate_candidate(skel_m.masked, cand_m.masked, config=profile.validation)

        return json.dumps(report.__dict__, indent=2, ensure_ascii=False)

    @mcp.tool()
    async def audit_latex_rewrite(
        original: str,
        candidate: str,
        skeleton: str | None = None,
        style: str = "prl",
        physanchor_toml: str | None = None,
        known_acronyms: list[str] | None = None,
        context_path: str | None = None,
        rules_path: str | None = None,
        locked_terms: list[str] | None = None,
        strict_alerts: bool = True,
        profile: str = "auto",
    ) -> str:
        """Run deterministic cross-step audit (Original Draft <-> Final Candidate) with entity conservation, locked-term checks, 15 drift alert classes (9 high-risk blockers + `DROPPED_TERM_GLOSS` author term-gloss conservation under default `strict_alerts=True` + medium advisories), `density_comparison`, `fidelity_passed` / `missing_premises`, mentor lint, context rephrases, and claim checklist."""
        if (profile or "").strip().lower() not in VALID_LINT_PROFILES:
            _fail(
                f"Invalid profile '{profile}'. Expected one of: auto, prl_main, sm_appendix."
            )
        style_profile = _get_style(style)
        p_toml = Path(physanchor_toml) if physanchor_toml else None
        if p_toml is not None and not p_toml.exists():
            _fail(f"PhysAnchor manifest not found: {physanchor_toml}")
        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        try:
            report = await asyncio.to_thread(
                audit_draft,
                _normalize_text_input(original),
                _normalize_text_input(candidate),
                skeleton_text=_normalize_text_input(skeleton) if skeleton is not None else None,
                validation_config=style_profile.validation,
                physanchor_toml=p_toml,
                known_acronyms=set(known_acronyms) if known_acronyms else None,
                rules=loaded_rules,
                context=loaded_ctx,
                locked_terms=locked_terms,
                strict_alerts=strict_alerts,
                profile=profile,
            )
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            _fail(f"Audit failed: {exc}")
        return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def mentor_lint_draft(
        text: str,
        known_acronyms: list[str] | None = None,
        context_path: str | None = None,
        rules_path: str | None = None,
        profile: str = "prl_main",
        role: str | None = None,
        is_abstract: bool = False,
    ) -> str:
        """Run advisory universal readability lints, three-track concept-density/sentence-load checks + actionable remediation, Phase 1.5 focus/scope flags, and optional `.asr-rules.yaml` checks on a physics LaTeX paragraph."""
        if (profile or "").strip().lower() not in VALID_LINT_PROFILES:
            _fail(
                f"Invalid profile '{profile}'. Expected one of: auto, prl_main, sm_appendix."
            )
        loaded_rules, loaded_ctx = _load_rules_ctx(rules_path, context_path)
        eff_rules, eff_acronyms, _ = merge_rules_and_context(
            rules=loaded_rules,
            context=loaded_ctx,
            extra_known_acronyms=set(known_acronyms) if known_acronyms else None,
        )
        prior_syms, exempt_syms = _split_lint_symbols(loaded_rules, loaded_ctx)
        eff_is_abstract = is_abstract or ((role or "").strip().lower() == "abstract")
        rep = lint_physics_prose(
            _normalize_text_input(text),
            is_raw_latex=True,
            known_acronyms=eff_acronyms or None,
            rules=eff_rules,
            profile=profile,
            role=role,
            is_abstract=eff_is_abstract,
            prior_symbols=prior_syms,
            exempt_symbols=exempt_syms,
        )
        return json.dumps(rep.to_dict(), indent=2, ensure_ascii=False)

    @mcp.tool()
    async def check_latex_build(
        tex_path: str,
        run_build: bool = False,
        engine: str = "auto",
        overfull_threshold_pt: float = 5.0,
        page_limit: int | None = None,
        timeout_seconds: int = 120,
        combined_pdf: str | None = None,
    ) -> str:
        """Inspect a LaTeX `.log` file (or compile `tex_path` when `run_build=True`) for build errors, undefined refs/citations, multiply-defined labels, overfull hboxes, page-limit regressions, hygiene observations, and optional `combined_pdf` bookmarks/links."""
        p_tex = Path(tex_path)
        if p_tex.is_dir():
            _fail(f"Expected a LaTeX file path but got a directory: {tex_path}")
        if run_build and not p_tex.is_file():
            _fail(f"LaTeX file not found: {tex_path}")
        if engine.strip().lower() not in {"auto", *SUPPORTED_ENGINES}:
            _fail(
                f"Unsupported LaTeX engine {engine!r}; expected 'auto' or one of {', '.join(SUPPORTED_ENGINES)}."
            )
        if overfull_threshold_pt < 0:
            _fail(f"overfull_threshold_pt must be >= 0, got {overfull_threshold_pt}.")
        if page_limit is not None and page_limit < 1:
            _fail(f"page_limit must be >= 1, got {page_limit}.")
        if timeout_seconds < 1:
            _fail(f"timeout_seconds must be >= 1, got {timeout_seconds}.")
        try:
            report = await asyncio.to_thread(
                _check_latex_build,
                p_tex,
                run_build=run_build,
                engine=engine,
                overfull_threshold_pt=overfull_threshold_pt,
                page_limit=page_limit,
                timeout_seconds=timeout_seconds,
                combined_pdf=combined_pdf,
            )
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as exc:
            _fail(f"Failed to check LaTeX build: {exc}")
        return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Stylus MCP server (stdio, 13 tools) — powered by Comet-4.1-Prelude / Comet-4.1-Fugue"
        )
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Optional path to styles.yaml config (overrides STYLUS_CONFIG / ASR_CONFIG / default).",
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"Stylus {__version__} (Comet-4.1-Prelude / Comet-4.1-Fugue)",
    )
    args, _ = parser.parse_known_args()
    server = build_mcp_server(config_path=args.config)
    server.run()


if __name__ == "__main__":
    main()



