"""Phase 1/2 Lossless Skeleton Extraction handoff pack exporter and Phase 2 admission gate.

Workflow (v3.0 — Native `Skeleton -> Paragraph` with PhysAnchor-Aligned IR):
1. Remote exports `01_to_aiize/` (3,160 masked human paragraphs, per-style splits, 40-row train
   pilot, and v3.0 single-step extraction templates) to Drive.
2. User runs ONE clean extraction pass externally (no Step B AI-prose simulation needed!):
   - `physanchor_ir` (70%): Extracts a compact, lossless PhysAnchor-aligned Paragraph Skeleton IR
     (`[ROLE]`, optional `[TRANSITION]`, `[POINTS]` with `[rigor: ...]`, `[CONDITIONS]`, `[CAVEATS]`).
   - `plain_bullets` (30%): Extracts lossless telegraphic `- ` bullet notes so the Brush remains
     robust to free-form human/Agent notes.
   User uploads outputs to Drive `02_aiized_raw/`.
3. Remote pulls `02_aiized_raw/` and runs `gate_aiized_jsonl()` (`validate_skeleton`) to drop any
   lossy, malformed, or placeholder-broken pair, then emits paper-level disjoint
   `train_<style>.jsonl`, `val_<style>.jsonl`, `blind_eval_<style>.jsonl` to `03_sft_ready/`.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from asr.config import AppConfig
from asr.prompting import format_training_example
from asr.validator import validate_skeleton

TEMPLATE_VERSION = "3.1"

PROMPT_EXTRACT_PHYSANCHOR_IR = """You are a technical information extractor for theoretical physics papers.
Convert the paragraph below into a compact, lossless, PhysAnchor-aligned Paragraph Skeleton IR so that a style-specialized physics writer can reconstruct every physical fact, assumption, and epistemic nuance WITHOUT copying the original phrasing.

REQUIRED OUTPUT FORMAT (use these exact section headers; omit [TRANSITION] or [CAVEATS] only if genuinely absent):
[ROLE] abstract | intro | setup | derivation | result | discussion
[TRANSITION] <optional 1-line note if the paragraph explicitly links to or contrasts with a previous paragraph; omit for abstract>
[POINTS]
- [rigor: <tag>] <atomic physical point with grammatical role anchors next to every placeholder>
- ...
[CONDITIONS]
- <every explicit physical hypothesis, symmetry, parameter regime, limit, or boundary condition; omit section only if none exist>
[CAVEATS]
- <optional: open limitations, finite-size caveats, unproved assumptions, or tentative qualifiers>

SECTION HINT: {section_role}
(If SECTION HINT is `abstract`, you MUST output `[ROLE] abstract`. If `intro`, prefer `[ROLE] intro`. If `body`, pick the best fit among `setup`, `derivation`, `result`, or `discussion`.)

RIGOR TAGS (choose strictly based on what the source paragraph actually supports):
- proof: exact mathematical/analytical proof or rigorous identity
- derivation: physical or perturbative derivation, argument, or effective-theory reasoning
- numerical: numerical / computational observation (include finite-size or method scope)
- conjecture: expectation, hypothesis, heuristic suggestion, or open speculation
- literature: imported prior result or comparison with cited work
- definition: definition of a model, operator, notation, or convention
- context: motivation, paper roadmap, or high-level framing

STRICT RULES:
1. STRIP STYLE, ZERO INFORMATION LOSS: Use dry, telegraphic bullet fragments. Do NOT copy the original sentences or rhetorical transitions, and do NOT drop ANY physical fact, approximation, limit, comparison, or logical/causal link.
2. GRAMMATICAL ROLE ANCHORS: Keep a 1-2 word noun/role anchor next to every placeholder (e.g., "Hamiltonian <MATH_1>", "bulk gap <MATH_2>", "Eq. <REF_1>", "Ref. <CITE_1>").
3. PRESERVE EVERY PLACEHOLDER VERBATIM: Every placeholder token (`<MATH_k>`, `<DMATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`) in the source MUST appear verbatim in your output with the exact same count. Do NOT rename, renumber, drop, duplicate, or wrap them in `$` or backticks.
4. HONEST EPISTEMICS: Never upgrade tentative claims ("suggests", "indicates", "for small ...") into "proof" or stronger claims.
5. Output ONLY the Skeleton IR (no markdown code fences, no preamble or commentary).

SOURCE PARAGRAPH:
{human_masked}
"""

PROMPT_EXTRACT_PLAIN_BULLETS = """You are a technical note extractor for theoretical physics papers.
Convert the paragraph below (section hint: {section_role}) into a complete, lossless, neutral bullet list of atomic technical notes (as a physicist would jot down before drafting a paragraph).

STRICT RULES:
1. STRIP STYLE, ZERO INFORMATION LOSS: Use dry, telegraphic `- ` bullet fragments. Do NOT copy the original sentence structures or transitions, and do NOT omit ANY physical object, assumption, parameter regime, boundary condition, caveat, or causal link.
2. PRESERVE EPISTEMIC STRENGTH: Explicitly note tentative or conditional language ("suggests", "under the assumption that", "for small ...", "finite-size numerical evidence") instead of strengthening it.
3. GRAMMATICAL ROLE ANCHORS: Keep a brief 1-2 word role noun next to every placeholder (e.g., "Hamiltonian <MATH_1>", "Eq. <REF_1>", "Ref. <CITE_1>").
4. PRESERVE EVERY PLACEHOLDER VERBATIM: Every placeholder token (`<MATH_k>`, `<DMATH_k>`, `<CITE_k>`, `<REF_k>`, `<LABEL_k>`, `<MACRO_k>`, `<NUM_k>`) in the source MUST appear verbatim with the exact same count. Do NOT rename, renumber, drop, duplicate, or wrap placeholders in `$` or backticks.
5. Output ONLY the `- ` bullet list (no headings, no code fences, no preamble or commentary).

SOURCE PARAGRAPH:
{human_masked}
"""


def _select_pilot_rows(exported_rows: list[dict], pilot_per_style: int, ir_ratio: float) -> list[dict]:
    """Select a deterministic, paper-diverse train-only pilot covering abstract + intro + body."""
    if pilot_per_style <= 0:
        return []
    by_style: dict[str, list[dict]] = defaultdict(list)
    for rec in exported_rows:
        if rec.get("split") == "train":
            by_style[rec["style"]].append(rec)

    pilot: list[dict] = []
    for style in sorted(by_style.keys()):
        pool = by_style[style]
        want_ir = int(round(pilot_per_style * ir_ratio))
        want_plain = pilot_per_style - want_ir

        chosen: list[dict] = []
        used_papers: set[str] = set()
        # Prioritize balanced role mix (abstract -> intro -> body) inside each variant
        role_cycle = ("abstract", "intro", "body")
        for variant, quota in (("physanchor_ir", want_ir), ("plain_bullets", want_plain)):
            by_role = {
                role: [r for r in pool if r["prompt_variant"] == variant and r.get("section_role", "body") == role]
                for role in role_cycle
            }
            # Desired rough role targets inside this variant slice (~20% abstract, ~35% intro, ~45% body)
            role_quotas = {
                "abstract": max(1, int(round(quota * 0.20))) if by_role["abstract"] else 0,
                "intro": max(1, int(round(quota * 0.35))) if by_role["intro"] else 0,
                "body": quota,
            }
            picked = 0
            for role in role_cycle:
                r_picked = 0
                for r in by_role[role]:
                    if picked >= quota or r_picked >= role_quotas[role]:
                        break
                    if r["paper_id"] not in used_papers:
                        chosen.append(r)
                        used_papers.add(r["paper_id"])
                        picked += 1
                        r_picked += 1
            if picked < quota:
                chosen_ids = {r["paragraph_id"] for r in chosen}
                for r in [x for x in pool if x["prompt_variant"] == variant]:
                    if picked >= quota:
                        break
                    if r["paragraph_id"] not in chosen_ids and r["paper_id"] not in used_papers:
                        chosen.append(r)
                        chosen_ids.add(r["paragraph_id"])
                        used_papers.add(r["paper_id"])
                        picked += 1
            if picked < quota:
                chosen_ids = {r["paragraph_id"] for r in chosen}
                for r in [x for x in pool if x["prompt_variant"] == variant]:
                    if picked >= quota:
                        break
                    if r["paragraph_id"] not in chosen_ids:
                        chosen.append(r)
                        chosen_ids.add(r["paragraph_id"])
                        picked += 1
        pilot.extend(chosen)
    return pilot


def export_aiize_pack(
    human_jsonl: Path,
    out_dir: Path,
    *,
    physanchor_ir_ratio: float = 0.70,
    pilot_per_style: int = 20,
) -> dict:
    """Export masked human paragraphs + v3.1 single-step lossless skeleton extraction templates."""
    if not (0.0 <= physanchor_ir_ratio <= 1.0):
        raise ValueError(f"physanchor_ir_ratio must be in [0, 1], got {physanchor_ir_ratio}")

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with human_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    # Deterministically assign 70/30 ("physanchor_ir" vs "plain_bullets") stratified by (style, split, section_role)
    ir_slots = int(round(physanchor_ir_ratio * 10))
    bucket_idx: dict[tuple[str, str, str], int] = defaultdict(int)
    style_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    style_role_counts: dict[str, Counter[str]] = defaultdict(Counter)
    style_variant_counts: dict[str, Counter[str]] = defaultdict(Counter)
    exported_rows: list[dict] = []

    for rec in records:
        style = rec["style"]
        split = rec.get("split", "")
        section_role = rec.get("section_role", "body")
        k = bucket_idx[(style, split, section_role)]
        bucket_idx[(style, split, section_role)] += 1
        variant = "physanchor_ir" if (k % 10) < ir_slots else "plain_bullets"

        style_counts[style] += 1
        variant_counts[variant] += 1
        role_counts[section_role] += 1
        style_role_counts[style][section_role] += 1
        style_variant_counts[style][variant] += 1

        exported_rows.append(
            {
                "paragraph_id": rec["paragraph_id"],
                "paper_id": rec["paper_id"],
                "style": style,
                "section_role": section_role,
                "source_type": rec.get("source_type", "arxiv"),
                "split": split,
                "year": rec.get("year"),
                "journal_ref": rec.get("journal_ref", ""),
                "matched_author": rec.get("matched_author", ""),
                "prompt_variant": variant,
                "human_masked": rec["masked_text"],
            }
        )

    # Combined task file
    tasks_path = out_dir / "to_aiize_tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as out_fh:
        for row in exported_rows:
            out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Per-style convenience files
    style_files: dict[str, str] = {}
    for style in sorted(style_counts.keys()):
        s_path = out_dir / f"to_aiize_{style}.jsonl"
        with s_path.open("w", encoding="utf-8") as s_fh:
            for row in exported_rows:
                if row["style"] == style:
                    s_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        style_files[style] = str(s_path)

    # Small train-only pilot slice (default 20/style = 40 rows, covering abstract + intro + body)
    pilot_rows = _select_pilot_rows(exported_rows, pilot_per_style=pilot_per_style, ir_ratio=physanchor_ir_ratio)
    pilot_path: Path | None = None
    if pilot_rows:
        pilot_path = out_dir / f"to_aiize_pilot_{len(pilot_rows)}.jsonl"
        with pilot_path.open("w", encoding="utf-8") as p_fh:
            for row in pilot_rows:
                p_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    prompts_path = out_dir / "prompt_templates.json"
    prompts_payload = {
        "template_version": TEMPLATE_VERSION,
        "architecture": "native_skeleton_to_paragraph",
        "variant_mix": {
            "physanchor_ir": physanchor_ir_ratio,
            "plain_bullets": round(1.0 - physanchor_ir_ratio, 4),
        },
        "execution_rules": [
            "Single API call per paragraph! No Step B AI-prose drafting is needed.",
            "Select the template matching each row's `prompt_variant` (`physanchor_ir` or `plain_bullets`) and fill BOTH `{section_role}` and `{human_masked}`.",
            "Verify every placeholder token from `human_masked` appears verbatim in `skeleton_masked` (retry once if any placeholder was dropped).",
            "Model choice: 1 strong, accurate extraction model suffices (rotating 2 models is optional for slight phrasing diversity).",
        ],
        "physanchor_ir": {
            "description": (
                "Compact PhysAnchor-aligned Paragraph Skeleton IR (70%): captures [ROLE] "
                "(abstract|intro|setup|derivation|result|discussion), optional [TRANSITION], "
                "[POINTS] with epistemic [rigor: ...] tags, [CONDITIONS], and [CAVEATS]."
            ),
            "prompt": PROMPT_EXTRACT_PHYSANCHOR_IR,
        },
        "plain_bullets": {
            "description": (
                "Lossless plain atomic bullet notes (30%): keeps the drafting Brush resilient to "
                "casual human or Agent notes without explicit section headers."
            ),
            "prompt": PROMPT_EXTRACT_PLAIN_BULLETS,
        },
        "expected_return_schema": {
            "paragraph_id": "string (must match input)",
            "paper_id": "string (must match input)",
            "style": "prl | prb_prx",
            "section_role": "abstract | intro | body (preserve input section_role verbatim)",
            "source_type": "curated | broad_topic | group",
            "split": "train | val | blind_eval (preserve input split verbatim)",
            "extractor_model": "string (model used for lossless skeleton extraction)",
            "prompt_variant": "physanchor_ir | plain_bullets",
            "human_masked": "string (verbatim target human paragraph)",
            "skeleton_masked": "string (extracted lossless skeleton preserving all placeholders)",
        },
    }
    prompts_path.write_text(
        json.dumps(prompts_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "template_version": TEMPLATE_VERSION,
        "architecture": "native_skeleton_to_paragraph",
        "total_exported": len(exported_rows),
        "by_style": dict(style_counts),
        "by_section_role": dict(role_counts),
        "by_style_and_role": {s: dict(c) for s, c in style_role_counts.items()},
        "by_variant": dict(variant_counts),
        "by_style_and_variant": {s: dict(c) for s, c in style_variant_counts.items()},
        "pilot_count": len(pilot_rows),
        "pilot_file": str(pilot_path) if pilot_path else None,
        "style_files": style_files,
        "tasks_file": str(tasks_path),
        "prompts_file": str(prompts_path),
    }


def _assign_paper_split(paper_id: str, *, val_frac: float = 0.08, eval_frac: float = 0.08) -> str:
    """Deterministic paper-level split so a paper never leaks across train/val/eval."""
    h = int(hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < eval_frac:
        return "blind_eval"
    if h < eval_frac + val_frac:
        return "val"
    return "train"


def gate_aiized_jsonl(
    extracted_jsonl: Path,
    out_dir: Path,
    config: AppConfig,
    *,
    reject_dropped_conditions: bool = True,
    reject_certainty_inflation: bool = True,
) -> dict:
    """Screen `(skeleton_masked, human_masked)` pairs and emit paper-disjoint SFT-ready JSONL.

    Crucial anti-hallucination rule: if `skeleton_masked` dropped placeholders, facts, or qualifiers
    present in `human_masked` (or compressed too aggressively <0.35x), REJECT the pair so the local
    Brush never learns to hallucinate physical details absent from its input skeleton.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    accepted_by_style_split: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rejected_records: list[dict] = []
    rejection_reasons: Counter[str] = Counter()
    accepted_by_variant: Counter[str] = Counter()
    accepted_by_extractor: Counter[str] = Counter()

    with extracted_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            style = rec["style"]
            config.get_style(style)
            human_masked = (rec.get("human_masked") or "").strip()
            # Primary field is `skeleton_masked`; accept legacy `ai_masked` as fallback alias
            skeleton_masked = (rec.get("skeleton_masked") or rec.get("ai_masked") or "").strip()
            variant = rec.get("prompt_variant", "physanchor_ir")

            report = validate_skeleton(
                human_masked,
                skeleton_masked,
                prompt_variant=variant,
            )
            reasons = list(report.hard_errors)

            if reject_dropped_conditions and report.dropped_condition_markers:
                reasons.append(f"skeleton_dropped_condition:{','.join(report.dropped_condition_markers)}")
            if reject_certainty_inflation and report.certainty_inflation_flags:
                reasons.append(f"skeleton_certainty_inflation:{','.join(report.certainty_inflation_flags)}")

            if reasons:
                for r in reasons:
                    rejection_reasons[r.split(":")[0]] += 1
                rejected_records.append({**rec, "rejection_reasons": reasons})
                continue

            split = rec.get("split") or _assign_paper_split(rec["paper_id"])
            extractor = rec.get("extractor_model") or rec.get("teacher_model") or "unknown"
            section_role = rec.get("section_role", "body")
            accepted_by_variant[variant] += 1
            accepted_by_extractor[extractor] += 1

            sft_example = {
                "paragraph_id": rec["paragraph_id"],
                "paper_id": rec["paper_id"],
                "style": style,
                "section_role": section_role,
                "source_type": rec.get("source_type", "arxiv"),
                "extractor_model": extractor,
                "prompt_variant": variant,
                **format_training_example(style, skeleton_masked, human_masked),
            }
            accepted_by_style_split[(style, split)].append(sft_example)

    written_counts: dict[str, int] = {}
    for (style, split), items in sorted(accepted_by_style_split.items()):
        out_path = out_dir / f"{split}_{style}.jsonl"
        with out_path.open("w", encoding="utf-8") as out_fh:
            for item in items:
                out_fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        written_counts[f"{split}_{style}"] = len(items)

    rej_path = out_dir / "rejected_audit.jsonl"
    with rej_path.open("w", encoding="utf-8") as out_fh:
        for item in rejected_records:
            out_fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "accepted_total": sum(written_counts.values()),
        "rejected_total": len(rejected_records),
        "by_split_and_style": written_counts,
        "by_variant": dict(accepted_by_variant),
        "by_extractor": dict(accepted_by_extractor),
        "rejection_breakdown": dict(rejection_reasons),
        "out_dir": str(out_dir),
    }


