"""Deterministic Actionable Density Remediation & Causality-Guarded Split-Point Engine.

Upgrades raw cognitive-load diagnostics (`CONCEPT_DENSITY_ALERT`, `SENTENCE_LOAD_METRICS`)
from passive alarms into compact, executable remediation guidance:
- Pinpoints the highest-load bottleneck sentence (`culprit_sentence_index`, `culprit_load`).
- Selects a natural paragraph split boundary (`suggested_split_after_sentence`) via the
  H3 causality-guarded composite heuristic (reading-word mass gate, causal/anaphoric glue
  protection, orphan-fragment guard, explicit discourse-shift bonus, block-level symbol
  separation, and load/word balance), abstaining cleanly when splitting would sever a tight
  causal chain or fragment a short paragraph.
- Enumerates concrete offloadable/single-use symbols, prose parentheticals to weave or move
  to Supplemental Material, and defensive/branching clauses eligible for `[weight: cut_candidate]`.

Designed with zero top-level imports from `asr.mentor_lint` to avoid circular dependencies
and accepts pre-computed `mask_res` / `density_info` / `sent_info` to avoid redundant masking.
"""

from __future__ import annotations

import inspect
import re
from collections import Counter
from typing import Any

from asr.masker import PLACEHOLDER_RE, MaskResult, extract_placeholders, mask_text
from asr.rules import (
    ProjectRules,
    _symbol_base_stem,
    extract_local_symbol_tokens,
    extract_prose_symbol_stems,
    find_coined_compounds,
)

# ---------------------------------------------------------------------------
# Shared H3 Discourse, Causal-Glue & Anaphora Patterns (reused by `audit.py`)
# ---------------------------------------------------------------------------

LOWERCASE_TRAILER_RE = re.compile(
    r"^\s*(?:where|with|and|or|via|in\s+which|such\s+that)\b"
)

HARD_CAUSAL_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"Therefore\b|Thus\b|Hence\b|Consequently\b|Accordingly\b|As\s+a\s+result\b|"
    r"It\s+follows\b|This\s+(?:implies|yields|shows|reduces|unifies|gives|fixes|"
    r"establishes|confirms|demonstrates|forces|ensures|leads|means|proves|rules)\b|"
    r"These\s+(?:results?|relations?|constraints?|identities|conditions?|equations?)\b|"
    r"Such\s+(?:a|an|constraints?|states?|operators?|phases?|symmetries)\b"
    r")",
    re.IGNORECASE,
)

SOFT_ANAPHORIC_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"This\b|These\b|Its\b|Their\b|Here[,\s]|Namely\b|Specifically\b|"
    r"In\s+particular\b|Indeed\b|That\s+is\b|Instead\b|Rather\b|"
    r"Since\s+(?:this|these|it|the\s+above|such)\b|"
    r"When\s+this\b|Because\s+(?:this|these|it)\b|"
    r"Note\s+that\s+this\b"
    r")",
    re.IGNORECASE,
)

TOPIC_SHIFT_OPEN_RE = re.compile(
    r"^\s*(?:"
    r"Physically\b|Conversely\b|By\s+contrast\b|In\s+contrast\b|On\s+the\s+other\s+hand\b|"
    r"Turning\s+to\b|Next\b|Second\b|Third\b|Finally\b|"
    r"To\s+(?:test|illustrate|verify|check|probe|apply)\b|"
    r"For\s+(?:example|instance)\b|As\s+an\s+(?:example|application)\b|"
    r"Numerically\b|Experimentally\b|Beyond\b|What\b|Recent\s+(?:studies|work|works)\b|"
    r"More\s+generally\b|In\s+addition\b|Importantly\b|To\s+summarize\b|"
    r"Infinite[\s-]chain\b|Complete\b|Working\s+on\b|On\s+periodic\b|Enlarging\b"
    r")",
    re.IGNORECASE,
)

_LEADIN_ORPHAN_CUE_RE = re.compile(
    r"\b(?:following|below|three|two|several)\b",
    re.IGNORECASE,
)

_SM_REF_PAREN_LIKE_RE = re.compile(
    r"^\s*(?:see\s+|cf\.?\s*)?(?:SM\s+Secs?\.?|Supplemental\s+Material|Appendix|App\.|Sec\.|Secs\.)"
    r"[\s~A-Za-z0-9\\{},.;:\-\u2013\u2014<>\[\]_]+$",
    re.IGNORECASE,
)

_EMPH_OR_QUOTE_RE = re.compile(r"\\emph\{([^{}]{2,80})\}|``([^'']{2,80})''")
_HEADING_STRIP_RE = re.compile(
    r"\\(?:letterhead|section|subsection|subsubsection|paragraph|title)\*?\s*\{[^{}]*\}(?:\s*\{[^{}]*\})?"
)


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Return Jaccard similarity between two symbol sets (0.0 when both are empty)."""
    if not a and not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn(*args, ...)` passing only keyword arguments accepted by its signature."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered)


def choose_split_point_h3(
    sent_records: list[dict[str, Any]],
) -> tuple[int | None, str, str]:
    """Select an optimal paragraph split index using the H3 causality-guarded composite heuristic.

    Returns ``(suggested_split_after_sentence, split_confidence, split_rationale)``.
    Abstains (`None`, `"none"`) when the paragraph is too short/single-sentence or when
    every candidate boundary would sever a tight causal or anaphoric chain.
    """
    n = len(sent_records)
    total_rw = sum(int(r["reading_words"]) for r in sent_records)
    if n < 2:
        return None, "none", "single_sentence_split_internally"
    if n == 2:
        if total_rw < 75 or min(int(sent_records[0]["reading_words"]), int(sent_records[1]["reading_words"])) < 28:
            return None, "none", "too_short_for_paragraph_split"
    elif total_rw < 65:
        return None, "none", "too_short_for_paragraph_split"

    total_load = max(sum(max(float(r["load_score"]), 0.25) for r in sent_records), 1e-6)
    best_k: int | None = None
    best_score = -1e9
    best_reasons: list[str] = []

    cum_rw = 0
    cum_load = 0.0
    for k in range(n - 1):
        cum_rw += int(sent_records[k]["reading_words"])
        cum_load += max(float(sent_records[k]["load_score"]), 0.25)
        left_rw = cum_rw
        right_rw = total_rw - cum_rw
        word_frac = left_rw / max(total_rw, 1)
        load_frac = cum_load / total_load

        next_lead = str(sent_records[k + 1]["plain_lead"])
        cur_lead = str(sent_records[k]["plain_lead"])
        score = 0.0
        reasons: list[str] = []

        # 1. Segment mass guard (prevent orphan lead-ins or equation trailers)
        if min(left_rw, right_rw) < 20:
            score -= 2.8
            reasons.append("small_fragment_penalty")
        elif k == 0 and left_rw < 25 and _LEADIN_ORPHAN_CUE_RE.search(cur_lead):
            score -= 2.2
            reasons.append("leadin_orphan_penalty")

        # 2. Causal / anaphoric glue guard on S_{k+1}
        is_causal_or_anaphoric = False
        if LOWERCASE_TRAILER_RE.match(next_lead) or (next_lead and next_lead[0].islower()):
            score -= 3.5
            is_causal_or_anaphoric = True
            reasons.append("lowercase_continuation")
        elif HARD_CAUSAL_OPEN_RE.match(next_lead):
            score -= 2.8
            is_causal_or_anaphoric = True
            reasons.append("hard_causal_glue")
        elif SOFT_ANAPHORIC_OPEN_RE.match(next_lead):
            score -= 1.8
            is_causal_or_anaphoric = True
            reasons.append("anaphoric_glue")

        # Adjacent symbol continuity penalty
        adj_jacc = jaccard_similarity(set(sent_records[k]["stems"]), set(sent_records[k + 1]["stems"]))
        if adj_jacc > 0.0:
            score -= 0.8 * adj_jacc

        # 3. Topic shift / discourse boundary bonus
        if TOPIC_SHIFT_OPEN_RE.match(next_lead):
            score += 1.3
            reasons.append("discourse_topic_shift")

        # Block-level symbol separation
        left_syms: set[str] = set().union(*(set(r["stems"]) for r in sent_records[: k + 1]))
        right_syms: set[str] = set().union(*(set(r["stems"]) for r in sent_records[k + 1 :]))
        if left_syms or right_syms:
            blk_sep = 1.0 - jaccard_similarity(left_syms, right_syms)
            score += 0.8 * blk_sep
            if blk_sep >= 0.6:
                reasons.append("symbol_block_separation")

        # 4. Load & word balance
        load_bal = 1.0 - abs(load_frac - 0.5) * 2.0
        word_bal = 1.0 - abs(word_frac - 0.5) * 2.0
        score += 0.8 * load_bal + 0.6 * word_bal

        if is_causal_or_anaphoric and score < 0.2:
            score -= 0.5

        if score > best_score:
            best_score = score
            best_k = k
            best_reasons = reasons

    if best_k is None or best_score < 0.0:
        return None, "none", "causal_chain_intact_prefer_sentence_prune"

    confidence = "high" if best_score >= 1.0 else "medium"
    rationale = ",".join(best_reasons) if best_reasons else "balanced_load_boundary"
    return best_k, confidence, rationale


def build_density_remediation(
    text: str,
    *,
    is_raw_latex: bool = True,
    mask_res: MaskResult | None = None,
    rules: ProjectRules | None = None,
    profile: str = "prl_main",
    role: str | None = None,
    paper_once_used_symbols: set[str] | None = None,
    seen_symbols: set[str] | None = None,
    exempt_symbols: set[str] | None = None,
    density_info: dict[str, Any] | None = None,
    sent_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact, actionable density/sentence-load remediation guidance for a paragraph.

    Accepts optional pre-computed `mask_res`, `density_info`, and `sent_info` to avoid
    redundant `mask_text` calls, and optional `seen_symbols` / `paper_once_used_symbols`
    for cross-paragraph awareness inside `scan_paper`.
    """
    from asr.mentor_lint import (
        analyze_prose_cognitive_load,
        check_micro_branching_in_motivation,
        check_unanchored_defensive_hedge,
        compute_concept_density,
        extract_prose_parentheticals,
        resolve_lint_profile,
        split_prose_sentences_for_lint,
    )

    raw = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return {}

    resolved = resolve_lint_profile(profile, text=raw)
    if mask_res is not None:
        masked_no_cmt = re.sub(r"<COMMENT_[1-9]\d*>", "", mask_res.masked)
        masked_raw = _HEADING_STRIP_RE.sub(" ", masked_no_cmt)
        mapping = mask_res.mapping
    elif is_raw_latex:
        cleaned = _HEADING_STRIP_RE.sub(" ", raw)
        mres = mask_text(cleaned, mask_numbers=True, preserve_comments=False)
        masked_raw = mres.masked
        mapping = mres.mapping
    else:
        masked_raw = _HEADING_STRIP_RE.sub(" ", raw)
        mapping = {}

    sents = split_prose_sentences_for_lint(masked_raw)
    if not sents:
        return {}

    # Align exempt whitelist with `compute_concept_density`: explicit `exempt_symbols` takes
    # precedence; otherwise deduct `seen_symbols` from `rules.known_symbols` so context-merged
    # `defined_symbols` stay visible as active symbols instead of being erased.
    seen_raw = {s.strip() for s in (seen_symbols or set()) if s and s.strip()}
    if exempt_symbols is not None:
        known_syms = {s.strip() for s in exempt_symbols if s and s.strip()}
    else:
        known_syms = {s.strip() for s in (rules.known_symbols if rules else []) if s and s.strip()}
        if seen_raw:
            seen_check = {_symbol_base_stem(s) for s in seen_raw} | seen_raw
            known_syms = {
                s for s in known_syms if s not in seen_check and _symbol_base_stem(s) not in seen_check
            }

    # Optionally consult density_info (or compute with seen_symbols when omitted)
    eff_density = density_info
    if eff_density is None and seen_symbols is not None:
        eff_density = _call_with_supported_kwargs(
            compute_concept_density,
            raw,
            is_raw_latex=is_raw_latex,
            rules=rules,
            profile=resolved,
            prior_symbols=seen_symbols,
            exempt_symbols=known_syms,
            mask_res=mask_res,
        )

    known_stems = {_symbol_base_stem(s) for s in known_syms if s}
    seen_stems = {_symbol_base_stem(s) for s in seen_raw if s}
    allowed_compounds = set(rules.allowed_compounds) if rules else set()
    long_cap = 40 if resolved == "prl_main" else 55

    sent_records: list[dict[str, Any]] = []
    para_tok_counts: Counter[str] = Counter()

    for idx, sent in enumerate(sents):
        phs = extract_placeholders(sent)
        math_raws = [
            mapping[p]
            for p in phs
            if p.startswith(("<MATH_", "<DMATH_")) and p in mapping
        ]
        stems = extract_prose_symbol_stems(math_raws, known_symbols=known_syms)
        local_toks = extract_local_symbol_tokens(math_raws, known_symbols=known_syms)
        for tok in local_toks:
            para_tok_counts[tok] += 1

        no_ph_space = PLACEHOLDER_RE.sub(" ", sent)
        no_ph_tok = PLACEHOLDER_RE.sub(" PH ", sent)
        prose_wc = len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", no_ph_space))
        reading_wc = len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", no_ph_tok))

        parens = [
            p
            for p in extract_prose_parentheticals(sent)
            if not _SM_REF_PAREN_LIKE_RE.match(p)
        ]
        coined = find_coined_compounds(no_ph_tok, allowed_compounds=allowed_compounds)
        emphs = _EMPH_OR_QUOTE_RE.findall(sent)
        term_cnt = len({c.lower() for c in coined}) + len(emphs)

        novel_cnt = sum(1 for st in stems if st not in seen_stems)
        reused_cnt = len(stems) - novel_cnt
        sym_weight = novel_cnt + 0.35 * reused_cnt

        sent_prose_info = analyze_prose_cognitive_load(sent, profile=resolved)
        sent_prose_load = float(sent_prose_info.get("prose_cognitive_load", 0.0) or 0.0)

        excess_len_tax = max(0, prose_wc - long_cap) * 0.15 + max(0, prose_wc - 30) * 0.05
        load_score = round(
            sym_weight + term_cnt + 1.5 * len(parens) + 0.5 * sent_prose_load + excess_len_tax,
            2,
        )

        sent_records.append(
            {
                "index": idx,
                "masked": sent,
                "plain_lead": re.sub(r"\s+", " ", no_ph_space).strip(),
                "word_count": prose_wc,
                "reading_words": reading_wc,
                "stems": stems,
                "local_tokens": local_toks,
                "term_count": term_cnt,
                "parens": parens,
                "paren_count": len(parens),
                "prose_load": sent_prose_load,
                "load_score": load_score,
            }
        )

    culprit = max(
        sent_records,
        key=lambda r: (float(r["load_score"]), int(r["word_count"]), -int(r["index"])),
    )
    split_k, split_conf, split_rationale = choose_split_point_h3(sent_records)

    # Offloadable / single-use symbols (paper-wide once-used if available, else local single-use decorated/subscripted)
    culprit_toks = set(culprit["local_tokens"])
    offload_symbols: list[str] = []
    if paper_once_used_symbols is not None:
        for tok in sorted(
            para_tok_counts,
            key=lambda t: (
                0 if t in culprit_toks else 1,
                0 if t.startswith(("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde")) else 1,
                t,
            ),
        ):
            if tok in paper_once_used_symbols:
                offload_symbols.append(tok)
    else:
        for tok, cnt in sorted(
            para_tok_counts.items(),
            key=lambda kv: (
                0 if kv[0] in culprit_toks else 1,
                0 if kv[0].startswith(("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde")) else 1,
                kv[0],
            ),
        ):
            stem = _symbol_base_stem(tok)
            if cnt == 1 and stem not in seen_stems and stem not in known_stems:
                if bool(re.search(r"[_^]", tok)) or tok.startswith(
                    ("\\mathcal", "\\mathfrak", "\\tilde", "\\widetilde")
                ):
                    offload_symbols.append(tok)

    # Prose parentheticals to weave into prose or move to SM (pure SM cross-ref parens already excluded)
    unpack_parentheticals: list[dict[str, Any]] = []
    for r in sent_records:
        for p_inner in r["parens"]:
            p_wc = len(re.findall(r"[A-Za-z0-9]+", PLACEHOLDER_RE.sub(" ", p_inner)))
            action = "split_or_move_to_sm" if p_wc >= 8 else "weave_into_prose"
            unpack_parentheticals.append(
                {
                    "s": r["index"],
                    "words": p_wc,
                    "snippet": f"({p_inner[:60]})",
                    "action": action,
                }
            )

    # Cut-candidate defensive / branching clauses
    cut_candidates: list[dict[str, str]] = []
    masked_full = " ".join(str(r["masked"]) for r in sent_records)
    prose_no_ph = PLACEHOLDER_RE.sub(" PH ", masked_full)
    for hit in check_unanchored_defensive_hedge(masked_full):
        cut_candidates.append({"rule_id": hit["rule_id"], "snippet": hit["span"][:75]})
    for hit in check_micro_branching_in_motivation(prose_no_ph, role=role):
        cut_candidates.append({"rule_id": hit["rule_id"], "snippet": hit["span"][:75]})

    # Concise prioritized action tags
    recommended_actions: list[str] = []
    if split_k is not None:
        recommended_actions.append(f"split_paragraph_after_S{split_k}")
    if int(culprit["word_count"]) > long_cap:
        recommended_actions.append(
            f"split_long_sentence_S{culprit['index']}({culprit['word_count']}w>{long_cap}w)"
        )
    if unpack_parentheticals:
        recommended_actions.append(f"unpack_parentheticals({len(unpack_parentheticals)})")
    if offload_symbols:
        recommended_actions.append(f"offload_symbols({len(offload_symbols)})")
    if cut_candidates:
        recommended_actions.append(f"prune_cut_candidates({len(cut_candidates)})")
    if eff_density and "prose_cognitive_load" in (eff_density.get("trigger_reasons") or ()):
        recommended_actions.append("simplify_dense_prose_clauses")
    if sent_info and int(sent_info.get("max_sentence_parens", 0) or 0) >= 2 and not unpack_parentheticals:
        recommended_actions.append("reduce_parenthetical_stacking")

    result: dict[str, Any] = {
        "culprit_sentence_index": int(culprit["index"]),
        "culprit_sentence_snippet": str(culprit["plain_lead"])[:90],
        "culprit_load": {
            "words": int(culprit["word_count"]),
            "symbols": len(culprit["stems"]),
            "terms": int(culprit["term_count"]),
            "parens": int(culprit["paren_count"]),
            "prose_load": float(culprit["prose_load"]),
            "load_score": float(culprit["load_score"]),
        },
        "suggested_split_after_sentence": split_k,
        "split_confidence": split_conf,
        "split_rationale": split_rationale,
    }
    if offload_symbols:
        result["offload_symbols"] = offload_symbols[:6]
    if unpack_parentheticals:
        result["unpack_parentheticals"] = unpack_parentheticals[:4]
    if cut_candidates:
        result["cut_candidates"] = cut_candidates[:3]
    if recommended_actions:
        result["recommended_actions"] = recommended_actions
    return result
