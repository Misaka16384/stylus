"""Polite, resumable arXiv (+ optional research-group) corpus harvester for `prl` and `prb_prx`.

Strictly uses peer-reviewed published papers (verified via `journal_ref` or APS `doi`),
respects arXiv rate limits, caches metadata and e-print archives locally under `data/cache/`,
and guarantees paper-level disjoint splits between train/val and blind_eval.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from asr.corpus.aiize_io import export_aiize_pack
from asr.corpus.tex_parser import (
    extract_abstract_from_tex,
    extract_main_tex_from_eprint,
    extract_paragraphs_from_tex,
)
from asr.validator import AI_ISM_PATTERNS

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

PRL_JREF_RE = re.compile(
    r"(?:Phys\.?\s*Rev\.?\s*Lett\.?|\bPRL\b|Phys\.?\s*Rev\.?\s*B\s+\d+\s*,\s*(?:L\d+|[\d]+\(R\))|Rapid\s+Commun)",
    re.IGNORECASE,
)
PRB_PRX_JREF_RE = re.compile(
    r"(?:Phys\.?\s*Rev\.?\s*B\b|Phys\.?\s*Rev\.?\s*X\b|PRX\s*Quantum|Phys\.?\s*Rev\.?\s*Research|\bPRB\b|\bPRX\b|\bPRR\b)",
    re.IGNORECASE,
)
PRL_DOI_RE = re.compile(r"10\.1103/PhysRevLett\.", re.IGNORECASE)
PRB_LETTER_DOI_RE = re.compile(r"10\.1103/PhysRevB\.\d+\.L\d+", re.IGNORECASE)
PRB_PRX_DOI_RE = re.compile(
    r"10\.1103/(?:PhysRevB|PhysRevX|PRXQuantum|PhysRevResearch)\.", re.IGNORECASE
)


@dataclass
class PaperMeta:
    arxiv_id: str  # base id without version, e.g. "1703.01926"
    versioned_id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    published_year: int
    journal_ref: str
    doi: str
    style: str  # "prl" | "prb_prx"
    pool: str  # "curated" | "broad_topic" | "group"
    matched_author: str = ""


def strip_arxiv_version(aid: str) -> str:
    return re.sub(r"v\d+$", "", aid.strip())


def classify_aps_style(journal_ref: str, doi: str) -> str | None:
    """Classify a paper into `prl` (short letter) or `prb_prx` (long paper), or None."""
    jref = journal_ref or ""
    d = doi or ""
    if PRL_JREF_RE.search(jref) or PRL_DOI_RE.search(d) or PRB_LETTER_DOI_RE.search(d):
        return "prl"
    if PRB_PRX_JREF_RE.search(jref) or PRB_PRX_DOI_RE.search(d):
        return "prb_prx"
    return None


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _author_matches(entry_authors: list[str], aliases: list[str]) -> bool:
    norm_aliases = {_normalize_name(a) for a in aliases}
    for ea in entry_authors:
        if _normalize_name(ea) in norm_aliases:
            return True
    return False


def _http_get(url: str, user_agent: str, *, retries: int = 3, delay: float = 2.0) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            wait = delay * (2**attempt)
            time.sleep(wait)
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def _parse_atom_entries(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    out: list[dict] = []
    for e in root.findall("atom:entry", ATOM_NS):
        raw_id = e.findtext("atom:id", "", ATOM_NS)
        if "/abs/" not in raw_id:
            continue
        ver_id = raw_id.split("/abs/")[-1].strip()
        base_id = strip_arxiv_version(ver_id)
        pub = e.findtext("atom:published", "", ATOM_NS)
        year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else 0
        title = " ".join((e.findtext("atom:title", "", ATOM_NS) or "").split())
        abstract = " ".join((e.findtext("atom:summary", "", ATOM_NS) or "").split())
        authors = [
            " ".join((a.findtext("atom:name", "", ATOM_NS) or "").split())
            for a in e.findall("atom:author", ATOM_NS)
        ]
        cats = [c.attrib.get("term", "") for c in e.findall("atom:category", ATOM_NS)]
        jref = " ".join((e.findtext("arxiv:journal_ref", "", ATOM_NS) or "").split())
        doi = " ".join((e.findtext("arxiv:doi", "", ATOM_NS) or "").split())
        out.append(
            {
                "arxiv_id": base_id,
                "versioned_id": ver_id,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "categories": cats,
                "published_year": year,
                "journal_ref": jref,
                "doi": doi,
            }
        )
    return out


def _query_arxiv_cached(
    query_params: str,
    cache_dir: Path,
    cache_key: str,
    user_agent: str,
    delay: float,
) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"{cache_key}.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    url = f"https://export.arxiv.org/api/query?{query_params}"
    time.sleep(delay)
    raw = _http_get(url, user_agent)
    entries = _parse_atom_entries(raw)
    cpath.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


def _fetch_group_arxiv_ids(author_page_url: str, cache_dir: Path, user_agent: str) -> list[str]:
    if not author_page_url or not author_page_url.strip():
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / "group_author_ids.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))
    html = _http_get(author_page_url, user_agent).decode("utf-8", errors="replace")
    ids = list(dict.fromkeys(re.findall(r"arXiv:(\d{4}\.\d{4,5})", html)))
    cpath.write_text(json.dumps(ids, indent=2), encoding="utf-8")
    return ids


def _is_experimental_or_dft(title: str, abstract: str, blacklist: list[str]) -> bool:
    blob = f"{title} {abstract}".lower()
    return any(term.lower() in blob for term in blacklist)


def _has_ai_ism(text: str) -> bool:
    return any(pat.search(text) for _name, pat in AI_ISM_PATTERNS)


def _has_anchor_connector(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def _download_eprint_cached(arxiv_id: str, cache_dir: Path, user_agent: str, delay: float) -> bytes | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = arxiv_id.replace("/", "_")
    fpath = cache_dir / f"{safe}.eprint"
    miss_marker = cache_dir / f"{safe}.miss"
    if fpath.exists():
        return fpath.read_bytes()
    if miss_marker.exists():
        return None
    time.sleep(delay)
    try:
        raw = _http_get(f"https://arxiv.org/e-print/{arxiv_id}", user_agent, retries=2, delay=2.0)
    except Exception:
        miss_marker.write_text("fetch_error", encoding="utf-8")
        return None
    if raw.startswith(b"%PDF") or raw.startswith(b"<!DOCTYPE") or raw.startswith(b"<html"):
        miss_marker.write_text("non_tex", encoding="utf-8")
        return None
    fpath.write_bytes(raw)
    return raw


def discover_candidate_papers(recipe: dict, cache_root: Path) -> dict[str, list[PaperMeta]]:
    """Discover and classify candidate published papers across Pools A, B, and C."""
    meta_cache = cache_root / "metadata"
    ua = recipe["user_agent"]
    delay = float(recipe["polite_request_delay_seconds"])
    allowed_cats = set(recipe["allowed_physics_categories"])
    exp_blacklist = recipe["broad_topic_pool"]["experimental_blacklist"]

    seen_ids: set[str] = set()
    by_pool: dict[str, list[PaperMeta]] = {"group": [], "curated": [], "broad_topic": []}

    # --- Pool C: Optional research-group papers (discover first so group IDs stay cleanly tagged) ---
    gcfg = recipe.get("group_pool") or {}
    group_label = str(gcfg.get("label") or "group")
    group_ids = _fetch_group_arxiv_ids(str(gcfg.get("author_page_url") or ""), meta_cache, ua)
    for start in range(0, len(group_ids), 35):
        batch = group_ids[start : start + 35]
        q = f"id_list={','.join(batch)}&max_results={len(batch)}"
        entries = _query_arxiv_cached(q, meta_cache, f"group_batch_{start}", ua, delay)
        for e in entries:
            aid = e["arxiv_id"]
            if aid in seen_ids:
                continue
            yr = e["published_year"]
            if not (gcfg["min_year"] <= yr <= gcfg["max_year"]):
                continue
            style = classify_aps_style(e["journal_ref"], e["doi"])
            if style is None:
                continue
            seen_ids.add(aid)
            by_pool["group"].append(
                PaperMeta(
                    arxiv_id=aid,
                    versioned_id=e["versioned_id"],
                    title=e["title"],
                    abstract=e["abstract"],
                    authors=e["authors"],
                    categories=e["categories"],
                    published_year=yr,
                    journal_ref=e["journal_ref"],
                    doi=e["doi"],
                    style=style,
                    pool="group",
                    matched_author=group_label,
                )
            )

    # --- Pool A: Optional curated author pool ---
    ccfg = recipe.get("curated_pool") or {}
    for a_spec in ccfg.get("authors") or []:
        a_query = a_spec["query"]
        aliases = a_spec["aliases"]
        slug = re.sub(r"[^a-z0-9]+", "_", a_query.lower()).strip("_")
        sq = urllib.parse.quote(f'au:"{a_query}"')
        params = (
            f"search_query={sq}&start=0&max_results={ccfg['max_results_per_author']}"
            f"&sortBy=submittedDate&sortOrder=descending"
        )
        entries = _query_arxiv_cached(params, meta_cache, f"author_{slug}", ua, delay)
        for e in entries:
            aid = e["arxiv_id"]
            if aid in seen_ids:
                continue
            yr = e["published_year"]
            if not (ccfg["min_year"] <= yr <= ccfg["max_year"]):
                continue
            if not (set(e["categories"]) & allowed_cats):
                continue
            if not _author_matches(e["authors"], aliases):
                continue
            if _is_experimental_or_dft(e["title"], e["abstract"], exp_blacklist):
                continue
            style = classify_aps_style(e["journal_ref"], e["doi"])
            if style is None:
                continue
            seen_ids.add(aid)
            by_pool["curated"].append(
                PaperMeta(
                    arxiv_id=aid,
                    versioned_id=e["versioned_id"],
                    title=e["title"],
                    abstract=e["abstract"],
                    authors=e["authors"],
                    categories=e["categories"],
                    published_year=yr,
                    journal_ref=e["journal_ref"],
                    doi=e["doi"],
                    style=style,
                    pool="curated",
                    matched_author=a_query,
                )
            )

    # --- Pool B: Broad topic-filtered generalization backfill ---
    bcfg = recipe["broad_topic_pool"]
    for q_idx, raw_q in enumerate(bcfg["queries"]):
        sq = urllib.parse.quote(raw_q)
        for start in (0, bcfg["max_results_per_query"]):
            params = (
                f"search_query={sq}&start={start}&max_results={bcfg['max_results_per_query']}"
                f"&sortBy=submittedDate&sortOrder=descending"
            )
            entries = _query_arxiv_cached(params, meta_cache, f"topic_{q_idx}_{start}", ua, delay)
            for e in entries:
                aid = e["arxiv_id"]
                if aid in seen_ids:
                    continue
                yr = e["published_year"]
                if not (bcfg["min_year"] <= yr <= bcfg["max_year"]):
                    continue
                if not (set(e["categories"]) & allowed_cats):
                    continue
                if _is_experimental_or_dft(e["title"], e["abstract"], exp_blacklist):
                    continue
                style = classify_aps_style(e["journal_ref"], e["doi"])
                if style is None:
                    continue
                seen_ids.add(aid)
                by_pool["broad_topic"].append(
                    PaperMeta(
                        arxiv_id=aid,
                        versioned_id=e["versioned_id"],
                        title=e["title"],
                        abstract=e["abstract"],
                        authors=e["authors"],
                        categories=e["categories"],
                        published_year=yr,
                        journal_ref=e["journal_ref"],
                        doi=e["doi"],
                        style=style,
                        pool="broad_topic",
                        matched_author="",
                    )
                )

    return by_pool


def _select_group_splits(
    group_papers: list[PaperMeta],
    blind_prl: int,
    blind_prb: int,
) -> tuple[set[str], list[PaperMeta]]:
    """Deterministically reserve whole research-group papers for blind_eval (never in train)."""
    blind_ids: set[str] = set()
    for style, want in (("prl", blind_prl), ("prb_prx", blind_prb)):
        cands = sorted(
            [p for p in group_papers if p.style == style],
            key=lambda p: (-p.published_year, p.arxiv_id),
        )
        # Take evenly spaced papers (mix of recent + pre-2022) for representative blind eval
        chosen = cands[:want] if len(cands) <= want else [
            cands[int(i * len(cands) / want)] for i in range(want)
        ]
        for p in chosen:
            blind_ids.add(p.arxiv_id)
    return blind_ids, group_papers


def _interleave_by_author(papers: list[PaperMeta], max_per_author: int, seed: int = 42) -> list[PaperMeta]:
    """Round-robin papers across authors so no single author dominates the pool."""
    rng = random.Random(seed)
    by_author: dict[str, list[PaperMeta]] = defaultdict(list)
    for p in papers:
        by_author[p.matched_author or "broad"].append(p)
    authors = sorted(by_author.keys())
    rng.shuffle(authors)
    for a in authors:
        rng.shuffle(by_author[a])
        by_author[a] = by_author[a][:max_per_author]

    ordered: list[PaperMeta] = []
    while True:
        added = False
        for a in authors:
            if by_author[a]:
                ordered.append(by_author[a].pop(0))
                added = True
        if not added:
            break
    return ordered


def harvest_corpus(
    recipe_path: Path,
    work_dir: Path,
    *,
    seed: int = 42,
) -> dict:
    """Run full Phase 1B harvest: discover -> download/cache e-prints -> extract -> balance -> export."""
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    cache_root = work_dir / "data" / "cache"
    eprint_cache = cache_root / "eprints"
    out_corpus_dir = work_dir / "data" / "human_corpus"
    out_aiize_dir = work_dir / "data" / "01_to_aiize"
    out_corpus_dir.mkdir(parents=True, exist_ok=True)
    out_aiize_dir.mkdir(parents=True, exist_ok=True)

    ua = recipe["user_agent"]
    ep_delay = float(recipe["eprint_delay_seconds"])
    pf = recipe["paragraph_filter"]
    gcfg = recipe["group_pool"]
    anchor_blacklist = gcfg["anchor_connector_blacklist"]

    print("[harvest] Discovering published PRL / PRB / PRX / PRXQ / PRR papers on arXiv...", flush=True)
    by_pool = discover_candidate_papers(recipe, cache_root)
    for pname, plist in by_pool.items():
        c = Counter(p.style for p in plist)
        print(f"  pool={pname:12s}: total={len(plist):4d}  prl={c['prl']:4d}  prb_prx={c['prb_prx']:4d}", flush=True)

    group_blind_ids, _ = _select_group_splits(
        by_pool["group"],
        gcfg["blind_eval_papers_prl"],
        gcfg["blind_eval_papers_prb_prx"],
    )

    rng = random.Random(seed)
    seen_text_hashes: set[str] = set()
    all_records: list[dict] = []
    stats: dict = {"styles": {}, "discovered": {k: len(v) for k, v in by_pool.items()}}

    def harvest_from_papers(
        papers: list[PaperMeta],
        *,
        style: str,
        quota: int,
        max_per_paper: int,
        split_label: str,
        filter_ai_isms_2023plus: bool = False,
        filter_anchor_connectors: bool = False,
        consumed_ids: set[str] | None = None,
    ) -> list[dict]:
        collected: list[dict] = []
        processed = 0
        for pm in papers:
            if len(collected) >= quota:
                break
            if consumed_ids is not None and pm.arxiv_id in consumed_ids:
                continue
            processed += 1
            if consumed_ids is not None:
                consumed_ids.add(pm.arxiv_id)
            raw_bytes = _download_eprint_cached(pm.arxiv_id, eprint_cache, ua, ep_delay)
            if raw_bytes is None:
                continue
            tex = extract_main_tex_from_eprint(raw_bytes)
            if not tex:
                continue
            abstract_ep = extract_abstract_from_tex(
                tex,
                paper_id=f"arXiv:{pm.arxiv_id}",
                style=style,
                source_type=pm.pool,
                year=pm.published_year,
            )
            paras = extract_paragraphs_from_tex(
                tex,
                paper_id=f"arXiv:{pm.arxiv_id}",
                style=style,
                source_type=pm.pool,
                year=pm.published_year,
                min_words=pf["min_words"],
                max_words=pf["max_words"],
                max_math_ratio=pf["max_math_ratio"],
            )
            if not paras and abstract_ep is None:
                continue

            # Prioritize 1 abstract + up to 3-4 intro paragraphs per paper, then sample body uniformly
            intros = [p for p in paras if p.section_role == "intro"]
            bodies = [p for p in paras if p.section_role != "intro"]
            max_intro = 3 if style == "prl" else 4
            selected: list = []
            if abstract_ep is not None:
                selected.append(abstract_ep)
            selected.extend(intros[:max_intro])
            rem = max(0, max_per_paper - len(selected))
            if rem > 0 and bodies:
                if len(bodies) > rem:
                    step = len(bodies) / rem
                    selected.extend(bodies[int(i * step)] for i in range(rem))
                else:
                    selected.extend(bodies)
            # If body was sparse and extra intro paragraphs remain, backfill up to max_per_paper
            if len(selected) < max_per_paper and len(intros) > max_intro:
                selected.extend(intros[max_intro : max_intro + (max_per_paper - len(selected))])

            for p in selected:
                if len(collected) >= quota:
                    break
                if filter_ai_isms_2023plus and (pm.published_year >= 2023) and _has_ai_ism(p.masked_text):
                    continue
                if filter_anchor_connectors and _has_anchor_connector(p.masked_text, anchor_blacklist):
                    continue
                th = hashlib.sha256(p.masked_text.lower().encode("utf-8")).hexdigest()[:16]
                if th in seen_text_hashes:
                    continue
                seen_text_hashes.add(th)
                collected.append(
                    {
                        "paragraph_id": p.paragraph_id,
                        "paper_id": p.paper_id,
                        "style": style,
                        "section_role": p.section_role,
                        "source_type": pm.pool,
                        "split": split_label,
                        "year": pm.published_year,
                        "journal_ref": pm.journal_ref or pm.doi,
                        "matched_author": pm.matched_author,
                        "authors": pm.authors[:6],
                        "title": pm.title,
                        "word_count": p.word_count,
                        "math_token_ratio": p.math_token_ratio,
                        "raw_tex": p.raw_tex,
                        "masked_text": p.masked_text,
                        "mapping": p.mapping,
                    }
                )
            if processed % 25 == 0:
                print(
                    f"    [{style}/{split_label}] scanned {processed} papers -> {len(collected)}/{quota} paragraphs",
                    flush=True,
                )
        return collected

    for style in ("prl", "prb_prx"):
        tcfg = recipe["targets"][style]
        tv_quota = int(tcfg["train_val_paragraphs"])
        be_quota = int(tcfg["blind_eval_paragraphs"])
        max_pp = int(tcfg["max_paragraphs_per_paper"])
        max_pa = int(tcfg["max_papers_per_author"])
        shares = tcfg["pool_shares"]

        print(f"\n[harvest] === Style: {style} (target train/val={tv_quota}, blind_eval={be_quota}) ===", flush=True)

        group_blind_papers = [p for p in by_pool["group"] if p.style == style and p.arxiv_id in group_blind_ids]
        group_anchor_papers = [p for p in by_pool["group"] if p.style == style and p.arxiv_id not in group_blind_ids]

        curated_all = _interleave_by_author(
            [p for p in by_pool["curated"] if p.style == style],
            max_per_author=max_pa,
            seed=seed,
        )
        curated_blind_papers = curated_all[:14]
        curated_train_papers = curated_all[14:]

        broad_all = [p for p in by_pool["broad_topic"] if p.style == style]
        rng.shuffle(broad_all)

        be_group_recs = harvest_from_papers(
            group_blind_papers,
            style=style,
            quota=max(20, be_quota // 2),
            max_per_paper=max_pp,
            split_label="blind_eval",
        )
        be_curated_recs = harvest_from_papers(
            curated_blind_papers,
            style=style,
            quota=max(0, be_quota - len(be_group_recs)),
            max_per_paper=min(8, max_pp),
            split_label="blind_eval",
        )
        blind_recs = be_group_recs + be_curated_recs
        print(
            f"  [blind_eval] total={len(blind_recs)} (group={len(be_group_recs)}, curated={len(be_curated_recs)})",
            flush=True,
        )

        consumed_tv: set[str] = set()
        q_group = int(tv_quota * shares["group_anchor"])
        q_curated = int(tv_quota * shares["curated_authors"])

        tv_group_recs = harvest_from_papers(
            group_anchor_papers,
            style=style,
            quota=q_group,
            max_per_paper=max_pp,
            split_label="train_val",
            filter_anchor_connectors=True,
            consumed_ids=consumed_tv,
        )
        curated_target = q_curated + max(0, q_group - len(tv_group_recs))
        tv_curated_recs = harvest_from_papers(
            curated_train_papers,
            style=style,
            quota=curated_target,
            max_per_paper=max_pp,
            split_label="train_val",
            consumed_ids=consumed_tv,
        )
        broad_target = tv_quota - len(tv_group_recs) - len(tv_curated_recs)
        tv_broad_recs = harvest_from_papers(
            broad_all,
            style=style,
            quota=max(0, broad_target),
            max_per_paper=min(8, max_pp),
            split_label="train_val",
            filter_ai_isms_2023plus=True,
            consumed_ids=consumed_tv,
        )
        shortfall = tv_quota - (len(tv_group_recs) + len(tv_curated_recs) + len(tv_broad_recs))
        if shortfall > 0:
            extra_curated = harvest_from_papers(
                curated_train_papers,
                style=style,
                quota=shortfall,
                max_per_paper=max_pp,
                split_label="train_val",
                consumed_ids=consumed_tv,
            )
            tv_curated_recs.extend(extra_curated)

        train_val_recs = tv_group_recs + tv_curated_recs + tv_broad_recs
        print(
            f"  [train_val]  total={len(train_val_recs)} "
            f"(curated={len(tv_curated_recs)}, broad={len(tv_broad_recs)}, group={len(tv_group_recs)})",
            flush=True,
        )

        # Assign deterministic paper-level train vs val split (~92% train / ~8% val)
        for r in train_val_recs:
            h = int(hashlib.sha256(r["paper_id"].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            r["split"] = "val" if h < 0.08 else "train"

        style_recs = train_val_recs + blind_recs
        all_records.extend(style_recs)

        # Write per-style human corpus JSONL
        style_path = out_corpus_dir / f"human_{style}.jsonl"
        with style_path.open("w", encoding="utf-8") as fh:
            for r in style_recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Verify strict paper-level disjointness between train/val and blind_eval
        tv_papers = {r["paper_id"] for r in train_val_recs}
        be_papers = {r["paper_id"] for r in blind_recs}
        assert tv_papers.isdisjoint(be_papers), f"Paper leakage in {style}: {tv_papers & be_papers}"

        wc_vals = [r["word_count"] for r in style_recs]
        mr_vals = [r["math_token_ratio"] for r in style_recs]
        stats["styles"][style] = {
            "total_paragraphs": len(style_recs),
            "by_split": dict(Counter(r["split"] for r in style_recs)),
            "by_section_role": dict(Counter(r.get("section_role", "body") for r in style_recs)),
            "by_pool": dict(Counter(r["source_type"] for r in style_recs)),
            "unique_papers": len({r["paper_id"] for r in style_recs}),
            "unique_papers_train_val": len(tv_papers),
            "unique_papers_blind_eval": len(be_papers),
            "blind_eval_papers": sorted(be_papers),
            "top_authors": Counter(r["matched_author"] for r in style_recs if r["matched_author"]).most_common(12),
            "year_distribution": dict(sorted(Counter(r["year"] for r in style_recs).items())),
            "avg_word_count": round(sum(wc_vals) / max(len(wc_vals), 1), 1),
            "avg_math_ratio": round(sum(mr_vals) / max(len(mr_vals), 1), 3),
        }

    all_path = out_corpus_dir / "human_all.jsonl"
    with all_path.open("w", encoding="utf-8") as fh:
        for r in all_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export 01_to_aiize handoff pack (combined, per-style, train pilot, and v2 templates)
    handoff_summary = export_aiize_pack(all_path, out_aiize_dir)

    stats["handoff"] = handoff_summary
    stats_path = out_corpus_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_aiize_dir / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats
