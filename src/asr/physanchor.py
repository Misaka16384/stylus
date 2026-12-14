"""Deterministic PhysAnchor (`physanchor.toml` + optional dynamic evaluation JSON) -> Paragraph Skeleton IR exporter.

Projects a selected subgraph of a PhysAnchor claim-evidence ledger onto the compact,
pure-text Paragraph Skeleton IR consumed by the local ASR drafting Brush:

    [ROLE] abstract | intro | setup | derivation | result | discussion
    [TRANSITION] <optional 1-line link from previous paragraph>
    [POINTS]
    - [rigor: definition] ...
    - [rigor: literature] ...
    - [rigor: proof | derivation | numerical | conjecture] ...
    [CONDITIONS]
    - ...
    [CAVEATS]
    - ...

Zero LLM calls: epistemic rigor tags, scopes, stated/unstated hypotheses, open
obligations, and blocking review findings are mapped deterministically from the
PhysAnchor manifest. When authoritative dynamic grading JSON from PhysAnchor
(`physanchor frontier --json` -> `physanchor.frontier.v0`, or `physanchor report --json`
-> `physanchor.report.v0`) is supplied, this exporter consumes the computed `AGrade`
(`F/P2/P1/D/C/NONE`), `KGrade` (`K0..K4`), active blockers, sticky refutation records,
and enforces a hard `RefutedNodeError` guard against drafting refuted claims/nodes.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_ROLES = ("abstract", "intro", "setup", "derivation", "result", "discussion")
_BIBTEX_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")


class RefutedNodeError(RuntimeError):
    """Raised when attempting to export a PhysAnchor subgraph containing a REFUTED node/claim."""

    def __init__(self, refuted_ids: list[str]) -> None:
        self.refuted_ids = list(refuted_ids)
        super().__init__(
            f"Refusing to draft refuted PhysAnchor node(s): {', '.join(self.refuted_ids)}. "
            "Pass allow_refuted=True (or --allow-refuted) only to draft an explicit negative/refutation discussion."
        )


@dataclass
class PhysAnchorExportResult:
    project: str
    selected_nodes: list[str]
    included_nodes: list[str]
    role: str
    skeleton_text: str
    open_caveat_count: int = 0
    refuted_nodes: list[str] = field(default_factory=list)
    used_dynamic_grades: bool = False
    warnings: list[str] = field(default_factory=list)


def _format_scope(scope: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for k, v in scope.items():
        if isinstance(v, dict) and "range" in v:
            rng = v["range"]
            if isinstance(rng, list) and len(rng) >= 2:
                items.append(f"{k} in [{rng[0]}, {rng[1]}]")
            else:
                items.append(f"{k}: {v}")
        else:
            items.append(f"{k}: {v}")
    return items


def _clean_line(text: str) -> str:
    return " ".join(text.strip().split())


def _resolve_citation_key(nid: str, node: dict[str, Any]) -> str:
    """Resolve the best BibTeX citation key for a PhysAnchor `[[citations]]` node.

    Priority:
    1. Explicit `bibtex_key` display field if present;
    2. First BibTeX-shaped alias in `aliases` (already in PhysAnchor's `DISPLAY_METADATA_FIELDS`);
    3. `ref` if it is a single BibTeX-shaped key without whitespace (as emitted by `physanchor scan-tex`);
    4. Fallback: node ID with leading `CIT-` stripped.
    """
    explicit = str(node.get("bibtex_key") or "").strip()
    if explicit and _BIBTEX_KEY_RE.match(explicit):
        return explicit

    for alias in node.get("aliases", []) or []:
        cand = str(alias).strip()
        if cand and _BIBTEX_KEY_RE.match(cand):
            return cand

    ref_val = str(node.get("ref") or "").strip()
    if ref_val and _BIBTEX_KEY_RE.match(ref_val):
        return ref_val

    return nid.replace("CIT-", "") if nid.startswith("CIT-") else nid


def _parse_dynamic_eval(eval_json: Path | dict[str, Any] | None) -> dict[str, Any] | None:
    """Parse authoritative `physanchor.frontier.v0` or `physanchor.report.v0` JSON."""
    if eval_json is None:
        return None
    if isinstance(eval_json, Path):
        data = json.loads(eval_json.read_text(encoding="utf-8-sig"))
    else:
        data = dict(eval_json)

    claims_by_id: dict[str, dict[str, Any]] = {}
    for c in data.get("claims", []) or []:
        cid = c.get("id") or c.get("claim_id")
        if cid:
            claims_by_id[str(cid)] = c

    nodes_by_id: dict[str, dict[str, Any]] = {}
    for key in ("nodes", "next", "unverified", "weakest_links", "unverified_queue"):
        for n in data.get(key, []) or []:
            nid = n.get("node_id") or n.get("id")
            if nid and str(nid) not in nodes_by_id:
                nodes_by_id[str(nid)] = n

    refuted_set: set[str] = {str(x) for x in (data.get("refuted", []) or [])}
    for nid, n in nodes_by_id.items():
        if n.get("refuted"):
            refuted_set.add(nid)
    for cid, c in claims_by_id.items():
        if str(c.get("empirical", "")).upper() == "REFUTED_IN_SCOPE":
            refuted_set.add(cid)

    refutation_record_claims: set[str] = {str(x) for x in (data.get("refutation_records", []) or [])}
    return {
        "schema": str(data.get("schema", "")),
        "claims": claims_by_id,
        "nodes": nodes_by_id,
        "refuted": refuted_set,
        "refutation_record_claims": refutation_record_claims,
    }


def _claim_floor_from_dynamic(claim_eval: dict[str, Any]) -> str | None:
    grades = claim_eval.get("grades")
    if isinstance(grades, dict) and grades.get("floor"):
        return str(grades["floor"]).upper()
    if claim_eval.get("floor"):
        return str(claim_eval["floor"]).upper()
    return None


def _claim_corr_from_dynamic(claim_eval: dict[str, Any]) -> tuple[str | None, str | None]:
    grades = claim_eval.get("grades")
    if isinstance(grades, dict):
        k = str(grades.get("corroboration", "")).upper() or None
        note = str(grades.get("corroboration_note") or "").strip() or None
        return k, note
    k = str(claim_eval.get("corroboration", "")).upper() or None
    return k, None


def _map_grade_to_rigor(
    grade: str,
    *,
    claim_kind: str = "",
    has_open_caveat: bool = False,
) -> str:
    """Map authoritative PhysAnchor AGrade (`F/P2/P1/D/C/NONE`) conservatively to ASR Skeleton IR rigor."""
    g = grade.upper()
    if claim_kind == "numerical":
        return "numerical"
    if g in ("F", "P2"):
        return "derivation" if has_open_caveat else "proof"
    if g in ("P1", "D"):
        return "derivation"
    return "conjecture"


def _infer_claim_rigor(
    claim: dict[str, Any],
    steps_by_id: dict[str, dict[str, Any]],
    has_open_caveat: bool,
    *,
    claim_eval: dict[str, Any] | None = None,
) -> str:
    """Map PhysAnchor claim grade/kind + supporting step rigor into a conservative IR rigor tag."""
    kind = str(claim.get("kind", "")).lower()
    if claim_eval is not None:
        floor = _claim_floor_from_dynamic(claim_eval)
        if floor:
            return _map_grade_to_rigor(floor, claim_kind=kind, has_open_caveat=has_open_caveat)

    if kind == "conjecture":
        return "conjecture"
    if kind == "numerical":
        return "numerical"

    sup_rigors: list[str] = []
    for sid in claim.get("supported_by", []) or []:
        step = steps_by_id.get(sid)
        if step:
            sup_rigors.append(str(step.get("rigor", "derivation")).lower())

    if "conjecture" in sup_rigors:
        return "conjecture"
    if "derivation" in sup_rigors:
        return "derivation"
    if not sup_rigors:
        return "conjecture"
    if has_open_caveat:
        return "derivation"
    return "proof"


def list_physanchor_nodes(toml_path: Path) -> list[dict[str, str]]:
    """Return a summary list of exportable nodes in a `physanchor.toml` ledger."""
    data = tomllib.loads(toml_path.read_text(encoding="utf-8-sig"))
    out: list[dict[str, str]] = []
    for section, kind_label, text_key in (
        ("claims", "claim", "statement"),
        ("prose_steps", "prose_step", "conclusion"),
        ("hypotheses", "hypothesis", "text"),
        ("definitions", "definition", "text"),
        ("citations", "citation", "statement"),
    ):
        for item in data.get(section, []) or []:
            out.append(
                {
                    "id": str(item.get("id", "")),
                    "type": kind_label,
                    "label": str(item.get("display_label") or ""),
                    "preview": _clean_line(str(item.get(text_key, "")))[:120],
                }
            )
    return out


def export_physanchor_skeleton(
    toml_path: Path,
    node_ids: list[str] | None = None,
    *,
    include_closure: bool = True,
    role: str = "derivation",
    transition: str = "",
    eval_json: Path | dict[str, Any] | None = None,
    allow_refuted: bool = False,
) -> PhysAnchorExportResult:
    """Deterministically project a PhysAnchor manifest (or node subset) into Paragraph Skeleton IR.

    When `eval_json` (`physanchor frontier --json` or `physanchor report --json`) is supplied:
    - Computes authoritative rigor tags directly from PhysAnchor's evaluated grades (`F/P2/P1/D/C/NONE`),
      including `[[lean_steps]]` `formalizes` upgrades and `K0..K4` corroboration;
    - Surfaces active blockers, sticky falsity records, and undischarged obligations into `[CAVEATS]`;
    - Raises `RefutedNodeError` if any included node or selected claim is `REFUTED` / `REFUTED_IN_SCOPE`
      (unless `allow_refuted=True`, in which case it emits an explicit `[REFUTED — DO NOT DRAFT AS RESULT]` caveat).

    When `role == "abstract"`, emits only the selected/core headline claims in `[POINTS]` (still
    walking the closure to collect all scopes, hypotheses, and open caveats so the abstract never
    overclaims beyond the ledger's weakest link).
    """
    if role not in VALID_ROLES:
        raise ValueError(f"Unknown role '{role}'. Expected one of: {', '.join(VALID_ROLES)}")

    data = tomllib.loads(toml_path.read_text(encoding="utf-8-sig"))
    project = str(data.get("project", toml_path.stem))
    dyn = _parse_dynamic_eval(eval_json)

    claims = {n["id"]: n for n in (data.get("claims", []) or []) if "id" in n}
    steps = {n["id"]: n for n in (data.get("prose_steps", []) or []) if "id" in n}
    hyps = {n["id"]: n for n in (data.get("hypotheses", []) or []) if "id" in n}
    defs = {n["id"]: n for n in (data.get("definitions", []) or []) if "id" in n}
    cits = {n["id"]: n for n in (data.get("citations", []) or []) if "id" in n}
    findings = list(data.get("review_findings", []) or [])

    all_nodes: dict[str, tuple[str, dict[str, Any]]] = {}
    for k, v in claims.items():
        all_nodes[k] = ("claim", v)
    for k, v in steps.items():
        all_nodes[k] = ("prose_step", v)
    for k, v in hyps.items():
        all_nodes[k] = ("hypothesis", v)
    for k, v in defs.items():
        all_nodes[k] = ("definition", v)
    for k, v in cits.items():
        all_nodes[k] = ("citation", v)

    warnings: list[str] = []

    if node_ids:
        roots = [nid.strip() for nid in node_ids if nid.strip()]
        missing = [nid for nid in roots if nid not in all_nodes]
        if missing:
            raise KeyError(f"Unknown PhysAnchor node ID(s): {', '.join(missing)}")
    else:
        core = [cid for cid, c in claims.items() if c.get("importance") == "core"]
        roots = core or list(claims.keys())
        if not roots:
            roots = list(steps.keys())

    visited: set[str] = set()
    visiting: set[str] = set()
    ordered_ids: list[str] = []

    def deps_of(nid: str) -> list[str]:
        ntype, node = all_nodes[nid]
        d: list[str] = []
        if ntype == "claim":
            d.extend(node.get("assumes", []) or [])
            d.extend(node.get("depends_on_claims", []) or [])
            d.extend(node.get("supported_by", []) or [])
        elif ntype == "prose_step":
            d.extend(node.get("assumptions", []) or [])
        return [x for x in d if x in all_nodes]

    def dfs(nid: str) -> None:
        if nid in visited:
            return
        if nid in visiting:
            warnings.append(f"cycle_detected_at:{nid}")
            return
        visiting.add(nid)
        if include_closure:
            for dep in deps_of(nid):
                dfs(dep)
        visiting.remove(nid)
        visited.add(nid)
        ordered_ids.append(nid)

    for r in roots:
        dfs(r)

    included_set = set(ordered_ids)

    # Hard REFUTED guard when dynamic PhysAnchor evaluation is supplied
    refuted_in_subgraph: list[str] = []
    if dyn is not None:
        refuted_in_subgraph = [nid for nid in ordered_ids if nid in dyn["refuted"]]
        if refuted_in_subgraph and not allow_refuted:
            raise RefutedNodeError(refuted_in_subgraph)

    # Collect discharged obligations inside the selected graph
    discharged_obls: set[str] = set()
    for nid in ordered_ids:
        ntype, node = all_nodes[nid]
        if ntype == "prose_step":
            for d_ref in node.get("discharges", []) or []:
                discharged_obls.add(str(d_ref))

    points: list[str] = []
    conditions: list[str] = []
    caveats: list[str] = []
    seen_conds: set[str] = set()
    seen_caveats: set[str] = set()
    nodes_with_caveats: set[str] = set()

    def add_cond(text: str) -> None:
        t = _clean_line(text)
        if t and t not in seen_conds:
            seen_conds.add(t)
            conditions.append(t)

    def add_caveat(owner_id: str, text: str) -> None:
        nodes_with_caveats.add(owner_id)
        t = _clean_line(text)
        if t and t not in seen_caveats:
            seen_caveats.add(t)
            caveats.append(t)

    # Surface refuted nodes explicitly if allow_refuted=True
    for rnid in refuted_in_subgraph:
        warnings.append(f"refuted_node_allowed:{rnid}")
        add_caveat(rnid, f"[REFUTED — DO NOT DRAFT AS RESULT] Node {rnid} is refuted by PhysAnchor checks.")

    # First pass: collect hypotheses, open obligations, scopes, regimes, and dynamic blockers
    for nid in ordered_ids:
        ntype, node = all_nodes[nid]
        if ntype == "hypothesis":
            htext = _clean_line(str(node.get("text", "")))
            if node.get("origin") == "unstated":
                add_caveat(nid, f"Unstated assumption ({nid}): {htext}")
            else:
                add_cond(htext)
        elif ntype in ("prose_step", "citation"):
            for obl in node.get("obligations", []) or []:
                obl_key = f"{nid}.{obl.get('id', '')}"
                status = str(obl.get("status", "open")).lower()
                if status == "open" and obl_key not in discharged_obls and not obl.get("discharged_by"):
                    add_caveat(nid, f"Open obligation ({obl_key}): {_clean_line(str(obl.get('text', '')))}")
        elif ntype == "claim":
            scope = node.get("scope") or {}
            if isinstance(scope, dict):
                for s_item in _format_scope(scope):
                    add_cond(f"Scope ({nid}): {s_item}")
            for excl in node.get("scope_exclusions", []) or []:
                add_cond(f"Exclusion ({nid}): {_clean_line(str(excl))}")
            regime = str(node.get("regime", "")).strip()
            if regime in ("sampled_L", "sampled_chi"):
                add_caveat(
                    nid,
                    f"Finite-size / sampled regime ({nid}, regime={regime}): do not overclaim thermodynamic limit.",
                )

            if dyn is not None and nid in dyn["claims"]:
                ce = dyn["claims"][nid]
                k_grade, k_note = _claim_corr_from_dynamic(ce)
                if k_grade and k_grade != "K0":
                    note_txt = f" ({k_note})" if k_note else ""
                    add_cond(f"Corroboration ({nid}): {k_grade}{note_txt}")
                for b_node, b_codes in (ce.get("blockers") or {}).items():
                    if b_codes:
                        add_caveat(nid, f"Active blocker on {b_node} ({', '.join(str(x) for x in b_codes)}).")
                if nid in dyn["refutation_record_claims"]:
                    add_caveat(nid, f"Sticky refutation record attached to support of {nid}; qualify scope carefully.")
                det = ce.get("details") or {}
                for sb in det.get("sticky_blockers", []) or []:
                    add_caveat(nid, f"Sticky falsity record ({nid}): {_clean_line(str(sb))}")

    for f in findings:
        target = str(f.get("target", ""))
        fkind = str(f.get("kind", "")).lower()
        if target in included_set and fkind in ("gap", "missing_hypothesis"):
            add_caveat(target, f"Open {fkind} on {target}: {_clean_line(str(f.get('evidence', '')))}")

    def closure_of(start_id: str) -> set[str]:
        seen: set[str] = set()
        stack = [start_id]
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in all_nodes:
                continue
            seen.add(cur)
            stack.extend(deps_of(cur))
        return seen

    type_rank = {"definition": 0, "citation": 1, "prose_step": 2, "claim": 3}
    if role == "abstract":
        root_set = set(roots)
        point_nodes = [
            nid
            for nid in ordered_ids
            if all_nodes[nid][0] == "claim" and (nid in root_set or all_nodes[nid][1].get("importance") == "core")
        ]
        if not point_nodes:
            point_nodes = [nid for nid in ordered_ids if all_nodes[nid][0] in type_rank]
    else:
        point_nodes = [nid for nid in ordered_ids if all_nodes[nid][0] in type_rank]
    point_nodes.sort(key=lambda nid: type_rank[all_nodes[nid][0]])

    for nid in point_nodes:
        ntype, node = all_nodes[nid]
        if ntype == "definition":
            points.append(f"- [rigor: definition] {_clean_line(str(node.get('text', '')))}")
        elif ntype == "citation":
            stmt = _clean_line(str(node.get("statement", ""))).rstrip(".")
            cite_key = _resolve_citation_key(nid, node)
            points.append(f"- [rigor: literature] {stmt} (\\cite{{{cite_key}}}).")
        elif ntype == "prose_step":
            concl = _clean_line(str(node.get("conclusion", "")))
            dyn_node = dyn["nodes"].get(nid) if dyn is not None else None
            if dyn_node and dyn_node.get("A"):
                rigor = _map_grade_to_rigor(str(dyn_node["A"]), has_open_caveat=(nid in nodes_with_caveats))
            else:
                rigor = str(node.get("rigor", "derivation")).lower()
                if rigor not in ("proof", "derivation", "conjecture"):
                    rigor = "derivation"
            points.append(f"- [rigor: {rigor}] {concl}")
        elif ntype == "claim":
            stmt = _clean_line(str(node.get("statement", "")))
            has_open = bool(closure_of(nid) & nodes_with_caveats)
            ce = dyn["claims"].get(nid) if dyn is not None else None
            rigor = _infer_claim_rigor(node, steps, has_open_caveat=has_open, claim_eval=ce)
            if ce is None:
                review_kind = str((node.get("support_review") or {}).get("kind", "")).lower()
                if rigor == "proof" and review_kind != "human_signed":
                    warnings.append(f"claim_unsigned_kept_conservative:{nid}")
            else:
                floor = _claim_floor_from_dynamic(ce)
                if floor == "F":
                    add_cond(f"Formal verification ({nid}): Lean-checked floor F.")
            points.append(f"- [rigor: {rigor}] {stmt}")

    lines: list[str] = [f"[ROLE] {role}"]
    if transition.strip():
        lines.append(f"[TRANSITION] {_clean_line(transition)}")
    lines.append("[POINTS]")
    lines.extend(points if points else ["- [rigor: context] (no claim/step nodes selected)"])
    if conditions:
        lines.append("[CONDITIONS]")
        lines.extend(f"- {c}" for c in conditions)
    if caveats:
        lines.append("[CAVEATS]")
        lines.extend(f"- {c}" for c in caveats)

    return PhysAnchorExportResult(
        project=project,
        selected_nodes=roots,
        included_nodes=ordered_ids,
        role=role,
        skeleton_text="\n".join(lines),
        open_caveat_count=len(caveats),
        refuted_nodes=refuted_in_subgraph,
        used_dynamic_grades=(dyn is not None),
        warnings=warnings,
    )
