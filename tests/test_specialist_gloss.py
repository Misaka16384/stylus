"""Black-box unit and integration tests for unexplained specialist terms, DROPPED_TERM_GLOSS, and Cold-Start Reader protocol."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from asr.audit import (
    FIDELITY_BLOCKING_ALERT_CODES,
    HIGH_RISK_ALERT_CODES,
    audit_draft,
    check_skeleton_drift,
    evaluate_candidate_drift,
    extract_term_glosses,
    is_gloss_preserved_in_prose,
)
from asr.backend import RawCandidate
from asr.build_check import check_latex_build
from asr.cli import app
from asr.config import load_config
from asr.glossary_audit import (
    UNEXPLAINED_SPECIALIST_TERMS_CAP,
    audit_unexplained_specialist_terms,
)
from asr.mcp_server import build_mcp_server
from asr.pipeline import draft_paragraph, redraft_paragraph
from asr.rules import ProjectRules
from asr.scanner import SourceLine, scan_paper

REPO_ROOT = Path(__file__).resolve().parent.parent
runner = CliRunner()


# ---------------------------------------------------------------------------
# 1. Visibility-Lens Locator: unexplained_specialist_terms
# ---------------------------------------------------------------------------


def test_unexplained_specialist_terms_detection_exemptions_and_whitelists(tmp_path: Path) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We use the Casoratian to analyze local spin-chain modes in the Heisenberg model.
\end{abstract}
\maketitle
\section{Introduction}
We study a standard Ising Hamiltonian on a Hilbert space using Kramers--Wannier duality and Fourier transforms.
For $N = 4$, we invoke the Radon--Nikodym derivative on the local algebra.
We also apply Kaplansky's density theorem and the Cuntz algebra without further review.
In addition, we construct the Choi matrix, compute the Smith normal form, and restrict to a Hausdorff space.
Using the Casoratian (the discrete analogue of the Wronskian), we classify linear independence.
We require a PID and the GNS representation alongside an ultraweakly continuous functional.

% Explained terms that MUST NOT be flagged:
We use a Stinespring dilation (a representation of a quantum channel as an isometry into a larger Hilbert space).
The phases are related by Morita equivalence, i.e., having equivalent module categories.
We take the Pontryagin dual, namely the group of continuous characters, to label charges.
A Dedekind domain is defined as an integral domain where every nonzero proper ideal factors into prime ideals.
By a paracompact space we mean a topological space where every open cover admits a locally finite refinement.
We form the Gram matrix
\begin{equation}
G_{ij} = \langle \psi_i | \psi_j \rangle .
\end{equation}
\begin{definition}
A Groebner basis generates the leading-term ideal of a polynomial ring.
\end{definition}
We work over a unique factorization domain (UFD) with explicit bounds.

% Author surname citations MUST NOT be flagged:
Earlier work by Choi et al.~\cite{choi2020}, Kaplansky~\cite{kap1951}, and Cuntz and Smith~\cite{cs1980} established background bounds.

% Two specialist terms in one sentence: only the second is explained -> first MUST still be flagged:
Applying a Noetherian ring, we examine a Tychonoff space (a completely regular topological space separating points and closed sets).
\end{document}
""",
        encoding="utf-8",
    )

    sm_tex = tmp_path / "supplement.tex"
    sm_tex.write_text(
        r"""
\documentclass[aps,prl,onecolumn]{revtex4-2}
\begin{document}
\section{Technical Proofs}
In the supplement we compute the Wasserstein distance and invoke the Banach--Alaoglu theorem.
\end{document}
""",
        encoding="utf-8",
    )

    (tmp_path / "main.log").write_text(
        "[1]\n[2]\nOutput written on main.pdf (2 pages, 32000 bytes).\n",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex, sm_tex=sm_tex)
    by_canon = {item["canonical"]: item for item in rep.unexplained_specialist_terms}

    # Unexplained specialist terms MUST be surfaced
    for expected in (
        "Casoratian",
        "Radon--Nikodym",
        "Kaplansky",
        "Cuntz",
        "Choi",
        "Smith normal form",
        "Hausdorff",
        "PID",
        "GNS",
        "ultraweakly continuous",
        "Noetherian",
        "Wasserstein",
        "Banach--Alaoglu",
    ):
        assert expected in by_canon, f"Expected {expected!r} in unexplained_specialist_terms"

    # Casoratian appeared unexplained in abstract, then explained in main -> records explained_later_at
    assert by_canon["Casoratian"]["region"] == "abstract"
    assert by_canon["Casoratian"]["explained_later_at"] is not None
    assert by_canon["Casoratian"]["total_count"] == 2

    # SM-only unexplained terms carry region="supplement"
    assert by_canon["Wasserstein"]["region"] == "supplement"
    assert by_canon["Banach--Alaoglu"]["region"] == "supplement"

    # Locally explained terms, definition env, adjacent defining eq, and UFD expansion MUST NOT be flagged
    for explained in (
        "Stinespring",
        "Morita equivalence",
        "Pontryagin dual",
        "Dedekind domain",
        "paracompact",
        "Gram matrix",
        "Groebner basis",
        "UFD",
        "Tychonoff",
    ):
        assert explained not in by_canon, f"Explained term {explained!r} was falsely flagged"

    # Pre-cap count recorded cleanly
    assert rep.structure_summary["total_unexplained_specialist_terms"] == len(rep.unexplained_specialist_terms)

    # Visibility Lens Only: zero pass/fail verdicts and zero check-build downgrades
    for item in rep.unexplained_specialist_terms:
        assert "passed" not in item
        assert "failed" not in item
    build_rep = check_latex_build(main_tex, run_build=False, page_limit=4)
    assert build_rep.status == "ok"
    assert build_rep.compiled_ok is True

    # .asr-rules.yaml whitelists (`known_acronyms`, `allowed_jargon`, `allowed_compounds`)
    rules_path = tmp_path / ".asr-rules.yaml"
    rules_path.write_text(
        """
known_acronyms:
  - "PID"
  - "GNS"
allowed_jargon:
  - "Radon-Nikodym"
  - "ultraweakly continuous"
allowed_compounds:
  - "Smith normal form"
""",
        encoding="utf-8",
    )
    rep_wl, _ = scan_paper(main_tex, sm_tex=sm_tex, rules_path=rules_path)
    wl_canons = {item["canonical"] for item in rep_wl.unexplained_specialist_terms}
    for whitelisted in ("PID", "GNS", "Radon--Nikodym", "ultraweakly continuous", "Smith normal form"):
        assert whitelisted not in wl_canons
    assert "Kaplansky" in wl_canons
    assert "Hausdorff" in wl_canons


def test_unexplained_specialist_terms_author_citations_only_and_boundaries() -> None:
    # Empty input -> empty output
    empty_res = audit_unexplained_specialist_terms([])
    assert empty_res["unexplained_specialist_terms"] == []
    assert empty_res["total_unexplained_specialist_terms"] == 0
    assert "passed" not in empty_res
    assert "failed" not in empty_res

    # Pure author citations without mathematical nouns -> zero hits
    cite_lines = [
        SourceLine("m.tex", 1, r"Choi et al.~\cite{choi2020} studied open systems.", "main", 1),
        SourceLine("m.tex", 2, r"As proved by Kaplansky~\cite{kap1951}, the bound holds.", "main", 2),
        SourceLine("m.tex", 3, r"Cuntz and Krieger~\cite{ck1980} introduced symbolic dynamics.", "main", 3),
        SourceLine("m.tex", 4, r"Haagerup proved a related inequality.", "main", 4),
    ]
    cite_res = audit_unexplained_specialist_terms(cite_lines)
    assert cite_res["unexplained_specialist_terms"] == []

    # Cap behavior (`max_entries=3` with 6 distinct terms)
    many_lines = [
        SourceLine(
            "m.tex",
            1,
            "We combine the Casoratian, the Gram matrix, the Choi state, a Noetherian ring, a Hausdorff space, and a martingale.",
            "main",
            1,
        )
    ]
    capped = audit_unexplained_specialist_terms(many_lines, max_entries=3)
    assert len(capped["unexplained_specialist_terms"]) == 3
    assert capped["total_unexplained_specialist_terms"] == 6
    assert UNEXPLAINED_SPECIALIST_TERMS_CAP == 50


# ---------------------------------------------------------------------------
# 2. Author Term-Gloss Conservation (DROPPED_TERM_GLOSS)
# ---------------------------------------------------------------------------


def test_dropped_term_gloss_all_patterns_smooth_unpacking_and_blocking() -> None:
    # Backward compatibility of v4.3 HIGH_RISK_ALERT_CODES + inclusion in FIDELITY_BLOCKING_ALERT_CODES
    assert "DROPPED_TERM_GLOSS" not in HIGH_RISK_ALERT_CODES
    assert "DROPPED_TERM_GLOSS" in FIDELITY_BLOCKING_ALERT_CODES

    # 1. Parenthetical glosses: `normal (ultraweakly continuous)` & `a factor (a von Neumann algebra with trivial center)`
    orig_paren = (
        r"We restrict to normal (ultraweakly continuous) states on a factor "
        r"(a von Neumann algebra with trivial center $\mathcal{Z} = \mathbb{C} I$)."
    )
    glosses = extract_term_glosses(orig_paren)
    assert len(glosses) == 2
    assert glosses[0].gloss == "ultraweakly continuous"
    assert "von Neumann algebra with trivial center" in glosses[1].gloss

    # Smooth unpacking of parentheses into appositive clauses -> ZERO alerts!
    cand_unpacked = (
        r"We restrict to normal, ultraweakly continuous states on a factor, "
        r"namely a von Neumann algebra whose center $\mathcal{Z} = \mathbb{C} I$ is trivial."
    )
    rep_ok = audit_draft(orig_paren, cand_unpacked, strict_alerts=True)
    assert rep_ok.hard_passed is True
    assert rep_ok.fidelity_passed is True
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_ok.drift_alerts)
    assert rep_ok.missing_premises == []

    # Silent dropping of the first gloss while unpacking the second -> flags ONLY the dropped gloss!
    cand_drop_one = (
        r"We restrict to normal states on a factor, "
        r"namely a von Neumann algebra whose center $\mathcal{Z} = \mathbb{C} I$ is trivial."
    )
    rep_drop1 = audit_draft(orig_paren, cand_drop_one, strict_alerts=True)
    assert rep_drop1.hard_passed is False
    assert rep_drop1.fidelity_passed is False
    assert "high_drift_alert:DROPPED_TERM_GLOSS" in rep_drop1.hard_errors
    gloss_alert1 = next(a for a in rep_drop1.drift_alerts if a.code == "DROPPED_TERM_GLOSS")
    assert gloss_alert1.severity == "high"
    assert gloss_alert1.original_matches == ["ultraweakly continuous"]
    assert "ultraweakly continuous" in rep_drop1.missing_premises
    assert "DROPPED_TERM_GLOSS" in rep_drop1.claim_checklist[0].related_alerts

    # Gutting the second gloss (dropping `von Neumann`) while keeping `algebra` & `trivial center` -> MUST STILL BLOCK!
    cand_gutted = (
        r"We restrict to normal, ultraweakly continuous states on a factor, "
        r"an operator algebra with trivial center $\mathcal{Z} = \mathbb{C} I$."
    )
    rep_gut = audit_draft(orig_paren, cand_gutted, strict_alerts=True)
    assert rep_gut.fidelity_passed is False
    assert any(a.code == "DROPPED_TERM_GLOSS" for a in rep_gut.drift_alerts)

    # 2. Appositive `namely` and `i.e.` glosses
    orig_app = (
        "We evaluate the Casoratian, namely the discrete analogue of the Wronskian, "
        "over a PID, i.e., an integral domain in which every ideal is principal."
    )
    cand_app_ok = (
        "We evaluate the Casoratian (the discrete analog of the Wronskian) "
        "over a PID, meaning an integral domain whose ideals are all principal."
    )
    rep_app_ok = audit_draft(orig_app, cand_app_ok, strict_alerts=True)
    assert rep_app_ok.fidelity_passed is True
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_app_ok.drift_alerts)

    cand_app_drop = "We evaluate the Casoratian over a PID."
    rep_app_drop = audit_draft(orig_app, cand_app_drop, strict_alerts=True)
    assert rep_app_drop.hard_passed is False
    assert rep_app_drop.fidelity_passed is False
    alert_app = next(a for a in rep_app_drop.drift_alerts if a.code == "DROPPED_TERM_GLOSS")
    assert len(alert_app.original_matches) == 2
    assert any("Wronskian" in m for m in rep_app_drop.missing_premises)
    assert any("integral domain" in m for m in rep_app_drop.missing_premises)

    # 3. `By X we mean ...` and `X is defined as ...` (including optional math after term)
    orig_def = (
        r"By a \emph{Noetherian ring} $R$ we mean a ring in which every ideal is finitely generated. "
        "A Hausdorff space is defined as a topological space in which distinct points have disjoint neighborhoods."
    )
    cand_def_ok = (
        r"Every ideal in a Noetherian ring $R$ is finitely generated. "
        "In a Hausdorff space, distinct points admit disjoint topological neighborhoods."
    )
    rep_def_ok = audit_draft(orig_def, cand_def_ok, strict_alerts=True)
    assert rep_def_ok.fidelity_passed is True
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_def_ok.drift_alerts)

    cand_def_drop = r"We consider a Noetherian ring $R$. We also work on a Hausdorff space."
    rep_def_drop = audit_draft(orig_def, cand_def_drop, strict_alerts=True)
    assert rep_def_drop.fidelity_passed is False
    alert_def = next(a for a in rep_def_drop.drift_alerts if a.code == "DROPPED_TERM_GLOSS")
    assert len(alert_def.original_matches) == 2


def test_dropped_term_gloss_non_gloss_negative_controls_and_approved_rephrase_exemption() -> None:
    # Non-gloss parentheticals & pure-math definitions MUST NOT false-trigger
    orig = (
        r"Using density matrix renormalization group (DMRG), the Hamiltonian is defined as "
        r"$H = -J \sum_i Z_i Z_{i+1}$ on an $L \times L$ lattice (where $L \le 20$) "
        r"(see Ref.~\cite{wen1990} and Eq.~\eqref{eq:1}) in panel (a)."
    )
    cand = (
        r"With DMRG, we define $H = -J \sum_i Z_i Z_{i+1}$ on an $L \times L$ lattice "
        r"with $L \le 20$ following Ref.~\cite{wen1990} and Eq.~\eqref{eq:1} in panel (a)."
    )
    rep = audit_draft(orig, cand, strict_alerts=True)
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep.drift_alerts)

    # Exempt when a glossed deprecated phrase is explicitly in `approved_rephrases`
    orig_dep = "We inspect the parity wrapper (an auxiliary bitmask buffer) on the chain."
    cand_dep = "We inspect the parity operator on the chain."
    rep_dep = audit_draft(
        orig_dep,
        cand_dep,
        approved_rephrases={"parity wrapper": "parity operator"},
    )
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_dep.drift_alerts)

    # Stemmer guard: `general` MUST NOT falsely satisfy `generated`
    assert not is_gloss_preserved_in_prose(
        "finitely generated",
        "finite general",
    )


def test_check_skeleton_drift_catches_dropped_gloss_and_allows_unpacked_skeleton() -> None:
    original = (
        "We restrict to normal (ultraweakly continuous) states on a factor "
        "(a von Neumann algebra with trivial center).\r\n"
    )
    skel_dropped = (
        "[ROLE] setup\r\n"
        "[POINTS]\r\n"
        "- [rigor: definition] Restrict to normal states on a factor.\r\n"
        "- [rigor: context] States act on local observables.\r\n"
    )
    rep_drop = check_skeleton_drift(original, skel_dropped)
    assert any(a.code == "DROPPED_TERM_GLOSS" and a.severity == "high" for a in rep_drop.drift_alerts)

    skel_kept = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Restrict to normal, ultraweakly continuous states.\n"
        "- [rigor: definition] States act on a factor, namely a von Neumann algebra whose center is trivial.\n"
    )
    rep_ok = check_skeleton_drift(original, skel_kept)
    assert rep_ok.passed is True
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_ok.drift_alerts)


# ---------------------------------------------------------------------------
# 3. Pipeline Integration: draft_paragraph (auto_redraft) & redraft_paragraph
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_draft_and_redraft_pipeline_protect_author_term_glosses() -> None:
    cfg = load_config()
    original = (
        "We restrict to normal (ultraweakly continuous) states on a factor "
        "(a von Neumann algebra with trivial center)."
    )
    skeleton_with_gloss = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Restrict to normal (ultraweakly continuous) states on a factor "
        "(a von Neumann algebra with trivial center).\n"
    )

    # Part A: Round 1 drops gloss -> Tier 2 -> auto_redraft Round 2 unpacks smoothly -> Tier 0
    call_count = {"n": 0}
    seen_prompts: list[str] = []

    class _AutoRedraftGlossBackend:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            call_count["n"] += 1
            seen_prompts.append(prompt)
            if call_count["n"] == 1:
                # Drops both glosses -> MUST be demoted to Tier 2 via DROPPED_TERM_GLOSS
                txt = "We restrict to normal states on a factor."
            else:
                # Smoothly unpacks parentheses into appositive clauses -> MUST pass Tier 0!
                txt = (
                    "We restrict to normal, ultraweakly continuous states on a factor, "
                    "namely a von Neumann algebra whose center is trivial."
                )
            return [RawCandidate(i, base_seed + i, txt, txt) for i in range(n or 2)]

    # First verify without auto_redraft: Tier 2 + missing_premises_summary populated
    resp_no_auto = await draft_paragraph(
        skeleton_with_gloss,
        "prl",
        cfg,
        backend=_AutoRedraftGlossBackend(),
        n=2,
        original=original,
        auto_redraft=False,
    )
    assert resp_no_auto.tier0_count == 0
    assert resp_no_auto.candidates[0].fidelity_tier == 2
    assert resp_no_auto.candidates[0].needs_redraft is True
    assert "drift:DROPPED_TERM_GLOSS" in resp_no_auto.candidates[0].repair_needed
    assert "ultraweakly continuous" in resp_no_auto.missing_premises_summary
    assert "a von Neumann algebra with trivial center" in resp_no_auto.missing_premises_summary

    # Now verify with auto_redraft=True: automatically recovers Tier 0 in Round 2
    call_count["n"] = 0
    seen_prompts.clear()
    resp_auto = await draft_paragraph(
        skeleton_with_gloss,
        "prl",
        cfg,
        backend=_AutoRedraftGlossBackend(),
        n=2,
        original=original,
        auto_redraft=True,
    )
    assert resp_auto.redraft_rounds_run == 1
    assert resp_auto.tier0_count >= 1
    assert resp_auto.candidates[0].fidelity_tier == 0
    assert resp_auto.candidates[0].round_index == 2
    assert resp_auto.missing_premises_summary == []

    # Part B: Guided `redraft_paragraph` fed `audit_draft.missing_premises` directly
    audit_rep = audit_draft(original, "We restrict to normal states on a factor.")
    assert "ultraweakly continuous" in audit_rep.missing_premises
    assert "a von Neumann algebra with trivial center" in audit_rep.missing_premises

    skeleton_missing_gloss = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Restrict to normal states on a factor.\n"
    )
    redraft_prompts: list[str] = []

    class _GuidedRedraftBackend:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=1042, max_tokens_override=None
        ):
            redraft_prompts.append(prompt)
            c_still_dropped = "We restrict to normal states on a factor."
            # Smooth appositive rephrase (NOT verbatim parentheses or verbatim "with trivial center")!
            c_smooth = (
                "We restrict to normal, ultraweakly continuous states on a factor, "
                "namely a von Neumann algebra whose center is trivial."
            )
            outs = [c_still_dropped, c_smooth]
            return [RawCandidate(i, base_seed + i, outs[i % len(outs)], outs[i % len(outs)]) for i in range(n or 2)]

    redraft_resp = await redraft_paragraph(
        skeleton_missing_gloss,
        "prl",
        cfg,
        missing_premises=audit_rep.missing_premises,
        original=original,
        backend=_GuidedRedraftBackend(),
        n=2,
    )
    assert len(redraft_prompts) == 1
    assert "ultraweakly continuous" in redraft_prompts[0]
    assert "von Neumann algebra with trivial center" in redraft_prompts[0]
    assert redraft_resp.tier0_count == 1
    assert redraft_resp.candidates[0].fidelity_tier == 0
    assert "whose center is trivial" in redraft_resp.candidates[0].unmasked_text
    assert redraft_resp.candidates[1].fidelity_tier == 2


# ---------------------------------------------------------------------------
# 4. CLI, MCP (13-tool compatibility) & Cold-Start Reader Docs Invariants
# ---------------------------------------------------------------------------


class _OfflineMCPServer:
    def __init__(self, name: str, *, instructions: str = "", version: str = "") -> None:
        self.name = name
        self.instructions = instructions
        self.version = version
        self.tools: dict[str, object] = {}

    def tool(self):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _dec


@pytest.mark.asyncio
async def test_cli_and_mcp_specialist_terms_and_dropped_gloss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tex = tmp_path / "paper.tex"
    tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\section{Introduction}
We apply the Radon--Nikodym derivative and Smith normal form to a Casoratian matrix.
\end{document}
""",
        encoding="utf-8",
    )

    # CLI scan-paper JSON + human-readable summary
    res_json = runner.invoke(app, ["scan-paper", str(tex)])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    canons = {item["canonical"] for item in data["unexplained_specialist_terms"]}
    assert {"Radon--Nikodym", "Smith normal form", "Casoratian"} <= canons
    assert data["structure_summary"]["total_unexplained_specialist_terms"] >= 3

    res_human = runner.invoke(app, ["scan-paper", str(tex), "--no-json"])
    assert res_human.exit_code == 0, res_human.output
    assert "unexplained_specialist=" in res_human.output
    assert "Radon--Nikodym" in res_human.output

    # CLI audit --strict-alerts exits 2 when gloss dropped, 0 when unpacked
    orig_f = tmp_path / "orig.tex"
    drop_f = tmp_path / "drop.tex"
    ok_f = tmp_path / "ok.tex"
    orig_f.write_text("We study normal (ultraweakly continuous) states on a chain.", encoding="utf-8")
    drop_f.write_text("We study normal states on a chain.", encoding="utf-8")
    ok_f.write_text("We study normal, ultraweakly continuous states on a chain.", encoding="utf-8")

    res_fail = runner.invoke(app, ["audit", "-o", str(orig_f), "-t", str(drop_f), "--strict-alerts"])
    assert res_fail.exit_code == 2, res_fail.output
    fail_json = json.loads(res_fail.output)
    assert fail_json["fidelity_passed"] is False
    assert "ultraweakly continuous" in fail_json["missing_premises"]

    res_pass = runner.invoke(app, ["audit", "-o", str(orig_f), "-t", str(ok_f), "--strict-alerts"])
    assert res_pass.exit_code == 0, res_pass.output

    # MCP server stays strictly 13 backward-compatible tools and surfaces both features
    mcp_pkg = types.ModuleType("mcp")
    server_pkg = types.ModuleType("mcp.server")
    mod = types.ModuleType("mcp.server.mcpserver")
    mod.MCPServer = _OfflineMCPServer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", mcp_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server", server_pkg)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", mod)
    monkeypatch.delitem(sys.modules, "mcp.server.fastmcp", raising=False)

    srv = build_mcp_server()
    assert len(srv.tools) == 13

    scan_mcp = json.loads(await srv.tools["scan_latex_paper"](main_tex=str(tex)))
    assert any(x["canonical"] == "Radon--Nikodym" for x in scan_mcp["unexplained_specialist_terms"])

    audit_mcp = json.loads(
        await srv.tools["audit_latex_rewrite"](
            original=orig_f.read_text(encoding="utf-8"),
            candidate=drop_f.read_text(encoding="utf-8"),
        )
    )
    assert audit_mcp["hard_passed"] is False
    assert audit_mcp["fidelity_passed"] is False
    assert "ultraweakly continuous" in audit_mcp["missing_premises"]
    assert any(a["code"] == "DROPPED_TERM_GLOSS" for a in audit_mcp["drift_alerts"])


def test_cold_start_reader_subagent_and_specialist_gloss_docs_invariants() -> None:
    skill_md = REPO_ROOT / "skills" / "stylus" / "SKILL.md"
    ref_md = REPO_ROOT / "skills" / "stylus" / "references" / "cli_mcp_reference.md"

    raw_skill = skill_md.read_bytes()
    assert b"\r" not in raw_skill
    skill_text = raw_skill.decode("utf-8")
    body = skill_text.split("\n---\n", 1)[1]
    assert len(body.encode("utf-8")) <= 22_000
    assert not [ch for ch in skill_text if (ord(ch) < 32 and ch not in ("\n", "\t")) or ord(ch) == 127]

    ref_text = ref_md.read_text(encoding="utf-8")

    for marker in (
        "unexplained_specialist_terms",
        "Cold-Start Independent Reader Subagent",
        "familiarity bias",
        "zero-history",
        "standard physics graduate-student baseline",
        "DROPPED_TERM_GLOSS",
    ):
        assert marker in body, f"Missing {marker!r} in SKILL.md"
        assert marker in ref_text, f"Missing {marker!r} in cli_mcp_reference.md"


@pytest.mark.asyncio
async def test_adversarial_edge_cases_specialist_locator_and_gloss_conservation(tmp_path: Path) -> None:
    """Adversarial edge cases: empty/preamble inputs, acronym+appositive, LaTeX accents,
    same-sentence second-mention gloss, caption region, math-heavy author glosses,
    citation-led non-gloss parentheticals, skeleton-only draft, and strict_alerts."""
    # 1. Empty & preamble/comment-only inputs produce zero specialist hits cleanly
    empty_res = audit_unexplained_specialist_terms([])
    assert empty_res["total_unexplained_specialist_terms"] == 0
    assert empty_res["unexplained_specialist_terms"] == []

    preamble_tex = tmp_path / "preamble_only.tex"
    preamble_tex.write_text(
        "\\documentclass{revtex4-2}\n"
        "\\newcommand{\\Cuntz}{\\mathcal{O}_n}\n"
        "\\begin{document}\n"
        "% Kaplansky density and Casoratian in comment only\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    rep_empty, _ = scan_paper(preamble_tex)
    assert rep_empty.unexplained_specialist_terms == []
    assert rep_empty.structure_summary["total_unexplained_specialist_terms"] == 0

    # 2. Acronym+appositive, LaTeX \l{} accent, same-sentence second-mention explanation,
    #    next-sentence i.e., caption region, and nested inline definitions
    edge_tex = tmp_path / "edge_paper.tex"
    edge_tex.write_text(
        "\\documentclass{revtex4-2}\n"
        "\\begin{document}\n"
        "\\section{Setup}\n"
        "We work over a principal ideal domain (PID), i.e., an integral domain in which every ideal is generated by a single element.\n"
        "We also apply the Gelfand--Naimark--Segal (GNS) construction, which is a canonical map from a state to a Hilbert-space representation.\n"
        "To study the Cuntz algebra, recall that the Cuntz algebra is generated by isometries $S_i$ obeying $S_i^\\dagger S_j = \\delta_{ij}$.\n"
        "We verify the Noetherian property. Specifically, i.e., every ascending chain of ideals stabilizes.\n"
        "We compute the Choi--Jamio\\l{}kowski operator directly without further explanation.\n"
        "\\begin{figure}\n"
        "\\caption{Scaling of the Casoratian across system sizes.}\n"
        "\\end{figure}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    rep_edge, _ = scan_paper(edge_tex)
    by_canon = {item["canonical"]: item for item in rep_edge.unexplained_specialist_terms}
    assert "principal ideal domain" not in by_canon
    assert "PID" not in by_canon
    assert "Gelfand--Naimark--Segal" not in by_canon
    assert "GNS" not in by_canon
    assert "Cuntz" not in by_canon
    assert "Noetherian" not in by_canon
    assert "Choi" in by_canon
    assert "Jamio" in by_canon["Choi"]["term"]
    assert "Casoratian" in by_canon
    assert by_canon["Casoratian"]["region"] == "caption"

    # 3. Empty string & nested-paren + math-with-\mathrm gloss conservation
    assert extract_term_glosses("") == []

    orig_math_gloss = (
        r"The local algebra is a factor (a von Neumann algebra with trivial center "
        r"$Z(\mathcal{M}_{\mathrm{loc}}) = \mathbb{C}\mathrm{Id}$)."
    )
    extracted_mg = extract_term_glosses(orig_math_gloss)
    assert len(extracted_mg) == 1
    assert "von Neumann algebra" in extracted_mg[0].gloss

    # Identical rewrite MUST NOT false-positive due to `\mathrm{loc}` inside math
    rep_same = audit_draft(orig_math_gloss, orig_math_gloss)
    assert "DROPPED_TERM_GLOSS" not in [a.code for a in rep_same.drift_alerts]
    assert rep_same.fidelity_passed is True

    # Smooth unpacking MUST pass
    cand_unpacked_mg = (
        r"The local algebra is a factor, a von Neumann algebra whose center is trivial, "
        r"$Z(\mathcal{M}_{\mathrm{loc}}) = \mathbb{C}\mathrm{Id}$."
    )
    rep_unp = audit_draft(orig_math_gloss, cand_unpacked_mg)
    assert "DROPPED_TERM_GLOSS" not in [a.code for a in rep_unp.drift_alerts]

    # Dropping prose gloss while keeping math MUST block (and fail strict_alerts)
    cand_drop_mg = (
        r"The local algebra is a factor satisfying "
        r"$Z(\mathcal{M}_{\mathrm{loc}}) = \mathbb{C}\mathrm{Id}$."
    )
    rep_drop = audit_draft(orig_math_gloss, cand_drop_mg, strict_alerts=True)
    assert "DROPPED_TERM_GLOSS" in [a.code for a in rep_drop.drift_alerts]
    assert rep_drop.fidelity_passed is False
    assert rep_drop.hard_passed is False
    assert rep_drop.passed is False
    assert any('DROPPED_TERM_GLOSS' in e for e in rep_drop.hard_errors)

    # 4. Both `i.e.,` and `namely` glosses extracted & individually protected
    orig_both = (
        "The map is normal, i.e., ultraweakly continuous, and the ring is a PID, "
        "namely an integral domain whose ideals are principal."
    )
    both_glosses = extract_term_glosses(orig_both)
    assert len(both_glosses) == 2
    cand_drop_ie_only = (
        "The map is normal, and the ring is a PID, an integral domain whose ideals are principal."
    )
    rep_ie = audit_draft(orig_both, cand_drop_ie_only)
    assert "DROPPED_TERM_GLOSS" in [a.code for a in rep_ie.drift_alerts]

    # 5. Citation/Ref-led parentheticals are NOT misclassified as author term glosses
    non_gloss_cite_paren = (
        r"We compute the entanglement entropy (Fig.~\ref{fig:1}, solid curve) "
        r"using the transfer matrix (\cite{refA}, Theorem 2)."
    )
    assert extract_term_glosses(non_gloss_cite_paren) == []

    # 6. Skeleton-only drafting (no `original` supplied) still protects glosses in `[POINTS]`
    skel_only = (
        "[ROLE] Methods\n"
        "[POINTS]\n"
        "- [rigor: definition] State that the local algebra is a factor (a von Neumann algebra with trivial center).\n"
    )
    config = load_config()

    class _SkeletonOnlyGlossBackend:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=42, max_tokens_override=None
        ):
            texts = [
                "The local algebra is a factor.",
                "The local algebra is a factor, a von Neumann algebra whose center is trivial.",
            ]
            return [RawCandidate(i, base_seed + i, t, t) for i, t in enumerate(texts[: (n or 2)])]

    resp_skel = await draft_paragraph(
        skel_only,
        "prb_prx",
        config,
        backend=_SkeletonOnlyGlossBackend(),
        n=2,
        original=None,
        auto_redraft=False,
    )
    assert resp_skel.candidates
    assert resp_skel.candidates[0].fidelity_tier == 0
    assert "von Neumann" in resp_skel.candidates[0].unmasked_text
    assert any(
        any(a.get("code") == "DROPPED_TERM_GLOSS" for a in c.drift_alerts)
        for c in resp_skel.candidates
    )


@pytest.mark.asyncio
async def test_specialist_and_gloss_regression_fixes_from_review() -> None:
    r"""Regression coverage for bugs identified during skeptical review:
    1. Generic next sentences (`Here we...`, `Specifically, we...`, `Recall that...`) must NOT
       excuse unexplained specialist terms, while genuine next-sentence definitions MUST.
    2. Multi-term sentence + next sentence defining only ONE term still flags the other term.
    3. Unrelated preceding/following display equations and unrelated inline equations must NOT
       excuse specialist terms.
    4. Author initials (`S. Choi`, `M.-D. Choi`), year citations (`Choi (1975)`), and
       `in Ref.~\cite{...}` must NOT falsely trigger specialist-term hits.
    5. `weak-*` / `weak-$*$` detection, `GNS (Gelfand--Naimark--Segal)` post-paren explanation,
       and LaTeX-accent whitelist matching (`Choi--Jamio\l{}kowski`).
    6. Author gloss extraction with internal coordinate commas, `meaning`, paired em-dashes,
       straight quotes, math-prefixed terms (`$C^*$-algebra`, no `MATH` token leak),
       `Here, X is defined as ...`, `We define X as ...`, and 1-word explicit `i.e.` glosses.
    7. Plot/style/meta parentheticals (`blue dashed curve`, `open circles`, `which we obtain`)
       and pure-math `is defined as $H = ...$` definitions must NOT false-trigger.
    8. `approved_rephrases` replacing a word inside a gloss substitutes into the gloss check
       rather than silently disabling `DROPPED_TERM_GLOSS`.
    9. Guided `redraft_paragraph` accepts smooth rephrases of short (`<= 3` word) author glosses
       (e.g. `ultraweakly continuous` -> `continuous in the ultraweak topology`) and math+prose
       glosses without duplicating already-present math placeholders.
    """
    # 1-2. Next-sentence window precision & recall
    lines_generic_next = [
        SourceLine(
            "m.tex",
            1,
            "We apply Kaplansky's density theorem to the local algebra. Here we focus on one-dimensional spin chains at finite temperature.",
            "main",
            1,
        ),
        SourceLine(
            "m.tex",
            2,
            "We compute the Radon--Nikodym derivative of the reduced state. Specifically, we restrict attention to zero temperature.",
            "main",
            2,
        ),
        SourceLine(
            "m.tex",
            3,
            "We use the Smith normal form to diagonalize the coupling matrix. Recall that the lattice has periodic boundaries.",
            "main",
            3,
        ),
    ]
    canons_gn = {
        x["canonical"] for x in audit_unexplained_specialist_terms(lines_generic_next)["unexplained_specialist_terms"]
    }
    assert {"Kaplansky", "Radon--Nikodym", "Smith normal form"} <= canons_gn

    lines_multi_next = [
        SourceLine(
            "m.tex",
            1,
            "We combine Kaplansky's density theorem with the Casoratian. Specifically, the Casoratian is the discrete analogue of the Wronskian.",
            "main",
            1,
        )
    ]
    canons_mn = {
        x["canonical"] for x in audit_unexplained_specialist_terms(lines_multi_next)["unexplained_specialist_terms"]
    }
    assert canons_mn == {"Kaplansky"}

    lines_valid_next = [
        SourceLine(
            "m.tex",
            1,
            "We apply the Casoratian to the recursion. The Casoratian is the discrete analogue of the Wronskian.",
            "main",
            1,
        ),
        SourceLine(
            "m.tex",
            2,
            "We restrict to a Noetherian ring. A Noetherian ring is defined as a ring in which every ideal is finitely generated.",
            "main",
            2,
        ),
        SourceLine(
            "m.tex",
            3,
            "We invoke the Radon--Nikodym derivative. The Radon--Nikodym derivative measures the ratio of two measures.",
            "main",
            3,
        ),
    ]
    assert audit_unexplained_specialist_terms(lines_valid_next)["unexplained_specialist_terms"] == []

    # 3. Unrelated display & inline equations must NOT excuse specialist terms
    lines_unrel_eq = [
        SourceLine("m.tex", 1, "We study the transverse-field Ising Hamiltonian", "main", 1),
        SourceLine("m.tex", 2, r"\begin{equation}", "main", 1),
        SourceLine("m.tex", 3, r"H = -J \sum_i \sigma_i^z \sigma_{i+1}^z - h \sum_i \sigma_i^x .", "main", 1),
        SourceLine("m.tex", 4, r"\end{equation}", "main", 1),
        SourceLine(
            "m.tex",
            5,
            "By Kaplansky's density theorem and the Radon--Nikodym derivative, the ground state is unique.",
            "main",
            1,
        ),
        SourceLine("m.tex", 6, "We apply the Cuntz algebra to compute the correlation function", "main", 2),
        SourceLine("m.tex", 7, r"\begin{equation}", "main", 2),
        SourceLine("m.tex", 8, r"C(r) = \langle O_0 O_r \rangle .", "main", 2),
        SourceLine("m.tex", 9, r"\end{equation}", "main", 2),
        SourceLine(
            "m.tex",
            10,
            r"For the Hamiltonian $H = -J \sum_i Z_i Z_{i+1}$ we invoke a Hausdorff space.",
            "main",
            3,
        ),
    ]
    canons_eq = {
        x["canonical"] for x in audit_unexplained_specialist_terms(lines_unrel_eq)["unexplained_specialist_terms"]
    }
    assert {"Kaplansky", "Radon--Nikodym", "Cuntz", "Hausdorff"} <= canons_eq

    # 4. Author initials, year citations, and `in Ref.~\cite{...}`
    lines_authors = [
        SourceLine("m.tex", 1, r"Recent experiments by S. Choi, J. Choi, and M. D. Lukin observed discrete time crystals.", "main", 1),
        SourceLine("m.tex", 2, r"As proved by Choi (1975) and by Kaplansky in Ref.~\cite{kap1951}, the bound is tight.", "main", 2),
        SourceLine("m.tex", 3, r"Following M.-D. Choi, we evaluate the channel capacity.", "main", 3),
        SourceLine("m.tex", 4, r"S. Choi, J. Choi, and coauthors studied Floquet dynamics.", "main", 4),
    ]
    assert audit_unexplained_specialist_terms(lines_authors)["unexplained_specialist_terms"] == []

    # 5. weak-* / weak-$*$, GNS (Gelfand--Naimark--Segal), and accent whitelist normalization
    lines_misc = [
        SourceLine("m.tex", 1, r"We establish weak-* convergence and weak-$*$ continuity of the sequence.", "main", 1),
        SourceLine(
            "m.tex",
            2,
            "We apply the GNS (Gelfand--Naimark--Segal) construction, which is a canonical map from a state to a Hilbert-space representation.",
            "main",
            2,
        ),
    ]
    misc_canons = {
        x["canonical"] for x in audit_unexplained_specialist_terms(lines_misc)["unexplained_specialist_terms"]
    }
    assert misc_canons == {"weak-star"}

    lines_acc = [SourceLine("m.tex", 1, r"We compute the Choi--Jamio\l{}kowski operator.", "main", 1)]
    rules_acc = ProjectRules(allowed_jargon=["Choi--Jamiołkowski operator"])
    assert audit_unexplained_specialist_terms(lines_acc, rules=rules_acc)["unexplained_specialist_terms"] == []

    # 5b. Cross-reference / deferral parentheticals must NOT suppress unexplained specialist terms
    lines_defer = [
        SourceLine("m.tex", 1, r"We consider the Casoratian (see the Supplemental Material for details).", "main", 1),
        SourceLine("m.tex", 2, r"We apply Kaplansky's density theorem (see Appendix A for a proof).", "main", 2),
        SourceLine("m.tex", 3, r"We compute the Radon--Nikodym derivative (see Ref.~\cite{foo} for a pedagogical review).", "main", 3),
        SourceLine("m.tex", 4, r"We use a Hausdorff space (introduced in Sec. II below).", "main", 4),
    ]
    canons_defer = {
        x["canonical"] for x in audit_unexplained_specialist_terms(lines_defer)["unexplained_specialist_terms"]
    }
    assert {"Casoratian", "Kaplansky", "Radon--Nikodym", "Hausdorff"} <= canons_defer

    # 6. Expanded gloss patterns & zero placeholder leak into `TermGloss.term`
    g_cstar = extract_term_glosses(
        r"The algebra is a $C^*$-algebra, i.e., a closed, self-adjoint algebra of bounded operators."
    )
    assert len(g_cstar) == 1
    assert g_cstar[0].term == r"$C^*$-algebra"
    assert "MATH" not in g_cstar[0].term
    assert "self-adjoint algebra of bounded operators" in g_cstar[0].gloss

    for sample, expected_sub in (
        ("We work over a PID, i.e., a commutative, integral domain in which every ideal is principal.", "integral domain"),
        ("We consider a PID, meaning an integral domain in which every ideal is principal.", "integral domain"),
        ('By "normal" we mean ultraweakly continuous.', "ultraweakly continuous"),
        (r"By a $C^*$-algebra we mean a norm-closed self-adjoint subalgebra of bounded operators.", "norm-closed"),
        ("Here, a Hausdorff space is defined as a topological space separating distinct points by disjoint open sets.", "disjoint open sets"),
        ("We define a factor as a von Neumann algebra with trivial center.", "trivial center"),
        ("We restrict to faithful, i.e., nondegenerate, states.", "nondegenerate"),
        ("The Casoratian---the discrete analogue of the Wronskian---vanishes identically.", "Wronskian"),
    ):
        gs = extract_term_glosses(sample)
        assert gs and any(expected_sub in g.gloss for g in gs), f"Missed gloss in: {sample}"

    # Verify `Recall that` is NOT polluted into term name
    g_recall = extract_term_glosses(
        "Recall that a Noetherian ring is defined as a ring in which every ideal is finitely generated."
    )
    assert len(g_recall) == 1
    assert g_recall[0].term == "Noetherian ring"

    # 7. Negative controls: plot descriptors, meta parentheticals, and pure-math `is defined as`
    for non_gloss in (
        r"We plot the magnetization (red solid line) and susceptibility (blue dashed curve) in Fig.~\ref{fig:1}.",
        r"The gap (open circles) matches the exact diagonalization data (filled squares) in the lower panel.",
        r"The ground state (which we obtain via DMRG) exhibits algebraic correlations.",
        r"The Hamiltonian (first introduced by Kitaev) supports Majorana zero modes.",
        r"The effective Hamiltonian is defined as $H_{\mathrm{eff}} = P H P$ in the low-energy sector.",
        r"Here $G_{ij}$ is defined as $\langle \psi_i | \psi_j \rangle$ on the finite lattice.",
        r"The Hamiltonian---the focus of the next section---commutes with $Q$.",
        r"The gap---the main result of Ref.~\cite{foo}---vanishes at $g_c$.",
    ):
        assert extract_term_glosses(non_gloss) == [], f"False positive gloss in: {non_gloss}"

    # 8. `approved_rephrases` on a minor word inside a gloss must NOT disable `DROPPED_TERM_GLOSS`
    orig_reph = "We compute the Casoratian (the discrete analogue of the Wronskian on the chain)."
    rep_reph_drop = audit_draft(
        orig_reph,
        "We compute the Casoratian on the lattice.",
        approved_rephrases={"chain": "lattice"},
        strict_alerts=True,
    )
    assert any(a.code == "DROPPED_TERM_GLOSS" for a in rep_reph_drop.drift_alerts)
    rep_reph_keep = audit_draft(
        orig_reph,
        "We compute the Casoratian, the discrete analogue of the Wronskian on the lattice.",
        approved_rephrases={"chain": "lattice"},
        strict_alerts=True,
    )
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in rep_reph_keep.drift_alerts)

    # 9. Guided `redraft_paragraph` accepts smooth rephrases of short (<=3 word) glosses
    #    and math+prose glosses without duplicating existing math placeholders
    cfg = load_config()
    orig_short = "We consider normal (ultraweakly continuous) states on a spin chain."
    aud_short = audit_draft(orig_short, "We consider normal states on a spin chain.")
    assert aud_short.missing_premises == ["ultraweakly continuous"]
    skel_short = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Consider normal states on a spin chain.\n"
    )

    class _ShortGlossRephraseBackend:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=1042, max_tokens_override=None
        ):
            t = "We consider normal states, continuous in the ultraweak topology, on a spin chain."
            return [RawCandidate(i, base_seed + i, t, t) for i in range(n or 1)]

    redraft_short = await redraft_paragraph(
        skel_short,
        "prl",
        cfg,
        missing_premises=aud_short.missing_premises,
        original=orig_short,
        backend=_ShortGlossRephraseBackend(),
        n=1,
    )
    assert redraft_short.tier0_count == 1
    assert redraft_short.candidates[0].fidelity_tier == 0
    assert redraft_short.candidates[0].repair_needed == []

    # Math+prose gloss round-trip where math entity is already present in skeleton
    orig_mp = (
        r"The local algebra is a factor (a von Neumann algebra with trivial center "
        r"$\mathcal{Z}(\mathcal{M}) = \mathbb{C} I$)."
    )
    skel_mp = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        r"- [rigor: definition] The local algebra is a factor satisfying $\mathcal{Z}(\mathcal{M}) = \mathbb{C} I$.\n"
    )
    aud_mp = audit_draft(
        orig_mp,
        r"The local algebra is a factor satisfying $\mathcal{Z}(\mathcal{M}) = \mathbb{C} I$.",
        strict_alerts=True,
    )
    assert any("von Neumann algebra" in m for m in aud_mp.missing_premises)

    mp_prompts: list[str] = []

    class _MathProseGlossBackend:
        async def generate_candidates(
            self, prompt, style, *, n=None, base_seed=1042, max_tokens_override=None
        ):
            mp_prompts.append(prompt)
            t = "The local algebra is a factor, a von Neumann algebra whose center <MATH_1> is trivial."
            return [RawCandidate(0, base_seed, t, t)]

    redraft_mp = await redraft_paragraph(
        skel_mp,
        "prl",
        cfg,
        missing_premises=aud_mp.missing_premises,
        original=orig_mp,
        backend=_MathProseGlossBackend(),
        n=1,
    )
    assert len(mp_prompts) == 1
    assert mp_prompts[0].count("<MATH_1>") == 1
    assert "<MATH_2>" not in mp_prompts[0]
    assert redraft_mp.tier0_count == 1
    assert redraft_mp.candidates[0].fidelity_tier == 0


def test_cloud_blind_eval_fp_fixes_skeleton_dedup_quantifiers_and_cite_parens() -> None:
    """Verify 3 live blind-eval FP fixes: skeleton odd/even/nonzero dedup, per/solely quantifiers, and cite-ending parens."""
    # 1. [POINTS] + [CONDITIONS] both mention `odd` and `nonzero` -> merged `2 -> 1` passes; drop/flip still blocks
    skel = (
        "[ROLE] result\n"
        "[POINTS]\n"
        "- [rigor: proof] An odd-body interaction $V$ yields a nonzero gap $\\Delta$.\n"
        "[CONDITIONS]\n"
        "- Odd number of spins per vertex and nonzero coupling $g$.\n"
    )
    cand_merged = (
        "For an odd-body interaction $V$ with coupling $g$ at each vertex, the gap $\\Delta$ is nonzero."
    )
    aud_ok = audit_draft(skel, cand_merged, strict_alerts=True)
    codes_ok = {a.code for a in aud_ok.drift_alerts}
    assert "SIGN_OR_BOUND_SHIFT" not in codes_ok
    assert "NEGATION_SHIFT" not in codes_ok
    assert "QUANTIFIER_SHIFT" not in codes_ok

    # True polarity flip (`odd` -> `even`) and total drop of `nonzero` must STILL hard-block
    cand_flip = (
        "For an even-body interaction $V$ with coupling $g$ at each vertex, the gap $\\Delta$ is small."
    )
    aud_flip = audit_draft(skel, cand_flip, strict_alerts=True)
    codes_flip = {a.code for a in aud_flip.drift_alerts}
    assert "SIGN_OR_BOUND_SHIFT" in codes_flip
    assert "NEGATION_SHIFT" in codes_flip
    assert aud_flip.fidelity_passed is False

    # 2. Quantifier synonyms: `per vertex` <-> `at each vertex`, `solely`/`exclusively` <-> `only`
    orig_q = "Each site carries one spin per vertex, and the phase depends solely on $g$."
    cand_q_ok = "Each site carries one spin at each vertex, and the phase depends only on $g$."
    aud_q_ok = audit_draft(orig_q, cand_q_ok, strict_alerts=True)
    assert not any(a.code == "QUANTIFIER_SHIFT" for a in aud_q_ok.drift_alerts)
    assert aud_q_ok.fidelity_passed is True

    cand_q_excl = "Each site carries one spin at each vertex, and the phase depends exclusively on $g$."
    aud_q_excl = audit_draft(orig_q, cand_q_excl, strict_alerts=True)
    assert not any(a.code == "QUANTIFIER_SHIFT" for a in aud_q_excl.drift_alerts)

    # Dropping `solely` completely must STILL trigger QUANTIFIER_SHIFT
    cand_q_drop = "Each site carries one spin at each vertex, and the phase depends on $g$."
    aud_q_drop = audit_draft(orig_q, cand_q_drop, strict_alerts=True)
    assert any(a.code == "QUANTIFIER_SHIFT" for a in aud_q_drop.drift_alerts)

    # 3. `DROPPED_TERM_GLOSS` must skip Supplemental Material / End Matter / trailing <CITE_k>/<REF_k> parens
    non_gloss_refs = (
        r"The boundary anomaly vanishes (Supplemental Material~\cite{sm1}) and follows "
        r"the exact reduction (End Matter, Sec. A) via the duality map (proof in Appendix~\ref{app:b}) "
        r"established earlier (details in Ref.~\cite{ref1})."
    )
    assert extract_term_glosses(non_gloss_refs) == []


def test_joint_boost1_boost2_dense_proof_integration() -> None:
    """Verify Boost 1 (modality + verbs + cite binding) and Boost 2 (author gloss) work cohesively together."""
    from asr.audit import inspect_text_locks

    orig = (
        r"For a nontrivial involution $u$, the map need not cancel the bulk string~\cite[Thm.~1.5]{refA}. "
        r"The correlation matrix $C$ factors through $P_I \mathcal{A}_I P_I$ and extends uniquely to a "
        r"normal (ultraweakly continuous) endomorphism $\Xi$~\cite[Thms.~1.5--1.6]{refB}."
    )

    locks = inspect_text_locks(orig)
    assert locks["author_term_glosses"]
    assert any("ultraweakly continuous" in g["gloss"] for g in locks["author_term_glosses"])
    assert locks["builtin_guarded_predicates"]
    assert len(locks["tracked_citations_and_refs"]) == 2

    # Faithful rewrite: equivalent weak negation + unpacked appositive gloss + reordered sentences with cites intact
    faithful = (
        r"The correlation matrix $C$ factors through $P_I \mathcal{A}_I P_I$ and extends uniquely to a "
        r"normal, ultraweakly continuous endomorphism $\Xi$~\cite[Thms.~1.5--1.6]{refB}. "
        r"For a nontrivial involution $u$, the map does not necessarily cancel the bulk string~\cite[Thm.~1.5]{refA}."
    )
    aud_ok = audit_draft(orig, faithful, strict_alerts=True)
    assert aud_ok.fidelity_passed is True
    assert aud_ok.drift_alerts == []

    # Corrupted rewrite violating all 4 guards simultaneously
    corrupted = (
        r"For a nontrivial involution $u$, the map no longer cancels the bulk string~\cite[Thms.~1.5--1.6]{refB}. "
        r"The correlation matrix $C$ depends on $P_I \mathcal{A}_I P_I$ and maps to a "
        r"normal endomorphism $\Xi$~\cite[Thm.~1.5]{refA}."
    )
    aud_bad = audit_draft(orig, corrupted, strict_alerts=True)
    bad_codes = {a.code for a in aud_bad.drift_alerts}
    assert aud_bad.fidelity_passed is False
    assert "NEGATION_SHIFT" in bad_codes
    assert "CONCEPT_SUBSTITUTION" in bad_codes
    assert "ENTITY_BINDING_SHIFT" in bad_codes
    assert "DROPPED_TERM_GLOSS" in bad_codes

    # Regression for PLACEHOLDER_RE.finditer on next-sentence defining equation
    next_eq_lines = [
        SourceLine(
            "m.tex",
            1,
            r"We evaluate the Gram matrix of the basis. Specifically, it is defined by $G_{ij} = \langle v_i | v_j \rangle$.",
            "main",
            1,
        )
    ]
    assert audit_unexplained_specialist_terms(next_eq_lines)["unexplained_specialist_terms"] == []


def test_dropped_term_gloss_v533_label_meta_accents_nested_parens_conditions_dedup_and_unpacking() -> None:
    """Verify general fixes for DROPPED_TERM_GLOSS: label meta-annotations, LaTeX/Unicode accents,
    unbalanced nested parens, skeleton [POINTS]-vs-[CONDITIONS] dedup, and natural gloss paraphrasing."""
    from asr.audit import _normalize_tex_accents

    # 1. Skeleton label meta-annotations in parentheses MUST NOT be extracted as term glosses
    for meta_sample in (
        "We derive the master equation <DMATH_1> (equation label <LABEL_1>) for the spin chain.",
        "We plot the phase diagram (figure label <LABEL_2>) and summary table (table label <LABEL_3>).",
        r"The effective action is written below (Hamiltonian equation label \label{eq:eff}).",
        r"We review the duality map (section label \label{sec:dual}) and lemma (eq. label \label{eq:lem}).",
        "We solve the saddle-point relation (with label <LABEL_4>, see text) on the lattice.",
    ):
        assert extract_term_glosses(meta_sample) == [], f"Label meta leaked as gloss: {meta_sample}"

    # 2. General LaTeX accent-macro & Unicode diacritic normalization (without harming math operators or TeX cmds)
    assert _normalize_tex_accents(
        r"E ≠ 0, L ≤ 20, g ≥ 1, ±1, R\'enyi, R{\'e}nyi, Poincar\' e, Schr\"odinger, Erd\H{o}s, \v{C}ech, \v Cech, Jamio\l{}kowski, Jamio\l kowski, M\o ller, Gau\ss, G\aa rding, {\'\i}, moiré, Rényi, Jamiołkowski, ß, æ, œ"
    ) == (
        "E ≠ 0, L ≤ 20, g ≥ 1, ±1, Renyi, Renyi, Poincare, Schrodinger, Erdos, Cech, Cech, Jamiolkowski, Jamiolkowski, Moller, Gauss, Garding, i, moire, Renyi, Jamiolkowski, ss, ae, oe"
    )
    assert _normalize_tex_accents(
        r"\cite{a} \vec{x} \url{https://example.org} \underline{u} \ref{eq:1} \begin{equation} \det \ker \label{a} \left( \omega \sigma \alpha"
    ) == (
        r"\cite{a} \vec{x} \url{https://example.org} \underline{u} \ref{eq:1} \begin{equation} \det \ker \label{a} \left( \omega \sigma \alpha"
    )
    assert is_gloss_preserved_in_prose("Renyi entropy on a flat superlattice", r"R\'enyi entropy on a flat superlattice")
    assert is_gloss_preserved_in_prose(r"R{\'e}nyi entropy on a flat superlattice", "Renyi entropy on a flat superlattice")
    assert is_gloss_preserved_in_prose(r"\emph{R{\'e}nyi entropy} on a \v Cech cover", "Renyi entropy on a Cech cover")
    assert is_gloss_preserved_in_prose(r"Schr\"odinger operator on a \v{C}ech cover", "Schrodinger operator on a Cech cover")
    assert is_gloss_preserved_in_prose(r"Erd\H{o}s bound for Jamio\l kowski channels", "Erdos bound for Jamiolkowski channels")
    # Unicode `≠ -> =` must STILL fire SIGN_OR_BOUND_SHIFT!
    assert any(
        a.code == "SIGN_OR_BOUND_SHIFT" and a.severity == "high"
        for a in evaluate_candidate_drift("The spectral gap obeys E ≠ 0.", "The spectral gap obeys E = 0.")
    )

    # 3. Balanced-parenthesis scanning for appositive/em-dash/definition glosses with nested `( ... ; ... )`
    nested_samples = (
        (
            "We tune to flat bands, i.e., a dispersionless Bloch band <MATH_1> (carrying quantized Berry flux; Ref. <CITE_2>).",
            "carrying quantized Berry flux",
        ),
        (
            "The excitations form chiral vortices, namely quantized winding defects (with integer charge; see Ref. <CITE_3>).",
            "with integer charge",
        ),
        (
            "We study a Hilbert space, i.e., a vector space (complete; separable) equipped with an inner product.",
            "equipped with an inner product",
        ),
    )
    for sample, must_keep_substr in nested_samples:
        gs = extract_term_glosses(sample)
        assert gs, f"Expected balanced appositive gloss in: {sample}"
        assert any(must_keep_substr in g.gloss for g in gs), f"Nested paren gloss truncated: {gs}"
        for g in gs:
            assert g.gloss.count("(") == g.gloss.count(")"), f"Unbalanced parens in gloss: {g}"

    # Faithful unpacking of nested `( ... ; Ref. <CITE_k>)` (dropping `"Ref."`) -> 0 FP; dropping nested content -> HARD-BLOCK!
    orig_nested_ref = "We tune to flat bands, i.e., a dispersionless Bloch band <MATH_1> (carrying quantized Berry flux; Ref. <CITE_2>)."
    cand_nested_ok = "We tune to flat bands at a dispersionless Bloch band <MATH_1> carrying quantized Berry flux~<CITE_2>."
    cand_nested_drop = "We tune to flat bands, i.e., a dispersionless Bloch band <MATH_1> <CITE_2>."
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in evaluate_candidate_drift(orig_nested_ref, cand_nested_ok))
    assert any(
        a.code == "DROPPED_TERM_GLOSS" and a.severity == "high"
        for a in evaluate_candidate_drift(orig_nested_ref, cand_nested_drop)
    )
    # Dropping the tail after a nested `(complete; separable)` parenthetical MUST HARD-BLOCK!
    orig_hilb = "We study a Hilbert space, i.e., a vector space (complete; separable) equipped with an inner product."
    cand_hilb_drop_tail = "We study a Hilbert space, i.e., a vector space (complete; separable)."
    assert any(
        a.code == "DROPPED_TERM_GLOSS" and a.severity == "high"
        for a in evaluate_candidate_drift(orig_hilb, cand_hilb_drop_tail)
    )
    # Malformed unclosed `(` in source falls back cleanly without unbalanced output
    malformed_gs = extract_term_glosses("We study a space, i.e., a normed vector space (complete over reals.")
    assert malformed_gs and malformed_gs[0].gloss.count("(") == malformed_gs[0].gloss.count(")")

    # 4. Skeleton [POINTS]-vs-[CONDITIONS]/[CAVEATS] dedup vs genuinely unique [CONDITIONS] glosses
    skel_dedup = (
        "[ROLE] setup\n"
        "[POINTS]\n"
        "- [rigor: definition] Topological defects such as skyrmions (winding spin textures in two dimensions) carry quantized charge.\n"
        "- [rigor: context] The Hamiltonian describes interacting spin chains on a lattice with continuous spectrum for normal states.\n"
        "[CONDITIONS]\n"
        "- Valid for normal states (states that are ultraweakly continuous on the spin lattice).\n"
        "[CAVEATS]\n"
        "- Applies to skyrmions (generalizing to two-dimensional winding spin textures).\n"
    )
    extracted = extract_term_glosses(skel_dedup)
    assert len(extracted) == 2
    assert any("winding spin textures" in g.gloss for g in extracted)
    assert any("ultraweakly continuous" in g.gloss for g in extracted)
    assert not any("generalizing" in g.gloss for g in extracted)

    cand_keep_both = (
        "Topological defects such as skyrmions, namely winding spin textures in two dimensions, carry quantized charge. "
        "The Hamiltonian describes interacting spin chains on a lattice with continuous spectrum for normal, "
        "ultraweakly continuous states on the spin lattice."
    )
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in evaluate_candidate_drift(skel_dedup, cand_keep_both, skeleton_text=skel_dedup))

    # Dropping the unique [CONDITIONS] gloss (even though it shares `spin` & `lattice` with [POINTS]) MUST STILL BLOCK!
    cand_drop_cond_gloss = (
        "Topological defects such as skyrmions, namely winding spin textures in two dimensions, carry quantized charge. "
        "The Hamiltonian describes interacting spin chains on a lattice with continuous spectrum for normal states."
    )
    assert any(
        a.code == "DROPPED_TERM_GLOSS" and a.severity == "high"
        for a in evaluate_candidate_drift(skel_dedup, cand_drop_cond_gloss, skeleton_text=skel_dedup)
    )

    # Dropping the [POINTS] gloss MUST STILL BLOCK!
    cand_drop_pts_gloss = (
        "Topological defects such as skyrmions carry quantized charge. "
        "The Hamiltonian describes interacting spin chains on a lattice with continuous spectrum for normal, "
        "ultraweakly continuous states on the spin lattice."
    )
    assert any(
        a.code == "DROPPED_TERM_GLOSS" and a.severity == "high"
        for a in evaluate_candidate_drift(skel_dedup, cand_drop_pts_gloss, skeleton_text=skel_dedup)
    )

    # 5. Natural gloss unpacking & conservative prose synonyms pass, while real gloss drops stay blocked
    orig_syn = (
        r"At density $\rho$, we couple bosonic modes (large count) to a synthetic gauge field "
        r"(analogous to fermions at density $\rho_0$) with local coupling (average strength $\bar{J}$)."
    )
    cand_syn_ok = (
        r"At density $\rho$, we couple bosonic modes (a large number) to a synthetic gauge field, "
        r"akin to fermions at density $\rho_0$, with local coupling of mean strength $\bar{J}$."
    )
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in evaluate_candidate_drift(orig_syn, cand_syn_ok))

    # Unseen paraphrase (`echoing`, NOT in synonym table) on a 3-stem gloss whose unique_stems shrank to 2
    cand_unseen_paraphrase = (
        r"At density $\rho$, we couple bosonic modes (a large number) to a synthetic gauge field, "
        r"echoing fermions at density $\rho_0$, with local coupling of mean strength $\bar{J}$."
    )
    assert not any(a.code == "DROPPED_TERM_GLOSS" for a in evaluate_candidate_drift(orig_syn, cand_unseen_paraphrase))

    # Additional general domain-neutral prose synonyms (including British spellings)
    assert is_gloss_preserved_in_prose("rapid decay", "fast decay")
    assert is_gloss_preserved_in_prose("short distance", "short range")
    assert is_gloss_preserved_in_prose("distinct sectors", "different sectors")
    assert is_gloss_preserved_in_prose("high precision", "high accuracy")
    assert is_gloss_preserved_in_prose("analogously to fermions", "akin to fermions")
    assert is_gloss_preserved_in_prose("neighbouring sites", "adjacent sites")

    # Genuine gloss deletion (keeping only outside-prose `density`) MUST STILL HARD-BLOCK!
    cand_syn_drop = (
        r"At density $\rho$, we couple bosonic modes (a large number) to a synthetic gauge field "
        r"at density $\rho_0$, with local coupling of mean strength $\bar{J}$."
    )
    assert any(
        a.code == "DROPPED_TERM_GLOSS" and a.severity == "high"
        for a in evaluate_candidate_drift(orig_syn, cand_syn_drop)
    )

    # Strict 2-stem technical gloss guards MUST remain intact
    assert not is_gloss_preserved_in_prose("finitely generated", "finite general")
    assert not is_gloss_preserved_in_prose("ultraweakly continuous", "normal continuous")
    assert not is_gloss_preserved_in_prose("large count", "small number")
    assert not is_gloss_preserved_in_prose("short distance", "long range")
    assert not is_gloss_preserved_in_prose("rapid decay", "slow decay")




