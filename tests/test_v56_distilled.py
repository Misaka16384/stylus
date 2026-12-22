"""Cross-subfield unit and integration tests for Stylus v5.6.0 visibility-lens locators.

Covers:
1. `ambiguous_spatial_backref` (`asr.reader_locators`) + physics comparison/bound & explicit-ref negative controls + cap 20.
2. `concessive_hedge_cluster` (`asr.reader_locators`) + concessive/causal clusters & temporal/single-pivot negative controls + cap 15.
3. `redundant_acronym_redefinition` (`asr.scanner`) + `from_abstract` flag + non-definition parenthetical negative controls + cap 25.
4. `stacked_acronyms` (`asr.scanner`) + title/abstract/prose detection + Roman-numeral/unit/math/cmd exclusions + cap 20.
5. Visibility Lens Only invariants (zero soft pass/fail verdicts, zero build downgrades, full backward compatibility).
"""

from __future__ import annotations

import json
from pathlib import Path

from asr.build_check import check_latex_build
from asr.reader_locators import (
    AMBIGUOUS_SPATIAL_BACKREF_CAP,
    CONCESSIVE_HEDGE_CLUSTER_CAP,
    audit_reader_path,
)
from asr.scanner import (
    REDUNDANT_ACRONYM_REDEF_CAP,
    STACKED_ACRONYMS_CAP,
    SourceLine,
    scan_paper,
)


def _make_lines(entries: list[tuple[str, int, str, str, int]]) -> list[SourceLine]:
    return [
        SourceLine(file=f, line_no=lno, text=txt, region=reg, paragraph_id=pid)
        for f, lno, txt, reg, pid in entries
    ]


# ---------------------------------------------------------------------------
# 1. ambiguous_spatial_backref (positive cross-subfield, negative controls, cap)
# ---------------------------------------------------------------------------


def test_ambiguous_spatial_backref_positive_cross_subfield() -> None:
    lines = _make_lines(
        [
            ("main.tex", 1, r"\section{High-Energy Effective Theory}", "main", 1),
            ("main.tex", 2, r"The results above show that the anomaly cancels at one loop.", "main", 1),
            ("main.tex", 3, r"The effective action derived above reduces to a local functional.", "main", 1),
            ("main.tex", 4, r"From above, we obtain the beta function for the gauge coupling.", "main", 2),
            ("main.tex", 5, r"It follows from above that the UV fixed point is weakly coupled.", "main", 2),
            ("main.tex", 7, r"\section{Condensed Matter and Stat Mech}", "main", 3),
            ("main.tex", 8, r"As shown below, the spin gap closes continuously at the transition.", "main", 3),
            ("main.tex", 9, r"The order parameter defined above vanishes in the symmetric phase.", "main", 3),
            ("main.tex", 10, r"The RG flow equations are summarized below.", "main", 4),
            ("main.tex", 11, r"The transfer-matrix step described below preserves positivity.", "main", 4),
            ("main.tex", 12, r"As discussed above, finite-size corrections scale as $1/L^2$.", "main", 4),
            ("main.tex", 14, r"\section{AMO and Quantum Information}", "main", 5),
            ("main.tex", 15, r"We evaluate the fidelity threshold (see below).", "main", 5),
            ("main.tex", 16, r"The above construction generalizes to arbitrary stabilizer codes.", "main", 5),
            ("main.tex", 17, r"We show below that the entanglement entropy obeys an area law.", "main", 6),
            ("main.tex", 18, r"The figure below displays the cavity-detuning spectrum.", "main", 6),
            ("main.tex", 19, r"The above-mentioned protocol requires no ancilla qubits.", "main", 6),
        ]
    )

    rp = audit_reader_path(lines)
    spatial = [c for c in rp["narrative_and_lexical_clues"] if c["kind"] == "ambiguous_spatial_backref"]
    assert rp["counts"]["ambiguous_spatial_backref"] == len(spatial) == 14

    spans_lower = {c["span"].lower() for c in spatial}
    for expected in (
        "the results above",
        "derived above",
        "from above",
        "follows from above",
        "as shown below",
        "defined above",
        "summarized below",
        "described below",
        "as discussed above",
        "see below",
        "the above construction",
        "we show below",
        "the figure below",
        "above-mentioned",
    ):
        assert expected in spans_lower, f"Expected spatial backref {expected!r} in {spans_lower}"

    for clue in spatial:
        assert ":" in clue["location"]
        assert clue["excerpt"]
        assert "passed" not in clue and "failed" not in clue


def test_ambiguous_spatial_backref_zero_fp_physics_negative_controls() -> None:
    lines = _make_lines(
        [
            ("main.tex", 1, r"\section{Negative Controls Across Subfields}", "main", 1),
            # Physical comparisons & energy/temperature/filling thresholds
            ("main.tex", 2, r"Excitations above the gap decay into the two-particle continuum.", "main", 1),
            ("main.tex", 3, r"At energies below the threshold, pair production is kinematically forbidden.", "main", 1),
            ("main.tex", 4, r"The resistivity above $T_c$ follows a linear temperature law, while states below $E_F$ remain filled.", "main", 1),
            ("main.tex", 5, r"Above critical temperature the susceptibility obeys the Curie--Weiss law.", "main", 2),
            ("main.tex", 6, r"The system above half filling hosts electron pockets rather than hole pockets.", "main", 2),
            ("main.tex", 7, r"The results above $T_c$ confirm mean-field scaling, and the data below the threshold vanish.", "main", 2),
            ("main.tex", 8, r"Our predictions above half filling and measurements below $E_F$ agree with numerics.", "main", 2),
            ("main.tex", 9, r"Quasiparticle states obtained above the gap and resonances found below the threshold are broadened.", "main", 3),
            ("main.tex", 10, r"The effective action defined below the cutoff $\Lambda$ remains renormalizable.", "main", 3),
            ("main.tex", 11, r"We introduce a UV cutoff above $\Lambda$ and an IR cutoff below $\mu$.", "main", 3),
            ("main.tex", 12, r"The energy above the ground state scales as $1/L$, and any energy below the continuum is discrete.", "main", 3),
            # Mathematical bounds & one-sided limits / physical directions
            ("main.tex", 14, r"The entanglement entropy is bounded from above by $c \log L$ and bounded from below by a constant.", "main", 4),
            ("main.tex", 15, r"We bound the correlation function from above by an exponential and from below by zero.", "main", 4),
            ("main.tex", 16, r"As $T$ approaches $T_c$ from above, the correlation length diverges; approaching from below yields the ordered phase.", "main", 4),
            ("main.tex", 17, r"The cavity mirror is illuminated from above and constrained from above and below.", "main", 4),
            # Explicitly anchored spatial references (Eq., Fig., Sec., Table, Theorem, Lemma, Proposition, Appendix, \ref/\eqref/\extref/\cref)
            ("main.tex", 19, r"As shown in Fig.~\ref{fig:1} below, the magnetization saturates.", "main", 5),
            ("main.tex", 20, r"As shown below in Fig.~\ref{fig:2}, the optical lattice depth tunes the gap.", "main", 5),
            ("main.tex", 21, r"The Ward identity derived above in Eq.~\eqref{eq:ward} fixes the residue.", "main", 5),
            ("main.tex", 22, r"The gauge choice discussed in Sec.~\ref{sec:gauge} above eliminates zero modes.", "main", 5),
            ("main.tex", 23, r"Critical exponents are summarized below in Table~\ref{tab:exp}.", "main", 6),
            ("main.tex", 24, r"The stability bound proved above in Theorem~\ref{thm:stab} applies uniformly.", "main", 6),
            ("main.tex", 25, r"By Lemma~\ref{lem:gap} above and Proposition~\ref{prop:norm} below, the operator is bounded.", "main", 6),
            ("main.tex", 26, r"Explicit matrix elements are described below in Appendix~\ref{app:mat} and in \extref{sm:s1}.", "main", 6),
            ("main.tex", 27, r"As derived above (\cref{eq:master}), the Lindblad dissipator is trace preserving.", "main", 7),
            ("main.tex", 28, r"Details are summarized in the Appendix below and listed in Table 2 below.", "main", 7),
        ]
    )

    rp = audit_reader_path(lines)
    spatial = [c for c in rp["narrative_and_lexical_clues"] if c["kind"] == "ambiguous_spatial_backref"]
    assert spatial == [], f"Unexpected false-positive spatial backrefs: {spatial}"
    assert rp["counts"]["ambiguous_spatial_backref"] == 0


def test_ambiguous_spatial_backref_cap_and_precap_count() -> None:
    entries: list[tuple[str, int, str, str, int]] = [("main.tex", 1, r"\section{Many Backrefs}", "main", 1)]
    for i in range(1, 27):
        entries.append(
            (
                "main.tex",
                i + 1,
                f"The results above confirm scaling regime {i} across finite lattices.",
                "main",
                i + 1,
            )
        )
    rp = audit_reader_path(_make_lines(entries))
    spatial = [c for c in rp["narrative_and_lexical_clues"] if c["kind"] == "ambiguous_spatial_backref"]
    assert AMBIGUOUS_SPATIAL_BACKREF_CAP == 20
    assert len(spatial) == 20
    assert rp["counts"]["ambiguous_spatial_backref"] == 26


# ---------------------------------------------------------------------------
# 2. concessive_hedge_cluster (concessive, causal, mixed, negative controls, cap)
# ---------------------------------------------------------------------------


def test_concessive_hedge_cluster_positive_and_negative_controls() -> None:
    lines = _make_lines(
        [
            ("main.tex", 1, r"\section{Cluster Tests}", "main", 1),
            # Positive 1 (condensed matter): 4 concessive pivots
            (
                "main.tex",
                2,
                (
                    "Although the bare coupling is small, the renormalization flow grows rapidly. "
                    "However, lattice anisotropy splits the degeneracy, yet the edge modes survive. "
                    "Nevertheless, strong disorder eventually closes the bulk gap."
                ),
                "main",
                2,
            ),
            # Positive 2 (HEP/QFT): 3 causal connectors (`because`, causal `since`, `because`)
            (
                "main.tex",
                4,
                (
                    "The counterterm vanishes because gauge symmetry forbids local mass terms. "
                    "Since $H$ commutes with the chiral charge, the anomaly coefficient stays quantized, "
                    "because higher-loop corrections remain strictly finite."
                ),
                "main",
                3,
            ),
            # Positive 3 (quantum info): 3 concessives (`though`, `nonetheless`, `albeit`) + 3 causals
            (
                "main.tex",
                6,
                (
                    "Though gate errors accumulate, the threshold holds because syndrome extraction is local; "
                    "nonetheless, overhead rises since ancilla routing scales with distance, albeit slowly, "
                    "because decoding stays parallelized."
                ),
                "main",
                4,
            ),
            # Negative 1 (stat mech): single `however` + single `because` -> below threshold (< 3)
            (
                "main.tex",
                8,
                (
                    "Mean-field theory captures the phase boundary qualitatively. "
                    "However, critical fluctuations alter the exponents in two dimensions because the correlation length diverges."
                ),
                "main",
                5,
            ),
            # Negative 2 (AMO): 2 concessives + 2 causals (each < 3 -> must NOT trigger)
            (
                "main.tex",
                10,
                (
                    "Although Doppler cooling lowers the temperature, recoil heating persists; "
                    "whereas optical lattices trap the atoms because the ac Stark shift creates wells, "
                    "since detuning suppresses spontaneous emission."
                ),
                "main",
                6,
            ),
            # Negative 3: temporal `since` + degree-adverb `however` + non-concessive `yet` -> 0 causal / 0 concessive!
            (
                "main.tex",
                12,
                (
                    "Ever since 1983, topological order has been studied extensively since the discovery of the fractional quantum Hall effect. "
                    "Since $t = 0$, the quench dynamics have not yet reached equilibrium and remain as yet unmeasured, "
                    "yet to be observed in cold atoms despite however small a coupling or however weak a drive."
                ),
                "main",
                7,
            ),
        ]
    )

    rp = audit_reader_path(lines)
    clusters = [c for c in rp["narrative_and_lexical_clues"] if c["kind"] == "concessive_hedge_cluster"]
    assert rp["counts"]["concessive_hedge_cluster"] == 3
    assert len(clusters) == 3

    by_loc = {c["location"]: c for c in clusters}
    assert set(by_loc.keys()) == {"main.tex:2", "main.tex:4", "main.tex:6"}

    c1 = by_loc["main.tex:2"]
    assert c1["concessive_count"] == 4
    assert c1["causal_count"] == 0
    assert c1["matched_markers"] == ["although", "however", "yet", "nevertheless"]
    assert c1["excerpt"]

    c2 = by_loc["main.tex:4"]
    assert c2["concessive_count"] == 0
    assert c2["causal_count"] == 3
    assert c2["matched_markers"] == ["because", "since", "because"]

    c3 = by_loc["main.tex:6"]
    assert c3["concessive_count"] == 3
    assert c3["causal_count"] == 3
    assert set(c3["matched_markers"]) == {"though", "because", "nonetheless", "since", "albeit"}

    # Negative paragraphs (lines 8, 10, 12) must not appear
    for neg_loc in ("main.tex:8", "main.tex:10", "main.tex:12"):
        assert neg_loc not in by_loc


def test_concessive_hedge_cluster_cap_and_precap_count() -> None:
    entries: list[tuple[str, int, str, str, int]] = [("main.tex", 1, r"\section{Many Clusters}", "main", 1)]
    for i in range(1, 20):
        entries.append(
            (
                "main.tex",
                i + 1,
                (
                    f"Case {i}: although the coupling varies, however the gap persists, "
                    "whereas the correlation length stays finite."
                ),
                "main",
                i + 1,
            )
        )
    rp = audit_reader_path(_make_lines(entries))
    clusters = [c for c in rp["narrative_and_lexical_clues"] if c["kind"] == "concessive_hedge_cluster"]
    assert CONCESSIVE_HEDGE_CLUSTER_CAP == 15
    assert len(clusters) == 15
    assert rp["counts"]["concessive_hedge_cluster"] == 19


# ---------------------------------------------------------------------------
# 3. redundant_acronym_redefinition & stacked_acronyms (`asr.scanner`)
# ---------------------------------------------------------------------------


def test_redundant_acronym_redefinition_from_abstract_vs_body_and_backward_compat(
    tmp_path: Path,
) -> None:
    main_tex = tmp_path / "main.tex"
    main_tex.write_text(
        r"""
\documentclass[aps,prl,twocolumn]{revtex4-2}
\begin{document}
\begin{abstract}
We analyze quantum field theory (QFT), symmetry-protected topological (SPT) phases,
and fractional quantum Hall (FQH) liquids on finite lattices.
\end{abstract}
\maketitle
\section{Introduction}
In this paper we formulate a quantum field theory (QFT) description of lattice anomalies
and review \emph{symmetry-protected topological} (SPT) invariants.
We also apply density matrix renormalization group (DMRG) simulations to a
Bose--Einstein
condensate (BEC) and compare against quantum chromodynamics (QCD) lattice benchmarks.
Using FQH states without re-expanding FQH, we note a single-use rare quantum invariant (RQI).
\section{Methods and Results}
Later we mistakenly re-expand symmetry-protected topological (SPT) phases and
density matrix renormalization group (DMRG) algorithms, as well as Bose--Einstein condensate (BEC) traps.
In contrast, non-definition parenthetical mentions such as our numerical study (DMRG),
consistent with experiment (LHC), tensor networks (MPS), the ground state (AKLT),
and Section II (IV) are NOT acronym redefinitions.
\appendix
\section{Lattice Details}
Here we expand quantum chromodynamics (QCD) a second time in the appendix.
\end{document}
""",
        encoding="utf-8",
    )

    rep, _ = scan_paper(main_tex)
    redefs = rep.redundant_acronym_redefinition
    assert rep.structure_summary["total_redundant_acronym_redefinition"] == len(redefs)

    # 1. QFT: Abstract -> Main once -> from_abstract=True
    qft_hits = [r for r in redefs if r["acronym"] == "QFT"]
    assert len(qft_hits) == 1
    assert qft_hits[0]["from_abstract"] is True
    assert qft_hits[0]["first_region"] == "abstract"
    assert qft_hits[0]["region"] == "main"

    # 2. SPT: Abstract -> Intro (from_abstract=True), then Intro -> Methods (from_abstract=False!)
    spt_hits = [r for r in redefs if r["acronym"] == "SPT"]
    assert len(spt_hits) == 2
    assert spt_hits[0]["from_abstract"] is True
    assert spt_hits[0]["first_region"] == "abstract"
    assert spt_hits[1]["from_abstract"] is False
    assert spt_hits[1]["first_region"] == "main"
    assert spt_hits[1]["region"] == "main"

    # 3. DMRG & BEC (line-wrapped first def!) & QCD (main -> appendix): all from_abstract=False
    dmrg_hits = [r for r in redefs if r["acronym"] == "DMRG"]
    assert len(dmrg_hits) == 1  # non-definition `our numerical study (DMRG)` NOT double-counted!
    assert dmrg_hits[0]["from_abstract"] is False
    assert dmrg_hits[0]["first_region"] == "main"

    bec_hits = [r for r in redefs if r["acronym"] == "BEC"]
    assert len(bec_hits) == 1
    assert bec_hits[0]["from_abstract"] is False

    qcd_hits = [r for r in redefs if r["acronym"] == "QCD"]
    assert len(qcd_hits) == 1
    assert qcd_hits[0]["from_abstract"] is False
    assert qcd_hits[0]["first_region"] == "main"
    assert qcd_hits[0]["region"] == "appendix"

    # 4. Non-definition parentheticals & single-expansion acronyms must NOT appear
    redef_acrs = {r["acronym"] for r in redefs}
    for non_redef in ("FQH", "RQI", "LHC", "MPS", "AKLT", "IV"):
        assert non_redef not in redef_acrs

    # 5. Existing `acronym_issues` contract remains 100% backward-compatible
    acr_by_name = {a.acronym: a for a in rep.acronym_issues}
    assert "FQH" in acr_by_name and acr_by_name["FQH"].issue == "unexpanded_in_main"
    assert "RQI" in acr_by_name and acr_by_name["RQI"].issue == "one_off_acronym"


def test_stacked_acronyms_titles_abstracts_prose_and_exclusions(tmp_path: Path) -> None:
    # Test both preamble \title{...} (article style) and main-region prose/abstract/exclusions
    article_tex = tmp_path / "article_main.tex"
    article_tex.write_text(
        r"""
\documentclass{article}
\title{Non-Perturbative AKLT SPT Order in Spin Chains}
\author{A. B. Researcher}
\affiliation{Department of Physics, MIT, USA}
\begin{document}
\begin{abstract}
We connect RG QFT CFT fixed points across dimensions.
\end{abstract}
\maketitle
\section{MAIN RESULTS FOR SPIN CHAINS}
\section{Condensed Matter, HEP, AMO, and Quantum Info}
In one dimension, DMRG MPS simulations agree with BSM EFT bounds and QEC LDPC thresholds.
Furthermore, \emph{BEC} BCS transitions appear alongside ARPES STM measurements.
% Negative controls that MUST NOT trigger stacked_acronyms:
Parts I, II, III, IV, and V compare Eq.~(1), Fig.~2, Sec.~III, and Ref.~[4] in SM and SI tables.
The SM QFT appendix and PDF URL links report 5 GHz cavities and 100 MeV proton beams (GHz MeV scales).
Inside math $H_{\mathrm{AKLT}} H_{\mathrm{SPT}}$ and citations \cite{AKLT_SPT} or refs \ref{sec:RG_QFT}, acronyms are excluded.
Standard compounds like 2D CFT, 1D SPT, BCS-BEC crossover, UV/IR mixing, and comma-separated QFT, CFT, and TQFT stay clean.
\begin{equation}
\mathrm{RG} \, \mathrm{QFT} \, \mathrm{CFT} = 0 .
\end{equation}
\end{document}
""",
        encoding="utf-8",
    )

    rep, _ = scan_paper(article_tex)
    stacked = rep.stacked_acronyms
    assert rep.structure_summary["total_stacked_acronyms"] == len(stacked)

    found_pairs = {(item["region"], tuple(item["tokens"])) for item in stacked}
    assert ("title", ("AKLT", "SPT")) in found_pairs
    assert ("abstract", ("RG", "QFT", "CFT")) in found_pairs
    assert ("main", ("DMRG", "MPS")) in found_pairs
    assert ("main", ("BSM", "EFT")) in found_pairs
    assert ("main", ("QEC", "LDPC")) in found_pairs
    assert ("main", ("BEC", "BCS")) in found_pairs
    assert ("main", ("ARPES", "STM")) in found_pairs
    assert len(stacked) == 7

    for item in stacked:
        assert ":" in item["location"]
        assert isinstance(item["tokens"], list) and len(item["tokens"]) >= 2
        assert item["context"]
        assert "passed" not in item and "failed" not in item

    # Also verify RevTeX main-region \title{...} is tagged with region="title" and not double-counted
    revtex_tex = tmp_path / "revtex_main.tex"
    revtex_tex.write_text(
        r"""
\documentclass[aps,prl]{revtex4-2}
\begin{document}
\title{Coupled AKLT SPT Chains}
\author{C. D. Author}
\affiliation{CERN, ETH, USA}
\maketitle
\section{Introduction}
We study a single CFT model.
\end{document}
""",
        encoding="utf-8",
    )
    rep_rev, _ = scan_paper(revtex_tex)
    assert len(rep_rev.stacked_acronyms) == 1
    assert rep_rev.stacked_acronyms[0]["region"] == "title"
    assert rep_rev.stacked_acronyms[0]["tokens"] == ["AKLT", "SPT"]


# ---------------------------------------------------------------------------
# 4. Caps, Pre-Cap Totals & Visibility Lens Only Invariants
# ---------------------------------------------------------------------------


def test_scanner_v56_caps_json_serialization_and_visibility_lens_invariants(
    tmp_path: Path,
) -> None:
    # Build 30 distinct body-to-body acronym redefinitions (> cap 25) and 25 stacked runs (> cap 20)
    redef_lines: list[str] = []
    for i in range(30):
        c1 = chr(ord("A") + (i // 26))
        c2 = chr(ord("A") + (i % 26))
        acr = f"Q{c1}{c2}"
        w1 = f"quasiparticle"
        w2 = f"{c1.lower()}mode"
        w3 = f"{c2.lower()}band"
        redef_lines.append(
            f"Section first introduces {w1} {w2} {w3} ({acr}) and then defines {w1} {w2} {w3} ({acr}) again."
        )

    stacked_lines = [
        f"Run {i} studies AKLT SPT models on lattice {i}." for i in range(25)
    ]
    spatial_lines = [
        f"The results above hold for sample {i}." for i in range(5)
    ]
    hedge_lines = [
        "Although the lattice is finite, however the bound holds, whereas corrections vanish."
    ]

    tex_path = tmp_path / "stress.tex"
    tex_path.write_text(
        "\\documentclass[aps,prl]{revtex4-2}\n\\begin{document}\n\\section{Stress}\n"
        + "\n\n".join(redef_lines + stacked_lines + spatial_lines + hedge_lines)
        + "\n\\end{document}\n",
        encoding="utf-8",
    )
    (tmp_path / "stress.log").write_text(
        "[1]\n[2]\nOutput written on stress.pdf (2 pages, 32000 bytes).\n",
        encoding="utf-8",
    )

    rep, _ = scan_paper(tex_path)
    ss = rep.structure_summary

    assert REDUNDANT_ACRONYM_REDEF_CAP == 25
    assert STACKED_ACRONYMS_CAP == 20
    assert len(rep.redundant_acronym_redefinition) == 25
    assert ss["total_redundant_acronym_redefinition"] == 30
    assert len(rep.stacked_acronyms) == 20
    assert ss["total_stacked_acronyms"] == 25

    rp = rep.reader_path_clues
    assert rp["counts"]["ambiguous_spatial_backref"] == 5
    assert rp["counts"]["concessive_hedge_cluster"] == 1
    assert ss["reader_path_counts"]["ambiguous_spatial_backref"] == 5
    assert ss["reader_path_counts"]["concessive_hedge_cluster"] == 1

    # Visibility Lens Only: zero soft pass/fail verdicts, zero build downgrades, zero soft structure alerts
    forbidden_keys = {"passed", "failed", "status", "blocker", "severity"}
    for item in rep.redundant_acronym_redefinition:
        assert not (forbidden_keys & set(item.keys()))
    for item in rep.stacked_acronyms:
        assert not (forbidden_keys & set(item.keys()))
    for item in rp["narrative_and_lexical_clues"]:
        assert not (forbidden_keys & set(item.keys()))
    assert not any(
        tag in alert
        for alert in rep.structure_alerts
        for tag in (
            "AMBIGUOUS_SPATIAL_BACKREF",
            "CONCESSIVE_HEDGE_CLUSTER",
            "REDUNDANT_ACRONYM",
            "STACKED_ACRONYM",
        )
    )

    build_rep = check_latex_build(tex_path, run_build=False, page_limit=4)
    assert build_rep.status == "ok"
    assert build_rep.compiled_ok is True

    # Full JSON round-trip via PaperScanReport.to_dict()
    serialized = json.loads(json.dumps(rep.to_dict(), ensure_ascii=False))
    assert len(serialized["redundant_acronym_redefinition"]) == 25
    assert len(serialized["stacked_acronyms"]) == 20
    assert serialized["structure_summary"]["total_redundant_acronym_redefinition"] == 30
    assert serialized["structure_summary"]["total_stacked_acronyms"] == 25
