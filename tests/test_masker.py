"""Unit tests for deterministic LaTeX/Markdown masking & byte-lossless unmasking."""

from __future__ import annotations

import pytest

from asr.masker import extract_placeholders, mask_text, unmask_text


PHYSICS_PARAGRAPH = r"""In the strong-coupling regime ($g \gg \Delta$), the effective Hamiltonian
$H_{\text{eff}} = -\sum_{\langle i,j\rangle} J_{ij} \sigma_i^z \sigma_j^z + \mathcal{O}(e^{-L/\xi})$
exhibits a gapped topological phase~\cite[see][Sec.~III]{wen1990,kitaev2006}.
As shown in Eq.~\eqref{eq:eff_ham} and Fig.~\ref{fig:phase}, the excitation gap stays near
1.5\,meV at 4.2 K (with uncertainty 0.95 +/- 0.02 and 99.7% fidelity), while costs remain \$50.
Consider the exact identity:
\begin{align}
  Z(\beta) &= \mathrm{Tr}\left[e^{-\beta H_{\text{eff}}}\right], \label{eq:pf} \\
  F &= -\beta^{-1} \ln Z(\beta).
\end{align}
Further numerical tables are hosted at \url{https://example.org/data} using `mpskit` (see\footnote{Computed at bond dimension $\chi=256$.}). % internal note: check sign
"""


def test_lossless_roundtrip_complex_physics_tex() -> None:
    res = mask_text(PHYSICS_PARAGRAPH, mask_numbers=True, preserve_comments=True)
    assert res.counts["DMATH"] == 1
    assert res.counts["MATH"] == 2
    assert res.counts["CITE"] == 1
    assert res.counts["REF"] == 2
    assert res.counts["MACRO"] == 3  # \url, `mpskit`, \footnote{...}
    assert res.counts["COMMENT"] == 1
    # Numbers: 1.5\,meV, 4.2 K, 0.95 +/- 0.02, 99.7% (NOT \$50)
    assert res.counts["NUM"] == 4
    assert r"\$50" in res.masked

    restored = unmask_text(res.masked, res.mapping, strict=True)
    assert restored == PHYSICS_PARAGRAPH


def test_math_delimiters_and_subequations() -> None:
    tex = (
        r"Inline \(a + b = c\) and display \[E = mc^2\] plus $$S = k_B \ln \Omega$$ "
        r"and \begin{subequations}\begin{align} x &= 1 \\ y &= 2 \end{align}\end{subequations}."
    )
    res = mask_text(tex)
    assert res.counts["MATH"] == 1
    assert res.counts["DMATH"] == 3
    assert unmask_text(res.masked, res.mapping) == tex


def test_nested_braces_in_cite_and_href_and_verb() -> None:
    tex = (
        r"See \citep[e.g., Eq.~\eqref{eq:a} in][p.~12]{author2019} and "
        r"\href{https://arxiv.org/abs/2001.00001}{Ref.~\texttt{2001.00001}} with \verb|\alpha+$1|."
    )
    res = mask_text(tex)
    assert res.counts["CITE"] == 1
    assert res.counts["MACRO"] == 2  # \href and \verb
    assert unmask_text(res.masked, res.mapping) == tex


def test_does_not_mask_prose_dimensions_or_small_integers() -> None:
    tex = "We consider two phases of the 2D Ising model on a 3D lattice with 1.23(4) eV gap and 1.5e-4 error."
    res = mask_text(tex, mask_numbers=True)
    assert "2D" in res.masked
    assert "3D" in res.masked
    assert res.counts["NUM"] == 2
    assert unmask_text(res.masked, res.mapping) == tex


def test_unmask_strict_rejects_missing_or_extra_placeholder() -> None:
    res = mask_text("We study $H_0$ following \\cite{a2020}.")
    broken = res.masked.replace("<CITE_1>", "")
    with pytest.raises(ValueError, match="missing"):
        unmask_text(broken, res.mapping, strict=True)

    extra = res.masked + " <MATH_9>"
    with pytest.raises(ValueError, match="extra"):
        unmask_text(extra, res.mapping, strict=True)


def test_unmask_non_recursive_even_if_original_contains_placeholder_literal() -> None:
    tricky = "Inline code `<MATH_2>` and formula $x + y$."
    res = mask_text(tricky)
    assert extract_placeholders(res.masked) == ["<MACRO_1>", "<MATH_1>"]
    assert unmask_text(res.masked, res.mapping) == tricky


def test_latex_double_backtick_quotes_not_masked_as_code() -> None:
    tex = (
        r"These phases are dubbed ``\emph{fracton-physics}'' and ``spin liquids'', "
        r"distinguishing `topological' from `trivial' phases in \cite{a2020}."
    )
    res = mask_text(tex)
    assert res.counts.get("MACRO", 0) == 0
    assert "``" in res.masked
    assert "`topological'" in res.masked
    assert unmask_text(res.masked, res.mapping) == tex


def test_physanchor_precision_uncertainties_masked_losslessly() -> None:
    tex = (
        "Critical exponents are 0.630(2), 0.630(1)(3), and 1.23(5)e-4, with gap "
        "3.0 ± 0.1 (stat) ± 0.2 (sys) meV and shift (1.23 ± 0.05) × 10^-4 K, "
        "whereas f_0(980) and SU(2) stay unmasked."
    )
    res = mask_text(tex, mask_numbers=True)
    assert res.counts["NUM"] == 5
    assert "f_0(980)" in res.masked
    assert "SU(2)" in res.masked
    assert set(res.mapping.values()) == {
        "0.630(2)",
        "0.630(1)(3)",
        "1.23(5)e-4",
        "3.0 ± 0.1 (stat) ± 0.2 (sys) meV",
        "(1.23 ± 0.05) × 10^-4 K",
    }
    assert unmask_text(res.masked, res.mapping, strict=True) == tex


def test_extref_and_all_ref_commands_masked_as_ref_losslessly() -> None:
    tex = (
        r"See SM Sec.~\extref{sm:thm1}~\cite{SM}, \Extref{sm:eq2}, "
        r"\ref{sec:a}, \eqref{eq:b}, \autoref{fig:c}, \cref{sec:d}, \Cref{sec:e}, "
        r"\pageref{p:f}, \cpageref{p:g}, \nameref{sec:h}, \vref{eq:i}, \fref{fig:j}, and \Fref{fig:k}."
    )
    res = mask_text(tex, mask_numbers=True, preserve_comments=True)
    assert res.counts["REF"] == 13
    assert res.counts["CITE"] == 1
    assert res.mapping["<REF_1>"] == r"\extref{sm:thm1}"
    assert res.mapping["<REF_2>"] == r"\Extref{sm:eq2}"
    assert "SM Sec.~<REF_1>~<CITE_1>" in res.masked
    assert unmask_text(res.masked, res.mapping, strict=True) == tex


