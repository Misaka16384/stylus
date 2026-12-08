"""Unit tests for APS journal classification and arXiv archive extraction."""

from __future__ import annotations

import gzip
import io
import tarfile

from asr.corpus.arxiv_harvester import classify_aps_style, strip_arxiv_version
from asr.corpus.tex_parser import extract_main_tex_from_eprint


def test_classify_aps_style_jref_and_doi() -> None:
    assert classify_aps_style("Phys. Rev. Lett. 121, 061601 (2018)", "") == "prl"
    assert classify_aps_style("", "10.1103/PhysRevLett.130.126601") == "prl"
    assert classify_aps_style("Phys. Rev. B 105, L121115 (2022)", "") == "prl"
    assert classify_aps_style("", "10.1103/PhysRevB.105.L121115") == "prl"
    assert classify_aps_style("Phys. Rev. B 104, 235127 (2021)", "") == "prb_prx"
    assert classify_aps_style("", "10.1103/PhysRevX.13.021011") == "prb_prx"
    assert classify_aps_style("PRX Quantum 5, 030342 (2024)", "") == "prb_prx"
    assert classify_aps_style("Phys. Rev. Research 3, 043176 (2021)", "") == "prb_prx"
    assert classify_aps_style("JHEP 04 (2022) 138", "10.1007/JHEP04(2022)138") is None
    assert classify_aps_style("", "") is None
    assert strip_arxiv_version("2401.12345v3") == "2401.12345"


def test_extract_main_tex_from_tarball_with_input_and_supp() -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        files = {
            "main.tex": r"\documentclass{revtex4-2}\begin{document}\input{sec1}\end{document}",
            "sec1.tex": r"Body prose from section one.",
            "supplemental.tex": r"\documentclass{revtex4-2}\begin{document}Supplemental text.\end{document}",
        }
        for name, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    tex = extract_main_tex_from_eprint(buf.getvalue())
    assert tex is not None
    assert "Body prose from section one." in tex
    assert "Supplemental text." not in tex


def test_extract_main_tex_from_single_gzip_and_reject_pdf() -> None:
    single = gzip.compress(rb"\documentclass{article}\begin{document}Hello.\end{document}")
    tex = extract_main_tex_from_eprint(single)
    assert tex is not None and "Hello." in tex
    assert extract_main_tex_from_eprint(b"%PDF-1.5\n...") is None
