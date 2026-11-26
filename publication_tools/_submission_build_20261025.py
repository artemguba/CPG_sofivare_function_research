"""Assemble the current English manuscript inside the supplied Springer project."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "Guba_Differential_method_1_submission_EN_20261025"
INPUT_ZIP = Path(r"C:\Users\vvguba\Downloads\Guba_et__al__Differential_method_1.zip")
CURRENT_DOCX = ROOT / "Статья1_результаты_литературная_редакция_20261022.docx"

PREAMBLE = r"""% Springer Nature manuscript source, English revision 25 October 2026.
% The manuscript is self-contained in this single TeX file.
\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{placeins}
\raggedbottom
\emergencystretch=1.5em
\renewcommand{\floatpagefraction}{0.5}
\renewcommand{\textfraction}{0.1}
\begin{document}
"""

BACKMATTER = r"""
\FloatBarrier
\backmatter
\bmhead{Acknowledgements}
This work was supported by the Ministry of Science and Higher Education of the Russian Federation. The modeling of the spiking neural network was carried out under the federal assignment (project No. FSMG-2025-0070), while the data analysis and interpretation of the results were supported by project No. FSMG-2024-0047.

\section*{Declarations}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\bibliography{sn-bibliography}
"""

NEW_BIB = r"""
@article{Rybak2006,
  author = {Rybak, I. A. and Stecina, K. and Shevtsova, N. A. and McCrea, D. A.},
  title = {Modelling spinal circuitry involved in locomotor pattern generation: insights from the effects of afferent stimulation},
  journal = {The Journal of Physiology},
  year = {2006}, volume = {577}, number = {2}, pages = {641--658},
  doi = {10.1113/jphysiol.2006.118711}
}
@article{Vinck2010,
  author = {Vinck, M. and {van Wingerden}, M. and Womelsdorf, T. and Fries, P. and Pennartz, C. M. A.},
  title = {The pairwise phase consistency: a bias-free measure of rhythmic neuronal synchronization},
  journal = {NeuroImage},
  year = {2010}, volume = {51}, number = {1}, pages = {112--122},
  doi = {10.1016/j.neuroimage.2010.01.073}
}
@inproceedings{Rybak2002,
  author = {Rybak, I. A. and Ivashko, D. G. and Prilutsky, B. I. and Lewis, M. A. and Chapin, J. K.},
  title = {Modeling neural control of locomotion: integration of reflex circuits with {CPG}},
  editor = {Dorronsoro, J. R.},
  booktitle = {Artificial Neural Networks---ICANN 2002},
  series = {Lecture Notes in Computer Science}, volume = {2415},
  publisher = {Springer}, address = {Berlin, Heidelberg},
  year = {2002}, pages = {99--104},
  doi = {10.1007/3-540-46084-5_17}
}
@article{Ausborn2018,
  author = {Ausborn, J. and Snyder, A. C. and Shevtsova, N. A. and Rybak, I. A. and Rubin, J. E.},
  title = {State-dependent rhythmogenesis and frequency control in a half-center locomotor {CPG}},
  journal = {Journal of Neurophysiology},
  year = {2018}, volume = {119}, number = {1}, pages = {96--117},
  doi = {10.1152/jn.00550.2017}
}
@article{Spardy2011,
  author = {Spardy, L. E. and Markin, S. N. and Shevtsova, N. A. and Prilutsky, B. I. and Rybak, I. A. and Rubin, J. E.},
  title = {A dynamical systems analysis of afferent control in a neuromechanical model of locomotion: {I}. Rhythm generation},
  journal = {Journal of Neural Engineering},
  year = {2011}, volume = {8}, number = {6}, pages = {065003},
  doi = {10.1088/1741-2560/8/6/065003}
}
@article{Beyeler2013,
  author = {Beyeler, A. and Rao, G. and Ladepeche, L. and Jacques, A. and Simmers, J. and {Le Ray}, D.},
  title = {Vestibular lesion-induced developmental plasticity in spinal locomotor networks during {Xenopus laevis} metamorphosis},
  journal = {PLoS ONE},
  year = {2013}, volume = {8}, number = {8}, pages = {e71013},
  doi = {10.1371/journal.pone.0071013}
}
@article{Cole2019,
  author = {Cole, S. and Voytek, B.},
  title = {Cycle-by-cycle analysis of neural oscillations},
  journal = {Journal of Neurophysiology},
  year = {2019}, volume = {122}, number = {2}, pages = {849--861},
  doi = {10.1152/jn.00273.2019}
}
@article{Xu2006,
  author = {Xu, L. and Chen, Z. and Hu, K. and Stanley, H. E. and Ivanov, P. Ch.},
  title = {Spurious detection of phase synchronization in coupled nonlinear oscillators},
  journal = {Physical Review E},
  year = {2006}, volume = {73}, pages = {065201},
  doi = {10.1103/PhysRevE.73.065201}
}
"""


def bibliography_entries(source: str) -> dict[str, str]:
    entries = {}
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", source):
        brace = source.index("{", match.start())
        depth = 0
        for pos in range(brace, len(source)):
            if source[pos] == "{" and (pos == 0 or source[pos - 1] != "\\"):
                depth += 1
            elif source[pos] == "}" and (pos == 0 or source[pos - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    entries.setdefault(match.group(1), source[match.start():pos + 1])
                    break
    return entries


def clean_fragment(text: str) -> str:
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))
    for old, new in {
        "realizations": "realisations", "realization": "realisation",
        "normalized": "normalised", "normalization": "normalisation",
        "characterizes": "characterises", "characterize": "characterise",
        "analyzed": "analysed", "analyze": "analyse",
        "modeling": "modelling", "maximizing": "maximising",
        "--": "--",
    }.items():
        text = text.replace(old, new)
    return text.strip() + "\n"


def assemble() -> None:
    with ZipFile(INPUT_ZIP) as archive:
        old_tex = archive.read("sn-article.tex").decode("utf-8-sig")
        old_bib = archive.read("sn-bibliography.bib").decode("utf-8-sig")

    author_start = re.search(r"(?m)^\\author\*", old_tex).start()
    author_end = old_tex.index("%%==================================%%", author_start)
    authors = clean_fragment(old_tex[author_start:author_end])
    authors = re.sub(r"\\email\{\s*([^}]+?)\s*\}", lambda m: "\\email{" + m.group(1).strip() + "}", authors)
    authors = authors.replace("National Research Centre «Kurchatov Institute", "National Research Centre ``Kurchatov Institute''")
    authors = re.sub(r"\\orgdiv\{\},\s*", "", authors)
    authors = re.sub(r",\s*\\state\{\}", "", authors)

    front = (ROOT / "_submission_front_model_en_20261025.tex").read_text(encoding="utf-8")
    marker = "% Author and affiliation commands are inserted from the supplied manuscript."
    assert marker in front
    front = front.replace(marker, authors)
    methods = (ROOT / "_submission_methods_en_20261025.tex").read_text(encoding="utf-8")
    methods = methods[methods.index("\\subsection{Muscle-output measures"):]
    results = (ROOT / "_submission_results_en_20261025.tex").read_text(encoding="utf-8")
    results = results.replace("\\subsection{", "\\FloatBarrier\n\\subsection{")
    discussion = (ROOT / "_submission_discussion_en_20261025.tex").read_text(encoding="utf-8")
    supplement = (ROOT / "_submission_supplement_en_20261025.tex").read_text(encoding="utf-8")
    supplement = supplement.replace("\\renewcommand{\\thefigure}{S\\arabic{figure}}", "\\renewcommand{\\thefigure}{S\\arabic{figure}}\n\\def\\theHfigure{S\\arabic{figure}}")
    main = PREAMBLE + "\n\n".join(clean_fragment(part) for part in (front, methods, results, "\\FloatBarrier\n" + discussion, BACKMATTER, supplement)) + "\n\\end{document}\n"
    assert not re.search(r"[\u0400-\u04ff]", main), "Untranslated Cyrillic remains"
    assert "\\input{" not in main
    assert "S_{\\text{composite}}" not in main
    (PROJECT / "sn-article.tex").write_text(main, encoding="utf-8", newline="\n")

    doc = Document(CURRENT_DOCX)
    assert len(doc.inline_shapes) == 15
    figure_map = []
    for index, shape in enumerate(doc.inline_shapes, 1):
        blip = shape._inline.xpath(".//a:blip")[0]
        image = doc.part.related_parts[blip.get(qn("r:embed"))]
        assert image.content_type == "image/png", image.content_type
        name = f"results_{index:02}.png" if index <= 8 else f"supplement_{index - 8:02}.png"
        dest = PROJECT / "img" / name
        dest.write_bytes(image.blob)
        figure_map.append({"destination": "img/" + name, "source_active_figure_index": index, "sha256": hashlib.sha256(image.blob).hexdigest()})
    for suffix in ("pdf", "png"):
        shutil.copyfile(ROOT / f"_submission_cpg_current_20261025.{suffix}", PROJECT / "img" / f"cpg_current_configuration.{suffix}")

    entries = bibliography_entries(old_bib)
    entries.update(bibliography_entries(NEW_BIB))
    entries["Wilson2011"] = re.sub(r"year\s*=\s*\{2011\}", "year = {2012}", entries["Wilson2011"])
    entries["Markin2010"] = entries["Markin2010"].replace("locomotor CPG:", "locomotor {CPG}:")
    citation_order = []
    for match in re.finditer(r"\\cite\w*\{([^}]+)\}", main):
        for key in match.group(1).split(","):
            key = key.strip()
            if key not in citation_order:
                citation_order.append(key)
    missing = set(citation_order) - set(entries)
    assert not missing, missing
    (PROJECT / "sn-bibliography.bib").write_text("\n\n".join(entries[key] for key in citation_order) + "\n", encoding="utf-8", newline="\n")

    labels = re.findall(r"\\label\{([^}]+)\}", main)
    refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", main)
    assert len(labels) == len(set(labels)), "Duplicate labels"
    assert not set(refs) - set(labels), set(refs) - set(labels)
    figures = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", main)
    assert len(figures) == 16
    assert all((PROJECT / fig).is_file() for fig in figures)
    abstract = re.search(r"\\abstract\{(.*?)\}\s*\\keywords", main, re.S).group(1)
    report = {
        "source_archive": INPUT_ZIP.name,
        "article_source": CURRENT_DOCX.name,
        "main_figures": 9,
        "supplementary_figures": 7,
        "current_article_figures_transferred": 15,
        "author_and_funding_details_preserved": True,
        "untranslated_cyrillic": False,
        "citations": citation_order,
        "missing_citation_keys": sorted(missing),
        "unresolved_source_labels": sorted(set(refs) - set(labels)),
        "abstract_word_count_approx": len(abstract.split()),
        "figures": figure_map,
    }
    (ROOT / "_submission_source_verification_20261025.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"project": str(PROJECT), "figures": len(figures), "citations": len(citation_order), "abstract_words": report["abstract_word_count_approx"]}, ensure_ascii=False))


if __name__ == "__main__":
    assemble()
