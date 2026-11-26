"""Verify and package only the referenced English manuscript assets."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "Guba_Differential_method_1_submission_EN_20261025"
OUT_ZIP = ROOT / "Guba_Differential_method_1_EN_submission_20261025.zip"
OUT_PDF = ROOT / "Guba_Differential_method_1_EN_20261025.pdf"


def main() -> None:
    source = (PROJECT / "sn-article.tex").read_text(encoding="utf-8")
    log = (PROJECT / "sn-article.log").read_text(encoding="utf-8", errors="replace")
    forbidden = (
        "There were undefined citations", "There were undefined references",
        "multiply defined", "Float too large", "Overfull ", "Fatal error",
    )
    assert not any(token in log for token in forbidden), [x for x in forbidden if x in log]
    assert "Output written on sn-article.pdf" in log
    assert not re.search(r"[\u0400-\u04ff]", source)
    assert not re.search(r"[A-Za-z]:[\\/]", source)

    figure_paths = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source)
    assert len(figure_paths) == 16
    assert len(set(figure_paths)) == 16
    aux = (PROJECT / "sn-article.aux").read_text(encoding="utf-8")
    assert all("\\newlabel{fig:r" + str(i) + "}" in aux for i in range(1, 9))
    assert all("\\newlabel{fig:s" + str(i) + "}" in aux for i in range(1, 8))
    assert "\\newlabel{fig:cpg}" in aux
    assert all("{{S" + str(i) + "}" in aux for i in range(1, 8))

    pdf = PROJECT / "sn-article.pdf"
    reader = PdfReader(pdf)
    text = " ".join(" ".join((page.extract_text() or "").split()) for page in reader.pages)
    assert "Mapping input-current operating points" in text
    assert "1681" in text and "0.130" in text and "0.181" in text
    assert "Supplementary figures" in text
    assert "??" not in text
    assert 20 <= len(reader.pages) <= 40

    names = [
        "sn-article.tex", "sn-article.pdf", "sn-article.bbl", "sn-bibliography.bib",
        "sn-jnl.cls", "sn-mathphys-num.bst", "README.txt",
        *figure_paths, "img/cpg_current_configuration.png",
    ]
    assert len(names) == len(set(names))
    manifest = {
        "revision": "2026-10-25",
        "main_file": "sn-article.tex",
        "pdf_pages": len(reader.pages),
        "main_figures": 9,
        "supplementary_figures": 7,
        "compile_succeeded": True,
        "undefined_citations_or_references": False,
        "files": [],
    }
    for name in names:
        path = PROJECT / name
        data = path.read_bytes()
        manifest["files"].append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (PROJECT / "submission_contents.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ZipFile(OUT_ZIP, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
        for name in [*names, "submission_contents.json"]:
            archive.write(PROJECT / name, arcname=name)
    with ZipFile(OUT_ZIP) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set([*names, "submission_contents.json"])
        for item in manifest["files"]:
            assert hashlib.sha256(archive.read(item["path"])).hexdigest() == item["sha256"]
    shutil.copyfile(pdf, OUT_PDF)
    print(json.dumps({"archive": str(OUT_ZIP), "pdf": str(OUT_PDF), "pages": len(reader.pages), "packaged_files": len(names) + 1}, ensure_ascii=False))


if __name__ == "__main__":
    main()
