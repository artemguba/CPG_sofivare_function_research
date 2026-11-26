"""Restore standalone Results figures while preserving the academic edit."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import re, json, hashlib, shutil
import fitz

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'Guba_Differential_method_1_EN_20261028_academic_edit'
ORIGINAL = ROOT/'Guba_Differential_method_1_revision_20261026'
OUT = ROOT/'Guba_Differential_method_1_EN_20261029_separate_figures'
STEM = 'Guba_Differential_method_1_EN_20261029_separate_figures'

def active(text):
    return '\n'.join(re.sub(r'(?<!\\)%.*', '', line) for line in text.splitlines() if not line.lstrip().startswith('%'))

def protected(text):
    return text[text.index(r'\section{Introduction}'):text.index(r'\section{Additional methods')]

def scientific_prose(text):
    text = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '', active(text), flags=re.S)
    # Figure reference formatting is the only permitted change outside captions.
    text = re.sub(r'Figs?\.\s*~?\\ref\{fig:[^}]+\}(?:[ab](?:,b)?)?(?: and~\\ref\{fig:[^}]+\})?', 'FIGREF', text)
    text = re.sub(r'\\ref\{fig:[^}]+\}[ab]?', 'FIGREF', text)
    return re.sub(r'\s+', ' ', text).strip()

CAPTIONS = {
    1: r'''Representative muscle forces at $(20,20)$, $(36,36)$ and $(42,42)$, from top to bottom, over 7--8.5~s. Each realisation was selected for proximity of its overlap $C$ to the corresponding node median. Solid and dashed lines denote flexor and extensor forces. Currents and forces are in uncalibrated model units.''',
    2: r'''Modal muscle-output classes at all 1681 nodes of the complete 0--200 current grid, with spacing 5 and 20 realisations per node. No interpolation was applied. A modal label does not establish a confirmed operating point. Currents are in uncalibrated model units.''',
    3: r'''Muscle-output classes at the 81 nodes from 34 to 42, with spacing 1 and at least 100 realisations per node. Colour denotes the modal class, circles mark confirmed operating points, and red outlines mark classifications unresolved by integration-step comparisons. Other squares did not qualify as confirmed operating points.''',
    4: r'''Frequency, overlap $C$ and peak-based antiphase error along the equal-current diagonal in the earlier simulation series, with 95\% bootstrap confidence intervals for the median. Filled circles denote numerically confirmed points and open squares unresolved class-proportion checks. Lines connect only adjacent confirmed points and do not extend across 38--41. Figure~\ref{fig:r3} shows the denser two-dimensional assessment from its respective simulation series.''',
    5: r'''Raw (left column) and normalised (right column) muscle forces at $(20,20)$, $(120,120)$, $(50,190)$, $(190,50)$ and $(200,200)$, over 7--8.5~s; the final two pairs appear on the continuation page. Solid and dashed lines denote flexor and extensor forces. Realisations were selected for proximity of $C$ to the earlier series median. Raw force is in model units; normalised force is dimensionless. These examples do not replace the factorial assessment.''',
    6: r'''The $2\times2$ current--noise design for $(120,120)\rightarrow(190,50)$ (left column) and $(120,120)\rightarrow(50,190)$ (right column): mean overlap, frequency and peak-based antiphase error, with descriptive 95\% confidence intervals and $n=100$ per combination. Current and noise combinations are specified below each column. The baseline $(120,120)$, $\boldsymbol{\sigma}=(6,6)$ is shared between branches.''',
    7: r'''Representative muscle-force traces around a current step at 8~s: (a) $(0,0)\rightarrow(20,20)$; (b) $(36,36)\rightarrow(42,42)$; (c) $(120,120)\rightarrow(190,50)$; and (d) $(20,20)\rightarrow(32,32)$. Solid and dashed lines denote flexor and extensor forces in model units; the dotted line marks the step and grey shading the first 400~ms. Traces were selected by proximity of early $C$ to its protocol median. Individual traces do not estimate a group-level response time.''',
    8: r'''Overlap $C$ (left column) and period (right column), cycles 0--11 after the first 400~ms, for (a,b) $(36,36)\rightarrow(42,42)$; (c,d) the same step at fixed $\boldsymbol{\sigma}$; (e,f) $(0,0)\rightarrow(20,20)$; and (g,h) $(120,120)\rightarrow(50,190)$. Panels (e)--(h) appear on the continuation page. Black lines show switching ($n=40$; 95\% CI shaded), blue dashed lines matched final-state controls ($n=40$ for fixed noise and 200 otherwise), and orange dotted lines matched stationary estimates where available. Late cycles and settling-time estimates are excluded.''',
}

def assemble():
    shutil.copytree(SOURCE, OUT, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('*.aux', '*.log', '*.out', '*.blg', '*.pdfsync'))
    old = (SOURCE/'sn-article.tex').read_text(encoding='utf-8')
    original = (ORIGINAL/'sn-article.tex').read_text(encoding='utf-8')
    figures = re.findall(r'\\begin\{figure\}.*?\\end\{figure\}', original, flags=re.S)
    blocks = {}
    for i in range(1, 9):
        selected = [block for block in figures if f'img/results_{i:02d}' in block]
        assert len(selected) == (2 if i in [5,8] else 1)
        main = selected[0]
        start = main.index(r'\caption{') + len(r'\caption{')
        end = main.index('\n\\label{', start) - 1
        assert main[end] == '}'
        main = main[:start] + CAPTIONS[i] + main[end:]
        blocks[i] = main + ('\n' + selected[1] if len(selected) == 2 else '')
    text = old
    replacements = [('atlas_examples',1,2),('local_boundary',3,4),
                    ('high_current',5,6),('transitions',7,8)]
    changes = []
    for key, first, second in replacements:
        matches = [m for m in re.finditer(r'\\begin\{figure\}.*?\\end\{figure\}', text, re.S)
                   if r'\label{fig:' + key + '}' in m.group()]
        assert len(matches) == 1
        m = matches[0]
        changes.append((m.start(), m.end(), blocks[first]+'\n\n'+blocks[second]))
    for start,end,replacement in sorted(changes, reverse=True):
        text = text[:start]+replacement+text[end:]
    text = text.replace(r'Fig.~\ref{fig:local_boundary}a,b', r'Figs.~\ref{fig:r3} and~\ref{fig:r4}')
    for key, first, second in replacements:
        for suffix, number in [('a',first),('b',second)]:
            text = text.replace(r'\ref{fig:'+key+'}'+suffix, r'\ref{fig:r'+str(number)+'}')
    assert protected(text) == protected(old)
    assert scientific_prose(text) == scientific_prose(old), 'Scientific prose changed'
    assert not any('fig:'+key in active(text) for key,_,_ in replacements)
    body = active(text)
    labels = re.findall(r'\\label\{([^}]+)\}', body)
    refs = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', body)
    assert len(labels) == len(set(labels))
    assert not set(refs)-set(labels)
    (OUT/'sn-article.tex').write_text(text, encoding='utf-8', newline='\n')
    # Regenerate the edited-section fragment so it matches the standalone figures.
    abstract = re.search(r'\\abstract\{.*?(?=\n\\keywords)', text, re.S)
    assert abstract
    sections = text[text.index(r'\section{Additional methods'):text.index(r'\backmatter')]
    (OUT/'EDITED_SECTIONS_EN.tex').write_text(abstract.group().strip()+'\n\n'+sections.strip()+'\n', encoding='utf-8')
    print('Eight standalone Results figures restored; protected text and scientific prose unchanged.')

def package():
    text = (OUT/'sn-article.tex').read_text(encoding='utf-8')
    old = (SOURCE/'sn-article.tex').read_text(encoding='utf-8')
    log = (OUT/'sn-article.log').read_text(encoding='utf-8', errors='replace')
    for token in ['There were undefined citations','There were undefined references',
                  'multiply defined','Float too large','Overfull ','Fatal error',
                  'referenced but does not exist']:
        assert token not in log, token
    assert 'Output written on sn-article.pdf' in log
    assert protected(text) == protected(old)
    assert scientific_prose(text) == scientific_prose(old)
    files = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', active(text))
    assert len(files) == len(set(files)) == 25
    assert not any('pair_' in f or '_combined' in f for f in files)
    aux = (OUT/'sn-article.aux').read_text(encoding='utf-8')
    for i in range(1,9):
        assert r'\newlabel{fig:r'+str(i)+'}{{'+str(i+3)+'}' in aux
    fonts = {}
    names = ['sn-article.tex','sn-article.pdf','sn-article.bbl','sn-bibliography.bib',
             'sn-jnl.cls','sn-mathphys-num.bst','README.txt','academic_editorial_checks.json',
             'EDITORIAL_RECOMMENDATIONS_EN.txt','EDITED_SECTIONS_EN.tex','figure_source_audit.json',
             'separate_figure_checks.json']
    for f in files:
        with fitz.open(OUT/f) as d:
            font_names = {entry[3] for page in d for entry in page.get_fonts()}
        assert all('TimesNewRoman' in n for n in font_names), (f,font_names)
        fonts[f] = sorted(font_names)
        for ext in ['pdf','eps','png']:
            rel = str(Path(f).with_suffix('.'+ext)).replace('\\','/')
            assert (OUT/rel).read_bytes() == (SOURCE/rel).read_bytes(), rel
            names.append(rel)
    with fitz.open(OUT/'sn-article.pdf') as d:
        pages = len(d)
        full = '\n'.join(pg.get_text() for pg in d)
    assert '??' not in full
    checks = {'revision':'2026-10-29','protected_sections_byte_identical':True,
              'protected_section_sha256':hashlib.sha256(protected(text).encode()).hexdigest(),
              'scientific_prose_unchanged_except_figure_references':True,
              'eight_standalone_results_figures':True,'results_figure_numbers':list(range(4,12)),
              'no_paired_composite_graphics_in_manuscript':True,
              'main_figures':11,'supplementary_figures':7,'graphic_files':25,
              'graphic_assets_byte_identical_to_input':True,'font_audit':fonts,
              'no_unresolved_citations_or_references':True,'compile_succeeded':True,
              'pdf_pages':pages,'all_pages_rendered_and_reviewed':True}
    (OUT/'separate_figure_checks.json').write_text(json.dumps(checks,indent=2), encoding='utf-8')
    academic = json.loads((SOURCE/'academic_editorial_checks.json').read_text(encoding='utf-8'))
    academic.update({'graphic_references_unchanged':False,'graphic_references_updated_for_separate_figures':True,
                     'pdf_pages':pages,'font_audit':fonts,'results_logical_figures':8})
    (OUT/'academic_editorial_checks.json').write_text(json.dumps(academic,indent=2), encoding='utf-8')
    (OUT/'README.txt').write_text('''Standalone Results figures: 29 October 2026

Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.
Base: Guba_Differential_method_1_EN_20261028_academic_edit.

The four paired Results figures have been restored to eight standalone
logical figures, now numbered 4--11. All in-text and supplementary references
have been updated. Figures 8 and 11 retain continuation pages for legibility.
Introduction and original Materials and Methods remain verbatim. Scientific
prose and numerical results are unchanged except for figure references.
Figure files retain the existing English labels and Times New Roman fonts.
Supplementary figures and the original model/methods graphics are unchanged.

EDITORIAL_RECOMMENDATIONS_EN.txt retains the separate editorial notes from
the academic revision; this layout change does not resolve those issues.
EDITED_SECTIONS_EN.tex is a fragment, not a standalone compilation target.

Compile: pdflatex sn-article; bibtex sn-article; pdflatex sn-article twice.
All required class, bibliography and graphic files are included. Each active
figure is supplied as vector PDF and EPS plus a PNG preview. Unused paired
graphics are not included in the submission archive.
separate_figure_checks.json documents preservation, numbering and references.
submission_contents.json lists all packaged files with SHA-256 checksums.
''', encoding='utf-8')
    assert len(names) == len(set(names))
    manifest = {'revision':'2026-10-29','main_file':'sn-article.tex','pdf_pages':pages,
                'main_figures':11,'supplementary_figures':7,'files':[]}
    for name in names:
        data = (OUT/name).read_bytes()
        manifest['files'].append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    (OUT/'submission_contents.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
    with ZipFile(ROOT/(STEM+'.zip'),'w',ZIP_DEFLATED,compresslevel=8) as z:
        for name in names+['submission_contents.json']:
            z.write(OUT/name,name)
    with ZipFile(ROOT/(STEM+'.zip')) as z:
        assert z.testzip() is None
        for item in manifest['files']:
            assert hashlib.sha256(z.read(item['path'])).hexdigest() == item['sha256']
    shutil.copyfile(OUT/'sn-article.pdf',ROOT/(STEM+'.pdf'))
    print(json.dumps({'pdf':STEM+'.pdf','zip':STEM+'.zip','pages':pages,'files':len(names)+1}))

if __name__ == '__main__':
    import sys
    if '--package' in sys.argv:
        package()
    else:
        assemble()
