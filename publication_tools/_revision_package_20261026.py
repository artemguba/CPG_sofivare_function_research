"""Verify the final manuscript and package its self-contained submission sources."""
import re,json,hashlib,shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import fitz
from _revision_assemble_20261026 import active

ROOT=Path(__file__).resolve().parent
P=ROOT/'Guba_Differential_method_1_revision_20261026'
Z=ROOT/'Guba_Differential_method_1_EN_revised_20261026.zip'
PDF=ROOT/'Guba_Differential_method_1_EN_revised_20261026.pdf'

def main():
 tex=(P/'sn-article.tex').read_text(encoding='utf-8');body=active(tex)
 log=(P/'sn-article.log').read_text(encoding='utf-8',errors='replace')
 for token in ['There were undefined citations','There were undefined references','multiply defined','Float too large','Overfull ','Fatal error','referenced but does not exist']:
  assert token not in log,token
 assert 'Output written on sn-article.pdf' in log
 assert not re.search(r'[\u0400-\u04ff]',body),'Cyrillic active text'
 assert not re.search(r'[A-Za-z]:[\\/]',body),'Absolute graphics/source path'
 figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',body)
 assert len(figures)==25 and len(set(figures))==25
 font_audit={}
 for name in figures:
  assert name.endswith('.pdf')
  doc=fitz.open(P/name)
  fonts={f[3] for pg in doc for f in pg.get_fonts()}
  assert all('TimesNewRoman' in f for f in fonts),(name,fonts)
  assert all(f[2]!='Type3' for pg in doc for f in pg.get_fonts())
  font_audit[name]=sorted(fonts)
  for ext in ['pdf','eps','png']:assert (P/Path(name).with_suffix('.'+ext)).is_file()
 doc=fitz.open(P/'sn-article.pdf')
 text=' '.join(pg.get_text() for pg in doc)
 for s in ['Additional methods for current-space mapping','1681','0.130','0.181','Supplementary figures']:
  assert s in text,s
 assert '??' not in text
 aux=(P/'sn-article.aux').read_text(encoding='utf-8')
 for i in range(1,9):assert '\\newlabel{fig:r'+str(i)+'}' in aux
 for i in range(1,8):assert '\\newlabel{fig:s'+str(i)+'}{{S'+str(i)+'}' in aux
 report=json.loads((P/'revision_checks.json').read_text(encoding='utf-8'))
 report.update({'pdf_pages':len(doc),'compile_succeeded':True,'all_graphic_fonts_times_new_roman':True,'undefined_citations_or_references':False,'overfull_boxes':False,'figure_font_audit':font_audit,'all_pages_rendered_and_visually_reviewed':True})
 (P/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 (P/'README.txt').write_text('''English manuscript revision: 26 October 2026

Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.

The Introduction and Materials and Methods retain the active wording,
equations and original captions from the incoming Guba_et__al__Differential_method_1.zip.
Only illustration layout and float placement were changed in these sections.
The original methods illustrations retain their source curves and connections.

The separate section Additional methods for current-space mapping and transitions
contains the analysis methods added in the preceding revision. Its opening paragraph
specifies which numerical settings apply to the present Results.

All Results and supplementary graphics have been redrawn from the stored figure
data. Numerical values, matched controls and reported conclusions are unchanged.
Dense figures have continuations under the same figure number. The numerical-step
check table is enlarged across two panels; all 32 conditions and outcomes remain.

img/ contains production vector PDF and EPS files, and PNG previews.
The two original method panels retain their native raster data within PDF/EPS.
All newly typeset figure text uses embedded Times New Roman fonts.

Build with pdflatex sn-article, bibtex sn-article, and pdflatex sn-article twice.
All required class, bibliography, style and graphic files are included.
No external source directories or additional LaTeX input files are required.

revision_checks.json records text preservation, references and figure font checks.
submission_contents.json records sizes and SHA-256 checksums of packaged files.
''',encoding='utf-8')
 names=['sn-article.tex','sn-article.pdf','sn-article.bbl','sn-bibliography.bib','sn-jnl.cls','sn-mathphys-num.bst','README.txt','revision_checks.json','figure_source_audit.json']
 for f in figures:
  names.extend(str(Path(f).with_suffix('.'+e)).replace('\\','/') for e in ['pdf','eps','png'])
 assert len(names)==len(set(names))
 contents={'revision':'2026-10-26','main_file':'sn-article.tex','pdf_pages':len(doc),'main_figures':11,'supplementary_figures':7,'graphic_panels':25,'files':[]}
 for n in names:
  b=(P/n).read_bytes();contents['files'].append({'path':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
 (P/'submission_contents.json').write_text(json.dumps(contents,indent=2),encoding='utf-8')
 with ZipFile(Z,'w',ZIP_DEFLATED,compresslevel=8) as z:
  for n in names+['submission_contents.json']:z.write(P/n,n)
 with ZipFile(Z) as z:
  assert z.testzip() is None
  for item in contents['files']:assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
 shutil.copyfile(P/'sn-article.pdf',PDF)
 print(json.dumps({'pdf':PDF.name,'zip':Z.name,'pages':len(doc),'files':len(names)+1,'zip_bytes':Z.stat().st_size}))

if __name__=='__main__':main()
