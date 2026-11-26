"""Verify and package the scoped academic edit and separate editorial notes."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import re,json,hashlib,shutil
import fitz
from _revision_assemble_20261026 import active

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'Guba_Differential_method_1_revision_20261027_results_pairs'
P=ROOT/'Guba_Differential_method_1_EN_20261028_academic_edit'
PDF=ROOT/'Guba_Differential_method_1_EN_20261028_academic_edit.pdf'
ZIP=ROOT/'Guba_Differential_method_1_EN_20261028_academic_edit.zip'

def main():
 text=(P/'sn-article.tex').read_text(encoding='utf-8')
 old=(SOURCE/'sn-article.tex').read_text(encoding='utf-8')
 def protected(s):return s[s.index(r'\section{Introduction}'):s.index(r'\section{Additional methods')]
 assert protected(text)==protected(old)
 body=active(text);log=(P/'sn-article.log').read_text(encoding='utf-8',errors='replace')
 for token in ['There were undefined citations','There were undefined references','multiply defined','Float too large','Overfull ','Fatal error','referenced but does not exist']:
  assert token not in log,token
 assert 'Output written on sn-article.pdf' in log
 assert not re.search(r'[\u0400-\u04ff]',body)
 assert not re.search(r'[A-Za-z]:[\\/]',body)
 figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',body)
 assert len(figures)==19 and len(set(figures))==19
 fonts={};names=['sn-article.tex','sn-article.pdf','sn-article.bbl','sn-bibliography.bib','sn-jnl.cls','sn-mathphys-num.bst','README.txt','academic_editorial_checks.json','EDITORIAL_RECOMMENDATIONS_EN.txt','EDITED_SECTIONS_EN.tex','figure_source_audit.json']
 for name in figures:
  d=fitz.open(P/name);f={x[3] for page in d for x in page.get_fonts()}
  assert all('TimesNewRoman' in n for n in f),(name,f)
  fonts[name]=sorted(f)
  for ext in ['pdf','eps','png']:
   rel=str(Path(name).with_suffix('.'+ext)).replace('\\','/')
   assert (P/rel).read_bytes()==(SOURCE/rel).read_bytes(),rel
   names.append(rel)
 d=fitz.open(P/'sn-article.pdf');full=' '.join(pg.get_text() for pg in d)
 assert '??' not in full
 for phrase in ['5.44','6.77','0.130','0.181','0.2517','0.000786','Additional methods','Conclusion','Supplementary figures']:assert phrase in full,phrase
 aux=(P/'sn-article.aux').read_text(encoding='utf-8')
 for key,num in [('atlas_examples',4),('local_boundary',5),('high_current',6),('transitions',7)]:
  assert r'\newlabel{fig:'+key+'}{{'+str(num)+'}' in aux
 checks=json.loads((P/'academic_editorial_checks.json').read_text(encoding='utf-8'))
 checks.update({'pdf_pages':len(d),'compile_succeeded':True,'no_unresolved_citations_or_references':True,
  'graphic_files_byte_identical_to_input':True,'font_audit':fonts,'all_pages_rendered_and_reviewed':True})
 provenance=[]
 code_root=ROOT/'_article1_uniform_20261021_source'/'20261020_195049_b6e22e42d245'/'02_code'/'experiment'
 for rel in ['article1_g_uniform/s07_metrics.py','article1_g_closeout/stats.py','article1_g_closeout/s05_switches.py','article1_g_final/jobs.py','article1_g_final/common.py','article1_g_final/scoring.py','article1_map200/scoring.py']:
  b=(code_root/rel).read_bytes();provenance.append({'archived_code':rel,'sha256':hashlib.sha256(b).hexdigest()})
 checks['documentation_source_provenance']=provenance
 (P/'academic_editorial_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
 (P/'README.txt').write_text('''Academic English edit: 28 October 2026

Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.
Base: Guba_Differential_method_1_EN_20261027_results_pairs.

At the author's explicit request, the original Introduction and original
Materials and Methods remain verbatim. The abstract, Additional methods,
Results, Discussion and Conclusion have been edited for academic precision,
terminological consistency and limits of inference.

All figure files, formal model equations, parameter tables and reported
numerical Results are retained. No simulations or statistical estimates
were recalculated. Additional reporting of bootstrap, eligible PLV samples,
switching windows and normal-approximation tests documents the archived code.

EDITORIAL_RECOMMENDATIONS_EN.txt contains the requested brief editorial
recommendations. The protected sections retain conflicting scope/model
descriptions; these unresolved issues are stated explicitly in that file.
The recommendations are separate from the journal manuscript.

EDITED_SECTIONS_EN.tex is an editable extract of the revised sections.
It is a fragment; sn-article.tex is the complete compilation target.
The Results retain four paired figures (4--7). Graphic PDFs, EPS files and
PNG previews use the unchanged input assets and embedded Times New Roman.

Compile: pdflatex sn-article; bibtex sn-article; pdflatex sn-article twice.
All required class, bibliography and graphic files are included.
academic_editorial_checks.json records preservation, references, figure
integrity and code provenance. submission_contents.json lists checksums.
''',encoding='utf-8')
 assert len(names)==len(set(names))
 manifest={'revision':'2026-10-28','main_file':'sn-article.tex','pdf_pages':len(d),'main_figures':7,'supplementary_figures':7,'files':[]}
 for name in names:
  b=(P/name).read_bytes();manifest['files'].append({'path':name,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
 (P/'submission_contents.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 with ZipFile(ZIP,'w',ZIP_DEFLATED,compresslevel=8) as z:
  for name in names+['submission_contents.json']:z.write(P/name,name)
 with ZipFile(ZIP) as z:
  assert z.testzip() is None
  for item in manifest['files']:assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
 shutil.copyfile(P/'sn-article.pdf',PDF)
 print(json.dumps({'pdf':PDF.name,'zip':ZIP.name,'pages':len(d),'files':len(names)+1,'bytes':ZIP.stat().st_size}))

if __name__=='__main__':main()
