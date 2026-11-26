"""Verify and package four paired Results plates without altering older releases."""
from pathlib import Path
import re,hashlib,json
from _revision_assemble_20261026 import active

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'Guba_Differential_method_1_revision_20261026_fig6_7'
TARGET=ROOT/'Guba_Differential_method_1_revision_20261027_results_pairs'
old=(SOURCE/'sn-article.tex').read_text(encoding='utf-8')
new=(TARGET/'sn-article.tex').read_text(encoding='utf-8')
assert old.split(r'\section{Results}')[0]==new.split(r'\section{Results}')[0]
oldfigs=set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',active(old)))
newfigs=set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',active(new)))
assert len(newfigs)==19 and len(oldfigs-newfigs)==8 and len(newfigs-oldfigs)==3
for f in oldfigs&newfigs:
 assert hashlib.sha256((SOURCE/f).read_bytes()).digest()==hashlib.sha256((TARGET/f).read_bytes()).digest()
aux=(TARGET/'sn-article.aux').read_text(encoding='utf-8')
for key,num in [('atlas_examples',4),('local_boundary',5),('high_current',6),('transitions',7)]:
 assert r'\newlabel{fig:'+key+'}{{'+str(num)+'}' in aux
assert not re.search(r'\\(?:label|ref)\{fig:r[125678]\}',new)
report=json.loads((TARGET/'revision_checks.json').read_text(encoding='utf-8'))
report['results_pairing_original_figure_numbers']=[[4,5],[6,7],[8,9],[10,11]]
report['unchanged_other_graphics_verified_by_sha256']=True
(TARGET/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

code=(ROOT/'_revision_package_20261026.py').read_text(encoding='utf-8')
code=code.replace("P=ROOT/'Guba_Differential_method_1_revision_20261026'","P=ROOT/'Guba_Differential_method_1_revision_20261027_results_pairs'")
code=code.replace("'Guba_Differential_method_1_EN_revised_20261026.zip'","'Guba_Differential_method_1_EN_20261027_results_pairs.zip'")
code=code.replace("'Guba_Differential_method_1_EN_revised_20261026.pdf'","'Guba_Differential_method_1_EN_20261027_results_pairs.pdf'")
code=code.replace('len(figures)==25 and len(set(figures))==25','len(figures)==19 and len(set(figures))==19')
code=code.replace("for i in range(1,9):assert '\\\\newlabel{fig:r'+str(i)+'}' in aux", "for key in ['atlas_examples','local_boundary','high_current','transitions']:assert '\\\\newlabel{fig:'+key+'}' in aux")
code=code.replace("'main_figures':11,'supplementary_figures':7,'graphic_panels':25","'main_figures':7,'supplementary_figures':7,'graphic_panels':19")
code=code.replace('English manuscript revision: 26 October 2026','English manuscript revision: 27 October 2026')
code=code.replace("'revision':'2026-10-26'","'revision':'2026-10-27'")
code=code.replace('Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.','Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.\n\nThe Results contain four paired figures, numbered 4--7. Original figure\npairs 4/5, 6/7, 8/9 and 10/11 are combined with panels (a) and (b).\nAll Results panels are retained; their source values have not changed.\nThe denser plates use a 180 mm production width to retain readable type.')
exec(compile(code,str(ROOT/'_revision_package_20261026.py'),'exec'),{'__file__':str(ROOT/'_revision_package_20261026.py'),'__name__':'__main__'})
