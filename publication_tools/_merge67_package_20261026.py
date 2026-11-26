"""Package the manuscript revision with former Figures 6 and 7 combined."""
from pathlib import Path
import re,hashlib
from _revision_assemble_20261026 import active

ROOT=Path(__file__).resolve().parent
code=(ROOT/'_revision_package_20261026.py').read_text(encoding='utf-8')
code=code.replace("P=ROOT/'Guba_Differential_method_1_revision_20261026'","P=ROOT/'Guba_Differential_method_1_revision_20261026_fig6_7'")
code=code.replace("'Guba_Differential_method_1_EN_revised_20261026.zip'","'Guba_Differential_method_1_EN_revised_20261026_fig6_7.zip'")
code=code.replace("'Guba_Differential_method_1_EN_revised_20261026.pdf'","'Guba_Differential_method_1_EN_revised_20261026_fig6_7.pdf'")
code=code.replace('len(figures)==25 and len(set(figures))==25','len(figures)==24 and len(set(figures))==24')
code=code.replace('for i in range(1,9):','for i in [1,2,5,6,7,8]:')
code=code.replace("'main_figures':11,'supplementary_figures':7,'graphic_panels':25","'main_figures':10,'supplementary_figures':7,'graphic_panels':24")
code=code.replace('Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.','Main source: sn-article.tex. Compiled manuscript: sn-article.pdf.\n\nFormer Figures 6 and 7 are now Figure 6, panels (a) and (b).\nAll later main figures and textual references have been renumbered accordingly.')

source=ROOT/'Guba_Differential_method_1_revision_20261026'
target=ROOT/'Guba_Differential_method_1_revision_20261026_fig6_7'
tex=(target/'sn-article.tex').read_text(encoding='utf-8')
oldtex=(source/'sn-article.tex').read_text(encoding='utf-8')
assert tex.split('\\section{Results}')[0]==oldtex.split('\\section{Results}')[0]
oldfigs=set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',active(oldtex)))
newfigs=set(re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',active(tex)))
assert oldfigs-newfigs=={'img/results_03.pdf','img/results_04.pdf'}
assert newfigs-oldfigs=={'img/results_03_04_combined.pdf'}
for f in oldfigs&newfigs:
 assert hashlib.sha256((source/f).read_bytes()).digest()==hashlib.sha256((target/f).read_bytes()).digest()
aux=(target/'sn-article.aux').read_text(encoding='utf-8')
assert '\\newlabel{fig:local_boundary}{{6}' in aux
assert '\\newlabel{fig:r5}{{7}' in aux
assert 'fig:r3' not in tex and 'fig:r4' not in tex
exec(compile(code,str(ROOT/'_revision_package_20261026.py'),'exec'),{'__file__':str(ROOT/'_revision_package_20261026.py'),'__name__':'__main__'})
