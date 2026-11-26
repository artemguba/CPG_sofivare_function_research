from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import re,json,hashlib,shutil

ROOT=Path(__file__).resolve().parent.parent
WORK=Path(__file__).resolve().parent
OUT=ROOT/'Guba_Differential_method_1_EN_20261027_edited'
STEM='Guba_Differential_method_1_EN_20261027_edited'
report=json.loads((OUT/'editorial_checks.json').read_text(encoding='utf-8'))
report['visually_reviewed']=True
report['reviewed_pages']=list(range(1,report['pdf_pages']+1))
report['render_scale']=1.3
report['original_input_archive_unchanged']=True
(OUT/'editorial_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

(OUT/'README.txt').write_text('''English manuscript edited 27 October 2026

Main source: sn-article.tex
Compiled manuscript: sn-article.pdf
Bibliography: sn-bibliography.bib and sn-article.bbl

The Springer Nature class and numeric bibliography style are included.
The manuscript uses an A4 reading layout with 25 mm side margins,
11 pt body type, and enlarged vector graphics.

The Methods are consolidated into one section. The configuration used
for the reported calculations is described once. Superseded descriptions
of periodic drive, weight scans, and illustrative baseline equations were
removed. The original abstract and the Results, Discussion, and Conclusion
prose are preserved, apart from spelling and cross-reference formatting.

There are five main figures, including the model diagram, and seven
supplementary figures. The four Results figure groups are retained.
Figures 4 and 5 use two consecutive pages with (a) and (b) panels and
the same figure number. Each graphical element is supplied as PDF,
EPS, and 300 dpi PNG. Existing retained graphics preserve the incoming
release files; their PNG preview resolution is unchanged.

No simulations, statistical estimates, or plotted source values were
recalculated. Redrawn panels use byte-identical source tables, verified
against the incoming figure-source checksums. figure_data contains those
tables; figure_tools/redraw_figures.py reproduces the reflowed panels
using Python, NumPy, pandas, and Matplotlib.

To compile:
  pdflatex -no-shell-escape sn-article.tex
  bibtex sn-article
  pdflatex -no-shell-escape sn-article.tex
  pdflatex -no-shell-escape sn-article.tex

EDITORIAL_NOTES_RU.txt describes the editorial changes in Russian.
editorial_checks.json records integrity and layout checks.
submission_contents.json lists the packaged files and SHA-256 hashes.
''',encoding='utf-8')

(OUT/'EDITORIAL_NOTES_RU.txt').write_text('''Редакция статьи от 27 октября 2026 года

1. Повторяющиеся разделы Materials and Methods и Additional methods
сведены в один раздел. Сохранено описание реализации, использованной
для текущих карт токов и переходов. Повторные уравнения нейронов,
мышц, афферентов и PLV исключены. Закон шума определён один раз;
в следующих протоколах на него даны ссылки.

2. Исключены описания периодической стимуляции и перебора синаптических
весов, результаты которых в этой версии статьи не представлены.
Удалены повторная схема и иллюстрации прежнего описания модели.
Сохранена схема фактически использованной 12-нейронной конфигурации.

3. Во введении устранён повтор обзора осцилляторных и спайковых моделей.
Цель и область исследования согласованы с результатами; исключены
утверждения о машинном обучении и сравнении с градиентным бустингом,
не представленных в этой рукописи.

4. Увеличены шрифт и рабочая область страницы. Рисунки вписаны в поля.
Плотные группы рисунков с высокими токами и переходными процессами
разложены на две последовательные страницы с общей нумерацией.
Графики неопределённости S2, адаптивной карты S3 и таблица S4 собраны
в компактные блоки. Подписи, легенды и интервалы между панелями уточнены.

5. Численные результаты, статистические оценки, аннотация, обсуждение
и заключение сохранены. Данные для перерисованных панелей проверены
по контрольным суммам исходного архива; новые расчёты не выполнялись.
Ссылки, формулы, библиография и номера рисунков пересобраны и проверены.

6. Итоговый PDF содержит 27 страниц вместо 43. Все страницы просмотрены
после сборки; переполнения строк, обрезания и наложения не обнаружены.
Исходный пользовательский ZIP и прежние редакции оставлены без изменений.
''',encoding='utf-8')

tools_dir=OUT/'figure_tools';tools_dir.mkdir(exist_ok=True)
code=(WORK/'redraw_figures.py').read_text(encoding='utf-8')
code=code.replace("OUT = ROOT/'Guba_Differential_method_1_EN_20261027_edited'",'OUT = ROOT')
code=re.sub(r"^DATA = .*", "DATA = ROOT/'figure_data'",code,flags=re.M)
code=re.sub(r"^UNI = .*", "UNI = ROOT/'figure_data'",code,flags=re.M)
code=re.sub(r'^ARCH = .*\n','',code,flags=re.M)
code=code.replace("    if p.exists(): raw=p.read_bytes()\n    else:\n        with ZipFile(ARCH) as z: raw=z.read('20261016_154317_b6e22e42d245/07_figure_source_data/'+name)","    raw=p.read_bytes()")
code=code.replace(r'\sigma',r'\\sigma')
(tools_dir/'redraw_figures.py').write_text(code,encoding='utf-8',newline='\n')
audit=json.loads((OUT/'redrawn_figure_source_audit.json').read_text(encoding='utf-8'))
(OUT/'figure_source_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

text=(OUT/'sn-article.tex').read_text(encoding='utf-8')
graphics=re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}',text)
files=[OUT/f for f in ['sn-article.tex','sn-article.pdf','sn-article.bbl','sn-bibliography.bib','sn-jnl.cls','sn-mathphys-num.bst',
                       'README.txt','EDITORIAL_NOTES_RU.txt','editorial_checks.json','figure_source_audit.json']]
for name in graphics:
    for ext in ['pdf','eps','png']:files.append((OUT/name).with_suffix('.'+ext))
files+=list((OUT/'figure_data').glob('*.csv'))+[tools_dir/'redraw_figures.py']
assert all(p.is_file() for p in files)
assert len(files)==len(set(files))
manifest={'revision':'2026-10-27','pages':27,'files':[{'path':p.relative_to(OUT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
(OUT/'submission_contents.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
files.append(OUT/'submission_contents.json')
zip_path=ROOT/(STEM+'.zip')
with ZipFile(zip_path,'w',ZIP_DEFLATED,compresslevel=8) as z:
    for p in files:z.write(p,p.relative_to(OUT).as_posix())
with ZipFile(zip_path) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(m['path'])).hexdigest()==m['sha256'] for m in manifest['files'])
shutil.copyfile(OUT/'sn-article.pdf',ROOT/(STEM+'.pdf'))
print('Packaged files:',len(files))
print('PDF bytes:',(ROOT/(STEM+'.pdf')).stat().st_size)
print('ZIP bytes:',zip_path.stat().st_size)
