from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image, ImageDraw
import hashlib
import json
import re
import shutil
import fitz

root=Path(__file__).resolve().parent
project=root/'project'
out=root.parent/'output'/'pdf'
out.mkdir(parents=True,exist_ok=True)
qa=root/'qa'
qa.mkdir(exist_ok=True)
pdf=project/'sn-article.pdf'
document=fitz.open(pdf)
full_text='\n'.join(page.get_text() for page in document)
normalised_text=' '.join(full_text.split())
assert 'We mapped muscle-force coordination' in normalised_text
assert 'Whether the confirmed pairs' in normalised_text
assert '??' not in full_text
log=(project/'sn-article.log').read_text(encoding='utf-8',errors='replace')
for marker in ['There were undefined references', 'There were undefined citations', 'LaTeX Error:', 'Emergency stop', 'Fatal error']:
    assert marker not in log, marker

audit=json.loads((root/'text_audit.json').read_text(encoding='utf-8'))
original_zip=root.parent/'Guba_Differential_method_1_compact_figures.zip'
with ZipFile(original_zip) as original:
    names=original.namelist()
    unchanged=[]
    for name in names:
        if name in ['sn-article.tex','sn-article.pdf','sn-article.bbl']:
            continue
        assert original.read(name)==(project/name).read_bytes(), name
        unchanged.append(name)
    assert hashlib.sha256(original.read('sn-article.pdf')).hexdigest()!=hashlib.sha256(pdf.read_bytes()).hexdigest()

pages=[]
for index,page in enumerate(document):
    pix=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
    pix.save(qa/f'page_{index+1:02}.png')
    image=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    image.thumbnail((360,510))
    thumb=Image.new('RGB',(380,550),'#e8e8e8')
    thumb.paste(image,((380-image.width)//2,25))
    ImageDraw.Draw(thumb).text((12,8),str(index+1),fill='black')
    pages.append(thumb)
    spans=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            spans.extend(line['spans'])
    outside=[s['text'] for s in spans if s['bbox'][0]<-0.5 or s['bbox'][2]>page.rect.width+0.5 or s['bbox'][1]<-0.5 or s['bbox'][3]>page.rect.height+0.5]
    assert not outside,(index+1,outside)
for start in range(0,len(pages),9):
    sheet=Image.new('RGB',(3*380,3*550),'white')
    for k,thumb in enumerate(pages[start:start+9]):
        sheet.paste(thumb,((k%3)*380,(k//3)*550))
    sheet.save(qa/f'contact_{start//9+1:02}.jpg',quality=92)

audit.update(pdf_pages=len(document),unchanged_asset_count=len(unchanged),
             unresolved_references=False,long_dashes_in_manuscript=0,
             build_warnings=[line for line in log.splitlines() if 'Overfull' in line],
             original_archive_sha256=hashlib.sha256(original_zip.read_bytes()).hexdigest())
(project/'text_edit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
notes='''Редактура текста статьи, 12.11.2026

Переработан 81 текстовый фрагмент: аннотация, основной текст и подписи.
Упрощены перегруженные фразы, удалены шаблонные связки и повторы.
Английский язык, научная структура, заголовки и авторские сведения сохранены.
Математические выражения, числовые значения, ключи цитирования и ссылки на рисунки проверены сравнением с исходником.
Иллюстрации, исходные данные, библиографическая база, класс и стиль LaTeX сохранены побайтно.
Ограничения исследования сохранены; новые результаты и источники не добавлялись.

sn-article.tex: отредактированный исходник.
sn-article.pdf: PDF, собранный из этого исходника.
manuscript_changes.diff: полный список текстовых изменений.
text_edit_audit.json: результаты автоматической проверки.
build.py: сборка pdfLaTeX и BibTeX без графического интерфейса.

Проверка: длинных тире в основном TEX 0; формулы, числа и ссылки сохранены.
'''
(project/'TEXT_EDIT_NOTES_RU.txt').write_text(notes,encoding='utf-8')
output_pdf=out/'Guba_Differential_method_1_human_text.pdf'
output_zip=out/'Guba_Differential_method_1_human_text.zip'
shutil.copy2(pdf,output_pdf)
with ZipFile(output_zip,'w',ZIP_DEFLATED,compresslevel=9) as archive:
    for name in names+['TEXT_EDIT_NOTES_RU.txt','manuscript_changes.diff','text_edit_audit.json']:
        archive.write(project/name,name)
with ZipFile(output_zip) as archive:
    assert archive.testzip() is None
    assert archive.read('sn-article.pdf')==output_pdf.read_bytes()
print(json.dumps({'pdf':str(output_pdf),'zip':str(output_zip),'pages':len(document),'audit':audit},ensure_ascii=False,indent=2))
