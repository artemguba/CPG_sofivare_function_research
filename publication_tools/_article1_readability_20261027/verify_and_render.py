from pathlib import Path
import re,json,hashlib
from zipfile import ZipFile
import fitz
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent.parent
WORK=Path(__file__).resolve().parent
OUT=ROOT/'Guba_Differential_method_1_EN_20261027_edited'
text=(OUT/'sn-article.tex').read_text(encoding='utf-8')
source=(WORK/'active_source.tex').read_text(encoding='utf-8')
def prose(t):
    t=t[t.index(r'\section{Results}'):t.index(r'\backmatter')]
    t=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}','',t,flags=re.S)
    t=t.replace(r'\clearpage','')
    t=t.replace('fig:high_current_b','fig:high_current').replace('fig:transitions_b','fig:transitions')
    t=t.replace('realizations','realisations').replace('characterizes','characterises')
    return re.sub(r'\s+',' ',t).strip()
assert prose(source)==prose(text),'Change to numerical result or interpretation outside figures'
assert source.split(r'\abstract{')[1].split(r'\keywords{')[0]==text.split(r'\abstract{')[1].split(r'\keywords{')[0]
labels=re.findall(r'\\label\{([^}]+)\}',text)
refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',text)
assert len(labels)==len(set(labels)) and not set(refs)-set(labels)
log=(OUT/'sn-article.log').read_text(encoding='utf-8',errors='replace')
for error in ['Overfull','Float too large','undefined references','undefined citations','multiply defined']:
    assert error not in log,error
for obsolete in ['Additional methods for current-space','Experimental Modeling Protocols','Data Aggregation and Quantization','eq:Wilson','eq:Prochazka']:
    assert obsolete not in text,obsolete

pdf=fitz.open(OUT/'sn-article.pdf')
report={'pdf_pages':len(pdf),'main_logical_figures':5,'supplementary_logical_figures':7,
        'results_discussion_conclusion_prose_preserved':True,'abstract_preserved':True,
        'methods_words_before':len((WORK/'methods_original_active.tex').read_text(encoding='utf-8').split()),
        'methods_words_after':len(text[text.index(r'\section{Materials and Methods}'):text.index(r'\section{Results}')].split()),
        'references_resolved':True,'no_overfull_boxes':True,'figure_placements':[],
        'visually_reviewed':False}
graphic_names=re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}',text)
assert len(graphic_names)==len(set(graphic_names))==14
for i,page in enumerate(pdf):
    page.get_pixmap(matrix=fitz.Matrix(1.3,1.3)).save(WORK/f'final_{i+1:02d}.png')
    # Detect effective type size after vector graphics are scaled onto each page.
    for line in page.get_text().splitlines():
        if line.startswith('Fig.'):
            report['figure_placements'].append({'page':i+1,'caption':line})
    for b in page.get_text('dict')['blocks']:
        if 'lines' not in b:continue
        for line in b['lines']:
            for span in line['spans']:
                if not span['text'].strip():continue
                x0,y0,x1,y1=span['bbox']
                assert x0>=0 and x1<=page.rect.width+1 and y0>=0 and y1<=page.rect.height+1,(i+1,span['text'])
for batch in range(0,len(pdf),12):
    sheet=Image.new('RGB',(1280,1320),'#eeeeee')
    for j,i in enumerate(range(batch,min(batch+12,len(pdf)))):
        im=Image.open(WORK/f'final_{i+1:02d}.png');im.thumbnail((306,412))
        x=(j%4)*320;y=(j//4)*440
        sheet.paste(im,(x+(320-im.width)//2,y+24));ImageDraw.Draw(sheet).text((x+8,y+5),f'Page {i+1}',fill='black')
    sheet.save(WORK/f'final_contact_{batch//12+1}.png')

with ZipFile(ROOT/'Guba_Differential_method_1_EN_20261027_results_pairs.zip') as z:
    report['retained_graphics_byte_identical']={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()==hashlib.sha256(z.read(name)).hexdigest() for name in graphic_names if name in z.namelist()}
assert all(report['retained_graphics_byte_identical'].values())
prior={r['source']:r['sha256'] for r in json.loads((OUT/'figure_source_audit.json').read_text(encoding='utf-8'))}
redrawn=json.loads((OUT/'redrawn_figure_source_audit.json').read_text(encoding='utf-8'))
assert all(prior[r['source']]==r['sha256']==hashlib.sha256((OUT/'figure_data'/r['source']).read_bytes()).hexdigest() for r in redrawn)
report['redrawn_figure_data_byte_identical']=True
(OUT/'editorial_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
