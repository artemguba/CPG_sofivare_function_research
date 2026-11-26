"""Restore the incoming introduction/methods and append the current analysis methods."""
import re,json,shutil,hashlib
from pathlib import Path
from zipfile import ZipFile
import _submission_build_20261025 as old

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Guba_Differential_method_1_revision_20261026'
OUT.mkdir(exist_ok=True)
INCOMING=Path(r'C:\Users\vvguba\Downloads\Guba_et__al__Differential_method_1.zip')

def active(s):
 return '\n'.join(re.sub(r'(?<!\\)%.*','',l) for l in s.splitlines() if not l.lstrip().startswith('%'))

def assemble():
 with ZipFile(INCOMING) as z:
  original=z.read('sn-article.tex').decode('utf-8-sig')
  bib=z.read('sn-bibliography.bib').decode('utf-8-sig')
  for n in z.namelist():
   if n.endswith(('.cls','.bst')):
    p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
 block=original[original.index('\\section{Introduction}'):original.index('\\section{Results}')]
 # Keep the original active prose, equations, captions and bibliography keys.
 # Only float placement, graphics paths and the layout of Figure 2 change.
 block=block.replace('\\begin{figure}[H]','\\begin{figure}[!htbp]')
 block=block.replace('{img/CPG.png}','{img/cpg_original_reflow.pdf}')
 block=block.replace('{img/comprehensive_muscle_afferent_gridspec.png}','{img/method_afferent_A.pdf}')
 end=block.index('\\end{figure}',block.index('img/method_afferent_A.pdf'))+len('\\end{figure}')
 continuation=r'''
\begin{figure}[p]
\ContinuedFloat
\centering
\includegraphics[width=\linewidth,height=0.76\textheight,keepaspectratio]{img/method_muscle_B.pdf}
\caption[]{Dynamics of muscle force generation and sensory afferent feedback (continued): original panels B1--B4, enlarged.}
\end{figure}
'''
 block=block[:end]+continuation+block[end:]
 # Height constraints apply to original diagrams as well as the new figures.
 block=block.replace('width=1.00\\linewidth','width=\\linewidth,height=0.75\\textheight,keepaspectratio')
 block=block.replace('width=\\linewidth]{img/method_afferent_A.pdf}','width=\\linewidth,height=0.74\\textheight,keepaspectratio]{img/method_afferent_A.pdf}')

 prev=(ROOT/'Guba_Differential_method_1_submission_EN_20261025'/'sn-article.tex').read_text(encoding='utf-8')
 front=prev[prev.index('\\title['):prev.index('\\section{Introduction}')]
 model=(ROOT/'_submission_front_model_en_20261025.tex').read_text(encoding='utf-8')
 model=model[model.index('\\subsection{CPG configuration'):]
 methods=(ROOT/'_submission_methods_en_20261025.tex').read_text(encoding='utf-8')
 methods=methods[methods.index('\\subsection{Muscle-output measures'):]
 additional=r'''\FloatBarrier
\section{Additional methods for current-space mapping and transitions}
\label{sec:additional_methods}

The baseline formulation and the broader experimental protocols are retained in the preceding Materials and Methods section. The additional methods below specify the implementation and analysis used for the current-space maps and directed switching results reported in this article. Where a parameter, numerical convention, or sampling protocol differs from the baseline description, the explicit value given in this additional section applies to those results. The present results concern constant-current states and directed current steps; the periodic-drive and afferent-weight protocols described above are outside this analysis.

'''+model+'\n'+methods
 # Namespace all added labels so that the restored source keeps its labels.
 labels=re.findall(r'\\label\{([^}]+)\}',additional)
 for lab in labels:
  for cmd in ['label','ref','eqref']:
   additional=additional.replace('\\'+cmd+'{'+lab+'}','\\'+cmd+'{current:'+lab+'}')

 results=(ROOT/'_submission_results_en_20261025.tex').read_text(encoding='utf-8')
 results=results.replace('\\subsection{','\\FloatBarrier\n\\subsection{')
 discussion=(ROOT/'_submission_discussion_en_20261025.tex').read_text(encoding='utf-8')
 supplement=(ROOT/'_submission_supplement_en_20261025.tex').read_text(encoding='utf-8')
 supplement=supplement.replace('\\renewcommand{\\thefigure}{S\\arabic{figure}}','\\renewcommand{\\thefigure}{S\\arabic{figure}}\n\\def\\theHfigure{S\\arabic{figure}}')
 supplement=supplement.replace('Circles show the outcomes for continuous metrics, and squares show the outcomes for operational-class proportions. The table within the figure specifies the current pairs, noise settings, and integration steps compared.','The enlarged table reports the outcomes for continuous metrics, operational-class proportions, and their combined assessment, together with the current pairs, noise settings, and integration steps compared.')
 for number,parts in [('02',['_continued_1','_continued_2']),('03',['_continued']),('04',['_continued'])]:
  pos=supplement.index('\\end{figure}',supplement.index('img/supplement_'+number+'.png'))+len('\\end{figure}')
  extra=''
  for suffix in parts:
   extra+='\n\\begin{figure}[p]\n\\ContinuedFloat\n\\centering\n\\includegraphics[width=\\linewidth,height=0.77\\textheight,keepaspectratio]{img/supplement_'+number+suffix+'.pdf}\n\\caption[]{Supplementary figure (continued).}\n\\end{figure}\n'
  supplement=supplement[:pos]+extra+supplement[pos:]
 # Cross-references outside the additional section must resolve to its labels.
 for lab in labels:
  for cmd in ['ref','eqref']:
   results=results.replace('\\'+cmd+'{'+lab+'}','\\'+cmd+'{current:'+lab+'}')
   discussion=discussion.replace('\\'+cmd+'{'+lab+'}','\\'+cmd+'{current:'+lab+'}')
 for name in ['results','supplement']:
  if name=='results':results=re.sub(r'(img/results_\d+)\.png',r'\1.pdf',results)
  else:supplement=re.sub(r'(img/supplement_\d+)\.png',r'\1.pdf',supplement)
 # Make the tallest multi-panel illustrations use the available page area.
 results=results.replace('height=0.72\\textheight','height=0.77\\textheight')
 results=results.replace('height=0.77\\textheight,keepaspectratio]{img/results_05.pdf}','height=0.83\\textheight,keepaspectratio]{img/results_05.pdf}')
 for number in ['05','08']:
  pos=results.index('\\end{figure}',results.index('img/results_'+number+'.pdf'))+len('\\end{figure}')
  extra='\n\\begin{figure}[p]\n\\ContinuedFloat\n\\centering\n\\includegraphics[width=\\linewidth,height=0.77\\textheight,keepaspectratio]{img/results_'+number+'_continued.pdf}\n\\caption[]{'+('Raw and normalised muscle-force traces' if number=='05' else 'Cycle-by-cycle responses to directed current steps')+' (continued).}\n\\end{figure}\n'
  results=results[:pos]+extra+results[pos:]
 # Citations in the incoming introduction retain the incoming Rybak2006 key.
 additional=additional.replace('Rybak2006','RybakAfferent2006')
 results=results.replace('Rybak2006','RybakAfferent2006')
 discussion=discussion.replace('Rybak2006','RybakAfferent2006')
 preamble=old.PREAMBLE.replace('25 October 2026','26 October 2026')
 preamble=preamble.replace('\\usepackage{placeins}','\\usepackage{placeins}\n\\usepackage[compatibility=false]{caption}')
 text=preamble+'\n\n'.join([front,block,additional,results,'\\FloatBarrier\n'+discussion,old.BACKMATTER,supplement])+'\n\\end{document}\n'
 (OUT/'sn-article.tex').write_text(text,encoding='utf-8',newline='\n')
 entries=old.bibliography_entries(bib)
 new=old.bibliography_entries(old.NEW_BIB)
 new['RybakAfferent2006']=new.pop('Rybak2006').replace('{Rybak2006,','{RybakAfferent2006,')
 entries.update(new)
 keys=[]
 for m in re.finditer(r'\\cite\w*\{([^}]+)\}',active(text)):
  for k in m.group(1).split(','):
   k=k.strip()
   if k not in keys:keys.append(k)
 assert not set(keys)-set(entries),set(keys)-set(entries)
 (OUT/'sn-bibliography.bib').write_text('\n\n'.join(entries[k] for k in keys)+'\n',encoding='utf-8')
 # Prove that the incoming introduction/methods wording and equations survive.
 original_block=original[original.index('\\section{Introduction}'):original.index('\\section{Results}')]
 def semantic(s):
  s=active(s)
  s=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}',lambda m: ''.join(re.findall(r'\\caption\{(.*?)\}\s*\\label',m.group(),re.S)),s,flags=re.S)
  return re.sub(r'\s+',' ',s).strip()
 assert semantic(block)==semantic(original_block),'Original active prose or equations changed'
 labs=re.findall(r'\\label\{([^}]+)\}',active(text));refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',active(text))
 assert len(labs)==len(set(labs)),[x for x in labs if labs.count(x)>1]
 assert not set(refs)-set(labs),set(refs)-set(labs)
 figs=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',active(text))
 assert all((OUT/f).is_file() for f in figs),[f for f in figs if not (OUT/f).is_file()]
 report={'original_introduction_and_methods_unchanged':True,'comparison':'Active text, equations, original captions; ignores only graphics layout and continued-panel caption','additional_methods_separate':True,'figure_panels':len(figs),'all_figures_exist':True,'no_duplicate_labels':True,'no_unresolved_source_references':True,'cited_references':len(keys)}
 (OUT/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps(report))

if __name__=='__main__':assemble()
