from pathlib import Path
import re
root=Path.cwd();out=root/'Guba_Differential_method_1_EN_20261027_edited'
p=out/'sn-article.tex';s=p.read_text(encoding='utf-8')
def figure(filename,caption,label=None,continued=False,height='0.80',placement='p'):
    return '\n'.join([r'\begin{figure}['+placement+']',r'\centering',r'\ContinuedFloat' if continued else '',r'\includegraphics[width=\linewidth,height='+height+r'\textheight,keepaspectratio]{img/'+filename+'.pdf}',r'\caption'+('[]' if continued else '')+'{'+caption+'}',r'\label{'+label+'}' if label else '',r'\end{figure}'])
def replace_group(filenames,new):
    global s
    hits=[m for m in re.finditer(r'\\begin\{figure\}.*?\\end\{figure\}',s,re.S) if any('img/'+name+'.pdf' in m.group() for name in filenames)]
    assert len(hits)==len(filenames),(filenames,len(hits))
    for m in reversed(hits[1:]):s=s[:m.start()]+s[m.end():]
    m=hits[0];s=s[:m.start()]+new+s[m.end():]
replace_group(['results_pair_05_06'],
 figure('high_current_a',r'High-current muscle-force profiles and factorial comparisons. (a) Raw and normalised forces over 7--8.5~s at the five labelled current pairs. Realisations were selected for proximity of $C$ to the earlier series median. Raw force is in model units; normalised force is dimensionless. The factorial comparisons are shown in panel (b) on the following page.','fig:high_current')+'\n\n'+
 figure('high_current_b',r'High-current muscle-force profiles and factorial comparisons (continued). (b) Mean overlap, frequency, and peak-based antiphase error in the $2\times2$ current--noise design, with descriptive 95\% confidence intervals and $n=100$ per combination. Each column specifies its new current and noise pair. Black circles and blue squares denote old and new currents; filled and open markers denote old and new noise settings. The baseline $(120,120)$, $\boldsymbol{\sigma}=(6,6)$ is shared by both branches. Representative traces in (a) do not replace this ensemble comparison.','fig:high_current_b',True))
replace_group(['results_pair_07_08'],
 figure('transitions_a',r'Early muscle-force traces and cycle-by-cycle responses. (a) Representative traces for the four labelled directed steps. The dotted line marks switching at 8~s and grey shading marks the first 400~ms. Forces are in model units. Traces were selected for proximity of early $C$ to the protocol median. The protocols selected for the cycle-by-cycle comparison in (b) differ from those illustrated here.','fig:transitions')+'\n\n'+
 figure('transitions_b',r'Early muscle-force traces and cycle-by-cycle responses (continued). (b) Overlap $C$ and period during cycles 0--11 after the first 400~ms, for the four labelled protocols. Black lines show switching ($n=40$; 95\% confidence intervals shaded), blue dashed lines show matched final-state controls ($n=40$ for fixed noise and 200 otherwise), and orange dotted lines show matched stationary estimates where available. Late cycles and settling-time estimates are excluded.','fig:transitions_b',True))
replace_group(['supplement_02','supplement_02_continued_1','supplement_02_continued_2'],
 figure('uncertainty_combined',r'Classification uncertainty and sampling density on the uniform current grid. (a) Modal-class proportion. (b) Width of its 95\% Wilson interval. (c) Total number of realisations per node. The overview used 20 realisations per node; selected confirmatory series contained at least 100.','fig:s2'))
replace_group(['supplement_03','supplement_03_continued'],
 figure('adaptive_combined',r'Earlier adaptive sample of 232 current pairs and 7520 trajectories. (a) Full sampled range. (b) Low-current detail. Symbol size indicates the modal-class proportion; open symbols denote mixed nodes with a modal share below 0.70. White gaps were not sampled. This sample is retained for comparison with the complete uniform map in Fig.~\ref{fig:atlas_examples}b.','fig:s3'))
replace_group(['supplement_04','supplement_04_continued'],
 figure('integration_checks_combined',r'Selected integration-step checks from the earlier series (D01--D32). The table gives the current and noise conditions, the two compared steps, and separate outcomes for continuous measures and class proportions. Overall status requires both assessments. These conditions do not constitute a complete check of the new uniform grid.','fig:s4',height='0.87'))
s=s.replace(r'\ref{fig:high_current}b',r'\ref{fig:high_current_b}b').replace(r'\ref{fig:transitions}b',r'\ref{fig:transitions_b}b')
# Compact figures may share a page with related text; dense plates use full pages.
for name in ['results_pair_01_02','results_03_04_combined']:
    block=next(m.group() for m in re.finditer(r'\\begin\{figure\}.*?\\end\{figure\}',s,re.S) if 'img/'+name+'.pdf' in m.group())
    s=s.replace(block,block.replace(r'\begin{figure}[p]',r'\begin{figure}[!htbp]'))
s=re.sub(r'\n\s*\n\s*\n','\n\n',s)
p.write_text(s,encoding='utf-8',newline='\n')
labels=re.findall(r'\\label\{([^}]+)\}',s);refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',s)
assert len(labels)==len(set(labels))
assert not set(refs)-set(labels),set(refs)-set(labels)
print('Figures laid out; all labels and references resolve in source.')
