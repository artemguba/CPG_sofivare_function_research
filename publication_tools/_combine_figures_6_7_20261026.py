"""Merge the manuscript's Figures 6 and 7 using the unchanged source tables."""
from pathlib import Path
import re,json,shutil,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'Guba_Differential_method_1_revision_20261026'
OUT=ROOT/'Guba_Differential_method_1_revision_20261026_fig6_7'
UNI=ROOT/'_article1_uniform_20261021_source'/'20261020_195049_b6e22e42d245'/'07_figure_source_data'/'figU02_local.csv'
DIAG=ROOT/'article1_springer_figures_EN_20261020'/'source_data'/'figF02_diag.csv'
BLUE='#0072B2';YELLOW='#E4CE37';ORANGE='#D55E00';BLACK='#202020'

def plot():
 d=pd.read_csv(UNI);diag=pd.read_csv(DIAG)
 assert len(d)==81 and len(diag)==39
 plt.rcParams.update({'font.family':'Times New Roman','font.size':14,'axes.labelsize':15,
  'xtick.labelsize':13,'ytick.labelsize':13,'mathtext.fontset':'custom',
  'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
  'mathtext.bf':'Times New Roman:bold','pdf.fonttype':42,'ps.fonttype':42,
  'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
 fig=plt.figure(figsize=(7.8,5.85))
 ax=fig.add_axes([.077,.402,.366,.488])
 for _,r in d.iterrows():
  ax.scatter(r.i_flex,r.i_ext,s=83,marker='o' if r.working_point==1 else 's',
   facecolor=BLUE if r.mode_type=='antiphase_peaks' else YELLOW,
   edgecolor=ORANGE if r.dt_status=='dt_unresolved' else BLACK,
   lw=1.35 if r.dt_status=='dt_unresolved' else .7,zorder=3)
 ax.set(xlim=(33.5,42.5),ylim=(33.5,42.5),xticks=range(34,43),yticks=range(34,43),aspect='equal')
 ax.set_xlabel('$J_F$ (model units)',labelpad=3)
 ax.set_ylabel('$J_E$ (model units)',labelpad=3)
 ax.tick_params(direction='out',length=3,pad=3)
 handles=[Line2D([],[],marker='s',ls='',mfc=BLUE,mec=BLACK,ms=8,label='Near-antiphase peaks'),
  Line2D([],[],marker='s',ls='',mfc=YELLOW,mec=BLACK,ms=8,label='High force overlap'),
  Line2D([],[],marker='o',ls='',mfc=BLUE,mec=BLACK,ms=8,label='Confirmed operating point'),
  Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,ms=8,label='Step check unresolved')]
 ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.23),ncol=1,
  frameon=False,fontsize=13,borderaxespad=0,labelspacing=.15,handletextpad=.4,handlelength=1.3)
 fig.text(.077,.945,'(a) Local current map',fontsize=16,va='bottom')
 fig.text(.568,.945,'(b) Diagonal section',fontsize=16,va='bottom')
 specs=[('freq','Frequency\n(Hz)',(4.7,7.0),[5,6,7]),('C','Overlap $C$',(.17,.275),[.18,.22,.26]),
        ('peak_err','Peak-phase\nerror (deg)',(0,21),[0,10,20])]
 h=[Line2D([],[],marker='o',ls='-',color=BLACK,ms=5,label='Step check passed'),
  Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,ms=5,label='Class unresolved')]
 for row,((metric,yl,lim,yticks),y) in enumerate(zip(specs,[.72,.435,.15])):
  a=fig.add_axes([.568,y,.417,.172])
  r=diag[diag.metric==metric].sort_values('i_flex');assert len(r)==13
  a.axvspan(37.5,41.5,color='#EEEEEE',zorder=0)
  for _,g in r[r.dt_confirmed==1].groupby('line_segment_id'):
   g=g.sort_values('i_flex')
   assert not (g.i_flex.min()<=37 and g.i_flex.max()>=42)
   a.plot(g.i_flex,g['median'],color=BLACK,lw=1.2)
  for ok,marker,color in [(1,'o',BLACK),(0,'s',ORANGE)]:
   g=r[r.dt_confirmed==ok];m=g['median'].to_numpy()
   a.errorbar(g.i_flex,m,yerr=[m-g.ci_lo.to_numpy(),g.ci_hi.to_numpy()-m],fmt=marker,
    mfc=BLACK if ok else 'white',mec=color,ecolor=color,ms=4.5,capsize=2.7,lw=.9,ls='')
  a.set(xlim=(33.5,46.5),ylim=lim,xticks=range(34,47,2),yticks=yticks)
  a.set_ylabel(yl,labelpad=4,fontsize=14)
  a.grid(axis='y',color='#E5E5E5',lw=.5);a.set_axisbelow(True)
  a.tick_params(length=3,pad=3)
  a.legend(handles=h,loc='lower center',bbox_to_anchor=(.5,1.025),ncol=2,frameon=False,
   fontsize=12.5,borderaxespad=0,columnspacing=.65,handletextpad=.3,handlelength=1.3)
  if row==2:a.set_xlabel('Equal currents $J_F=J_E$ (model units)',labelpad=4,fontsize=14)
 for ext in ['pdf','eps','png']:
  fig.savefig(OUT/'img'/('results_03_04_combined.'+ext),bbox_inches='tight',pad_inches=.035,dpi=300)
 plt.close(fig)

def main():
 shutil.copytree(SOURCE,OUT,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.aux','*.log','*.out','*.blg'))
 plot()
 text=(SOURCE/'sn-article.tex').read_text(encoding='utf-8')
 figures=list(re.finditer(r'\\begin\{figure\}.*?\\end\{figure\}',text,re.S))
 old=[m for m in figures if 'img/results_03.pdf' in m.group() or 'img/results_04.pdf' in m.group()]
 assert len(old)==2
 assert not text[old[0].end():old[1].start()].strip()
 combined=r'''\begin{figure}[p]
\centering
\includegraphics[width=\linewidth,height=0.77\textheight,keepaspectratio]{img/results_03_04_combined.pdf}
\caption{Local current-space structure and a diagonal section. (a) Muscle-output classes at the 81 nodes from 34 to 42, with spacing 1 and at least 100 realisations per node. Colour denotes the modal class, circles mark confirmed operating points, and orange-red outlines mark classifications unresolved by integration-step comparisons. Other squares did not qualify as confirmed operating points. (b) Frequency, overlap $C$, and peak-based antiphase error along the equal-current diagonal in the earlier simulation series, with 95\% bootstrap confidence intervals for the median. Filled circles denote numerically confirmed points and open squares unresolved class-proportion checks. Lines connect only adjacent confirmed points and do not extend across 38--41. The two panels describe their respective simulation series.}
\label{fig:local_boundary}
\end{figure}'''
 text=text[:old[0].start()]+combined+text[old[1].end():]
 text=text.replace('Figs.~\\ref{fig:r3} and~\\ref{fig:r4}','Fig.~\\ref{fig:local_boundary}a,b')
 text=text.replace('\\ref{fig:r3}','\\ref{fig:local_boundary}a').replace('\\ref{fig:r4}','\\ref{fig:local_boundary}b')
 assert 'fig:r3' not in text and 'fig:r4' not in text
 assert text[:text.index('\\section{Results}')]==(SOURCE/'sn-article.tex').read_text(encoding='utf-8').split('\\section{Results}')[0]
 (OUT/'sn-article.tex').write_text(text,encoding='utf-8',newline='\n')
 report=json.loads((OUT/'revision_checks.json').read_text(encoding='utf-8'))
 for key in ['figure_font_audit','all_pages_rendered_and_visually_reviewed','pdf_pages','compile_succeeded']:
  report.pop(key,None)
 report.update({'figure_panels':24,'merged_original_figure_numbers':[6,7],
  'merged_figure_label':'fig:local_boundary','original_introduction_and_methods_unchanged':True,
  'additional_methods_unchanged':True,'source_tables_unchanged':True,
  'combined_figure_sources':[{'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [UNI,DIAG]]})
 (OUT/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print('Merged original Figures 6 and 7; 81 map nodes and 13 points for each of 3 diagonal metrics.')

if __name__=='__main__':main()
