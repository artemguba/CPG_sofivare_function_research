"""Recompose the eight original Results graphics into four paired plates."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import re,json,hashlib,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from _revision_assemble_20261026 import active

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'Guba_Differential_method_1_revision_20261026_fig6_7'
OUT=ROOT/'Guba_Differential_method_1_revision_20261027_results_pairs'
DATA=ROOT/'article1_springer_figures_EN_20261020'/'source_data'
UNI=ROOT/'_article1_uniform_20261021_source'/'20261020_195049_b6e22e42d245'/'07_figure_source_data'
BLUE='#0072B2';ORANGE='#D55E00';BLACK='#202020'
COL={'inactive':'#939393','unilateral':'#9B64AF','irregular':'#E49A48','high_overlap':'#E4CE37','antiphase_peaks':BLUE,'shifted_peaks':ORANGE}
NAMES={'inactive':'Inactive','unilateral':'Unilateral','irregular':'Irregular','high_overlap':'High overlap','antiphase_peaks':'Near-antiphase peaks','shifted_peaks':'Shifted peaks'}
SOURCES={}
plt.rcParams.update({'font.family':'Times New Roman','font.size':16,'axes.labelsize':16,
 'xtick.labelsize':14,'ytick.labelsize':14,'mathtext.fontset':'custom',
 'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.85,'axes.unicode_minus':False})

def csv(name,uniform=False):
 p=(UNI if uniform else DATA)/name;b=p.read_bytes();SOURCES[name]=hashlib.sha256(b).hexdigest()
 return pd.read_csv(BytesIO(b))

def axes(fig,rect,ylabel=None):
 ax=fig.add_axes(rect)
 if ylabel:ax.set_ylabel(ylabel,labelpad=3,fontsize=15)
 ax.tick_params(direction='out',length=3,pad=3)
 ax.grid(axis='y',color='#E7E7E7',lw=.5);ax.set_axisbelow(True)
 return ax

def pair(ax,t,f,e):
 ax.plot(t,f,color=BLUE,lw=1.25,label='Flexor')
 ax.plot(t,e,color=ORANGE,ls='--',lw=1.25,label='Extensor')

def legend(ax,ncol=2,fontsize=14,handles=None):
 kw=dict(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=ncol,frameon=False,
  fontsize=fontsize,borderaxespad=0,handletextpad=.25,columnspacing=.6,labelspacing=.06,handlelength=1.35)
 if handles is not None:kw['handles']=handles
 return ax.legend(**kw)

def save(fig,name):
 for ext in ['pdf','eps','png']:
  fig.savefig(OUT/'img'/(name+'.'+ext),bbox_inches='tight',pad_inches=.04,dpi=250)
 plt.close(fig)

def atlas_examples():
 fig=plt.figure(figsize=(10.5,6.0))
 fig.text(.075,.965,'(a) Representative muscle forces',fontsize=18,va='bottom')
 fig.text(.605,.965,'(b) Uniform current map',fontsize=18,va='bottom')
 with ZipFile(DATA/'fig1_repro_traces.zip') as z:
  paths=[n for n in z.namelist() if n.endswith('.npz')]
  for row,(j,y) in enumerate(zip([20,36,42],[.73,.43,.13])):
   name=next(n for n in paths if f'I{j}_{j}_' in n)
   with np.load(BytesIO(z.read(name)),allow_pickle=False) as d:
    t=d['t_ms']/1000;keep=(t>=7)&(t<=8.5);assert keep.sum()==1501
    ax=axes(fig,[.075,y,.425,.16],'Force')
    pair(ax,t[keep],d['F_flex'][keep],d['F_ext'][keep])
   ax.set(xlim=(7,8.5),ylim=(0,5.5),xticks=[7,7.5,8,8.5],yticks=[0,2,4])
   ax.text(0,1.10,f'({j}, {j})',transform=ax.transAxes,fontsize=15,va='bottom')
   ax.legend(loc='lower right',bbox_to_anchor=(1,1.015),ncol=2,frameon=False,
    fontsize=14,borderaxespad=0,handlelength=1.5,handletextpad=.3,columnspacing=.7)
   if row==2:ax.set_xlabel('Time (s)',labelpad=3)
  SOURCES['fig1_repro_traces.zip']=hashlib.sha256((DATA/'fig1_repro_traces.zip').read_bytes()).hexdigest()
 d=csv('figU01_g5_class.csv',True);assert len(d)==1681
 ax=axes(fig,[.605,.315,.375,.56])
 for key,g in d.groupby('mode_type'):ax.scatter(g.i_flex,g.i_ext,c=COL[key],s=9,marker='s',lw=0)
 ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,50,100,150,200],yticks=[0,50,100,150,200],aspect='equal')
 ax.set_xlabel('$J_F$ (model units)',labelpad=3);ax.set_ylabel('$J_E$ (model units)',labelpad=3)
 handles=[Line2D([],[],marker='s',ls='',mfc=COL[k],mec='none',ms=8,label=NAMES[k]) for k in COL]
 ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2,frameon=False,
  fontsize=13.5,borderaxespad=0,handlelength=1,handletextpad=.3,columnspacing=.65,labelspacing=.1)
 save(fig,'results_pair_01_02')

def high_current():
 traces=csv('figG03_traces.csv');fact=csv('figF03_fact.csv')
 assert len(fact)==8
 fig=plt.figure(figsize=(11.0,7.8))
 fig.text(.055,.98,'(a) Muscle-force profiles',fontsize=18,va='bottom')
 fig.text(.58,.98,'(b) Current × noise factorial design',fontsize=18,va='bottom')
 fig.text(.15,.94,'Raw force',ha='center',fontsize=16)
 fig.text(.37,.94,'Normalised force',ha='center',fontsize=16)
 cases=[(20,20),(120,120),(50,190),(190,50),(200,200)]
 for row,((jf,je),y) in enumerate(zip(cases,[.76,.60,.44,.28,.12])):
  g=traces[(traces.i_flex==jf)&(traces.i_ext==je)&traces.t_s.between(7,8.5)].sort_values('t_s')
  assert len(g)==1501 and g.seed.nunique()==1
  for col,(f,e) in enumerate([('F_flex','F_ext'),('u','v')]):
   ax=axes(fig,[.055+col*.22,y,.19,.085],r'$F$' if col==0 else None)
   pair(ax,g.t_s,g[f],g[e]);ax.set(xlim=(7,8.5),xticks=[7,7.5,8,8.5],ylim=(0,7.5) if col==0 else (0,1.05),yticks=[0,3,6] if col==0 else [0,.5,1])
   legend(ax,fontsize=13)
   if col==0:ax.text(0,1.48,f'{row+1}: ({jf}, {je})',transform=ax.transAxes,fontsize=14,va='bottom')
   if row==4:ax.set_xlabel('Time (s)',fontsize=15,labelpad=3)
   else:ax.tick_params(labelbottom=False)
 for col,end in enumerate(['(190, 50)','(50, 190)']):
  fig.text(.665+col*.22,.94,'End: '+end,ha='center',fontsize=15)
 conditions=['Iold_Sold','Inew_Sold','Iold_Snew','Inew_Snew']
 specs=[('C_mean','Overlap $C$',(.205,.29)),('freq_mean','Frequency (Hz)',(4.65,6.05)),('peak_err_mean','Peak-phase\nerror (deg)',(5,67))]
 for row,((metric,yl,lim),y) in enumerate(zip(specs,[.70,.42,.14])):
  for col,branch in enumerate(['fe','ef']):
   ax=axes(fig,[.58+col*.22,y,.17,.17],yl if col==0 else None)
   g=fact[fact.branch==branch].set_index('condition').loc[conditions]
   for x,(_,r) in enumerate(g.iterrows()):
    c=BLACK if x in [0,2] else BLUE
    ax.errorbar(x,r[metric],yerr=[[r[metric]-r[metric+'_lo']],[r[metric+'_hi']-r[metric]]],fmt='o' if x in [0,2] else 's',mfc='white' if x>=2 else c,mec=c,ecolor=c,ms=6,capsize=3,lw=1.0)
   ax.axvline(1.5,color='#BBBBBB',lw=.6)
   ax.set(xlim=(-.5,3.5),ylim=lim,xticks=range(4),xticklabels=['old $J$\nold σ','new $J$\nold σ','old $J$\nnew σ','new $J$\nnew σ'])
   ax.tick_params(axis='x',labelsize=13)
   legend(ax,fontsize=13,handles=[Line2D([],[],marker='o',ls='',color=BLACK,label='Old $J$'),Line2D([],[],marker='s',ls='',color=BLUE,label='New $J$')])
   if row<2:ax.tick_params(labelbottom=False)
 save(fig,'results_pair_05_06')

def transitions():
 early=csv('figF04_early.csv');cycles=csv('figF05_plot_data.csv')
 fig=plt.figure(figsize=(11.0,7.9))
 fig.text(.06,.985,'(a) Early force traces',fontsize=18,va='bottom')
 fig.text(.48,.985,'(b) Cycle-by-cycle response',fontsize=18,va='bottom')
 ys=[.745,.535,.325,.115]
 names=['onset_fwd','boundary_fwd','sym_asym_fe_fwd','within_fwd']
 titles=['(0, 0) → (20, 20)','(36, 36) → (42, 42)','(120, 120) → (190, 50)','(20, 20) → (32, 32)']
 for row,(name,title,y) in enumerate(zip(names,titles,ys)):
  g=early[early.pair==name].sort_values('t_s')
  ax=axes(fig,[.06,y,.295,.11],'Force')
  ax.axvspan(8,8.4,color='#E7E7E7');pair(ax,g.t_s,g.F_flex,g.F_ext)
  ax.axvline(8,color=BLACK,ls=':',lw=1,label='Switch')
  ax.set(xlim=(7.8,10.5),xticks=[8,9,10,10.5],ylim=(-.1,max(g.F_flex.max(),g.F_ext.max())*1.04))
  ax.yaxis.set_major_locator(plt.MaxNLocator(3))
  legend(ax,ncol=3,fontsize=13)
  fig.text(.06,y+.11+.065,f'{row+1}: {title}',fontsize=14,va='bottom')
  if row==3:ax.set_xlabel('Time (s)',fontsize=15,labelpad=3)
  else:ax.tick_params(labelbottom=False)
 panels=['boundary_fwd','fixsig_fwd','onset_fwd','sym_asym_ef_fwd']
 titles=['(36, 36) → (42, 42)','Same step, fixed σ','(0, 0) → (20, 20)','(120, 120) → (50, 190)']
 for row,(panel,title,y) in enumerate(zip(panels,titles,ys)):
  fig.text(.48,y+.11+.065,f'{row+1}: {title}',fontsize=14,va='bottom')
  for col,(metric,yl,lim) in enumerate([('C','Overlap $C$',(.045,.39)),('period_ms','Period\n(ms)',(125,310))]):
   ax=axes(fig,[.48+col*.29,y,.21,.11],yl)
   p=cycles[(cycles.panel_id==panel)&(cycles.metric==metric)]
   for role,color,ls,label in [('switch',BLACK,'-','Switch'),('sham_end',BLUE,'--','Matched sham'),('stationary',ORANGE,':','Stationary')]:
    g=p[p.series_role==role].sort_values('cycle_index')
    if not len(g):continue
    if role in ['switch','sham_end']:assert len(g)==12 and list(g.cycle_index)==list(range(12))
    if role=='switch':ax.fill_between(g.cycle_index.to_numpy(),g.ci_lo.to_numpy(),g.ci_hi.to_numpy(),color='#DDDDDD')
    ax.plot(g.cycle_index,g['median'],color=color,ls=ls,lw=1.2,marker='o' if role=='switch' else None,ms=3,label=label)
   ax.set(xlim=(-.2,11.2),ylim=lim,xticks=[0,3,6,9,11])
   ax.yaxis.set_major_locator(plt.MaxNLocator(3))
   legend(ax,ncol=2,fontsize=13)
   if row==3:ax.set_xlabel('Cycle after first 400 ms',fontsize=14,labelpad=3)
   else:ax.tick_params(labelbottom=False)
 save(fig,'results_pair_07_08')

CAPTIONS={
 'atlas_examples':r'''Muscle-force examples and the uniform current atlas. (a) Representative forces at $(20,20)$, $(36,36)$ and $(42,42)$, from top to bottom, over 7--8.5~s. Each realisation was selected for proximity of its overlap $C$ to the corresponding node median. Solid and dashed lines denote flexor and extensor forces. (b) Modal output classes at all 1681 nodes of the complete 0--200 current grid, with spacing 5 and 20 realisations per node. No interpolation was applied. A modal label does not establish a confirmed operating point. Currents and forces are in uncalibrated model units.''',
 'high_current':r'''High-current muscle-force profiles and factorial comparisons. (a) Raw (left) and normalised (right) forces at $(20,20)$, $(120,120)$, $(50,190)$, $(190,50)$ and $(200,200)$, from top to bottom, over 7--8.5~s. Solid and dashed lines denote flexor and extensor forces. Realisations were selected for proximity of $C$ to the earlier series median. Raw force is in model units; $F_{norm}$ is dimensionless. (b) The $2\times2$ current--noise design for $(120,120)\rightarrow(190,50)$ (left) and $(120,120)\rightarrow(50,190)$ (right): mean overlap, frequency and peak-based antiphase error, with descriptive 95\% confidence intervals and $n=100$ per combination. Filled and open markers represent the old and new noise settings; current and noise combinations are specified below each column. The baseline $(120,120)$, $\boldsymbol{\sigma}=(6,6)$ is shared between branches. The examples in (a) do not replace the factorial assessment.''',
 'transitions':r'''Early muscle-force traces and cycle-by-cycle responses. (a) Representative traces around a step at 8~s for $(0,0)\rightarrow(20,20)$, $(36,36)\rightarrow(42,42)$, $(120,120)\rightarrow(190,50)$ and $(20,20)\rightarrow(32,32)$, from top to bottom. Solid and dashed lines denote flexor and extensor forces in model units; the dotted line marks the step and grey shading the first 400~ms. Traces were selected by proximity of early $C$ to its protocol median. (b) Overlap $C$ (left) and period (right), cycles 0--11 after the first 400~ms, for $(36,36)\rightarrow(42,42)$, the same step at fixed $\boldsymbol{\sigma}$, $(0,0)\rightarrow(20,20)$ and $(120,120)\rightarrow(50,190)$, from top to bottom. Thus, rows in (a) and (b) show their separately selected protocols. Black lines show switching ($n=40$; 95\% CI shaded), blue dashed lines matched final-state controls ($n=40$ for fixed noise and 200 otherwise), and orange dotted lines matched stationary estimates where available. Late cycles and settling-time estimates are excluded.'''
}

def float_text(key,filename):
 return '\n'.join([r'\begin{figure}[p]',r'\centering',r'\makebox[\linewidth][c]{\includegraphics[width=180mm,height=0.70\textheight,keepaspectratio]{img/'+filename+'.pdf}}',
  r'\caption{'+CAPTIONS[key]+'}',r'\label{fig:'+key+'}',r'\end{figure}'])

def assemble():
 old=(SOURCE/'sn-article.tex').read_text(encoding='utf-8');text=old
 blocks=list(re.finditer(r'\\begin\{figure\}.*?\\end\{figure\}',old,re.S))
 groups=[('atlas_examples','results_pair_01_02',['results_01.pdf','results_02.pdf']),
         ('high_current','results_pair_05_06',['results_05.pdf','results_05_continued.pdf','results_06.pdf']),
         ('transitions','results_pair_07_08',['results_07.pdf','results_08.pdf','results_08_continued.pdf'])]
 changes=[]
 for key,filename,images in groups:
  selected=[b for b in blocks if any('img/'+n in b.group() for n in images)]
  assert len(selected)==len(images)
  changes.append((selected[0].start(),selected[0].end(),float_text(key,filename)))
  changes.extend((b.start(),b.end(),'') for b in selected[1:])
 for start,end,new in sorted(changes,reverse=True):text=text[:start]+new+text[end:]
 refs={'fig:r1':'fig:atlas_examples}a','fig:r2':'fig:atlas_examples}b',
       'fig:r5':'fig:high_current}a','fig:r6':'fig:high_current}b',
       'fig:r7':'fig:transitions}a','fig:r8':'fig:transitions}b'}
 for oldkey,new in refs.items():text=text.replace(r'\ref{'+oldkey+'}',r'\ref{'+new)
 assert text.split(r'\section{Results}')[0]==old.split(r'\section{Results}')[0]
 # Outside figure blocks and references, every active sentence is preserved.
 def prose(s):
  s=re.sub(r'\\begin\{figure\}.*?\\end\{figure\}','',active(s),flags=re.S)
  s=re.sub(r'\\ref\{(?:fig:r[125678]|fig:atlas_examples|fig:high_current|fig:transitions)\}[ab]?','FIGREF',s)
  return re.sub(r'\s+',' ',s).strip()
 assert prose(old)==prose(text),'Unexpected change outside figure layout/references'
 labs=re.findall(r'\\label\{([^}]+)\}',active(text));refs=re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',active(text))
 assert len(labs)==len(set(labs)) and not set(refs)-set(labs)
 (OUT/'sn-article.tex').write_text(text,encoding='utf-8',newline='\n')
 report=json.loads((SOURCE/'revision_checks.json').read_text(encoding='utf-8'))
 for k in ['figure_font_audit','pdf_pages','compile_succeeded','all_pages_rendered_and_visually_reviewed']:report.pop(k,None)
 report.update({'figure_panels':19,'results_logical_figures':4,'results_pairing_original_indices':[[1,2],[3,4],[5,6],[7,8]],
  'original_introduction_and_methods_unchanged':True,'additional_methods_unchanged':True,'active_prose_unchanged_except_figure_captions_and_references':True,
  'pair_source_sha256':SOURCES})
 (OUT/'revision_checks.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':
 shutil.copytree(SOURCE,OUT,dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.aux','*.log','*.out','*.blg'))
 for fn in [atlas_examples,high_current,transitions]:fn();print(fn.__name__,flush=True)
 assemble();print('Four paired Results figures assembled.',flush=True)
