"""Publication-layout redraws. Source values are never recalculated or interpolated."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import importlib.util
import json
import ast
import re
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from PIL import Image, ImageChops

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'Guba_Differential_method_1_revision_20261026'/'img'
OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'article1_springer_figures_EN_20261020'/'source_data'
UNI=ROOT/'_article1_uniform_20261021_source'/'20261020_195049_b6e22e42d245'/'07_figure_source_data'
ARCH=Path(r'C:\Users\vvguba\Downloads\Telegram Desktop\20261016_154317_b6e22e42d245_tables_code_figures.zip')
BLUE='#0072B2'; ORANGE='#D55E00'; BLACK='#202020'; GRAY='#777777'
COL={'inactive':'#939393','unilateral':'#9B64AF','irregular':'#E49A48','high_overlap':'#E4CE37','antiphase_peaks':BLUE,'shifted_peaks':ORANGE}
NAMES={'inactive':'Inactive','unilateral':'Unilateral','irregular':'Irregular','high_overlap':'High overlap','antiphase_peaks':'Near-antiphase peaks','shifted_peaks':'Shifted peaks'}
AUDIT=[]

plt.rcParams.update({'font.family':'Times New Roman','font.size':14,'axes.labelsize':15,'axes.titlesize':15,
 'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12.5,'mathtext.fontset':'custom',
 'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'lines.linewidth':1.4,
 'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.unicode_minus':False})

def csv(name,uniform=False):
 p=(UNI if uniform else DATA)/name
 if p.exists():
  raw=p.read_bytes()
 else:
  with ZipFile(ARCH) as z: raw=z.read('20261016_154317_b6e22e42d245/07_figure_source_data/'+name)
 AUDIT.append({'source':name,'sha256':hashlib.sha256(raw).hexdigest()})
 return pd.read_csv(BytesIO(raw))

def save(fig,name):
 fig.canvas.draw()
 for ax in fig.axes:
  leg=ax.get_legend();title=ax._left_title
  if leg is not None and title.get_text():
   a=leg.get_window_extent();b=title.get_window_extent()
   overlap=max(0,min(a.x1,b.x1)-max(a.x0,b.x0))*max(0,min(a.y1,b.y1)-max(a.y0,b.y0))
   assert overlap<1,(name,'legend/title overlap',overlap)
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
 fig.savefig(OUT/(name+'.eps'),bbox_inches='tight',pad_inches=.025)
 fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.025,dpi=220)
 # A vector PDF is the authoritative production figure; a PNG is a convenient preview.
 plt.close(fig)
 print(name,flush=True)

def axis(ax,xlabel=None,ylabel=None,title=None):
 if xlabel: ax.set_xlabel(xlabel,labelpad=3)
 if ylabel: ax.set_ylabel(ylabel,labelpad=3)
 if title: ax.set_title(title,loc='left',pad=4)
 ax.tick_params(direction='out',length=3,pad=3)
 ax.grid(axis='y',color='#E8E8E8',lw=.5,zorder=0)
 ax.set_axisbelow(True)

def legend(ax,handles=None,ncol=2,loc='upper center',anchor=(.5,1.02),fontsize=12):
 # Reserve two compact header lines: panel title above, legend immediately
 # above the axes. This prevents enlarged legends from covering data or titles.
 if ax.get_title(loc='left'):
  title=ax.get_title(loc='left')
  count=len(handles) if handles is not None else len(ax.get_legend_handles_labels()[0])
  rows=max(1,int(np.ceil(count/ncol)))
  if len(title)==1:
   ax.set_title(title,loc='left',x=-.10,pad=4)
  else:
   ax.set_title(title,loc='left',pad=18+rows*(fontsize+3))
 if loc=='upper right':
  loc='lower right';anchor=(1,1.015)
 elif loc!='lower right':
  loc='lower center';anchor=(.5,1.015)
 kw=dict(loc=loc,bbox_to_anchor=anchor,ncol=ncol,frameon=False,borderaxespad=0,
         handlelength=1.55,handletextpad=.35,columnspacing=.7,labelspacing=.15,fontsize=fontsize)
 if handles is not None: kw['handles']=handles
 return ax.legend(**kw)

def pair(ax,t,f,e):
 ax.plot(t,f,color=BLUE,label='Flexor');ax.plot(t,e,color=ORANGE,ls='--',label='Extensor')

def classhandles():
 return [Line2D([],[],marker='s',ls='',ms=9,mfc=COL[k],mec='#444444',mew=.4,label=NAMES[k]) for k in COL]

def result1():
 with ZipFile(DATA/'fig1_repro_traces.zip') as z:
  names=[n for n in z.namelist() if n.endswith('.npz')]
  fig,axs=plt.subplots(3,1,figsize=(7.0,7.15),layout='constrained')
  for ax,prefix,letter in zip(axs,['I20_20_','I36_36_','I42_42_'],'abc'):
   n=next(n for n in names if prefix in n)
   with np.load(BytesIO(z.read(n)),allow_pickle=False) as d:
    t=d['t_ms']/1000;keep=(t>=7)&(t<=8.5);assert sum(keep)==1501
    pair(ax,t[keep],d['F_flex'][keep],d['F_ext'][keep])
   j=int(prefix.split('_')[0][1:]);axis(ax,'Time (s)','Force (model units)',f'{letter}  $J_F=J_E={j}$')
   ax.set(xlim=(7,8.5),ylim=(0,5.5),xticks=[7,7.5,8,8.5],yticks=[0,2,4])
   legend(ax,loc='upper right',anchor=(1,1.22))
 save(fig,'results_01')

def result2():
 d=csv('figU01_g5_class.csv',True);assert len(d)==1681
 fig,ax=plt.subplots(figsize=(7,7.2),layout='constrained')
 for key,g in d.groupby('mode_type'):
  ax.scatter(g.i_flex,g.i_ext,c=COL[key],s=20,marker='s',linewidths=0)
 ax.set(xlim=(-3,203),ylim=(-3,203),xticks=range(0,201,40),yticks=range(0,201,40),aspect='equal')
 axis(ax,'Flexor current $J_F$ (model units)','Extensor current $J_E$ (model units)')
 legend(ax,classhandles(),ncol=3,anchor=(.5,1.18),fontsize=13)
 save(fig,'results_02')

def result3():
 d=csv('figU02_local.csv',True);assert len(d)==81
 fig,ax=plt.subplots(figsize=(7,7.25),layout='constrained')
 for _,r in d.iterrows():
  ax.scatter(r.i_flex,r.i_ext,s=230,marker='o' if r.working_point==1 else 's',
   facecolor=COL[r.mode_type],edgecolor=ORANGE if r.dt_status=='dt_unresolved' else BLACK,lw=1.8 if r.dt_status=='dt_unresolved' else .9,zorder=3)
 ax.set(xlim=(33.5,42.5),ylim=(33.5,42.5),xticks=range(34,43),yticks=range(34,43),aspect='equal')
 handles=classhandles()[3:5][::-1]
 handles += [Line2D([],[],marker='o',ls='',mfc=BLUE,mec=BLACK,ms=10,label='Confirmed operating point'),Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,ms=10,label='Step check unresolved')]
 axis(ax,'Flexor current $J_F$ (model units)','Extensor current $J_E$ (model units)')
 legend(ax,handles,ncol=2,anchor=(.5,1.16),fontsize=12.5)
 save(fig,'results_03')

def result4():
 d=csv('figF02_diag.csv')
 fig,axs=plt.subplots(3,1,figsize=(7,7.8),layout='constrained')
 handles=[Line2D([],[],marker='o',color=BLACK,label='Step check passed'),Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,label='Class check unresolved')]
 for ax,(met,yl,lim),letter in zip(axs,[('freq','Frequency (Hz)',(4.7,7.0)),('C','Overlap $C$',(.17,.275)),('peak_err','Peak-phase error (deg)',(0,21))],'abc'):
  r=d[d.metric==met].sort_values('i_flex');assert len(r)==13
  ax.axvspan(37.5,41.5,color='#EEEEEE',zorder=0)
  for _,g in r[r.dt_confirmed==1].groupby('line_segment_id'):
   g=g.sort_values('i_flex'); assert not ((g.i_flex.min()<=37) and (g.i_flex.max()>=42))
   ax.plot(g.i_flex,g['median'],color=BLACK)
  for ok,marker,color in [(1,'o',BLACK),(0,'s',ORANGE)]:
   g=r[r.dt_confirmed==ok];m=g['median'].to_numpy()
   ax.errorbar(g.i_flex,m,yerr=[m-g.ci_lo.to_numpy(),g.ci_hi.to_numpy()-m],fmt=marker,mfc=BLACK if ok else 'white',mec=color,ecolor=color,ms=5,capsize=3,lw=1,ls='')
  ax.set(xlim=(33.5,46.5),ylim=lim,xticks=range(34,47,2))
  axis(ax,'Equal currents $J_F=J_E$ (model units)',yl,letter)
  legend(ax,handles,ncol=2,anchor=(.5,1.23),fontsize=11.5)
 save(fig,'results_04')

def result5():
 d=csv('figG03_traces.csv')
 for part,cases in enumerate([[(20,20),(120,120),(50,190)],[(190,50),(200,200)]]):
  result5_part(d,cases,part)

def result5_part(d,cases,part):
 fig,axs=plt.subplots(len(cases),2,figsize=(7.4,2.5*len(cases)),layout='constrained',squeeze=False)
 for row,(jf,je) in enumerate(cases):
  g=d[(d.i_flex==jf)&(d.i_ext==je)&d.t_s.between(7,8.5)].sort_values('t_s');assert len(g)==1501
  for col,(f,e,yl) in enumerate([('F_flex','F_ext','Force (model units)'),('u','v','Normalised force')]):
   ax=axs[row,col];pair(ax,g.t_s,g[f],g[e]);ax.set(xlim=(7,8.5),xticks=[7,7.5,8,8.5],ylim=(0,7.5) if col==0 else (0,1.05))
   axis(ax,'Time (s)',yl,f'{chr(97+2*(row+(3 if part else 0))+col)}  ({jf}, {je})')
   ax.set_yticks([0,3,6] if col==0 else [0,.5,1]);legend(ax,ncol=2,anchor=(.5,1.19),fontsize=12.5)
 save(fig,'results_05'+('_continued' if part else ''))

def result6():
 d=csv('figF03_fact.csv');conditions=['Iold_Sold','Inew_Sold','Iold_Snew','Inew_Snew']
 fig,axs=plt.subplots(3,2,figsize=(7.4,8.1),layout='constrained')
 specs=[('C_mean','Overlap $C$',(.205,.29)),('freq_mean','Frequency (Hz)',(4.65,6.05)),('peak_err_mean','Peak-phase error (deg)',(5,67))]
 for row,(metric,yl,lim) in enumerate(specs):
  for col,branch in enumerate(['fe','ef']):
   ax=axs[row,col];g=d[d.branch==branch].set_index('condition').loc[conditions]
   for x,(_,r) in enumerate(g.iterrows()):
    color=BLACK if x in (0,2) else BLUE
    ax.errorbar(x,r[metric],yerr=[[r[metric]-r[metric+'_lo']],[r[metric+'_hi']-r[metric]]],fmt='o' if x in (0,2) else 's',mfc='white' if x>=2 else color,mec=color,ecolor=color,ms=7,capsize=3,lw=1.2)
   ax.axvline(1.5,color='#BBBBBB',lw=.6);ax.set(xlim=(-.5,3.5),ylim=lim,xticks=range(4),xticklabels=['old $J$\nold $\sigma$','new $J$\nold $\sigma$','old $J$\nnew $\sigma$','new $J$\nnew $\sigma$'])
   ax.tick_params(axis='x',labelsize=11)
   end='(190, 50)' if col==0 else '(50, 190)'
   axis(ax,None,yl,f'{chr(97+row*2+col)}  End current: {end}')
   legend(ax,[Line2D([],[],marker='o',color=BLACK,ls='',label='Old current'),Line2D([],[],marker='s',color=BLUE,ls='',label='New current')],anchor=(.5,1.13),fontsize=12.5)
 save(fig,'results_06')

def result7():
 d=csv('figF04_early.csv');panels=['onset_fwd','boundary_fwd','sym_asym_fe_fwd','within_fwd']
 titles=['(0, 0) → (20, 20)','(36, 36) → (42, 42)','(120, 120) → (190, 50)','(20, 20) → (32, 32)']
 fig,axs=plt.subplots(4,1,figsize=(7,8.7),layout='constrained')
 for ax,p,ttl,letter in zip(axs,panels,titles,'abcd'):
  g=d[d.pair==p].sort_values('t_s');ax.axvspan(8,8.4,color='#E7E7E7');pair(ax,g.t_s,g.F_flex,g.F_ext)
  ax.axvline(8,color=BLACK,ls=':',label='Switch');ax.set(xlim=(7.8,10.5),xticks=[8,8.5,9,9.5,10,10.5],ylim=(-.1,max(g.F_flex.max(),g.F_ext.max())*1.04))
  axis(ax,'Time (s)','Force (model units)',f'{letter}  {ttl}')
  legend(ax,ncol=3,anchor=(.64,1.22),fontsize=11.5)
 save(fig,'results_07')

def result8():
 d=csv('figF05_plot_data.csv');panels=['boundary_fwd','fixsig_fwd','onset_fwd','sym_asym_ef_fwd']
 titles=['(36, 36) → (42, 42)','Same step, fixed σ','(0, 0) → (20, 20)','(120, 120) → (50, 190)']
 for part in range(2): result8_part(d,panels[2*part:2*part+2],titles[2*part:2*part+2],part)

def result8_part(d,panels,titles,part):
 fig,axs=plt.subplots(2,2,figsize=(7.6,5.8),layout='constrained')
 for row,(p,ttl) in enumerate(zip(panels,titles)):
  for col,(metric,yl,lim) in enumerate([('C','Overlap $C$',(.045,.39)),('period_ms','Period (ms)',(125,310))]):
   ax=axs[row,col];g=d[(d.panel_id==p)&(d.metric==metric)]
   for role,color,ls,label in [('switch',BLACK,'-','Switch'),('sham_end',BLUE,'--','Matched sham'),('stationary',ORANGE,':','Stationary')]:
    h=g[g.series_role==role].sort_values('cycle_index')
    if not len(h):continue
    if role in ['switch','sham_end']: assert len(h)==12 and h.cycle_index.min()==0 and h.cycle_index.max()==11
    if role=='switch':ax.fill_between(h.cycle_index.to_numpy(),h.ci_lo.to_numpy(),h.ci_hi.to_numpy(),color='#DDDDDD')
    ax.plot(h.cycle_index,h['median'],color=color,ls=ls,marker='o' if role=='switch' else None,ms=3,label=label)
   ax.set(xlim=(-.2,11.2),ylim=lim,xticks=[0,3,6,9,11])
   axis(ax,'Cycle after first 400 ms',yl,f'{chr(97+2*(row+2*part)+col)}  {ttl}')
   ax._left_title.set_fontsize(13)
   legend(ax,ncol=2,anchor=(.5,1.04),fontsize=12.5)
 save(fig,'results_08'+('_continued' if part else ''))

def supplement1():
 d=csv('figU03_continuous.csv',True)
 fig,axs=plt.subplots(2,2,figsize=(7.4,7.65),layout='constrained')
 for ax,(met,ttl,lo,hi),letter in zip(axs.flat,[('C_median','Overlap $C$',0,1),('freq_median','Frequency (Hz)',0,10),('plv_median','Interpretable PLV',0,1),('peak_err_median','Peak-phase error (deg)',0,180)],'abcd'):
  g=d[np.isfinite(d[met])]
  sc=ax.scatter(g.i_flex,g.i_ext,c=g[met],s=7,marker='s',cmap='viridis',vmin=lo,vmax=hi,lw=0)
  ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,100,200],yticks=[0,100,200],aspect='equal')
  axis(ax,'$J_F$ (model units)','$J_E$ (model units)',f'{letter}  {ttl}')
  cb=fig.colorbar(sc,ax=ax,shrink=.88,pad=.02);cb.ax.tick_params(labelsize=12)
  legend(ax,[Patch(facecolor='white',edgecolor=GRAY,label='White: undefined')],ncol=1,anchor=(.5,1.02),fontsize=12.5)
 save(fig,'supplement_01')

def supplement2():
 d=csv('figU04_uncertainty.csv',True)
 for part,((met,ttl,lo,hi),letter) in enumerate(zip([('p_mode','Modal-class proportion',0,1),('ci_width_mode','95% Wilson interval width',0,1),('n_full','Realisations per node',20,d.n_full.max())],'abc')):
  fig,ax=plt.subplots(figsize=(6.5,5.85),layout='constrained')
  sc=ax.scatter(d.i_flex,d.i_ext,c=d[met],s=8,marker='s',cmap='magma',vmin=lo,vmax=hi,lw=0)
  ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,50,100,150,200],yticks=[0,50,100,150,200],aspect='equal')
  axis(ax,'$J_F$ (model units)','$J_E$ (model units)',f'{letter}  {ttl}')
  fig.colorbar(sc,ax=ax,pad=.025,shrink=.9)
  save(fig,'supplement_02'+(f'_continued_{part}' if part else ''))

def supplement3():
 d=csv('figF01_map.csv');assert len(d)==232 and d.n_runs.sum()==7520
 for part,(lim,letter) in enumerate(zip([(-4,204),(-2,52)],'ab')):
  fig,ax=plt.subplots(figsize=(7,6.7),layout='constrained')
  for key,g in d.groupby('mode_type'):
   for mixed,h in g.groupby('mixed'):
    ax.scatter(h.i_flex,h.i_ext,s=30+35*h.p_mode,marker={'inactive':'s','unilateral':'D','irregular':'X','high_overlap':'o','antiphase_peaks':'^','shifted_peaks':'v'}[key],facecolors='white' if mixed else COL[key],edgecolors=COL[key] if mixed else BLACK,lw=.75)
  ax.set(xlim=lim,ylim=lim,aspect='equal');axis(ax,'$J_F$ (model units)','$J_E$ (model units)')
  symbols={'inactive':'s','unilateral':'D','irregular':'X','high_overlap':'o','antiphase_peaks':'^','shifted_peaks':'v'}
  handles=[Line2D([],[],marker=symbols[k],ls='',ms=9,mfc=COL[k],mec=BLACK,mew=.6,label=NAMES[k]) for k in COL]
  handles += [Line2D([],[],marker='o',ls='',mfc='white',mec=BLACK,label='Open: modal share < 0.70')]
  legend(ax,handles,ncol=3,anchor=(.5,1.23),fontsize=11.5)
  save(fig,'supplement_03'+('_continued' if part else ''))

def supplement4():
 d=csv('figS01_dt.csv');assert len(d)==32
 # All 32 conditions and all three outcomes are retained; the table replaces
 # redundant pass/fail points so that the same information can use larger type.
 for part in range(2):supplement4_part(d.iloc[16*part:16*part+16],part)

def supplement4_part(d,part):
 fig,ax=plt.subplots(figsize=(7.0,6.25));ax.axis('off')
 rows=[]
 for _,r in d.iterrows():
  noise=f'({r.noise_sigma_flex:g}, {r.noise_sigma_ext:g})' if pd.notna(r.get('noise_sigma_flex')) else 'relative'
  rows.append([r.short_id,f'({r.i_flex:g}, {r.i_ext:g})',noise,f'{r.dt_coarse:g}\n{r.dt_fine:g}',r.continuous_status.replace('N/A_rest','N/A rest'),r.class_share_status,r.overall])
 tbl=ax.table(cellText=rows,colLabels=['ID','Currents','Noise σ','Steps (ms)','Continuous','Classes','Overall'],colWidths=[.07,.14,.15,.18,.15,.15,.14],cellLoc='center',bbox=[0,0,1,1])
 tbl.auto_set_font_size(False);tbl.set_fontsize(12)
 for (row,col),cell in tbl.get_celld().items():
  cell.PAD=.015;cell.set_edgecolor('#CCCCCC');cell.set_linewidth(.4)
  if row==0:cell.set_facecolor('#E8EFF5');cell.get_text().set_weight('bold')
  elif row%2==0:cell.set_facecolor('#F4F4F4')
  if row and col>=4:
   cell.get_text().set_color(BLUE if rows[row-1][col]=='pass' else ORANGE if rows[row-1][col]=='fail' else GRAY)
 fig.subplots_adjust(left=.006,right=.994,bottom=.006,top=.994)
 save(fig,'supplement_04'+('_continued' if part else ''))

def supplement5():
 d=csv('figS02_synth.csv');assert len(d)==15 and d['pass'].astype(str).str.lower().eq('true').all()
 fig,ax=plt.subplots(figsize=(7,6.0),layout='constrained')
 ax.barh(np.arange(15),np.ones(15),height=.67,color=BLUE)
 ax.set_yticks(range(15),[s.replace('_',' ') for s in d.test]);ax.invert_yaxis();ax.set(xlim=(0,1.025),xticks=[0,1],xticklabels=['Fail (0)','Pass (1)'])
 axis(ax,'Synthetic-test outcome');legend(ax,[Patch(color=BLUE,label='15 of 15 tests passed')],ncol=1,loc='lower right',anchor=(1,0))
 save(fig,'supplement_05')

def supplement6():
 d=csv('figS03_sens.csv');fig,ax=plt.subplots(figsize=(7.4,4.8),layout='constrained');x=np.arange(len(d))
 for key in ['high_overlap','antiphase_peaks','shifted_peaks','unilateral','inactive']:
  ax.plot(x,d['share_'+key],marker='o',ms=6,color=COL[key],label=NAMES[key])
 ax.set(ylim=(-.02,1.02),xticks=x,xticklabels=[f'{r.C_max:.2f}\n{r.peak_err_max:g}°' for _,r in d.iterrows()])
 ax.tick_params(axis='x',labelsize=12)
 for b in [2.5,5.5]:ax.axvline(b,color='#BBBBBB',ls='--',lw=.7)
 axis(ax,'Thresholds: overlap $C$ (top), peak-phase error (bottom)','Share of trajectories')
 legend(ax,ncol=3,anchor=(.5,1.19),fontsize=12)
 save(fig,'supplement_06')

def supplement7():
 d=csv('figS_noise_controls.csv');pairs=[(50,190),(120,120),(190,50)]
 fig,ax=plt.subplots(figsize=(7,4.1),layout='constrained')
 for stage,offset,label,color,mark in [('sens_off',-.12,'No noise (σ = 0)',BLUE,'o'),('sens_abs005',.12,'Fixed noise (σ = 0.05)',ORANGE,'s')]:
  g=d[d.stage==stage].copy();g['order']=[pairs.index((r.i_flex,r.i_ext)) for _,r in g.iterrows()];g=g.sort_values('order');m=g.C_median.to_numpy()
  ax.errorbar(m,g.order+offset,xerr=[m-g.C_lo.to_numpy(),g.C_hi.to_numpy()-m],fmt=mark,color=color,ms=8,capsize=4,label=label)
 ax.set(yticks=range(3),yticklabels=[f'({f}, {e})' for f,e in pairs],ylim=(2.5,-.5))
 axis(ax,'Median overlap $C$ (95% bootstrap CI)','Current pair ($J_F$, $J_E$)');legend(ax,ncol=2,anchor=(.5,1.16))
 save(fig,'supplement_07')

def original_illustrations():
 # Layout-only crops of the supplied illustrations: every source curve and
 # network connection is preserved, with no digitisation or invented data.
 with ZipFile(r'C:\Users\vvguba\Downloads\Guba_et__al__Differential_method_1.zip') as z:
  cpg=Image.open(BytesIO(z.read('img/CPG.png'))).convert('RGB')
  muscle=Image.open(BytesIO(z.read('img/comprehensive_muscle_afferent_gridspec.png'))).convert('RGB')
 # Work in the coordinates of the inspected previews, scaling to original pixels.
 def crop(im,box,preview_width):
  sc=im.width/preview_width
  return im.crop(tuple(round(x*sc) for x in box))
 network=crop(cpg,(68,104,1167,1053),1800)
 fig,ax=plt.subplots(figsize=(7.2,7.7));ax.imshow(network);ax.axis('off')
 handles=[Line2D([],[],color=BLACK,label='Excitatory synapse'),Line2D([],[],color=BLACK,ls=':',marker='o',markevery=[1],label='Inhibitory synapse'),Line2D([],[],color=BLACK,label='Ia feedback'),Line2D([],[],color=BLACK,ls='--',label='Ib feedback'),Line2D([],[],color=BLACK,ls='-.',label='II feedback'),Line2D([],[],color=BLACK,label='Input from CNS')]
 ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.005),ncol=2,frameon=False,fontsize=14,handlelength=2.5,labelspacing=.2,columnspacing=1)
 fig.subplots_adjust(left=.003,right=.997,bottom=.13,top=.997)
 save(fig,'cpg_original_reflow')
 for name,box in [('method_afferent_A',(0,0,886,995)),('method_muscle_B',(897,0,1800,995))]:
  im=crop(muscle,box,1800)
  fig,ax=plt.subplots(figsize=(7.2,8.1));ax.imshow(im);ax.axis('off');fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
  save(fig,name)

def current_cpg():
 # Reuse the already audited topology, enlarge all source text, and save under
 # new filenames. No connection geometry or numerical labels are changed.
 src=(ROOT/'_submission_cpg_current_20261025.py').read_text(encoding='utf-8')
 src=src.replace('figsize=(6.70, 5.85)','figsize=(7.2, 6.1)')
 src=src.replace('"mathtext.fontset": "stix"','"mathtext.fontset": "custom"')
 src=src.replace('ax.text(6.0, -0.08, "Unlabelled intrinsic magnitudes: 0.5", va="center", fontsize=8.8)','')
 src=re.sub(r'fontsize=([0-9.]+)',lambda m:'fontsize='+str(round(float(m.group(1))*1.26,2)),src)
 src=src.replace('"_submission_cpg_current_20261025.pdf"','"Guba_Differential_method_1_revision_20261026/img/cpg_current_configuration.pdf"')
 src=src.replace('"_submission_cpg_current_20261025.png"','"Guba_Differential_method_1_revision_20261026/img/cpg_current_configuration.png"')
 # Original script uses f-string output paths; replace their stem as well.
 src=src.replace('ROOT / "_submission_cpg_current_20261025"','OUT / "cpg_current_configuration"')
 ns={'__file__':str(ROOT/'_submission_cpg_current_20261025.py'),'OUT':OUT}
 exec(compile(src,'audited_current_topology','exec'),ns)
 ns['fig'].savefig(OUT/'cpg_current_configuration.eps',bbox_inches='tight',pad_inches=.025)
 plt.rcParams.update({'font.family':'Times New Roman','font.size':14,'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})

if __name__=='__main__':
 original_illustrations();current_cpg()
 for f in [result1,result2,result3,result4,result5,result6,result7,result8,supplement1,supplement2,supplement3,supplement4,supplement5,supplement6,supplement7]:f()
 (OUT.parent/'figure_source_audit.json').write_text(json.dumps(AUDIT,indent=2),encoding='utf-8')
