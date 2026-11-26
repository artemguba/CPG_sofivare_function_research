"""Compact the supplied scientific figures without changing manuscript prose."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib
import json
import re
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageChops
import fitz

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'figure_sources/original_assets'
OUT=ROOT
IMG=OUT/'img'
DATA=OUT/'figure_sources'
OLD_DATA=DATA
UNI=DATA
ARCH=DATA/'missing_source_data.zip'
for folder in [OUT,IMG,DATA]:
    folder.mkdir(parents=True,exist_ok=True)
BLUE='#0072B2'; ORANGE='#D55E00'; BLACK='#202020'; GRAY='#777777'
COL={'inactive':'#939393','unilateral':'#9B64AF','irregular':'#E49A48','high_overlap':'#E4CE37','antiphase_peaks':BLUE,'shifted_peaks':ORANGE}
NAMES={'inactive':'Inactive','unilateral':'Unilateral','irregular':'Irregular','high_overlap':'High overlap','antiphase_peaks':'Near-antiphase peaks','shifted_peaks':'Shifted peaks'}
AUDIT=[]
plt.rcParams.update({'font.family':'Times New Roman','font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':8.5,
    'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':8,'mathtext.fontset':'custom',
    'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'lines.linewidth':.85,
    'pdf.fonttype':42,'savefig.facecolor':'white','axes.unicode_minus':False})

def source(name,uniform=False):
    p=(UNI if uniform else OLD_DATA)/name
    if p.exists():
        raw=p.read_bytes()
    else:
        with ZipFile(ARCH) as z:
            raw=z.read('20261016_154317_b6e22e42d245/07_figure_source_data/'+name)
    (DATA/name).write_bytes(raw)
    AUDIT.append({'file':name,'sha256':hashlib.sha256(raw).hexdigest()})
    return pd.read_csv(BytesIO(raw))

def axis(ax,x=None,y=None,title=None):
    if x:ax.set_xlabel(x,labelpad=2)
    if y:ax.set_ylabel(y.replace('Peak-phase error (deg)','Peak-phase error\n(deg)'),labelpad=2)
    if title:ax.set_title(title,loc='left',pad=3)
    ax.tick_params(direction='out',length=2.5,pad=2,width=.55)
    ax.grid(axis='y',color='#E8E8E8',lw=.35,zorder=0)
    ax.set_axisbelow(True)

def pair(ax,t,f,e):
    a=ax.plot(np.asarray(t),np.asarray(f),color=BLUE,label='Flexor')[0]
    b=ax.plot(np.asarray(t),np.asarray(e),color=ORANGE,ls='--',label='Extensor')[0]
    assert np.array_equal(a.get_ydata(),np.asarray(f))
    assert np.array_equal(b.get_ydata(),np.asarray(e))
    return a,b

def top_legend(fig,handles,ncol=2,y=1.0):
    return fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,y),ncol=ncol,frameon=False,
        handlelength=1.7,handletextpad=.4,columnspacing=1.0,borderaxespad=0,labelspacing=.25)

def save(fig,name):
    fig.canvas.draw()
    fig.savefig(IMG/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    fig.savefig(IMG/(name+'.png'),bbox_inches='tight',pad_inches=.045,dpi=180)
    plt.close(fig)
    print(name,flush=True)

def curves1():
    raw=(OLD_DATA/'fig1_repro_traces.zip').read_bytes()
    (DATA/'fig1_repro_traces.zip').write_bytes(raw)
    AUDIT.append({'file':'fig1_repro_traces.zip','sha256':hashlib.sha256(raw).hexdigest()})
    fig,axs=plt.subplots(3,1,figsize=(5.15,2.35),sharex=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.17,top=.86,hspace=.58)
    with ZipFile(BytesIO(raw)) as z:
        paths=[n for n in z.namelist() if n.endswith('.npz')]
        for ax,j,letter in zip(axs,[20,36,42],'abc'):
            path=next(n for n in paths if f'I{j}_{j}_' in n)
            with np.load(BytesIO(z.read(path)),allow_pickle=False) as d:
                t=d['t_ms']/1000; keep=(t>=7)&(t<=8.5)
                assert keep.sum()==1501
                handles=pair(ax,t[keep],d['F_flex'][keep],d['F_ext'][keep])
            ax.set(xlim=(7,8.5),ylim=(0,5.5),xticks=[7,7.5,8,8.5],yticks=[0,2,4])
            axis(ax,title=f'{letter}  $J_F=J_E={j}$')
    axs[-1].set_xlabel('Time (s)',labelpad=2)
    fig.text(.012,.50,'Force (model units)',rotation=90,va='center',fontsize=8.5)
    top_legend(fig,handles,y=.995)
    save(fig,'results_01')

def atlas():
    d=source('figU01_g5_class.csv',True);assert len(d)==1681
    fig,ax=plt.subplots(figsize=(4.3,3.0))
    fig.subplots_adjust(left=.20,right=.84,bottom=.18,top=.82)
    for key,g in d.groupby('mode_type'):
        ax.scatter(g.i_flex,g.i_ext,c=COL[key],s=5.5,marker='s',linewidths=0)
    ax.set(xlim=(-3,203),ylim=(-3,203),xticks=range(0,201,40),yticks=range(0,201,40),aspect='equal')
    axis(ax,'Flexor current $J_F$ (model units)','Extensor current $J_E$ (model units)')
    ax.grid(False)
    handles=[Line2D([],[],marker='s',ls='',ms=5,mfc=COL[k],mec='none',label=NAMES[k]) for k in COL]
    top_legend(fig,handles,ncol=3,y=.99)
    save(fig,'results_02')

def local():
    d=source('figU02_local.csv',True);assert len(d)==81
    fig,ax=plt.subplots(figsize=(4.4,3.15))
    fig.subplots_adjust(left=.20,right=.87,bottom=.17,top=.80)
    for _,r in d.iterrows():
        ax.scatter(r.i_flex,r.i_ext,s=42,marker='o' if r.working_point==1 else 's',
            facecolor=COL[r.mode_type],edgecolor=ORANGE if r.dt_status=='dt_unresolved' else BLACK,
            lw=.9 if r.dt_status=='dt_unresolved' else .5,zorder=3)
    ax.set(xlim=(33.5,42.5),ylim=(33.5,42.5),xticks=range(34,43),yticks=range(34,43),aspect='equal')
    axis(ax,'Flexor current $J_F$ (model units)','Extensor current $J_E$ (model units)')
    ax.grid(False)
    handles=[Line2D([],[],marker='s',ls='',ms=5,mfc=COL[k],mec=BLACK,mew=.4,label=NAMES[k]) for k in ['antiphase_peaks','high_overlap']]
    handles += [Line2D([],[],marker='o',ls='',mfc=BLUE,mec=BLACK,ms=5,label='Confirmed operating point'),
                Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,ms=5,label='Step check unresolved')]
    top_legend(fig,handles,ncol=2,y=.99)
    save(fig,'results_03')

def diagonal():
    d=source('figF02_diag.csv')
    fig,axs=plt.subplots(3,1,figsize=(5.15,2.8),sharex=True)
    fig.subplots_adjust(left=.13,right=.98,bottom=.17,top=.89,hspace=.45)
    for ax,(met,yl,lim),letter in zip(axs,[('freq','Frequency (Hz)',(4.7,7.0)),('C','Overlap $C$',(.17,.275)),('peak_err','Peak-phase error (deg)',(0,21))],'abc'):
        g=d[d.metric==met].sort_values('i_flex');assert len(g)==13
        ax.axvspan(37.5,41.5,color='#EEEEEE',zorder=0)
        for _,segment in g[g.dt_confirmed==1].groupby('line_segment_id'):
            segment=segment.sort_values('i_flex')
            assert not(segment.i_flex.min()<=37 and segment.i_flex.max()>=42)
            ax.plot(segment.i_flex,segment['median'],color=BLACK)
        for ok,marker,color in [(1,'o',BLACK),(0,'s',ORANGE)]:
            h=g[g.dt_confirmed==ok];m=h['median'].to_numpy()
            ax.errorbar(h.i_flex,m,yerr=[m-h.ci_lo.to_numpy(),h.ci_hi.to_numpy()-m],fmt=marker,
                mfc=BLACK if ok else 'white',mec=color,ecolor=color,ms=3,capsize=2,lw=.7,ls='')
        ax.set(xlim=(33.5,46.5),ylim=lim,xticks=range(34,47,2))
        axis(ax,y=yl)
        ax.text(-.12,1.02,letter,transform=ax.transAxes,va='bottom',fontsize=8.5)
    axs[-1].set_xlabel('Equal currents $J_F=J_E$ (model units)',labelpad=2)
    handles=[Line2D([],[],marker='o',color=BLACK,ms=3,label='Step check passed'),
        Line2D([],[],marker='s',ls='',mfc='white',mec=ORANGE,ms=3,label='Class check unresolved')]
    top_legend(fig,handles,y=1.0)
    save(fig,'results_04')

def high_current():
    d=source('figG03_traces.csv');cases=[(120,120),(50,190),(190,50)]
    fig,axs=plt.subplots(3,2,figsize=(5.15,3.0),sharex=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.14,top=.88,wspace=.25,hspace=.58)
    for row,(jf,je) in enumerate(cases):
        g=d[(d.i_flex==jf)&(d.i_ext==je)&d.t_s.between(7,8.5)].sort_values('t_s');assert len(g)==1501
        for col,(f,e,lim,ticks) in enumerate([('F_flex','F_ext',(0,7.5),[0,3,6]),('u','v',(0,1.05),[0,.5,1])]):
            ax=axs[row,col];handles=pair(ax,g.t_s,g[f],g[e])
            ax.set(xlim=(7,8.5),xticks=[7,7.5,8,8.5],ylim=lim,yticks=ticks)
            axis(ax,title=f'{chr(97+row*2+col)}  ({jf}, {je})')
    for ax in axs[-1]:ax.set_xlabel('Time (s)',labelpad=2)
    fig.text(.01,.51,'Force (model units)',rotation=90,va='center',fontsize=8.5)
    fig.text(.515,.51,'Normalised force',rotation=90,va='center',fontsize=8.5)
    top_legend(fig,handles,y=1.0)
    save(fig,'results_05_selected')

def factorial():
    d=source('figF03_fact.csv');conditions=['Iold_Sold','Inew_Sold','Iold_Snew','Inew_Snew']
    condition_labels=[current+' $J$'+'\n'+noise+r' $\sigma$' for current,noise in [('old','old'),('new','old'),('old','new'),('new','new')]]
    fig,axs=plt.subplots(3,2,figsize=(5.15,3.05),sharex=True)
    fig.subplots_adjust(left=.13,right=.985,bottom=.18,top=.83,wspace=.34,hspace=.43)
    specs=[('C_mean','Overlap $C$',(.205,.29)),('freq_mean','Frequency (Hz)',(4.65,6.05)),('peak_err_mean','Peak-phase error (deg)',(5,67))]
    for row,(metric,yl,lim) in enumerate(specs):
        for col,branch in enumerate(['fe','ef']):
            ax=axs[row,col];g=d[d.branch==branch].set_index('condition').loc[conditions]
            for x,(_,r) in enumerate(g.iterrows()):
                color=BLACK if x in (0,2) else BLUE
                ax.errorbar(x,r[metric],yerr=[[r[metric]-r[metric+'_lo']],[r[metric+'_hi']-r[metric]]],fmt='o' if x in (0,2) else 's',
                    mfc='white' if x>=2 else color,mec=color,ecolor=color,ms=4,capsize=2,lw=.7)
            ax.axvline(1.5,color='#BBBBBB',lw=.5)
            ax.set(xlim=(-.5,3.5),ylim=lim,xticks=range(4),xticklabels=condition_labels)
            ax.tick_params(axis='x',labelsize=7)
            axis(ax,y=yl if col==0 else None)
            ax.text(-.13,1.03,chr(97+row*2+col),transform=ax.transAxes,fontsize=8.5)
            if row==0:ax.set_title('End current: '+('(190, 50)' if col==0 else '(50, 190)'),pad=5,fontsize=8.5)
    handles=[Line2D([],[],marker='o',ls='',color=BLACK,ms=4,label='Old current'),Line2D([],[],marker='s',ls='',color=BLUE,ms=4,label='New current')]
    top_legend(fig,handles,y=1.0)
    save(fig,'results_06')

def switching_traces():
    d=source('figF04_early.csv')
    panels=['onset_fwd','boundary_fwd','sym_asym_fe_fwd','within_fwd']
    titles=['(0, 0) → (20, 20)','(36, 36) → (42, 42)','(120, 120) → (190, 50)','(20, 20) → (32, 32)']
    fig,axs=plt.subplots(2,2,figsize=(5.15,2.7),sharex=True)
    fig.subplots_adjust(left=.10,right=.985,bottom=.16,top=.84,wspace=.24,hspace=.58)
    for ax,panel,title,letter in zip(axs.flat,panels,titles,'abcd'):
        g=d[d.pair==panel].sort_values('t_s')
        ax.axvspan(8,8.4,color='#E7E7E7');handles=list(pair(ax,g.t_s,g.F_flex,g.F_ext))
        handles.append(ax.axvline(8,color=BLACK,ls=':',label='Switch',lw=.8))
        ax.set(xlim=(7.8,10.5),xticks=[8,8.5,9,9.5,10,10.5],ylim=(-.1,max(g.F_flex.max(),g.F_ext.max())*1.04))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        axis(ax,title=f'{letter}  {title}')
    for ax in axs[-1]:ax.set_xlabel('Time (s)',labelpad=2)
    fig.text(.01,.5,'Force (model units)',rotation=90,va='center',fontsize=8.5)
    top_legend(fig,handles,ncol=3,y=1.0)
    save(fig,'results_07')

def cycle_responses():
    d=source('figF05_plot_data.csv')
    panels=['boundary_fwd','fixsig_fwd','onset_fwd','sym_asym_ef_fwd']
    titles=['(36, 36) → (42, 42)','Same step, fixed σ','(0, 0) → (20, 20)','(120, 120) → (50, 190)']
    for part in range(2):
        fig,axs=plt.subplots(2,2,figsize=(5.15,2.65),sharex=True)
        fig.subplots_adjust(left=.11,right=.985,bottom=.17,top=.84,wspace=.34,hspace=.58)
        for row,(panel,title) in enumerate(zip(panels[part*2:part*2+2],titles[part*2:part*2+2])):
            for col,(metric,yl,lim) in enumerate([('C','Overlap $C$',(.045,.39)),('period_ms','Period (ms)',(125,310))]):
                ax=axs[row,col];g=d[(d.panel_id==panel)&(d.metric==metric)]
                for role,color,ls,label in [('switch',BLACK,'-','Switch'),('sham_end',BLUE,'--','Matched sham'),('stationary',ORANGE,':','Stationary')]:
                    h=g[g.series_role==role].sort_values('cycle_index')
                    if h.empty:continue
                    if role in ['switch','sham_end']:
                        assert len(h)==12 and list(h.cycle_index)==list(range(12))
                    if role=='switch':ax.fill_between(h.cycle_index.to_numpy(),h.ci_lo.to_numpy(),h.ci_hi.to_numpy(),color='#DDDDDD')
                    line=ax.plot(h.cycle_index,h['median'],color=color,ls=ls,marker='o' if role=='switch' else None,ms=2,label=label)[0]
                    assert np.array_equal(line.get_ydata(),h['median'].to_numpy())
                ax.set(xlim=(-.2,11.2),ylim=lim,xticks=[0,3,6,9,11])
                axis(ax,y=yl,title=f'{chr(97+2*(row+part*2)+col)}  {title}')
        for ax in axs[-1]:ax.set_xlabel('Cycle after first 400 ms',labelpad=2)
        handles=[Line2D([],[],color=BLACK,marker='o',ms=2,label='Switch'),Line2D([],[],color=BLUE,ls='--',label='Matched sham'),Line2D([],[],color=ORANGE,ls=':',label='Stationary')]
        top_legend(fig,handles,ncol=3,y=1.0)
        save(fig,'results_08'+('_continued' if part else ''))

def metric_maps():
    d=source('figU03_continuous.csv',True)
    fig,axs=plt.subplots(2,2,figsize=(5.15,3.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.14,top=.86,wspace=.38,hspace=.52)
    for ax,(metric,title,lo,hi),letter in zip(axs.flat,[('C_median','Overlap $C$',0,1),('freq_median','Frequency (Hz)',0,10),('plv_median','Interpretable PLV',0,1),('peak_err_median','Peak-phase error (deg)',0,180)],'abcd'):
        g=d[np.isfinite(d[metric])]
        sc=ax.scatter(g.i_flex,g.i_ext,c=g[metric],s=2.3,marker='s',cmap='viridis',vmin=lo,vmax=hi,lw=0)
        ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,100,200],yticks=[0,100,200],aspect='equal')
        axis(ax,'$J_F$ (model units)','$J_E$ (model units)',f'{letter}  {title}');ax.grid(False)
        cb=fig.colorbar(sc,ax=ax,pad=.03,shrink=.95,fraction=.055)
        cb.ax.tick_params(labelsize=7,length=2,pad=2)
    top_legend(fig,[Patch(facecolor='white',edgecolor=GRAY,label='White: undefined')],ncol=1,y=1.0)
    save(fig,'supplement_01')

def uncertainty():
    d=source('figU04_uncertainty.csv',True)
    for part,(metric,title) in enumerate([('p_mode','Modal-class proportion'),('ci_width_mode','95% Wilson interval width')]):
        fig,ax=plt.subplots(figsize=(4.1,2.65))
        fig.subplots_adjust(left=.21,right=.84,bottom=.18,top=.88)
        sc=ax.scatter(d.i_flex,d.i_ext,c=d[metric],s=4.2,marker='s',cmap='magma',vmin=0,vmax=1,lw=0)
        ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,50,100,150,200],yticks=[0,50,100,150,200],aspect='equal')
        axis(ax,'$J_F$ (model units)','$J_E$ (model units)',f'{chr(97+part)}  {title}');ax.grid(False)
        cb=fig.colorbar(sc,ax=ax,pad=.04,shrink=.95,fraction=.055);cb.ax.tick_params(labelsize=7.5,length=2,pad=2)
        save(fig,'supplement_02'+('_continued_1' if part else ''))

def step_tables():
    d=source('figS01_dt.csv')
    # The published table is authoritative for exact displayed text and ordering.
    for part in range(2):
        name='supplement_04'+('_continued' if part else '')
        doc=fitz.open(BASE/'img'/f'{name}.pdf')
        rows=doc[0].find_tables().tables[0].extract()
        assert len(rows)==17 and len(rows[0])==7
        fig,ax=plt.subplots(figsize=(5.15,2.85));ax.axis('off')
        table=ax.table(cellText=rows[1:],colLabels=rows[0],cellLoc='center',bbox=[0,0,1,1],
            colWidths=[.065,.15,.14,.17,.16,.145,.17])
        table.auto_set_font_size(False);table.set_fontsize(7.1)
        for (row,col),cell in table.get_celld().items():
            cell.PAD=.01;cell.set_edgecolor('#CCCCCC');cell.set_linewidth(.3)
            cell.get_text().set_linespacing(.96)
            if row==0:cell.set_facecolor('#E8EFF5');cell.get_text().set_weight('bold')
            elif row%2==0:cell.set_facecolor('#F4F4F4')
            if row and col>=4:
                val=rows[row][col]
                cell.get_text().set_color(BLUE if val=='pass' else ORANGE if val=='fail' else GRAY)
        fig.subplots_adjust(left=.006,right=.994,bottom=.006,top=.994)
        save(fig,name)
        new=fitz.open(IMG/f'{name}.pdf')
        old_words=' '.join(doc[0].get_text().split())
        new_words=' '.join(new[0].get_text().split())
        assert old_words==new_words,(name,'table text changed')

def threshold_sensitivity():
    d=source('figS03_sens.csv');x=np.arange(len(d))
    fig,ax=plt.subplots(figsize=(5.15,2.05));fig.subplots_adjust(left=.12,right=.985,bottom=.25,top=.79)
    for key in ['high_overlap','antiphase_peaks','shifted_peaks','unilateral','inactive']:
        line=ax.plot(x,d['share_'+key],marker='o',ms=3,color=COL[key],label=NAMES[key])[0]
        assert np.array_equal(line.get_ydata(),d['share_'+key].to_numpy())
    ax.set(ylim=(-.02,1.02),xticks=x,xticklabels=[f'{r.C_max:.2f}\n{r.peak_err_max:g}°' for _,r in d.iterrows()])
    for b in [2.5,5.5]:ax.axvline(b,color='#BBBBBB',ls='--',lw=.5)
    axis(ax,'Thresholds: overlap $C$ (top), peak-phase error (bottom)','Share of trajectories')
    top_legend(fig,ax.get_legend_handles_labels()[0],ncol=3,y=1.0)
    save(fig,'supplement_06')

def noise_controls():
    d=source('figS_noise_controls.csv');pairs=[(50,190),(120,120),(190,50)]
    fig,ax=plt.subplots(figsize=(5.15,1.85));fig.subplots_adjust(left=.19,right=.985,bottom=.26,top=.80)
    for stage,offset,label,color,marker in [('sens_off',-.12,'No noise (σ = 0)',BLUE,'o'),('sens_abs005',.12,'Fixed noise (σ = 0.05)',ORANGE,'s')]:
        g=d[d.stage==stage].copy();g['order']=[pairs.index((r.i_flex,r.i_ext)) for _,r in g.iterrows()];g=g.sort_values('order');m=g.C_median.to_numpy()
        ax.errorbar(m,g.order+offset,xerr=[m-g.C_lo.to_numpy(),g.C_hi.to_numpy()-m],fmt=marker,color=color,ms=4,capsize=2,label=label,lw=.8)
    ax.set(yticks=range(3),yticklabels=[f'({f}, {e})' for f,e in pairs],ylim=(2.5,-.5))
    axis(ax,'Median overlap $C$ (95% bootstrap CI)','Current pair ($J_F$, $J_E$)')
    top_legend(fig,ax.get_legend_handles_labels()[0],ncol=2,y=1.0)
    save(fig,'supplement_07')

def original_diagrams():
    for name in ['CPG.png','comprehensive_muscle_afferent_gridspec.png']:
        im=Image.open(BASE/'img'/name).convert('RGB')
        box=ImageChops.difference(im,Image.new('RGB',im.size,'white')).getbbox()
        assert box
        box=(max(0,box[0]-12),max(0,box[1]-12),min(im.width,box[2]+12),min(im.height,box[3]+12))
        cropped=im.crop(box);cropped.save(IMG/name,optimize=True)
        assert np.array_equal(np.asarray(cropped),np.asarray(im)[box[1]:box[3],box[0]:box[2]])


if __name__=='__main__':
    for fn in [original_diagrams,curves1,atlas,local,diagonal,high_current,factorial,switching_traces,cycle_responses,metric_maps,uncertainty,step_tables,threshold_sensitivity,noise_controls]:
        fn()
