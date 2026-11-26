"""Reflow published source values without re-simulation or interpolation."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import hashlib, json, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'Guba_Differential_method_1_EN_20261027_edited'
DATA = ROOT/'article1_springer_figures_EN_20261020'/'source_data'
UNI = ROOT/'_article1_uniform_20261021_source'/'20261020_195049_b6e22e42d245'/'07_figure_source_data'
ARCH = Path(r'C:\Users\vvguba\Downloads\Telegram Desktop\20261016_154317_b6e22e42d245_tables_code_figures.zip')
BLUE, ORANGE, BLACK = '#0072B2', '#D55E00', '#202020'
COL = {'inactive':'#939393','unilateral':'#9B64AF','irregular':'#E49A48','high_overlap':'#E4CE37','antiphase_peaks':BLUE,'shifted_peaks':ORANGE}
NAMES = {'inactive':'Inactive','unilateral':'Unilateral','irregular':'Irregular','high_overlap':'High overlap','antiphase_peaks':'Near-antiphase peaks','shifted_peaks':'Shifted peaks'}
AUDIT = []
plt.rcParams.update({'font.family':'Times New Roman','font.size':10.5,'axes.labelsize':10.5,
 'axes.titlesize':11,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,
 'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic',
 'mathtext.bf':'Times New Roman:bold','pdf.fonttype':42,'ps.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
 'axes.unicode_minus':False,'savefig.facecolor':'white'})

def csv(name, uniform=False):
    p=(UNI if uniform else DATA)/name
    if p.exists(): raw=p.read_bytes()
    else:
        with ZipFile(ARCH) as z: raw=z.read('20261016_154317_b6e22e42d245/07_figure_source_data/'+name)
    # All values can be traced to byte-identical source tables from the incoming release.
    AUDIT.append({'source':name,'sha256':hashlib.sha256(raw).hexdigest()})
    (OUT/'figure_data').mkdir(exist_ok=True)
    (OUT/'figure_data'/name).write_bytes(raw)
    return pd.read_csv(BytesIO(raw))

def style(ax):
    ax.tick_params(direction='out',length=3,pad=3)
    ax.grid(axis='y',color='#E4E4E4',lw=.5)
    ax.set_axisbelow(True)

def pair(ax,t,f,e):
    ax.plot(t,f,color=BLUE,lw=1.05,label='Flexor')
    ax.plot(t,e,color=ORANGE,ls='--',lw=1.05,label='Extensor')

def save(fig,name):
    fig.canvas.draw()
    for ext in ['pdf','eps','png']:
        fig.savefig(OUT/'img'/(name+'.'+ext),bbox_inches='tight',pad_inches=.04,dpi=300)
    plt.close(fig)
    print(name,flush=True)

def force_legend(fig,y):
    handles=[Line2D([],[],color=BLUE,lw=1.4,label='Flexor'),Line2D([],[],color=ORANGE,ls='--',lw=1.4,label='Extensor')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,y),ncol=2,frameon=False,handlelength=2.2)

def high_force():
    d=csv('figG03_traces.csv')
    fig,axs=plt.subplots(5,2,figsize=(6.30,7.00))
    fig.subplots_adjust(left=.10,right=.99,bottom=.075,top=.87,hspace=.73,wspace=.29)
    fig.text(.02,.99,'(a) Muscle-force profiles',fontsize=12,va='top',weight='bold')
    force_legend(fig,.955)
    fig.text(.30,.905,'Raw force (model units)',ha='center',fontsize=10.5)
    fig.text(.79,.905,'Normalised force',ha='center',fontsize=10.5)
    for row,(jf,je) in enumerate([(20,20),(120,120),(50,190),(190,50),(200,200)]):
        g=d[(d.i_flex==jf)&(d.i_ext==je)&d.t_s.between(7,8.5)].sort_values('t_s')
        assert len(g)==1501 and g.seed.nunique()==1
        for col,(f,e) in enumerate([('F_flex','F_ext'),('u','v')]):
            ax=axs[row,col];pair(ax,g.t_s,g[f],g[e]);style(ax)
            ax.set(xlim=(7,8.5),xticks=[7,7.5,8,8.5],ylim=(0,7.5) if col==0 else (0,1.05),yticks=[0,3,6] if col==0 else [0,.5,1])
            if col==0: ax.set_title(f'{row+1}  ($J_F$, $J_E$) = ({jf}, {je})',loc='left',pad=5,fontsize=10.5)
            if row<4:ax.tick_params(labelbottom=False)
            else:ax.set_xlabel('Time (s)',labelpad=3)
    save(fig,'high_current_a')

def factorial():
    d=csv('figF03_fact.csv');conditions=['Iold_Sold','Inew_Sold','Iold_Snew','Inew_Snew']
    assert len(d)==8
    fig,axs=plt.subplots(3,2,figsize=(6.30,5.75))
    fig.subplots_adjust(left=.14,right=.985,bottom=.13,top=.85,hspace=.30,wspace=.32)
    fig.text(.02,.99,'(b) Current and noise factorial comparisons',fontsize=12,va='top',weight='bold')
    fig.text(.55,.928,'Old current: (120, 120); old noise: (6, 6)',fontsize=10.5,ha='center')
    for col,(branch,end,sigma) in enumerate([('fe','(190, 50)','(9.5, 2.5)'),('ef','(50, 190)','(2.5, 9.5)')]):
        axs[0,col].set_title('New current: '+end+'\nNew noise: '+sigma,fontsize=10.5,pad=10)
        g=d[d.branch==branch].set_index('condition').loc[conditions]
        for row,(metric,yl,lim,yt) in enumerate([
            ('C_mean','Overlap $C$',(.205,.29),[.21,.24,.27]),
            ('freq_mean','Frequency (Hz)',(4.65,6.05),[4.8,5.4,6.0]),
            ('peak_err_mean','Peak-phase error\n(deg)',(5,67),[10,35,60])]):
            ax=axs[row,col];style(ax)
            for x,(_,r) in enumerate(g.iterrows()):
                color=BLACK if x in [0,2] else BLUE
                ax.errorbar(x,r[metric],yerr=[[r[metric]-r[metric+'_lo']],[r[metric+'_hi']-r[metric]]],fmt='o' if x in [0,2] else 's',mfc='white' if x>=2 else color,mec=color,ecolor=color,ms=5.5,capsize=3,lw=1.0)
            ax.axvline(1.5,color='#BBBBBB',lw=.7)
            ax.set(xlim=(-.5,3.5),ylim=lim,yticks=yt,xticks=range(4),xticklabels=['Old $J$\nOld $\sigma$','New $J$\nOld $\sigma$','Old $J$\nNew $\sigma$','New $J$\nNew $\sigma$'])
            if col==0:ax.set_ylabel(yl,labelpad=5)
            if row<2:ax.tick_params(labelbottom=False)
    save(fig,'high_current_b')

def transition_force():
    d=csv('figF04_early.csv')
    fig,axs=plt.subplots(4,1,figsize=(6.30,6.30))
    fig.subplots_adjust(left=.11,right=.99,bottom=.09,top=.88,hspace=.68)
    fig.text(.02,.99,'(a) Early muscle-force responses',fontsize=12,va='top',weight='bold')
    force_legend(fig,.955)
    names=['onset_fwd','boundary_fwd','sym_asym_fe_fwd','within_fwd']
    titles=['(0, 0) → (20, 20)','(36, 36) → (42, 42)','(120, 120) → (190, 50)','(20, 20) → (32, 32)']
    for row,(ax,name,title) in enumerate(zip(axs,names,titles)):
        g=d[d.pair==name].sort_values('t_s')
        ax.axvspan(8,8.4,color='#E7E7E7');pair(ax,g.t_s,g.F_flex,g.F_ext)
        ax.axvline(8,color=BLACK,ls=':',lw=1.0)
        ax.set(xlim=(7.8,10.5),xticks=[8,8.5,9,9.5,10,10.5],ylim=(-.1,max(g.F_flex.max(),g.F_ext.max())*1.06))
        ax.yaxis.set_major_locator(plt.MaxNLocator(3));style(ax)
        ax.set_ylabel('Force',labelpad=5);ax.set_title(f'{row+1}  {title}',loc='left',pad=5,fontsize=10.5)
        if row<3:ax.tick_params(labelbottom=False)
        else:ax.set_xlabel('Time (s)',labelpad=4)
    save(fig,'transitions_a')

def transition_cycles():
    d=csv('figF05_plot_data.csv')
    fig,axs=plt.subplots(4,2,figsize=(6.30,7.00))
    fig.subplots_adjust(left=.11,right=.99,bottom=.08,top=.85,hspace=.76,wspace=.35)
    fig.text(.02,.99,'(b) Cycle-by-cycle responses',fontsize=12,va='top',weight='bold')
    handles=[Line2D([],[],color=BLACK,marker='o',ms=3,lw=1,label='Switch'),
             Line2D([],[],color=BLUE,ls='--',lw=1,label='Final-state control'),
             Line2D([],[],color=ORANGE,ls=':',lw=1.3,label='Stationary estimate')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.951),ncol=3,frameon=False,fontsize=10,handlelength=1.7,columnspacing=1.1)
    fig.text(.30,.895,'Overlap $C$',ha='center',fontsize=10.5)
    fig.text(.80,.895,'Period (ms)',ha='center',fontsize=10.5)
    names=['boundary_fwd','fixsig_fwd','onset_fwd','sym_asym_ef_fwd']
    titles=['(36, 36) → (42, 42), relative noise','(36, 36) → (42, 42), fixed noise','(0, 0) → (20, 20)','(120, 120) → (50, 190)']
    for row,(name,title) in enumerate(zip(names,titles)):
        for col,(metric,lim,yt) in enumerate([('C',(.045,.39),[.1,.2,.3]),('period_ms',(125,310),[150,225,300])]):
            ax=axs[row,col];style(ax)
            g=d[(d.panel_id==name)&(d.metric==metric)]
            for role,color,ls in [('switch',BLACK,'-'),('sham_end',BLUE,'--'),('stationary',ORANGE,':')]:
                h=g[g.series_role==role].sort_values('cycle_index')
                if not len(h):continue
                if role in ['switch','sham_end']:assert list(h.cycle_index)==list(range(12))
                if role=='switch':ax.fill_between(h.cycle_index.to_numpy(),h.ci_lo.to_numpy(),h.ci_hi.to_numpy(),color='#D9D9D9')
                ax.plot(h.cycle_index,h['median'],color=color,ls=ls,lw=1.1,marker='o' if role=='switch' else None,ms=3)
            ax.set(xlim=(-.2,11.2),ylim=lim,yticks=yt,xticks=[0,3,6,9,11])
            if col==0:ax.set_title(f'{row+1}  {title}',loc='left',pad=6,fontsize=10.5)
            if row<3:ax.tick_params(labelbottom=False)
            else:ax.set_xlabel('Cycle after first 400 ms',labelpad=4,fontsize=10)
    save(fig,'transitions_b')

def uncertainty():
    d=csv('figU04_uncertainty.csv',True)
    fig=plt.figure(figsize=(6.30,6.60))
    specs=[('p_mode','(a) Modal-class proportion',0,1,[.10,.55,.35,.34]),
           ('ci_width_mode','(b) 95% Wilson interval width',0,1,[.61,.55,.35,.34]),
           ('n_full','(c) Realisations per node',20,d.n_full.max(),[.355,.095,.35,.34])]
    for met,title,lo,hi,pos in specs:
        ax=fig.add_axes(pos)
        sc=ax.scatter(d.i_flex,d.i_ext,c=d[met],s=6,marker='s',cmap='magma',vmin=lo,vmax=hi,lw=0)
        ax.set(xlim=(-3,203),ylim=(-3,203),xticks=[0,100,200],yticks=[0,100,200],aspect='equal')
        ax.set_xlabel('$J_F$ (model units)',labelpad=3);ax.set_ylabel('$J_E$ (model units)',labelpad=3)
        ax.set_title(title,loc='left',pad=8,fontsize=10.5)
        fig.colorbar(sc,ax=ax,pad=.025,shrink=.94,fraction=.05).ax.tick_params(labelsize=9.5)
    save(fig,'uncertainty_combined')

def adaptive():
    d=csv('figF01_map.csv');assert len(d)==232 and d.n_runs.sum()==7520
    fig,axs=plt.subplots(1,2,figsize=(6.30,3.90))
    fig.subplots_adjust(left=.10,right=.99,bottom=.16,top=.73,wspace=.35)
    symbols={'inactive':'s','unilateral':'D','irregular':'X','high_overlap':'o','antiphase_peaks':'^','shifted_peaks':'v'}
    for ax,lim,title in zip(axs,[(-4,204),(-2,52)],['(a) Complete adaptive sample','(b) Low-current detail']):
        for key,g in d.groupby('mode_type'):
            for mixed,h in g.groupby('mixed'):
                ax.scatter(h.i_flex,h.i_ext,s=15+18*h.p_mode,marker=symbols[key],facecolors='white' if mixed else COL[key],edgecolors=COL[key] if mixed else BLACK,lw=.5)
        ax.set(xlim=lim,ylim=lim,aspect='equal',xticks=[0,100,200] if lim[1]>100 else [0,25,50],yticks=[0,100,200] if lim[1]>100 else [0,25,50])
        ax.set_xlabel('$J_F$ (model units)',labelpad=3);ax.set_ylabel('$J_E$ (model units)',labelpad=3)
        ax.set_title(title,loc='left',pad=7,fontsize=10.5)
    handles=[Line2D([],[],marker=symbols[k],ls='',ms=5,mfc=COL[k],mec=BLACK,mew=.4,label=NAMES[k]) for k in COL]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=3,frameon=False,fontsize=10,columnspacing=.85,handletextpad=.35)
    fig.text(.55,.825,'Open symbols: modal-class proportion below 0.70',ha='center',fontsize=9.5)
    save(fig,'adaptive_combined')

def step_table():
    d=csv('figS01_dt.csv');assert len(d)==32
    rows=[]
    for _,r in d.iterrows():
        noise=f'({r.noise_sigma_flex:g}, {r.noise_sigma_ext:g})' if pd.notna(r.get('noise_sigma_flex')) else 'relative'
        rows.append([r.short_id,f'({r.i_flex:g}, {r.i_ext:g})',noise,f'{r.dt_coarse:g}\n{r.dt_fine:g}',r.continuous_status.replace('N/A_rest','N/A rest'),r.class_share_status,r.overall])
    fig,ax=plt.subplots(figsize=(6.30,8.20));ax.axis('off')
    fig.subplots_adjust(left=.005,right=.995,bottom=.005,top=.995)
    table=ax.table(cellText=rows,colLabels=['ID','Currents','Noise σ','Steps (ms)','Continuous','Classes','Overall'],colWidths=[.07,.14,.14,.18,.17,.14,.16],cellLoc='center',bbox=[0,0,1,1])
    table.auto_set_font_size(False);table.set_fontsize(9.2)
    for (row,col),cell in table.get_celld().items():
        cell.PAD=.02;cell.set_edgecolor('#C6C6C6');cell.set_linewidth(.4)
        cell.get_text().set_linespacing(.92)
        if row==0:cell.set_facecolor('#E8EFF5');cell.get_text().set_weight('bold')
        elif row%2==0:cell.set_facecolor('#F4F4F4')
        if row and col>=4:cell.get_text().set_color(BLUE if rows[row-1][col]=='pass' else ORANGE if rows[row-1][col]=='fail' else '#777777')
    save(fig,'integration_checks_combined')

if __name__=='__main__':
    for f in [high_force,factorial,transition_force,transition_cycles,uncertainty,adaptive,step_table]:f()
    previous=json.loads((OUT/'figure_source_audit.json').read_text(encoding='utf-8'))
    verified={r['source']:r['sha256'] for r in previous}
    for r in AUDIT:assert verified[r['source']]==r['sha256'],r
    (OUT/'redrawn_figure_source_audit.json').write_text(json.dumps(AUDIT,indent=2),encoding='utf-8')
