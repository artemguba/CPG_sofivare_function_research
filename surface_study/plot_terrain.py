"""Render manuscript figures and summarise paired terrain contrasts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FIGURES = HERE / 'article' / 'img'
LEVELS = (34, 36, 38, 40, 42)
CONDITIONS = ('sine_low', 'sine_high', 'sand_low', 'sand_high', 'step_low', 'step_high')
FAMILIES = ('Ia', 'II', 'Ib')
plt.rcParams.update({'font.family':'DejaVu Serif', 'font.size':9, 'pdf.fonttype':42})


def grid_plot(ax, array, low, high, cmap, title, xlabel=False, ylabel=False):
    picture = ax.imshow(array, origin='lower', cmap=cmap, vmin=low, vmax=high)
    for y, row in enumerate(array):
        for x, value in enumerate(row):
            color = picture.cmap(picture.norm(value))
            light = sum(luma * component for luma, component in zip((.2126, .7152, .0722), color))
            label = f'{value:+.0f}' if low < 0 and value != 0 else f'{value:.0f}'
            ax.text(x, y, label, ha='center', va='center', color='black' if light > .52 else 'white', fontsize=7.3)
    ax.set_xticks(range(5), LEVELS, fontsize=7)
    ax.set_yticks(range(5), LEVELS, fontsize=7)
    ax.tick_params(length=0, pad=2, labelbottom=xlabel, labelleft=ylabel)
    ax.set_title(title, fontsize=8.5, pad=4)
    return picture


def maps(proportions):
    def matrix(values):
        return values.unstack('jf').reindex(index=LEVELS, columns=LEVELS).to_numpy() * 100

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.75))
    baseline = proportions['control']
    p = grid_plot(axes[0,0], matrix(baseline), 0, 100, 'YlGnBu', 'Unforced (%)', True, True)
    for col, (family, label) in enumerate((('sine','Sinusoid'), ('sand','Damping + noise'), ('step','Obstacle pulse')), 1):
        for row, strength in enumerate(('low','high')):
            delta = matrix(proportions[f'{family}_{strength}'] - baseline)
            diff = grid_plot(axes[row,col], delta, -100, 100, 'RdBu', f'{label}, {strength}', row==1, col==1)
    axes[1,0].set_axis_off()
    cb = fig.add_axes([0.064, 0.31, 0.153, 0.019])
    fig.colorbar(p, cax=cb, orientation='horizontal', ticks=(0,50,100)).ax.tick_params(labelsize=7)
    cd = fig.add_axes([0.37, 0.093, 0.54, 0.018])
    bar = fig.colorbar(diff, cax=cd, orientation='horizontal', ticks=(-100,-50,0,50,100))
    bar.ax.tick_params(labelsize=7, pad=2)
    bar.set_label('Change in near-antiphase share (percentage points)', fontsize=8, labelpad=2)
    fig.supxlabel(r'Flexor current $J_F$ (model units)', x=.625, y=.147, fontsize=8)
    fig.supylabel(r'Extensor current $J_E$ (model units)', x=.012, y=.61, fontsize=8)
    fig.subplots_adjust(left=.062, right=.982, bottom=.25, top=.92, wspace=.23, hspace=.32)
    fig.savefig(FIGURES/'results_terrain_map.pdf')
    fig.savefig(HERE/'preview_terrain_map.png', dpi=160)


def afferent_traces():
    fig, axes = plt.subplots(4, 3, sharex=True, sharey='row', figsize=(7.0, 4.5))
    for col, (name, title) in enumerate((('sine_high','Sinusoid'),('sand_high','Damping + noise'),('step_high','Obstacle pulse'))):
        with np.load(HERE/f'trace_{name}.npz') as trace:
            t = trace['t_rel_ms']
            active = (t >= -15) & (t <= 150)
            diff = trace['afferents_on'] - trace['afferents_off']
            axes[0,col].plot(t[active], trace['torque_on'][active], color='#24292e', lw=1.0)
            for row in range(3):
                ax = axes[row+1,col]
                ax.plot(t[active], diff[active,row], lw=1.0, color='#19658d', label='Flexor')
                ax.plot(t[active], diff[active,row+3], lw=1.0, color='#b4591d', linestyle='--', label='Extensor')
        axes[0,col].set_title(title, fontsize=9)
        for ax in axes[:,col]:
            ax.axhline(0, color='#b1b8be', lw=.5, zorder=0)
            ax.axvline(0, color='#a0a7ad', lw=.6, zorder=0)
            if name == 'step_high':
                ax.axvline(50, color='#b0b7bd', lw=.6, linestyle=':')
            for spine in ('right', 'top'):
                ax.spines[spine].set_visible(False)
            ax.tick_params(labelsize=7, length=3)
            ax.set_xlim(-15,150)
    axes[0,0].set_ylabel('Torque (N m)', fontsize=8)
    for i, label in enumerate(FAMILIES, 1):
        axes[i,0].set_ylabel(r'$\Delta$ ' + label, fontsize=8)
    fig.supxlabel('Time from onset (ms)', y=.10, fontsize=8)
    handles, labels = axes[1,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,.018), ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.14, right=.985, bottom=.178, top=.925, wspace=.22, hspace=.18)
    fig.savefig(FIGURES/'results_terrain_afferents.pdf')
    fig.savefig(HERE/'preview_terrain_afferents.png', dpi=160)


def main():
    runs = pd.read_csv(HERE/'runs.csv')
    counts = runs.groupby(['condition','jf','je']).size()
    assert len(runs[runs.condition == 'control']) == 250
    for condition in ('control', *CONDITIONS):
        assert (counts.loc[condition] == 10).all() and len(counts.loc[condition]) == 25
    runs['near_antiphase'] = runs.atlas_type.eq('antiphase_peaks')
    proportions = runs.groupby(['jf','je','condition']).near_antiphase.mean().unstack()
    summary = runs.groupby('condition').agg(n=('seed','size'), near_antiphase=('near_antiphase','sum'),
        class_changes=('class_changed','sum'), delta_C=('delta_C','median'), delta_f_hz=('delta_freq_hz','median'),
        delta_C400=('delta_C400','median'), early_Qaff_rms=('early_Qaff_rms','median'))
    for receptor in FAMILIES:
        key = f'early_rms_{receptor}'
        runs[key] = np.sqrt((runs[f'{key}_F']**2 + runs[f'{key}_E']**2) / 2)
        summary[key] = runs.groupby('condition')[key].median()
    summary.to_csv(HERE/'condition_summary.csv')
    proportions.to_csv(HERE/'near_antiphase_maps.csv')
    maps(proportions)
    afferent_traces()
    print(summary.to_string(float_format=lambda x: f'{x:.5f}'))


if __name__ == '__main__':
    main()
