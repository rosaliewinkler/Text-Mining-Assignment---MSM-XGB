from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator


#=========================
# Publication style
#=========================

def publication_style():

    return {
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.7,
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    }


#=========================
# Interpolation (keep
# shape)
#=========================

def smooth_curve(x, y, log=False, num_points=1800):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    
    if log:
        valid &= x > 0
    x = x[valid]
    y = y[valid]
    
    if len(x) < 2:
        return x, y

    z = np.log10(x) if log else x
    grid = np.linspace(z.min(), z.max(), num_points)
    values = PchipInterpolator(z, y, extrapolate=False)(grid)
    
    if log:
        grid = 10 ** grid

    return grid, values


#=========================
# Four-panel figure
#=========================

def publication_figure(curves, output, pq_limit=0.2, f1_star_limit=0.05, benchmark=0.525):

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    
    styles = {
        "shared": ("#000000", "-", "WMWDD(-MSM/XGB)"),
        "wmwdd_xgb": ("#505050", "-", "WMWDD-XGB"),
        "wmwdd_msm": ("#707070", "--", "WMWDD-MSM"),
        "msmp_plus": ("#909090", "-.", "MSMP+")
    }
    
    panels = [
        ('PC', '(i)', 1.0),
        ('PQ', '(ii)', pq_limit),
        ('F1_star', '(iii)', f1_star_limit),
        ('F1', '(iv)', 1.0)
    ]

    with plt.rc_context(publication_style()):
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.0))
        for ax, (metric, title, upper) in zip(axes.flat, panels):
            log = metric == 'F1_star'
            if metric == 'F1_star':
                names = ['wmwdd_xgb']
            elif metric == 'F1':
                names = ['wmwdd_xgb', 'wmwdd_msm', 'msmp_plus']
            else:
                names = ['wmwdd_xgb', 'msmp_plus']
            for name in names:
                if name not in curves[metric]:
                    continue
                x, y, sd = curves[metric][name]
                style_name = 'shared' if metric != 'F1' and name == 'wmwdd_xgb' else name
                color, linestyle, label = styles[style_name]
                if metric in ['PC', 'PQ', 'F1_star'] and name != 'msmp_plus':
                    sx, sy = x, y
                else:
                    sx, sy = smooth_curve(x, y, log=log)
                ax.plot(sx, sy, color=color, linestyle=linestyle, linewidth=1.5)
            if metric == 'F1':
                ax.axhline(benchmark, color='#aaaaaa', linestyle=':', linewidth=1.2)
            if log:
                ax.set_xscale('log')
                x = curves[metric]['wmwdd_xgb'][0]
                ax.set_xlim(x[x > 0].min(), upper)
            else:
                ax.set_xlim(0, upper)
                
            ax.set_ylim(bottom=0)
            
            if metric in ['PC', 'F1']:
                ax.set_ylim(0, 1)
                
            ax.set_title(title, loc='left', fontsize=10)
            ax.set_xlabel('Fraction of Comparisons')
            ax.set_ylabel({'PC': 'PC', 'PQ': 'PQ', 'F1_star': r'$F_1^*$', 'F1': r'$F_1$'}[metric])
            ax.grid(axis='y', alpha=0.2, linewidth=0.5)
            ax.tick_params(direction='out', length=3, width=0.7)
            
        handles = []
        
        legend_names = ['shared', 'wmwdd_xgb', 'wmwdd_msm']
        
        if any("msmp_plus" in series for series in curves.values()):
            legend_names.append("msmp_plus")
        
        for name in legend_names:
            color, linestyle, label = styles[name]
            handles.append(
                Line2D(
                    [0], [0],
                    color=color,
                    linestyle=linestyle,
                    label=label,
                    linewidth=1.5
                )
            )
            
        handles.append(Line2D([0], [0], color='#aaaaaa', linestyle=':', label='MSM Benchmark', linewidth=1.2))
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.79, 0.5), ncol=1, 
                   frameon=False, fontsize=8, handlelength=2.8, labelspacing=1.2)
        fig.tight_layout(rect=(0, 0, 0.78, 1))
        
        for extension in ['pdf', 'png']:
            fig.savefig(output / f'performance_comparison.{extension}', dpi=600, bbox_inches='tight')
            
        return fig
