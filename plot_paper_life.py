"""English manuscript Life panels, using locally aggregated simulation frequencies."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    data = pd.read_csv('figuras/life_curves.csv')
    data = data[data.condicion.eq('sin_fragmentacion')]
    output = Path('paper/figures')
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.size': 17, 'axes.titlesize': 23, 'axes.labelsize': 20,
                         'xtick.labelsize': 16, 'ytick.labelsize': 16, 'pdf.fonttype': 42}):
        for name, grouping, selected, subtitle in [
            ('life-size', 'L', data[data.r.eq(1)], 'Radius 1'),
            ('life-radius', 'r', data[data.L.eq(100)], 'L = 100')]:
            groups = sorted(selected[grouping].unique())
            expected = [10, 20, 30, 40, 50, 75, 100] if grouping == 'L' else [1, 2, 3]
            if groups != expected:
                raise ValueError(f'Incomplete panel: {name}')
            colors = plt.cm.Blues(np.linspace(.4, .95, 7)) if grouping == 'L' else ['#2166ac', '#d55e00', '#009e73']
            fig, ax = plt.subplots(figsize=(10, 7))
            for value, color, marker in zip(groups, colors, ['o', 's', '^', 'D', 'v', 'P', 'X']):
                curve = selected[selected[grouping].eq(value)].sort_values('rho0_target')
                if (len(curve) != 50 or not curve.replicates.eq(50).all()
                        or not np.allclose(curve.rho0_target, np.arange(.01, 1, .02))
                        or not curve.persistence.between(0, 1).all()):
                    raise ValueError(f'Invalid curve: {name}, {value}')
                ax.plot(curve.rho0_target, curve.persistence, color=color, marker=marker,
                        markersize=5.5, linewidth=2.8, label=f'{grouping} = {value}')
            title = ('Game of Life (B[3, 3]/S[2, 3], r = 1)' if grouping == 'L'
                     else 'Game of Life and rescaled rules (L = 100)')
            ax.set(xlabel=r'Initial density $\rho_0$', ylabel=r'Persistence frequency $P_d^L$',
                   title=title, xlim=(0, 1), ylim=(-.025, 1.025))
            ax.grid(alpha=.18)
            if grouping == 'L':
                ax.legend(loc='center', bbox_to_anchor=(.5, .35), ncol=3, fontsize=14, framealpha=.95)
            else:
                ax.legend(loc='upper right', ncol=1, fontsize=14, framealpha=.95)
            fig.tight_layout()
            fig.savefig(output/f'{name}.pdf', facecolor='white')
            plt.close(fig)


if __name__ == '__main__':
    main()
