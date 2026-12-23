"""Importancia de ambos umbrales en una figura compacta de dos columnas."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    folder = Path('figuras/importancia_predictiva_tres_radios')
    labels = ['min(a,c)', 'max(a,c)', 'min(b,d)', 'max(b,d)']
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
    styles = {1: ('-', 'o'), 2: ('--', 's'), 3: (':', '^')}
    frames = []
    with plt.rc_context({'font.size': 10, 'axes.labelsize': 11,
                         'axes.titlesize': 13, 'xtick.labelsize': 10,
                         'ytick.labelsize': 10, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
        for column, side in enumerate(['izquierdo', 'derecho']):
            values = pd.read_csv(folder / f'importancia_{side}_datos.csv')
            sizes = sorted(values.L.unique())
            expected = pd.MultiIndex.from_product([sizes, list(styles), labels], names=['L', 'r', 'predictor'])
            actual = pd.MultiIndex.from_frame(values[['L', 'r', 'predictor']])
            if actual.has_duplicates or set(actual) != set(expected):
                raise ValueError(f'Datos incompletos o duplicados: {side}')
            if not np.isfinite(values[['delta_rmse', 'rmse_solo_variable']]).all().all():
                raise ValueError(f'Errores no finitos: {side}')
            frames.append(values.assign(umbral=side))
            for label, color in zip(labels, colors):
                for radius, (style, marker) in styles.items():
                    part = values[values.predictor.eq(label) & values.r.eq(radius)].sort_values('L')
                    for row, metric in enumerate(['delta_rmse', 'rmse_solo_variable']):
                        axes[row, column].plot(part.L, part[metric], color=color,
                            linestyle=style, marker=marker, linewidth=1.7, markersize=4)
            axes[0, column].set_title('Lower threshold' if side == 'izquierdo' else 'Upper threshold', fontweight='semibold', pad=7)
            axes[0, column].axhline(0, color='#444444', linestyle='--', linewidth=.7)
            axes[1, column].set_xlabel('L', labelpad=3)
            for ax in axes[:, column]:
                ax.set_xticks(sizes)
                ax.grid(alpha=.18)
                ax.tick_params(pad=3)
                ax.margins(x=.025)
        axes[0, 0].set_ylabel('Added predictive value\nRMSE increase on removal', labelpad=6)
        axes[1, 0].set_ylabel('Single predictor\nCross-validated RMSE', labelpad=6)
        handles = [Line2D([], [], color=c, linewidth=2, label=l) for l, c in zip(labels, colors)]
        handles += [Line2D([], [], color='#444444', linestyle=s, marker=m,
                          linewidth=1.7, markersize=4, label=f'r = {r}')
                    for r, (s, m) in styles.items()]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .008),
                   ncol=7, fontsize=9.5, frameon=False, handlelength=2.3,
                   columnspacing=1.3, handletextpad=.5)
        fig.subplots_adjust(left=.09, right=.99, top=.94, bottom=.145,
                            hspace=.10, wspace=.16)
        output = Path('paper/figures/predictors')
        output.parent.mkdir(parents=True, exist_ok=True)
        for ext in ['pdf']:
            fig.savefig(output.with_suffix('.' + ext), dpi=220, facecolor='white',
                        bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
    pd.concat(frames, ignore_index=True).to_csv(folder / 'importancia_izquierdo_derecho_datos.csv', index=False)
    print(output)


if __name__ == '__main__':
    main()
