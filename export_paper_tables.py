"""Generate all three manuscript tables from computed results, without embedded values."""
from pathlib import Path
import numpy as np
import pandas as pd

SIZES = [10, 20, 30, 40, 50, 75, 100]
CATEGORIES = ['solo_izquierdo', 'solo_derecho', 'ambos', 'ninguno']
LABELS = dict(zip(CATEGORIES, ['Lower only', 'Upper only', 'Both', 'Neither']))
END = r' \\'


def wrap(body, caption, label, resize=False):
    lines = [r'\begin{table}[!htb]', r'\centering', '\\caption{'+caption+'}', '\\label{'+label+'}',
             r'\small', r'\renewcommand{\arraystretch}{1.12}', r'\setlength{\tabcolsep}{2pt}']
    if resize:
        lines += [r'\resizebox{\textwidth}{!}{%']
    lines += body
    if resize:
        lines += ['}']
    return '\n'.join(lines+[r'\end{table}', ''])


def slopes_table(fits):
    part = fits[fits.condicion.eq('sin_fragmentacion')]
    if part.duplicated(['r', 'L']).any():
        raise ValueError('Duplicate slopes')
    wide = part.pivot(index='r', columns='L', values='pendiente').reindex(index=[1, 2, 3], columns=SIZES)
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError('Missing slopes')
    body = [r'\begin{tabular}{crrrrrrr}', r'\hline',
            '$r / L$ & '+' & '.join(map(str, SIZES))+END, r'\hline']
    for r, row in wide.iterrows():
        body.append(f'${r}$ & '+' & '.join(f'{v:.2f}' for v in row)+END)
    body += [r'\hline', r'\end{tabular}']
    return wrap(body, r'Slope $\alpha_1$ for the lower threshold with $\min(a,c)$ as the sole predictor, by radius $r$ and side length $L$.', 'tab:pendientes')


def principal(frame):
    return frame[frame.criterio.eq('P_positivo') & frame.condicion.eq('sin_fragmentacion')
                 & frame.seleccion.eq('todos_segun_codigo')]


def classification_table(counts):
    part = principal(counts)
    expected = {(r, L, c) for r in [1, 2, 3] for L in SIZES for c in CATEGORIES}
    if part.duplicated(['r', 'L', 'campo_medio']).any() or set(map(tuple, part[['r', 'L', 'campo_medio']].to_numpy())) != expected:
        raise ValueError('Incomplete classification matrix')
    if not part.groupby(['r', 'L'])[CATEGORIES].sum().sum(axis=1).eq(1620).all():
        raise ValueError('Each L/r must sum to 1620 rules; inspect excluded cases')
    if part.loc[part.campo_medio.eq('solo_derecho'), CATEGORIES].to_numpy().any():
        raise ValueError('MF upper-only row is nonzero: do not omit it from manuscript')
    lookup = part.set_index(['r', 'L', 'campo_medio'])
    body = [r'\begin{tabular}{|l|c|*{4}{*{7}{r}|}}', r'\hline',
            r'\multicolumn{2}{|c|}{} & \multicolumn{28}{c|}{Monte Carlo}'+END,
            r'\cline{3-30}', r'\multicolumn{2}{|c|}{Mean field} & '+
            ' & '.join(r'\multicolumn{7}{c|}{'+LABELS[c]+'}' for c in CATEGORIES)+END,
            r'\hline', ' & $r / L$ & '+' & '.join(map(str, SIZES*4))+END, r'\hline']
    for category in ['solo_izquierdo', 'ambos', 'ninguno']:
        for r in [1, 2, 3]:
            values = [int(lookup.loc[(r, L, category), ac]) for ac in CATEGORIES for L in SIZES]
            body.append(f'{LABELS[category]} & ${r}$ & '+' & '.join(map(str, values))+END)
        body += [r'\hline']
    body += [r'\end{tabular}']
    return wrap(body, 'Rule counts by mean-field (rows) and Monte Carlo (columns) classification without fragmentation. Each radius and size includes 1620 rules. The all-zero mean-field upper-only rows are omitted. Upper mean-field endpoints remain candidates where $J$ is not invariant.', 'tab:umbrales_rL', True)


def differences_table(differences):
    part = principal(differences)
    expected = {(side, r, L) for side in ['izquierdo', 'derecho'] for r in [1, 2, 3] for L in SIZES}
    if part.duplicated(['lado', 'r', 'L']).any() or set(map(tuple, part[['lado', 'r', 'L']].to_numpy())) != expected:
        raise ValueError('Incomplete paired differences')
    if not part.n_pares.gt(0).all() or not np.isfinite(part[['media_diferencia', 'media_absoluta']]).all().all():
        raise ValueError('No paired thresholds or nonfinite differences')
    lookup = part.set_index(['lado', 'r', 'L'])
    body = [r'\begin{tabular}{|l|c|*{2}{*{7}{r}|}}', r'\hline',
            r' & & \multicolumn{7}{c|}{Mean difference} & \multicolumn{7}{c|}{Mean absolute difference}'+END,
            r'\cline{3-16}', 'Threshold & $r / L$ & '+' & '.join(map(str, SIZES*2))+END, r'\hline']
    for side, label in [('izquierdo', 'Lower'), ('derecho', 'Upper')]:
        for r in [1, 2, 3]:
            values = [lookup.loc[(side, r, L), col] for col in ['media_diferencia', 'media_absoluta'] for L in SIZES]
            body.append(f'{label} & ${r}$ & '+' & '.join(f'${v:.3f}$' for v in values)+END)
        body += [r'\hline']
    body += [r'\end{tabular}']
    return wrap(body, 'Threshold differences (Monte Carlo $-$ mean field) without fragmentation, for rules where both methods detect the specified threshold.', 'tab:diferencias_umbrales', True)


def main():
    fits = pd.read_csv('figuras/umbrales_3d/proyeccion_min_log_izquierdo/solo_min_a_c/parametros.csv')
    counts = pd.read_csv('comparacion_campo_medio_ac/tablas_doble_entrada.csv')
    differences = pd.read_csv('comparacion_campo_medio_ac/diferencias_umbrales.csv')
    output = Path('paper/tables')
    output.mkdir(parents=True, exist_ok=True)
    texts = {'slopes.tex': slopes_table(fits), 'threshold-classification.tex': classification_table(counts),
             'threshold-differences.tex': differences_table(differences)}
    for name, text in texts.items():
        (output/name).write_text(text, encoding='utf-8')
    master = [r'\documentclass[landscape]{article}', r'\usepackage[margin=1cm]{geometry}',
              r'\usepackage{graphicx}', r'\begin{document}']
    for name in texts:
        master += ['\\input{tables/'+name+'}', r'\clearpage']
    master += [r'\end{document}']
    Path('paper/tables.tex').write_text('\n'.join(master)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
