"""Clasifica cruces de P(persistencia)=0.5 por regla, L y radio."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def crossings(x, y):
    left = np.flatnonzero((y[:-1] < .5) & (y[1:] >= .5))
    right = np.flatnonzero((y[:-1] >= .5) & (y[1:] < .5))
    def positions(indices):
        return [float(x[i] + (.5-y[i])*(x[i+1]-x[i])/(y[i+1]-y[i])) for i in indices]
    category = ('ambos' if len(right) else 'solo_izquierdo') if len(left) else (
        'solo_derecho' if len(right) else 'ninguno')
    return category, positions(left), positions(right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', default='resultados_1620')
    parser.add_argument('--out-dir', default='resumen_1620')
    args = parser.parse_args()
    folder = Path(args.results_dir)
    metadata = json.loads((folder / 'parameters.json').read_text())
    config = metadata['arguments']
    sizes = [int(x) for x in config['L'].split(',')]
    radii = [int(x) for x in config['r'].split(',')]
    densities = np.arange(config['rho_min'], config['rho_max']+1e-12, config['rho_step'])
    expected = len(sizes)*len(radii)*len(densities)*config['replicates']
    files = sorted(folder.glob('rule_*.csv'))
    if not files:
        parser.error('No hay archivos completos.')
    records, seen = [], set()
    columns = ['reference_rule', 'L', 'r', 'rho0_target', 'replicate', 'survived']
    for index, path in enumerate(files, 1):
        data = pd.read_csv(path, usecols=columns)
        rules = data.reference_rule.unique()
        if len(rules) != 1 or rules[0] in seen or len(data) != expected:
            raise ValueError(f'Archivo incompleto o regla duplicada: {path}')
        seen.add(rules[0])
        if (not data.survived.isin([0, 1]).all() or
                data.duplicated(['L', 'r', 'rho0_target', 'replicate']).any() or
                set(data.L) != set(sizes) or set(data.r) != set(radii)):
            raise ValueError(f'Datos inválidos en {path}')
        curves = data.groupby(['L', 'r', 'rho0_target']).survived.agg(['mean', 'size']).reset_index()
        for (L, radius), curve in curves.groupby(['L', 'r']):
            curve = curve.sort_values('rho0_target')
            x, y = curve.rho0_target.to_numpy(), curve['mean'].to_numpy()
            if (len(x) != len(densities) or not np.allclose(x, densities) or
                    not (curve['size'] == config['replicates']).all()):
                raise ValueError(f'Densidades o réplicas incompletas en {path}')
            category, left, right = crossings(x, y)
            records.append(dict(reference_rule=rules[0], file=path.name, L=L, r=radius,
                                category=category, A50=left[0] if left else np.nan,
                                U50=right[0] if right else np.nan,
                                n_left=len(left), n_right=len(right),
                                left_crossings=json.dumps(left), right_crossings=json.dumps(right),
                                multiple_crossings=len(left)>1 or len(right)>1,
                                p_min=y.min(), p_max=y.max()))
        if index % 200 == 0:
            print(f'{index}/{len(files)} archivos procesados', flush=True)
    detail = pd.DataFrame(records)
    categories = ['solo_izquierdo', 'solo_derecho', 'ambos', 'ninguno']
    counts = pd.crosstab([detail.L, detail.r], detail.category).reindex(columns=categories, fill_value=0)
    counts['total'] = counts.sum(axis=1)
    counts['cruces_multiples'] = detail.groupby(['L', 'r']).multiple_crossings.sum()
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / 'clasificacion_por_regla.csv', index=False)
    counts.to_csv(output / 'conteos_por_L_radio.csv')
    report = (f'Reglas completas: {len(seen)}/{metadata["rule_count"]}\n'
              'Umbral izquierdo: P[i] < 0.5 <= P[i+1].\n'
              'Umbral derecho: P[i] >= 0.5 > P[i+1].\n'
              'Categorías excluyentes; ninguno significa sin cruces en el rango muestreado.\n'
              'Cruces múltiples: más de un ascenso o más de un descenso; incluido en las categorías.\n\n'
              + counts.to_string() + '\n')
    (output / 'resumen.txt').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
