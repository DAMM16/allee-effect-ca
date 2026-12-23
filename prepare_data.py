"""Validate and aggregate the four historical sweeps without duplicating raw CSVs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from run_all_rules import load_rules
from argparse import Namespace
from reproduce import PARTITIONS, CONDITIONS
from summarize_thresholds import crossings

GRID = np.round(np.arange(.01, 1., .02), 10)
KEYS = ['L', 'r', 'rho0_target']
RULE_COLUMNS = ['reference_rule', 'r', 'effective_birth', 'effective_survival', 'z', 'kind']
CONFIG = dict(consecutive=True, r='1,2,3', replicates=50, steps=400, tail=50,
              eps=.01, rho_min=.01, rho_max=.99, rho_step=.02, boundary='zero', seed=12345)


def aggregate(data, sizes, rule, fragmentation):
    """Pure aggregation with completeness checks, shared with in-memory tests."""
    data = data.copy()
    data['rho0_target'] = data.rho0_target.round(10)
    expected = len(sizes)*3*50*50
    if (len(data) != expected or not data.reference_rule.eq(rule).all()
            or set(data.L) != set(sizes) or set(data.r) != {1, 2, 3}
            or not data.rho0_target.isin(GRID).all()
            or not data.replicate.isin(range(50)).all()
            or not data.survived.isin([0, 1]).all()
            or not data.fragmentation.eq(fragmentation).all()
            or not data.boundary.eq('zero').all()
            or not data.kind.eq('moore').all()
            or not data.z.eq((2*data.r+1)**2-1).all()
            or data.duplicated(KEYS+['replicate']).any()):
        raise ValueError(f'Incomplete or incompatible raw data: {rule}, {sizes}, {fragmentation}')
    effective = data[RULE_COLUMNS].drop_duplicates()
    if len(effective) != 3 or effective.r.duplicated().any():
        raise ValueError(f'Effective rule changes within sweep: {rule}')
    grouped = data.groupby(KEYS, as_index=False, sort=True).agg(
        persistence=('survived', 'mean'), replicates=('survived', 'size'),
        seed=('seed', 'first'), seed_count=('seed', 'nunique'))
    if not grouped.replicates.eq(50).all() or not grouped.seed_count.eq(1).all():
        raise ValueError('Invalid replicate count or inconsistent batch seed')
    return grouped.drop(columns='seed_count'), effective


def main():
    rules = load_rules(Namespace(consecutive=True))
    folders = {}
    expected_names = {f'rule_{i:04d}.csv' for i in range(1, 1621)}
    for partition, sizes_text in PARTITIONS:
        for short, fragmentation in CONDITIONS:
            folder = Path(f'raw/{partition}_{short}')
            metadata = json.loads((folder/'parameters.json').read_text())
            expected = CONFIG | dict(L=sizes_text, fragmentation=fragmentation)
            if metadata['rule_count'] != 1620 or any(metadata['arguments'].get(k) != v for k, v in expected.items()):
                raise ValueError(f'Unexpected simulation configuration: {folder}')
            if {p.name for p in folder.glob('rule_*.csv')} != expected_names or list(folder.glob('*.partial')):
                raise ValueError(f'Incomplete sweep: {folder}; resume simulations first')
            folders[partition, short] = folder
    for folder in ['impacto_fragmentacion', 'comparacion_campo_medio_ac', 'figuras',
                   'resumen_1620', 'resumen_1620_barrera']:
        Path(folder).mkdir(parents=True, exist_ok=True)
    target = Path('impacto_fragmentacion/por_densidad.csv')
    temporary = target.with_suffix('.csv.partial')
    p50 = {'sin': [], 'con': []}
    catalog, life, catalog_lookup = [], [], {}
    columns = list(dict.fromkeys(RULE_COLUMNS+KEYS+['replicate', 'seed', 'survived', 'fragmentation', 'boundary']))
    rows_written = 0
    with temporary.open('w', encoding='utf-8', newline='') as output:
        for partition, sizes_text in PARTITIONS:
            sizes = list(map(int, sizes_text.split(',')))
            rng = np.random.default_rng(12345)
            for index, rule in enumerate(rules, 1):
                expected_seeds = dict(zip(
                    ((L, r, float(rho)) for L in sizes for r in [1, 2, 3] for rho in GRID),
                    rng.integers(0, 2**32-1, size=len(sizes)*3*50)))
                curves = {}
                for short, fragmentation in CONDITIONS:
                    source = folders[partition, short]/f'rule_{index:04d}.csv'
                    data = pd.read_csv(source, usecols=columns,
                                       dtype={'effective_birth': str, 'effective_survival': str})
                    curve, effective = aggregate(data, sizes, rule.name, fragmentation)
                    for row in curve.itertuples():
                        if row.seed != expected_seeds[row.L, row.r, row.rho0_target]:
                            raise ValueError(f'Historical seed order not reproduced: {source}')
                    for row in effective.to_dict('records'):
                        key = row['reference_rule'], row['r']
                        if key in catalog_lookup and catalog_lookup[key] != row:
                            raise ValueError(f'Effective rule differs between sweeps: {key}')
                        if key not in catalog_lookup:
                            catalog_lookup[key] = row
                            catalog.append(row | {'archivo': str(source)})
                    for (L, r), group in curve.groupby(['L', 'r'], sort=True):
                        x = group.rho0_target.to_numpy()
                        y = group.persistence.to_numpy()
                        category, left, right = crossings(x, y)
                        p50[short].append(dict(reference_rule=rule.name, L=L, r=r,
                            category=category, A50=left[0] if left else np.nan,
                            U50=right[0] if right else np.nan,
                            multiple_crossings=len(left)>1 or len(right)>1))
                    curves[short] = curve
                    if rule.name == 'B3/S23':
                        life.append(curve.assign(reference_rule=rule.name,
                            condicion='sin_fragmentacion' if short == 'sin' else 'con_fragmentacion'))
                merged = curves['sin'].merge(curves['con'], on=KEYS, suffixes=('_without', '_with'), validate='one_to_one')
                if not merged.seed_without.eq(merged.seed_with).all():
                    raise ValueError('Conditions are not paired by seed')
                merged = merged.rename(columns={'persistence_without': 'p_without', 'persistence_with': 'p_with',
                                                'replicates_without': 'replicates'})
                merged['reference_rule'] = rule.name
                merged[['reference_rule', *KEYS, 'replicates', 'p_without', 'p_with']].to_csv(
                    output, index=False, header=rows_written == 0)
                rows_written += len(merged)
                if index % 100 == 0:
                    print(f'{partition}: {index}/1620 rules aggregated', flush=True)
    if rows_written != 1701000 or len(catalog) != 4860:
        raise ValueError('Unexpected aggregate dimensions')
    temporary.replace(target)
    pd.DataFrame(catalog).to_csv('comparacion_campo_medio_ac/catalogo_reglas.csv', index=False)
    pd.concat(life, ignore_index=True).to_csv('figuras/life_curves.csv', index=False)
    for short, folder in [('sin', 'resumen_1620'), ('con', 'resumen_1620_barrera')]:
        pd.DataFrame(p50[short]).to_csv(Path(folder)/'clasificacion_por_regla.csv', index=False)


if __name__ == '__main__':
    main()
