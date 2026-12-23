"""Derive original rule predictors and the paired interior-threshold samples."""
from pathlib import Path
import numpy as np
import pandas as pd


def model_inputs(data):
    data = data.copy()
    def bounds(name):
        birth, survival = name[1:].split('/S')
        return min(map(int, birth)), max(map(int, birth)), min(map(int, survival)), max(map(int, survival))
    data[['a', 'b', 'c', 'd']] = pd.DataFrame(data.reference_rule.map(bounds).tolist(), index=data.index)
    for operation in ['min', 'max']:
        data[f'{operation}_a_c'] = getattr(data[['a', 'c']], operation)(axis=1)
        data[f'{operation}_b_d'] = getattr(data[['b', 'd']], operation)(axis=1)
    value = data.umbral_izquierdo
    data['clase_umbral_inferior'] = np.where(value.isna(), 'sin_umbral_observado',
        np.where(np.isclose(value, .01), 'limite_inferior_001', 'interior'))
    pairs = data.pivot(index=['reference_rule', 'L', 'r'], columns='condicion', values='clase_umbral_inferior')
    if pairs.isna().any().any() or set(pairs.columns) != {'sin_fragmentacion', 'con_fragmentacion'}:
        raise ValueError('Missing paired condition')
    pairs['interior_en_ambas'] = pairs.eq('interior').all(axis=1)
    return data, pairs.reset_index()


def main():
    source = pd.read_csv('umbrales_persistencia_positiva/por_regla_L_radio_condicion.csv')
    if len(source) != 68040:
        raise ValueError('Expected 68040 threshold curves')
    data, pairs = model_inputs(source)
    Path('correlacion_umbrales').mkdir(exist_ok=True)
    root = Path('figuras/umbrales_3d/separacion_umbral_inferior')
    root.mkdir(parents=True, exist_ok=True)
    data.to_csv('correlacion_umbrales/datos_por_regla.csv', index=False)
    data[data.clase_umbral_inferior.eq('interior')].to_csv(root/'interior.csv', index=False)
    pairs.to_csv(root/'clasificacion_pareada.csv', index=False)


if __name__ == '__main__':
    main()
