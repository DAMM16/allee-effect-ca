"""Extremos observados con evidencia exacta de P(persistencia)>0."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def endpoints(x, k):
    positive = k > 0
    indices = np.flatnonzero(positive)
    blocks = int(np.count_nonzero(positive & np.r_[True, ~positive[:-1]]))
    if not len(indices):
        return dict(umbral_izquierdo=np.nan, umbral_derecho=np.nan,
                    persistentes_izquierdo=0, persistentes_derecho=0,
                    toca_limite_inferior=False, toca_limite_superior=False,
                    n_densidades_positivas=0, n_bloques_positivos=0)
    left, right = indices[0], indices[-1]
    return dict(umbral_izquierdo=float(x[left]), umbral_derecho=float(x[right]),
                persistentes_izquierdo=int(k[left]), persistentes_derecho=int(k[right]),
                toca_limite_inferior=bool(left == 0), toca_limite_superior=bool(right == len(x)-1),
                n_densidades_positivas=len(indices), n_bloques_positivos=blocks)


def main():
    source = Path('impacto_fragmentacion/por_densidad.csv')
    out = Path('umbrales_persistencia_positiva')
    out.mkdir(exist_ok=True)
    keys = ['reference_rule', 'L', 'r']
    data = pd.read_csv(source, usecols=keys+['rho0_target','replicates','p_without','p_with'])
    data['rho0_target'] = data.rho0_target.round(10)
    assert len(data) == 1701000 and not data.duplicated(keys+['rho0_target']).any()
    assert data.replicates.eq(50).all()
    # H0: p=0 is degenerate: any success has null probability under H0.
    for k in range(51):
        assert binomtest(k, 50, p=0, alternative='greater').pvalue == (1. if k == 0 else 0.)
    rows = []
    for identity, curve in data.groupby(keys,sort=False):
        curve = curve.sort_values('rho0_target')
        x = curve.rho0_target.to_numpy()
        assert np.allclose(x, np.arange(.01,1.,.02))
        for condition, column in [('sin_fragmentacion','p_without'),('con_fragmentacion','p_with')]:
            counts = curve[column].to_numpy()*50
            assert np.allclose(counts, np.rint(counts))
            k = np.rint(counts).astype(int)
            assert ((k >= 0) & (k <= 50)).all()
            row = dict(zip(keys, identity))
            row.update(condicion=condition, replicas=50, **endpoints(x,k))
            row['p_empirica_izquierdo'] = row['persistentes_izquierdo']/50 if k.any() else np.nan
            row['p_empirica_derecho'] = row['persistentes_derecho']/50 if k.any() else np.nan
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out/'por_regla_L_radio_condicion.csv',index=False)
    values = ['umbral_izquierdo','umbral_derecho','toca_limite_inferior',
              'toca_limite_superior','n_densidades_positivas','n_bloques_positivos']
    wide = result.pivot(index=keys,columns='condicion',values=values)
    wide.columns = ['_'.join(c) for c in wide.columns]
    wide.reset_index().to_csv(out/'comparacion_sin_con_fragmentacion.csv',index=False)
    matrix = result.pivot(index=keys[:2], columns=['condicion','r'],
                          values=['umbral_izquierdo','umbral_derecho'])
    matrix.columns = [f'{metric}_{condition}_r{radius}' for metric,condition,radius in matrix.columns]
    matrix.reset_index().to_csv(out/'por_regla_L.csv',index=False)
    summary = result.assign(sin_evidencia=result.n_densidades_positivas.eq(0),
                            bloques_multiples=result.n_bloques_positivos.gt(1)).groupby('condicion').agg(
        curvas=('reference_rule','size'), sin_evidencia=('sin_evidencia','sum'),
        toca_limite_inferior=('toca_limite_inferior','sum'),
        toca_limite_superior=('toca_limite_superior','sum'),
        bloques_multiples=('bloques_multiples','sum'))
    summary.to_csv(out/'conteos.csv')
    metadata = dict(source=str(source), test='Binomial exacto unilateral H0:P=0; H1:P>0; alfa=0.05.',
        pvalues='p=0 con al menos una réplica persistente; p=1 si no persiste ninguna. Es exacto, no redondeo numérico.',
        multiplicity='Los valores p exactos 0/1 no cambian bajo Bonferroni o BY; no se reutiliza el test entre condiciones.',
        left='Menor rho0 ensayada con al menos una réplica persistente.',
        right='Mayor rho0 ensayada con al menos una réplica persistente.',
        missing='Celda vacía: ninguna densidad ensayada tiene evidencia de P>0; no demuestra P=0.',
        limits='rho0 entre 0.01 y 0.99 en pasos de 0.02, sin interpolación. Tocar un límite no localiza una transición fuera del rango.',
        blocks='Los extremos pueden abarcar huecos sin evidencia; n_bloques_positivos informa regiones desconectadas.',
        persistence='Criterio original: densidad media en últimos 50 pasos >0.01, simulaciones de 400 pasos.',
        assumptions='Réplicas Bernoulli independientes con la misma probabilidad para una condición; resultados de persistencia correctamente medidos.',
        interpretation='Evidencia de probabilidad estrictamente positiva no implica persistencia frecuente ni una cota mínima relevante.')
    (out/'metodologia.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(summary.to_string())
    print(f'{len(result)} curvas; {len(matrix)} filas por regla y L.')


if __name__ == '__main__':
    main()
