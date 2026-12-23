"""Compara el análisis de Sturm del usuario con umbrales de AC ya simulados."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from allee_sturm import analizar_regla

CATEGORIES = ['solo_izquierdo', 'solo_derecho', 'ambos', 'ninguno']


def category(left, right):
    return 'ambos' if left and right else ('solo_izquierdo' if left else ('solo_derecho' if right else 'ninguno'))


def bounds(text):
    values = sorted(int(v) for v in str(text).split(','))
    if values != list(range(values[0], values[-1]+1)):
        raise ValueError(f'El análisis aportado requiere intervalos consecutivos: {text}')
    return values[0], values[-1]


def catalog(results, target):
    """Lee la primera configuración de cada radio de los CSV originales."""
    records = []
    config = json.loads((results/'parameters.json').read_text())
    radii = set(map(int, config['arguments']['r'].split(',')))
    for i, path in enumerate(sorted(results.glob('rule_*.csv')), 1):
        seen = set()
        with path.open() as f:
            for row in csv.DictReader(f):
                radius = int(row['r'])
                if radius in seen:
                    continue
                seen.add(radius)
                records.append({k: row[k] for k in ['reference_rule', 'r', 'effective_birth', 'effective_survival', 'z', 'kind']} | {'archivo': str(path)})
                if seen == radii:
                    break
        if seen != radii:
            raise ValueError(f'Faltan radios en {path}')
        if i % 200 == 0:
            print(f'Catálogo: {i} archivos', flush=True)
    df = pd.DataFrame(records)
    if df.reference_rule.nunique() != config['rule_count'] or df.duplicated(['reference_rule','r']).any():
        raise ValueError('Catálogo incompleto o duplicado')
    df.to_csv(target, index=False)
    return df


def compute_rule(key):
    a,b,c,d,r,decimals = key
    result = analizar_regla(a,b,c,d,r,decimals)
    return dict(key=key, clasificacion=result['clasificacion'],
        A_mf=float(result['umbral_inferior']) if result['umbral_inferior'] is not None else None,
        U_mf=float(result['umbral_superior']) if result['umbral_superior'] is not None else None,
        J_invariante=result['J_invariante'], ventana_unica=result['ventana_unica'],
        intervalos_J=[[float(a),float(b)] for a,b in result['intervalos_J']])


def verify_catalog(rules, output):
    """Comprueba los conteos efectivos en todas las filas y todos los L."""
    checked = []
    for i,(file,rows) in enumerate(rules.groupby('archivo',sort=True),1):
        df=pd.read_csv(file,usecols=['reference_rule','r','L','effective_birth','effective_survival'],
                       dtype={'effective_birth':str,'effective_survival':str})
        distinct=df.drop_duplicates()
        joined=distinct.merge(rows[['reference_rule','r','effective_birth','effective_survival']],
            on=['reference_rule','r'],suffixes=('_actual','_catalogo'),validate='many_to_one',how='left')
        for col in ['effective_birth','effective_survival']:
            if not joined[col+'_actual'].eq(joined[col+'_catalogo']).all():
                raise ValueError(f'Regla efectiva inconsistente: {file}')
        if distinct.duplicated(['reference_rule','r','L']).any():
            raise ValueError(f'Más de una regla efectiva por L/radio: {file}')
        stat=Path(file).stat()
        checked.append(dict(archivo=file,filas=len(df),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
        if i%200 == 0:
            print(f'Verificación de reglas efectivas: {i} archivos',flush=True)
    pd.DataFrame(checked).to_csv(output/'verificacion_reglas_efectivas.csv',index=False)


def mean_field(rules, out, decimals, workers=1):
    cache = out/'campo_medio_cache.jsonl'
    saved = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            row = json.loads(line)
            saved[tuple(row['key'])] = row
    prepared = []
    for rule in rules.itertuples():
        r = int(rule.r)
        if rule.kind != 'moore' or int(rule.z) != (2*r+1)**2-1:
            raise ValueError('Se requiere vecindad de Moore')
        a,b = bounds(rule.effective_birth)
        c,d = bounds(rule.effective_survival)
        prepared.append((rule.reference_rule, (a,b,c,d,r,decimals)))
    pending = sorted({key for _,key in prepared} - saved.keys())
    print(f'Campo medio: {len(pending)} cálculos pendientes; {workers} procesos', flush=True)
    with cache.open('a') as f, ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(compute_rule,key) for key in pending]
        try:
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                saved[tuple(row['key'])] = row
                f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush()
                if i % 100 == 0:
                    print(f'Campo medio: {i}/{len(pending)} pendientes completados', flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            if hasattr(pool, 'terminate_workers'):
                pool.terminate_workers()
            raise
    records = []
    for name,key in prepared:
        a,b,c,d,r,_ = key
        row = saved[key].copy()
        row.pop('key')
        uncertain = row['clasificacion'] == 'Caso degenerado o precisión insuficiente'
        left = row['A_mf'] is not None
        right = row['U_mf'] is not None and row['U_mf'] < 1
        row.update(reference_rule=name, r=r, a=a,b=b,c=c,d=d,
            categoria_mf='no_resuelto' if uncertain else category(left,right),
            izquierdo_mf=left, derecho_mf=right,
            comparable_certificado=(not uncertain and row['clasificacion'] != 'Contacto tangencial'
                                    and (not left or row['J_invariante'] is True)))
        records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(out/'campo_medio.csv', index=False)
    return frame


def simulations(positive_path, summaries):
    data = pd.read_csv(positive_path)
    left = data.n_densidades_positivas.gt(0) & ~data.toca_limite_inferior
    right = data.n_densidades_positivas.gt(0) & ~data.toca_limite_superior
    data['categoria_ac'] = [category(a,b) for a,b in zip(left,right)]
    data['A_ac'] = data.umbral_izquierdo.where(left)
    data['U_ac'] = data.umbral_derecho.where(right)
    data['criterio'] = 'P_positivo'
    data['multiple'] = data.n_bloques_positivos.gt(1)
    frames = [data]
    for condition, path in summaries:
        q = pd.read_csv(path)
        q = q.rename(columns={'category':'categoria_ac', 'A50':'A_ac', 'U50':'U_ac', 'multiple_crossings':'multiple'})
        q['condicion'] = condition
        q['criterio'] = 'P_50'
        frames.append(q)
    columns = ['reference_rule','L','r','condicion','criterio','categoria_ac','A_ac','U_ac','multiple',
               'n_densidades_positivas','n_bloques_positivos','toca_limite_inferior','toca_limite_superior']
    return pd.concat([f.reindex(columns=columns) for f in frames], ignore_index=True)


def tables(joined, out):
    keys = ['criterio','condicion','L','r']
    counts, differences = [], []
    for identity, group in joined.groupby(keys):
        for selection in ['todos_segun_codigo','invariancia_verificada']:
            valid = group.categoria_mf.isin(CATEGORIES)
            if selection == 'invariancia_verificada':
                valid &= group.comparable_certificado
            sub = group[valid]
            meta = dict(zip(keys, identity), seleccion=selection, n_total=len(group), n_incluidos=len(sub), n_excluidos=int((~valid).sum()))
            matrix = pd.crosstab(sub.categoria_mf, sub.categoria_ac).reindex(index=CATEGORIES,columns=CATEGORIES,fill_value=0)
            for cm in CATEGORIES:
                counts.append(dict(meta, campo_medio=cm, **{ac:int(matrix.loc[cm,ac]) for ac in CATEGORIES}))
            for side, col, exists in [('izquierdo','A','izquierdo_mf'),('derecho','U','derecho_mf')]:
                paired = sub[sub[exists] & sub[f'{col}_ac'].notna() & sub[f'{col}_mf'].notna()]
                delta = paired[f'{col}_ac']-paired[f'{col}_mf']
                differences.append(dict(meta, lado=side, n_pares=len(delta),
                    media_diferencia=delta.mean(), media_absoluta=delta.abs().mean(),
                    mediana_diferencia=delta.median(), desviacion_estandar=delta.std(),
                    rmse=np.sqrt((delta**2).mean()), pares_multiventana_ac=int(paired.multiple.sum())))
    counts = pd.DataFrame(counts); differences = pd.DataFrame(differences)
    counts.to_csv(out/'tablas_doble_entrada.csv', index=False)
    differences.to_csv(out/'diferencias_umbrales.csv', index=False)
    return counts, differences


def markdown_table(frame):
    columns = list(frame.columns)
    def fmt(v):
        if pd.isna(v): return '—'
        return f'{v:.6f}' if isinstance(v, float) else str(v)
    return '\n'.join(['| '+' | '.join(map(str,columns))+' |', '| '+' | '.join(['---']*len(columns))+' |'] + ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def report_by_radius(counts, out):
    """Una matriz por radio/condición, con todos los L dentro de cada celda."""
    labels = dict(solo_izquierdo='Solo izquierdo', solo_derecho='Solo derecho',
                  ambos='Ambos', ninguno='Ninguno')
    principal = counts[(counts.criterio == 'P_positivo') &
                       (counts.seleccion == 'todos_segun_codigo')]
    lines = ['# Tablas por radio: campo medio frente a simulación', '',
             'Filas: campo medio. Columnas: simulación. Cada celda desglosa el número '
             'de reglas por tamaño L. Criterio de simulación: P empírica > 0. '
             'Se conserva la clasificación del código aportado.', '',
             'Cada tamaño es un experimento separado: los conteos entre L no se suman. '
             'Los extremos derechos sin invariancia verificada son candidatos. '
             'El código busca el extremo derecho solo después de detectar el izquierdo; '
             'la fila «Solo derecho» refleja esa limitación.', '']
    for condition in ['sin_fragmentacion', 'con_fragmentacion']:
        subset = principal[principal.condicion == condition]
        lines += [f'## {condition.replace("_", " ").capitalize()}', '']
        for radius, group in subset.groupby('r', sort=True):
            sizes = sorted(group.L.unique())
            if group.duplicated(['L', 'campo_medio']).any() or len(group) != 4*len(sizes):
                raise ValueError('Matriz incompleta o duplicada')
            lookup = group.set_index(['L', 'campo_medio'])
            rows = []
            for cm in CATEGORIES:
                row = {'Campo medio / Simulación': labels[cm]}
                for ac in CATEGORIES:
                    row[labels[ac]] = '<br>'.join(
                        f'L={size}: {int(lookup.loc[(size, cm), ac])}' for size in sizes)
                rows.append(row)
            exclusions = group.groupby('L').n_excluidos.first()
            lines += [f'### Radio {radius}', '', markdown_table(pd.DataFrame(rows)), '',
                      'Reglas incluidas por L: ' + '; '.join(
                          f'{size}: {int(lookup.loc[(size, CATEGORIES[0]), "n_incluidos"])}'
                          for size in sizes) + '.', '']
            if exclusions.any():
                lines += ['Excluidas por indeterminación: ' + '; '.join(
                    f'L={size}: {int(exclusions.loc[size])}' for size in sizes) + '.', '']
    (out/'TABLAS_POR_RADIO.md').write_text('\n'.join(lines), encoding='utf-8')


def report(mf, joined, counts, diffs, out):
    report_by_radius(counts, out)
    lines = ['# Campo medio frente a simulaciones de autómatas celulares', '',
        '[Ver una tabla por radio con todos los tamaños L dentro de cada celda](TABLAS_POR_RADIO.md).', '',
        'Comparación principal: extremos con alguna réplica persistente (P empírica > 0). '
        'Cada tabla compara reglas para un único L, radio y condición; no son conteos de reglas independientes sumables entre experimentos.', '',
        'Las filas son campo medio y las columnas simulación. La clasificación principal sigue los extremos '
        'devueltos por el código aportado, incluso cuando J no es invariante: en esos casos el extremo derecho es candidato, '
        'no un umbral de persistencia certificado. Los CSV incluyen además tablas restringidas a casos con invariancia verificada. '
        'Los casos de precisión insuficiente se excluyen y se contabilizan explícitamente.', '',
        'En campo medio, U=1 es un extremo del dominio y no un umbral derecho interior. '
        'El código solo busca el extremo derecho después de encontrar un umbral izquierdo; '
        'la ausencia de casos solo_derecho en campo medio responde a ese alcance, no a una búsqueda independiente de todas las cuencas.', '',
        'En simulación, tocar 0,01 o 0,99 no cuenta como transición interior. «Ninguno» significa sin umbrales interiores detectados: '
        'puede incluir persistencia en todo el rango o ausencia de persistencia. Los extremos pueden abarcar huecos. '
        'Se conservan los cruces P=0,5 en los CSV como comparación secundaria.', '',
        'Diferencia = umbral de simulación − umbral de campo medio, solo cuando ambos métodos presentan ese umbral. '
        'Valores positivos indican un umbral mayor en simulación. Se informa también el error absoluto medio para evitar cancelación de signos. '
        'Las simulaciones tienen 50 réplicas, densidades 0,01–0,99 cada 0,02 y horizonte de 400 pasos; '
        'persistencia significa densidad media en los últimos 50 pasos >0,01. No equivale a supervivencia asintótica.', '',
        'La referencia de campo medio es homogénea, sin barreras ni dependencia de L; la comparación con fragmentación '
        'mide también los efectos espaciales omitidos por esa aproximación.', '',
        '## Diagnóstico del análisis polinómico', '',
        markdown_table(mf.groupby(['r','clasificacion'],dropna=False).size().rename('reglas').reset_index()), '']
    principal = counts[(counts.criterio=='P_positivo') & (counts.seleccion=='todos_segun_codigo')]
    for (condition,L,r), block in principal.groupby(['condicion','L','r']):
        lines += [f'## {condition}; L={L}; radio={r}', '',
            f'Reglas incluidas: {block.n_incluidos.iloc[0]}; excluidas por indeterminación: {block.n_excluidos.iloc[0]}.', '',
            markdown_table(block[['campo_medio',*CATEGORIES]]), '']
        ds = diffs[(diffs.criterio=='P_positivo') & (diffs.seleccion=='todos_segun_codigo') & (diffs.condicion==condition) & (diffs.L==L) & (diffs.r==r)]
        lines += [markdown_table(ds[['lado','n_pares','media_diferencia','media_absoluta']]), '']
    (out/'RESUMEN.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir',type=Path,default=Path('resultados_1620'))
    p.add_argument('--positive',type=Path,default=Path('umbrales_persistencia_positiva/por_regla_L_radio_condicion.csv'))
    p.add_argument('--out-dir',type=Path,default=Path('comparacion_campo_medio_ac'))
    p.add_argument('--decimales',type=int,default=12)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--verify-catalog',action='store_true',help='Verifica los conteos efectivos en todas las filas de los CSV originales.')
    args=p.parse_args()
    if args.workers < 1 or args.decimales < 1:
        p.error('workers y decimales deben ser positivos')
    args.out_dir.mkdir(exist_ok=True,parents=True)
    path=args.out_dir/'catalogo_reglas.csv'
    rules=pd.read_csv(path,dtype={'effective_birth':str,'effective_survival':str}) if path.exists() else catalog(args.results_dir,path)
    if args.verify_catalog:
        verify_catalog(rules,args.out_dir)
    mf=mean_field(rules,args.out_dir,args.decimales,args.workers)
    sim=simulations(args.positive,[('sin_fragmentacion','resumen_1620/clasificacion_por_regla.csv'),('con_fragmentacion','resumen_1620_barrera/clasificacion_por_regla.csv')])
    if sim.duplicated(['reference_rule','L','r','condicion','criterio']).any():
        raise ValueError('Simulaciones duplicadas')
    joined=sim.merge(mf,on=['reference_rule','r'],validate='many_to_one',how='left',indicator=True)
    if not joined['_merge'].eq('both').all(): raise ValueError('Reglas sin análisis de campo medio')
    joined=joined.drop(columns='_merge')
    for col in ['A','U']:
        joined[f'diferencia_{col}']= (joined[f'{col}_ac']-joined[f'{col}_mf']).where(joined['izquierdo_mf' if col=='A' else 'derecho_mf'])
    joined.to_csv(args.out_dir/'comparacion_por_regla.csv',index=False)
    counts,diffs=tables(joined,args.out_dir)
    report(mf,joined,counts,diffs,args.out_dir)
    sources=[Path('allee_sturm.py'),Path('compare_mean_field_ac.py'),path,args.positive,
             Path('resumen_1620/clasificacion_por_regla.csv'),
             Path('resumen_1620_barrera/clasificacion_por_regla.csv')]
    metadata=dict(decimales=args.decimales,reglas_por_radio=mf.groupby('r').size().to_dict(),
        diferencia='simulacion - campo_medio; solo pares con umbral presente en ambos',
        principal='P empirica > 0; limites del rango muestreado excluidos como transiciones',
        campo_medio='Codigo del usuario; U es extremo de J, candidato si J no es invariante',
        catalogo='Conteos efectivos guardados en los CSV originales, no recalculados con el escalado actual',
        fuentes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (args.out_dir/'metodologia.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(f'Completado: {len(mf)} reglas/radio; {len(joined)} comparaciones. {args.out_dir}/RESUMEN.md',flush=True)


if __name__=='__main__':
    main()
