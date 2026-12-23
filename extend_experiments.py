"""Resume validation helpers extracted from the original extension script."""
import csv
import numpy as np

def read_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def validate_rows(rows, sizes, config, rule=None):
    radii = [int(x) for x in config['r'].split(',')]
    densities = np.arange(config['rho_min'], config['rho_max']+1e-12, config['rho_step'])
    expected = len(sizes)*len(radii)*len(densities)*config['replicates']
    if len(rows) != expected:
        raise ValueError(f'CSV incompleto: {len(rows)} filas; esperadas {expected}')
    rules = {row['reference_rule'] for row in rows}
    if len(rules) != 1 or (rule is not None and rules != {rule}):
        raise ValueError('Las reglas de los archivos no coinciden')
    density_keys = {round(float(x), 10) for x in densities}
    keys = set()
    for row in rows:
        key = (int(row['L']), int(row['r']), round(float(row['rho0_target']), 10), int(row['replicate']))
        if (key in keys or key[0] not in sizes or key[1] not in radii or
                key[2] not in density_keys or not 0 <= key[3] < config['replicates'] or
                row.get('fragmentation', 'none') != config.get('fragmentation', 'none') or
                row['boundary'] != config['boundary'] or row['survived'] not in {'0', '1'}):
            raise ValueError('Filas duplicadas o parámetros incompatibles')
        keys.add(key)
    return next(iter(rules))


