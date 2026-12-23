"""Barrido PyCUDA sin campo medio; un CSV por regla, escalados reutilizados."""
import argparse
import csv
import json
import fcntl
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np

from ca_model import BSRule, consecutive_sets, neighborhood_size, scale_rule_probability
from fragmentation import barrier_columns


def load_rules(args):
    if args.consecutive:
        return [BSRule(b, s) for b in consecutive_sets(8) if 0 not in b
                for s in consecutive_sets(8)]
    with open(args.rules_csv, newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    rules = [BSRule(frozenset(int(k) for k in row['birth'].split(',') if k.strip()),
                    frozenset(int(k) for k in row['survival'].split(',') if k.strip()))
             for row in rows]
    if not rules or any(not (rule.birth | rule.survival) <= set(range(9)) for rule in rules):
        raise ValueError('El CSV debe contener reglas con conteos entre 0 y 8.')
    return list(dict.fromkeys(rules))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--consecutive', action='store_true',
                        help='1620 reglas: B intervalo en 1..8; S intervalo en 0..8; ambos no vacíos.')
    source.add_argument('--rules-csv', help='CSV con columnas birth y survival separadas por comas.')
    parser.add_argument('--L', default='50,75,100')
    parser.add_argument('--r', default='1,2,3')
    parser.add_argument('--replicates', type=int, default=50)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--tail', type=int, default=50)
    parser.add_argument('--eps', type=float, default=.01)
    parser.add_argument('--rho-min', type=float, default=.01)
    parser.add_argument('--rho-max', type=float, default=.99)
    parser.add_argument('--rho-step', type=float, default=.02)
    parser.add_argument('--boundary', choices=['zero', 'periodic'], default='zero')
    parser.add_argument('--fragmentation', choices=['none', 'vertical', 'vertical_thirds'], default='none',
                        help='vertical: muro central; vertical_thirds: muros en L//3 y (2*L)//3. '
                             'Crecen simultáneamente una fila por paso, con borde cero.')
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--out-dir', default='results_all_rules')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Retoma una carpeta existente con los mismos parámetros.')
    args = parser.parse_args()
    sizes = [int(x) for x in args.L.split(',')]
    radii = [int(x) for x in args.r.split(',')]
    try:
        walls_by_size = {L: barrier_columns(L, args.fragmentation) for L in sizes}
    except ValueError as exc:
        parser.error(str(exc))
    if args.fragmentation != 'none' and args.boundary != 'zero':
        parser.error('Las barreras verticales requieren --boundary zero.')
    if (min(sizes + radii) < 1 or args.replicates < 1 or args.steps < 0 or
            args.tail < 1 or args.rho_step <= 0 or not 0 <= args.rho_min <= args.rho_max <= 1):
        parser.error('Tamaños, radios, réplicas, tail y rho-step positivos; steps >= 0; 0 <= rho-min <= rho-max <= 1.')
    densities = np.arange(args.rho_min, args.rho_max + 1e-12, args.rho_step)
    rules = load_rules(args)
    batches = len(rules) * len(sizes) * len(radii) * len(densities)
    print(f'{len(rules)} reglas; {batches} lotes; {batches * args.replicates} simulaciones.', flush=True)
    if args.dry_run:
        return
    from ca_pycuda import simulate_batch_gpu, gpu_info
    info = gpu_info()
    destination = Path(args.out_dir)
    destination.mkdir(parents=True, exist_ok=args.resume)
    lock = (destination / '.run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    metadata_path = destination / 'parameters.json'
    if args.resume:
        previous = json.loads(metadata_path.read_text())
        for key, value in vars(args).items():
            if key not in {'resume', 'dry_run', 'out_dir'} and previous['arguments'].get(key) != value:
                raise ValueError(f'No se puede reanudar: parámetro diferente {key}')
        if previous['rule_count'] != len(rules):
            raise ValueError('La cantidad de reglas cambió')
    else:
        metadata_path.write_text(
            json.dumps({'arguments': vars(args), 'gpu': info, 'rule_count': len(rules),
                        'fragmentation_backend': ('precomputed_neighbors_then_strips_v2'
                                                  if args.fragmentation == 'vertical_thirds'
                                                  else 'direct'),
                        'barriers': {'columns_by_L': walls_by_size,
                                     'height': 'min(t,L), desde t=1, simultánea para todos los muros',
                                     'positions': 'x=k entre columnas k-1 y k (índices desde cero)',
                                     'tip_contact_allowed': True}}, indent=2),
            encoding='utf-8')
    print(info, flush=True)
    rng = np.random.default_rng(args.seed)
    started = perf_counter()
    recent_rule_seconds = deque(maxlen=20)
    metrics = ['survived', 'rho_final_mean', 'rho_final_sd', 'rho_min', 'rho_max', 'rho0_realized']
    for index, rule in enumerate(rules, 1):
        path = destination / f'rule_{index:04d}.csv'
        if args.resume and path.exists():
            from extend_experiments import read_rows, validate_rows
            _, existing = read_rows(path)
            validate_rows(existing, set(sizes), vars(args), rule.name)
            rng.integers(0, 2**32 - 1, size=len(sizes)*len(radii)*len(densities))
            print(f'{index}/{len(rules)} ya completo: {path}', flush=True)
            continue
        # La regla original se conserva exactamente cuando z=8.
        rule_started = perf_counter()
        effective = {r: (rule if r == 1 else scale_rule_probability(rule, 8, neighborhood_size(r)))
                     for r in radii}
        temporary = path.with_suffix('.csv.partial')
        with temporary.open('w', newline='', encoding='utf-8') as output:
            writer = None
            for L in sizes:
                for r in radii:
                    scaled = effective[r]
                    z = neighborhood_size(r)
                    for rho in densities:
                        seed = int(rng.integers(0, 2**32 - 1))
                        result = simulate_batch_gpu(L, scaled, float(rho), args.steps,
                                                    args.replicates, radius=r, boundary=args.boundary,
                                                    seed=seed, tail=args.tail, eps=args.eps,
                                                    fragmentation=args.fragmentation)
                        common = dict(reference_rule=rule.name,
                                      reference_birth=','.join(map(str, sorted(rule.birth))),
                                      reference_survival=','.join(map(str, sorted(rule.survival))),
                                      z_reference=8, effective_rule=scaled.name,
                                      effective_birth=','.join(map(str, sorted(scaled.birth))),
                                      effective_survival=','.join(map(str, sorted(scaled.survival))),
                                      device='pycuda', L=L, r=r, kind='moore', boundary=args.boundary,
                                      fragmentation=args.fragmentation,
                                      fragmentation_backend=('precomputed_neighbors_then_strips_v2'
                                                             if args.fragmentation == 'vertical_thirds'
                                                             else 'direct'),
                                      z=z, eta=z/(L*L), **{'lambda': r/L},
                                      rho0_target=float(rho), seed=seed, init='bernoulli')
                        for rep in range(args.replicates):
                            row = dict(common, replicate=rep,
                                       **{key: result[key][rep].item() for key in metrics})
                            if writer is None:
                                writer = csv.DictWriter(output, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                        output.flush()
        temporary.replace(path)
        elapsed = perf_counter() - started
        rule_seconds = perf_counter() - rule_started
        recent_rule_seconds.append(rule_seconds)
        remaining = sum(recent_rule_seconds) / len(recent_rule_seconds) * (len(rules) - index)
        print(f'{index}/{len(rules)} {rule.name}: {elapsed/3600:.2f} h; '
              f'última regla {rule_seconds:.1f} s; restante estimado {remaining/3600:.2f} h '
              f'(últimas {len(recent_rule_seconds)} reglas calculadas); {path}', flush=True)
    lock.close()


if __name__ == '__main__':
    main()
