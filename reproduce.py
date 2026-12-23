"""Run the paper workflow from sources only; all paths are relative to this folder."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PARTITIONS = [('base', '50,75,100'), ('extension', '10,20,30,40')]
CONDITIONS = [('sin', 'none'), ('con', 'vertical')]
STAGES = ('simulate', 'prepare', 'models', 'mean-field', 'figures', 'tables')


def commands(stage, workers=4, resume=False):
    if stage == 'simulate':
        for partition, sizes in PARTITIONS:
            for short, fragmentation in CONDITIONS:
                destination = f'raw/{partition}_{short}'
                command = ['run_all_rules.py', '--consecutive', '--L', sizes,
                           '--r', '1,2,3', '--replicates', '50', '--steps', '400',
                           '--tail', '50', '--eps', '0.01', '--rho-min', '0.01',
                           '--rho-max', '0.99', '--rho-step', '0.02',
                           '--boundary', 'zero', '--seed', '12345',
                           '--fragmentation', fragmentation, '--out-dir', destination]
                if resume and (ROOT / destination / 'parameters.json').exists():
                    command.append('--resume')
                yield command
    elif stage == 'prepare':
        yield ['prepare_data.py']
        yield ['summarize_positive_thresholds.py']
        yield ['prepare_model_inputs.py']
    elif stage == 'models':
        yield ['plot_importance_all_radii.py']
        yield ['plot_threshold_univariate_bands.py']
    elif stage == 'mean-field':
        yield ['compare_mean_field_ac.py', '--workers', str(workers)]
    elif stage == 'figures':
        yield ['plot_paper_life.py']
        yield ['plot_importance_combined.py']
    elif stage == 'tables':
        yield ['export_paper_tables.py']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['all', *STAGES])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='Resume completed simulation rule files.')
    parser.add_argument('--dry-run', action='store_true', help='Print commands only; create no results.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    for stage in STAGES if args.stage == 'all' else [args.stage]:
        for command in commands(stage, args.workers, args.resume):
            full = [sys.executable, '-B', '-u', *command]
            print(f'[{stage}] {shlex.join(full)}', flush=True)
            if not args.dry_run:
                subprocess.run(full, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
