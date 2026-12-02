"""Run the ten MUTAG seeds, reusing completed tagged fold parts. Use the qgnn Python."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
OUT = ROOT / 'results' / 'egoqgnn_v3'
SUMMARY = ROOT / 'results' / 'summary'
TAG = 'egoqgnn_v3_alg3'
FLAGS = ('--dataset MUTAG --model egoqgnn --graphlet_size 5 --num_gnn_layers 3 --hidden_channels 64 '
         '--num_ent_layers 1 --split_mode kfold --folds 10 --val_frac 0.1 --results '
         '--epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9 --batch_size 32 '
         '--select_metric acc --device cpu --num_threads 4').split()


def run_seed(seed):
    with (OUT / f'seed{seed}.log').open('a') as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        return run_missing_folds(seed, log)


def run_missing_folds(seed, log):
    from main import build_parser, tu_config, write_tu_summary
    flags = FLAGS + ['--tag', TAG, '--seed', str(seed)]
    args = build_parser().parse_args(flags)
    _, digest = tu_config(args)
    base = f'mutag_egoqgnn_kfold_{digest}'
    if (SUMMARY / (base + '.json')).exists():
        return True

    def missing():
        return [fold for fold in range(10)
                if not (SUMMARY / 'parts' / f'{base}_fold{fold}.json').exists()]

    def invoke(folds):
        cmd = [sys.executable, '-u', 'main.py', *flags, '--fold_ids', *map(str, folds)]
        print(f"OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY', '(unset)')}", file=log)
        print(shlex.join(cmd), file=log, flush=True)
        result = subprocess.run(cmd, cwd=SRC, stdout=log, stderr=subprocess.STDOUT)
        print(f'process exit code {result.returncode}', file=log, flush=True)
        if result.returncode:
            with (OUT / f'seed{seed}_failures.jsonl').open('a') as f:
                print(json.dumps(dict(command=cmd, exit_code=result.returncode, log=f'seed{seed}.log')), file=f)

    pending = missing()
    if pending:
        invoke(pending)
        for fold in missing():  # a failed fold must not prevent any remaining folds
            invoke([fold])
    if not missing() and not (SUMMARY / (base + '.json')).exists():
        # Recover a process interrupted between its last atomic part and merge.
        parts = [json.loads((SUMMARY / 'parts' / f'{base}_fold{fold}.json').read_text())
                 for fold in range(10)]
        write_tu_summary(args, [p['summary'] for p in parts], 'cpu', max(p['timestamp'] for p in parts))
    return (SUMMARY / (base + '.json')).exists()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, choices=range(10), default=list(range(10)))
    options = parser.parse_args()
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/ego-v3-mpl')
    os.chdir(SRC)
    sys.path.insert(0, str(SRC))
    OUT.mkdir(exist_ok=True, parents=True)
    seeds = list(dict.fromkeys(options.seeds))
    for seed in seeds:
        if not (ROOT / 'results' / 'splits' / f'mutag_kfold10_seed{seed}_val0.1.json').is_file():
            raise SystemExit(f'Missing saved MUTAG split for seed {seed}')
    with ThreadPoolExecutor(max_workers=3) as workers:
        complete = list(workers.map(run_seed, seeds))
    sys.exit(0 if all(complete) else 1)
