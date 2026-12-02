"""One bounded validation sweep on the saved MUTAG splits. Run ego_choose_readout.py first."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/egoqgnn_final'
SRC = ROOT / 'src'


def run(seed):
    args = [sys.executable, '-u', 'tune_baselines.py', '--seeds', str(seed), '--seed', str(seed),
            '--ego_readout', readout, '--ego_mapping', 'onehot', '--model', 'egoqgnn',
            '--tag', 'egoqgnn_final_onehot', '--dataset', 'MUTAG', '--split_mode', 'kfold',
            '--folds', '10', '--val_frac', '0.1', '--select_metric', 'acc', '--graphlet_size', '5',
            '--num_gnn_layers', '3', '--num_ent_layers', '1', '--hidden_channels', '64',
            '--batch_size', '32', '--step_size', '10', '--gamma', '0.9', '--patience', '30',
            '--lr', '0.005', '--epochs', '50', '--grid_lr', '0.005', '0.02', '0.05', '0.1',
            '--grid_epochs', '50', '200', '--device', 'cpu', '--num_threads', '4', '--save_model']
    with (OUT / f'seed{seed}.log').open('a') as f:
        print(shlex.join(args), file=f, flush=True)
        proc = subprocess.run(args, cwd=SRC, stdout=f, stderr=subprocess.STDOUT)
        print('exit', proc.returncode, file=f, flush=True)
    return proc.returncode


if __name__ == '__main__':
    readout = json.loads((OUT / 'readout.json').read_text())['chosen']
    os.environ.update(OMP_NUM_THREADS='4', OMP_WAIT_POLICY='PASSIVE', MPLCONFIGDIR='/tmp/ego-v3-mpl')
    if not all((ROOT/'results/splits'/f'mutag_kfold10_seed{s}_val0.1.json').is_file() for s in range(10)):
        raise SystemExit('Missing saved split')
    seeds = [int(s) for s in sys.argv[1:]] or list(range(10))
    with ThreadPoolExecutor(max_workers=10) as workers:
        codes = list(workers.map(run, seeds))
    sys.exit(int(any(codes)))
