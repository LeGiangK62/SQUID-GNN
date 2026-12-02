"""
T7  Trainable parameters per dataset for every model (quantum / classical split for SQUID), with the reduction of
SQUID relative to the median baseline and to the best-performing baseline of that dataset.

Counts come from the repository's own `--count_params` path (model built exactly as for training, no training run).
The source files are copied to a temporary directory first so that nothing is written under results/.
Cached in results/tables/cache/param_counts.json; delete that file (or pass --refresh) to recount.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import common as C

CACHE = os.path.join(C.CACHE, 'param_counts.json')
BASE = '--graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 --device cpu --count_params'
STAR = '--new_agg --no_pad --norm batch'
# column -> (script, dataset argument, extra arguments)
SPEC = {
    'mutag': ('main.py', 'MUTAG', '--split_mode kfold'), 'proteins': ('main.py', 'PROTEINS', '--split_mode kfold'),
    'reddit_const': ('main.py', 'REDDIT-BINARY', '--split_mode kfold'),
    'reddit_deg': ('main.py', 'REDDIT-BINARY', '--split_mode kfold --node_feat degree'),
    'molbace': ('main_bench.py', 'OGBG-MOLBACE', ''), 'molbbbp': ('main_bench.py', 'OGBG-MOLBBBP', ''),
    'molhiv_8k': ('main_bench.py', 'OGBG-MOLHIV', ''), 'zinc': ('main_bench.py', 'ZINC', ''),
    'cora_public': ('main_bench.py', 'CORA', ''), 'cornell': ('main_bench.py', 'CORNELL', ''),
    'texas': ('main_bench.py', 'TEXAS', ''), 'wisconsin': ('main_bench.py', 'WISCONSIN', ''),
    'chameleon': ('main_bench.py', 'CHAMELEON', ''), 'squirrel': ('main_bench.py', 'SQUIRREL', ''),
    'actor': ('main_bench.py', 'ACTOR', ''),
}
TITLE = dict({k: C.COLUMNS[k]['title'] for k in SPEC}, molhiv_8k='MolHIV', cora_public='Cora')


def count(ws, col, model):
    script, ds, extra = SPEC[col]
    cmd = [sys.executable, script, '--dataset', ds] + BASE.split() + extra.split() + ['--model', model]
    if model in ('qgnn', 'control'):
        cmd += STAR.split()
    out = subprocess.run(cmd, cwd=os.path.join(ws, 'src'), capture_output=True, text=True)
    t = re.search(r'Trainable parameters:\s*(\d+)', out.stdout)
    q = re.search(r'Quantum parameters:\s*(\d+)', out.stdout)
    if not t:
        return dict(error=(out.stderr or out.stdout)[-400:], cmd=' '.join(cmd[1:]))
    return dict(trainable=int(t.group(1)), quantum=int(q.group(1)), cmd=' '.join(cmd[1:]))


def collect(refresh=False):
    cache = {} if refresh or not os.path.exists(CACHE) else json.load(open(CACHE))
    todo = [(c, m) for c in SPEC for m in C.MODELS if '%s|%s' % (c, m) not in cache or 'error' in cache['%s|%s' % (c, m)]]
    if todo:
        ws = tempfile.mkdtemp(prefix='squid_params_')
        os.makedirs(os.path.join(ws, 'src')); os.makedirs(os.path.join(ws, 'results'))
        for f in os.listdir(os.path.join(C.ROOT, 'src')):
            if f.endswith('.py'):
                shutil.copy(os.path.join(C.ROOT, 'src', f), os.path.join(ws, 'src', f))
        os.symlink(os.path.join(C.ROOT, 'data'), os.path.join(ws, 'data'))
        env_threads = dict(os.environ, OMP_NUM_THREADS='1')
        os.environ.update(env_threads)
        with ThreadPoolExecutor(6) as ex:
            for (c, m), r in zip(todo, ex.map(lambda cm: count(ws, *cm), todo)):
                cache['%s|%s' % (c, m)] = r
        shutil.rmtree(ws, ignore_errors=True)
        json.dump(cache, open(CACHE, 'w'), indent=1, sort_keys=True)
    return cache


def main():
    cache = collect('--refresh' in sys.argv)
    import t06_circuit_cost as T6
    declared, effective, _ = T6.effective_weights()      # per PQC layer; the unused weight stays in the model
    cols = list(SPEC)
    header = ['Dataset'] + [C.SHORT[m] for m in C.MODELS[:1]] + ['quantum (declared)', 'quantum (effective)', 'classical'] + [C.SHORT[m] for m in C.MODELS[1:]] \
        + ['Median baseline', 'SQUID vs median', 'Best baseline', 'SQUID vs best']
    rows, pending, manifest = [], [], []
    baselines = ['gin', 'gcn', 'sage', 'gat', 'trans', 'hqgnn']
    for c in cols:
        g = {m: cache.get('%s|%s' % (c, m), {}) for m in C.MODELS}
        for m in C.MODELS:
            if 'trainable' not in g[m]:
                pending.append('%s / %s: count failed: %s' % (TITLE[c], C.LABEL[m], g[m].get('error', 'missing')[-150:]))
        n = {m: g[m].get('trainable') for m in C.MODELS}
        s = n['qgnn']
        med = float(np.median([n[m] for m in baselines if n[m]])) if any(n[m] for m in baselines) else None
        # best-performing baseline on this dataset from the shared-hyperparameter results
        sign = -1 if C.metric_of(c) == 'mae' else 1
        perf = {m: C.cell_stat(c, m) for m in baselines}
        perf = {m: v['mean'] * sign for m, v in perf.items() if v}
        best = max(perf, key=perf.get) if perf else None

        def red(x):
            return '--' if not (s and x) else ('%.1f\\%%' % (100 * (1 - s / x)), '%.1f%%' % (100 * (1 - s / x)))
        f = lambda v: '--' if v is None else '{:,}'.format(int(v))
        q = g['qgnn'].get('quantum')
        q_eff = None if q is None else q * effective // declared
        rows.append([TITLE[c], f(s), f(q), f(q_eff), f(s - q if s else None)]
                    + [f(n[m]) for m in C.MODELS[1:]]
                    + [f(med), red(med), '%s (%s)' % (C.SHORT[best], f(n[best])) if best else '--', red(n[best]) if best else '--'])
        manifest.append(dict(item='T7', column=c, counts=n, quantum=q, quantum_effective=q_eff, best_baseline=best,
                             source='src/main.py / src/main_bench.py --count_params (cache: %s)' % C.rel(CACHE),
                             commands={m: g[m].get('cmd') for m in C.MODELS},
                             best_from=C.cell_stat(c, best)['files'] if best else []))
    comment = ("Trainable parameters (sum of p.numel() over model.parameters() with requires_grad), from --count_params.\n"
               "SQUID is split into quantum (PQC weights of all layers) and classical parts. 'quantum (declared)' = weights registered in the\n"
               "model; 'quantum (effective)' = declared minus the one weight per entangling layer that no gate uses (inits[i,0]); that\n"
               "weight is trainable but has zero gradient. Totals and reductions use the declared count.\n"
               "Median baseline = median over GIN, GCN, GraphSAGE, GAT, Graph Transformer, HQGNN.\n"
               "Best baseline = baseline with the best mean test metric on that dataset (shared hyperparameters).\n"
               "'SQUID vs ...' = 1 - params(SQUID) / params(reference); negative = SQUID has more parameters.\n"
               "REDDIT-B, MolHIV and Cora each have one row per input feature set (parameter counts do not depend on the split or subset).")
    C.write_table('T7_parameters', header, rows, comment, caption='T7. Trainable parameters per dataset.',
                  align='l' + 'r' * (len(header) - 1), footnotes=[comment.replace('\n', ' ')])
    C.save_manifest('T7', manifest)
    C.save_pending('T7', 'partial' if pending else 'complete', pending)


if __name__ == '__main__':
    main()
