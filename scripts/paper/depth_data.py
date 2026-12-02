"""
Loader of job E (scripts/runs/run_E_depth.sh, run_E_baselines.sh): MUTAG runs tagged 'depth'
(SQUID: graphlet size k x layers L, 4 CPU threads; GCN / GIN: layers L), 3 seeds, 10 folds each, with Dirichlet energy.
"""
import glob
import json
import os

import numpy as np

import common as C

SEEDS = (0, 1, 2)


def load():
    """{(model, k, L): {seed: (path, summary dict)}} of the complete (10-fold) runs tagged 'depth'."""
    out = {}
    for p in sorted(glob.glob(os.path.join(C.SUM, 'mutag_*_kfold_*.json'))):
        if p.endswith('_OLD.json'):
            continue
        d = json.load(open(p))
        c = d.get('config') or {}
        if c.get('tag') != 'depth' or d.get('n_runs') != 10:
            continue
        if d['model'] == 'qgnn' and c.get('num_threads') != 4:
            continue
        out.setdefault((d['model'], c['graphlet_size'], c['num_gnn_layers']), {})[c['seed']] = (p, d)
    return out


def acc(cell):
    """(mean, std over the per-seed means in %, n seeds) of one cell, or None."""
    if not cell:
        return None
    v = [100.0 * d['test_acc_mean'] for _, d in cell.values()]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')), len(v)


def diverged(cell):
    """Number of folds with a non-finite loss at the selected epoch."""
    n = 0
    for _, d in (cell or {}).values():
        n += sum(1 for r in d['runs'] if not all(np.isfinite(r.get(k, 0.0)) for k in ('train_loss', 'val_loss', 'test_loss')))
    return n


def rayleigh(cell, split='test'):
    """Mean over seeds and folds of E_l / ||X_l||^2, per layer index (0 = before the first layer), or None."""
    rows = [r['dirichlet'][split]['rayleigh'] for _, d in (cell or {}).values() for r in d['runs'] if r.get('dirichlet')]
    return np.mean(np.array(rows, dtype=float), axis=0) if rows else None


def missing(db, model, k, L):
    have = set(db.get((model, k, L), {}))
    return [s for s in SEEDS if s not in have]
