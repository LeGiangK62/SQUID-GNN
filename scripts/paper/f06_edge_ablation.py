"""
F6  Edge / node-feature ablation of SQUID on OGBG-MolBACE and OGBG-MolBBBP (job F, 10 seeds, official scaffold split).
Cells: node features {all 9 OGB atom features / degree, is_aromatic, is_in_ring removed (columns 2, 7, 8)}
     x edge attributes {real bond features / constant (--no_Edge: the edge qubit stays in |0>)}.
Bar = mean test ROC-AUC over the seeds, error bar = std over seeds (ddof=1), dots = seeds.
Caption note: the reduced node features still contain hybridisation and the hydrogen count (and atomic number,
chirality, formal charge, radical electrons), which carry part of the bond information.
'all features, real edges' is the T2 run (untagged; reproduced exactly with 4 CPU threads, results/log/F_threadcheck.md);
the other three cells are tagged 'f6' and store num_threads = 4.
"""
import glob
import json
import os

import numpy as np

import common as C

DATASETS = (('ogbg-molbace', 'MolBACE'), ('ogbg-molbbbp', 'MolBBBP'))
CELLS = (('full_real', 'all\nreal'), ('full_const', 'all\nconst.'), ('drop_real', 'reduced\nreal'), ('drop_const', 'reduced\nconst.'))
SEEDS = tuple(range(10))
SHARED = dict(new_agg=True, no_pad=True, norm='batch', graphlet_size=5, epochs=50, lr=0.005, batch_size=32, hidden_channels=64,
              num_gnn_layers=3, num_ent_layers=1, patience=30, step_size=10, gamma=0.9, train_subset=None, num_seeds=1)


def cell_of(c):
    if any(c.get(k) != v for k, v in SHARED.items()):
        return None
    drop = c.get('drop_atom_feats')
    if drop not in (None, [2, 7, 8]):
        return None
    name = ('drop' if drop else 'full') + ('_const' if c.get('no_Edge') else '_real')
    if name == 'full_real':
        return name if not c.get('tag') else None
    return name if c.get('tag') == 'f6' and c.get('num_threads') == 4 else None


def load():
    db, dup = {}, []
    for ds, _ in DATASETS:
        for p in sorted(glob.glob(os.path.join(C.SUM, ds + '_qgnn_bench_*.json'))):
            if p.endswith('_OLD.json'):
                continue
            d = json.load(open(p))
            cell = cell_of(d.get('config') or {})
            if cell is None or d.get('n_runs') != 1:
                continue
            key = (ds, cell, d['config']['seed'])
            if key in db:
                dup.append('%s %s seed %d: more than one file, newest used' % key)
                if d.get('timestamp', '') < db[key][1].get('timestamp', ''):
                    continue
            db[key] = (p, d)
    return db, dup


def main():
    plt = C.setup_mpl()
    db, notes = load()
    pending, manifest = [], []
    n_new = sum(1 for (ds, cell, s) in db if cell != 'full_real')
    if n_new == 0:
        C.save_manifest('F6', [])
        C.save_pending('F6', 'no data', ['job F has no finished run yet (scripts/runs/run_F_edge_ablation.sh: 3 new cells x 2 datasets x 10 seeds; '
                                         'running)'], notes=['Edge ablation on MolBACE / MolBBBP'])
        return
    fig, axes = plt.subplots(1, 2, figsize=(C.TEXT_W, 2.4), sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        for i, (cell, lab) in enumerate(CELLS):
            got = {s: db[(ds, cell, s)] for s in SEEDS if (ds, cell, s) in db}
            miss = [s for s in SEEDS if s not in got]
            if miss:
                pending.append('%s %s: seeds %s not finished' % (title, cell, ', '.join(map(str, miss))))
            if not got:
                ax.text(i, 0.55, '--', ha='center'); continue
            v = np.array([d['test_rocauc_mean'] for _, d in got.values()])
            nc = int(np.sum(v == 0.5))
            if nc:
                notes.append('%s %s: %d of %d seeds collapsed (ROC-AUC exactly 0.5), kept in the mean' % (title, cell, nc, len(v)))
            color = C.COLOR['qgnn'] if cell.endswith('real') else '#999999'
            ax.bar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None, width=0.62, color=color, alpha=0.55 if cell.startswith('drop') else 0.9,
                   error_kw=dict(linewidth=0.8, capsize=2), linewidth=0)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, s=5, color='black', zorder=3, linewidths=0)
            ax.text(i, 0.31, '%.3f' % v.mean() + ('\n[c=%d]' % nc if nc else ''), ha='center', va='bottom', fontsize=8)
            manifest.append(dict(item='F6', dataset=ds, cell=cell, mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else None,
                                 n_seeds=len(v), collapsed=nc, files=[C.rel(p) for p, _ in got.values()]))
        ax.set_xticks(range(len(CELLS))); ax.set_xticklabels([l for _, l in CELLS]); ax.set_title(title)
        ax.set_ylim(0.3, 1.0); ax.axhline(0.5, color='black', linewidth=0.5, linestyle=':')
        ax.grid(axis='y', linewidth=0.3, alpha=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('Test ROC-AUC')
    fig.text(0.5, -0.02, 'Node features (all / reduced)   and   edge attributes (real / constant)', ha='center', fontsize=8)
    fig.tight_layout(w_pad=1.0)
    out = os.path.join(C.FIG, 'F6_edge_ablation.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F6', manifest)
    C.save_pending('F6', 'partial' if pending else 'complete', pending, notes=notes + [
        'caption: the reduced node features keep hybridisation and the hydrogen count (removed: degree, is_aromatic, is_in_ring)',
        "constant edge attributes = --no_Edge; 'all, real' is the T2 run, reused because 4 threads reproduce it exactly"])


if __name__ == '__main__':
    main()
