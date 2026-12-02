"""
F3  Training dynamics on MUTAG for SQUID, control, GIN and the egoQGNN reimplementation.
Line = mean over all runs (seeds x folds) still training at that epoch, band = 16th-84th percentile of those runs
(the +/- 1 sigma range of a normal distribution; mean +/- std is not used because a few diverging runs make it negative).
Loss panels use a log axis.
Curves come from the .npz written by each run (field curves_file of the result files used in T1).
"""
import os

import numpy as np

import common as C

MODELS = ['qgnn', 'control', 'gin', 'egoqgnn', 'egoqgnn_onehot']
PANELS = [('train_losses', 'Training loss'), ('val_losses', 'Validation loss'), ('train_accs', 'Training accuracy'), ('val_accs', 'Validation accuracy')]
MIN_RUNS = 10       # the mean is drawn only where at least this many runs are still training


def main():
    plt = C.setup_mpl()
    cells = C.load()['cells']
    fig, axes = plt.subplots(2, 2, figsize=(C.COL_W, 3.25), sharex=True)
    manifest, pending = [], []
    for m in MODELS:
        ent = cells.get(('mutag', m, 'shared'), {})
        curves, missing, files = {k: [] for k, _ in PANELS}, 0, []
        for s in sorted(ent):
            for cf in ent[s]['curves']:
                p = os.path.normpath(os.path.join(C.ROOT, 'src', cf)) if cf else None
                if not p or not os.path.exists(p):
                    missing += 1
                    continue
                z = np.load(p, allow_pickle=True); files.append(C.rel(p))
                for k, _ in PANELS:
                    a = np.full(50, np.nan); v = np.asarray(z[k], dtype=float)[:50]; a[:len(v)] = v
                    curves[k].append(a)
        n = len(files)
        if missing:
            pending.append('%s: %d curve files missing' % (C.LABEL[m], missing))
        manifest.append(dict(item='F3', model=m, n_runs=n, seeds=sorted(ent), files=files,
                             summaries=sorted({C.rel(e['file']) for e in ent.values()})))
        if not n:
            pending.append('%s: no curve files' % C.LABEL[m]); continue
        x = np.arange(1, 51)
        for ax, (k, _) in zip(axes.ravel(), PANELS):
            a = np.array(curves[k]); cnt = np.sum(~np.isnan(a), axis=0); ok = cnt >= MIN_RUNS
            if k.endswith('accs'):
                a = a * 100
            mu = np.nanmean(a, axis=0); lo, hi = np.nanpercentile(a, [16, 84], axis=0)
            ax.plot(x[ok], mu[ok], color=C.COLOR[m], label='%s' % C.SHORT[m])
            ax.fill_between(x[ok], lo[ok], hi[ok], color=C.COLOR[m], alpha=0.18, linewidth=0)
    for ax, (k, title) in zip(axes.ravel(), PANELS):
        ax.set_title(title.replace('accuracy', 'acc.') + (' (%)' if k.endswith('accs') else ''), pad=2); ax.grid(linewidth=0.3, alpha=0.5)
        if k.endswith('losses'):
            ax.set_yscale('log')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel('Epoch')
    fig.tight_layout(h_pad=0.5, w_pad=0.6, rect=(0, 0, 1, 0.84))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.5)
    out = os.path.join(C.FIG, 'F3_training_dynamics.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F3', manifest)
    C.save_pending('F3', 'partial' if pending else 'complete', pending,
                   notes=['line = mean, band = 16th-84th percentile over runs (seeds x folds), not over the folds of one seed; log axis for the loss',
                          'runs stopped early drop out of the mean after their last epoch; drawn while >= %d runs remain' % MIN_RUNS])


if __name__ == '__main__':
    main()
