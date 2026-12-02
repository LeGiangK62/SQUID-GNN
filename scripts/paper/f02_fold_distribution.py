"""F2  Distribution of per-fold test accuracy per model: MUTAG, PROTEINS, REDDIT-B (constant feature), REDDIT-B (degree)."""
import os

import numpy as np

import common as C

COLS = ['mutag', 'proteins', 'reddit_const', 'reddit_deg']


def main():
    plt = C.setup_mpl()
    cells = C.load()['cells']
    fig, axes = plt.subplots(1, len(COLS), figsize=(C.TEXT_W, 2.25), sharey=False)
    manifest, pending = [], []
    rng = np.random.RandomState(0)
    for ax, col in zip(axes, COLS):
        data, files = [], []
        for m in C.MODELS:
            ent = cells.get((col, m, 'shared'), {})
            v = np.concatenate([ent[s]['vals'] for s in sorted(ent)]) * 100 if ent else np.array([])
            data.append(v)
            manifest.append(dict(item='F2', panel=col, model=m, seeds=sorted(ent), n_points=int(len(v)),
                                 files=sorted({C.rel(e['file']) for e in ent.values()})))
            if not len(v):
                pending.append('%s / %s: no data' % (C.COLUMNS[col]['title'], C.LABEL[m]))
        pos = np.arange(len(C.MODELS))
        bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, widths=0.6, patch_artist=True,
                        showfliers=False, medianprops=dict(color='white', linewidth=1.0), whiskerprops=dict(linewidth=0.6),
                        capprops=dict(linewidth=0.6), boxprops=dict(linewidth=0.6))
        for patch, m in zip(bp['boxes'], C.MODELS):
            patch.set_facecolor(C.COLOR[m]); patch.set_alpha(0.75); patch.set_edgecolor('black')
        for i, (d, m) in enumerate(zip(data, C.MODELS)):
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(d)), d, s=2.2, color='black', alpha=0.35, linewidths=0, zorder=3)
        n_seeds = len(cells.get((col, 'qgnn', 'shared'), {}))
        ax.set_title('%s\n%d seeds $\\times$ 10 folds' % (C.COLUMNS[col]['title'], n_seeds))
        ax.set_xticks(pos); ax.set_xticklabels([C.SHORT[m] for m in C.MODELS], rotation=60, ha='right')
        ax.grid(axis='y', linewidth=0.3, alpha=0.5); ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('Test accuracy per fold (%)')
    fig.tight_layout(w_pad=0.6)
    out = os.path.join(C.FIG, 'F2_fold_distribution.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F2', manifest)
    C.save_pending('F2', 'partial' if pending else 'complete', pending,
                   notes=['shared-hyperparameter runs only; box = quartiles, whiskers = 1.5 IQR, dots = every fold of every seed'])


if __name__ == '__main__':
    main()
