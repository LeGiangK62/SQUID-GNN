"""
F4  MUTAG, SQUID: test accuracy versus graphlet size k and number of layers L (job E, runs tagged 'depth').
Cell = mean over seeds of the 10-fold mean accuracy; second line = std over the seeds. A cell with fewer than 3 seeds
shows (n); a cell with no finished seed shows '--'.
"""
import os

import numpy as np

import common as C
import depth_data as D

KS, LS = (2, 3, 4, 5), (1, 2, 3, 4, 5)


def main():
    plt = C.setup_mpl()
    db = D.load()
    grid = np.full((len(KS), len(LS)), np.nan)
    text, pending, manifest, notes = {}, [], [], []
    for i, k in enumerate(KS):
        for j, L in enumerate(LS):
            cell = db.get(('qgnn', k, L))
            a = D.acc(cell)
            miss = D.missing(db, 'qgnn', k, L)
            if miss:
                pending.append('k=%d L=%d: seeds %s not finished' % (k, L, ', '.join(map(str, miss))))
            if a is None:
                text[(i, j)] = '--'; continue
            grid[i, j] = a[0]
            text[(i, j)] = '%.1f' % a[0] + ('\n$\\pm$%.1f' % a[1] if a[2] > 1 else '') + ('\n(n=%d)' % a[2] if a[2] < 3 else '')
            nd = D.diverged(cell)
            if nd:
                notes.append('k=%d L=%d: %d folds with a non-finite loss (kept in the mean)' % (k, L, nd))
            manifest.append(dict(item='F4', k=k, L=L, mean=a[0], std=a[1], n_seeds=a[2], files=[C.rel(p) for p, _ in cell.values()]))
    if not manifest:
        C.save_manifest('F4', []); C.save_pending('F4', 'no data', ['job E running: no (k, L) cell has a finished seed yet'], notes=['Heatmap accuracy vs k and L']); return
    fig, ax = plt.subplots(figsize=(C.COL_W, 2.6))
    im = ax.imshow(np.ma.masked_invalid(grid), cmap='cividis', aspect='auto')
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    for (i, j), t in text.items():
        dark = np.isnan(grid[i, j]) or (hi > lo and (grid[i, j] - lo) / (hi - lo) > 0.55)
        ax.text(j, i, t, ha='center', va='center', fontsize=7, color='black' if dark else 'white', linespacing=0.95)
    ax.set_xticks(range(len(LS))); ax.set_xticklabels(LS); ax.set_yticks(range(len(KS))); ax.set_yticklabels(KS)
    ax.set_xlabel('Layers $L$'); ax.set_ylabel('Graphlet size $k$')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('Test accuracy (%)')
    fig.tight_layout()
    out = os.path.join(C.FIG, 'F4_graphlet_depth.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F4', manifest)
    C.save_pending('F4', 'partial' if pending else 'complete', pending,
                   notes=notes + ['SQUID runs with 4 CPU threads; std over 3 seed means (ddof=1)',
                                  'k=2: one neighbour per star, drawn at random for every node of degree > 1'])


if __name__ == '__main__':
    main()
