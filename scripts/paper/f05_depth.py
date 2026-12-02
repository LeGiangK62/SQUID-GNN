"""
F5  Depth study on MUTAG (job E, runs tagged 'depth'): SQUID (k = 5), GCN and GIN at L = 1..8 layers, 3 seeds, 10 folds.
(a) test accuracy versus L: mean over seeds of the 10-fold mean, band = std over the seeds.
(b) normalised Dirichlet energy E_l / ||X_l||^2 of the node embeddings after layer l, in the deepest model (L = 8),
    test graphs, best-validation weights, mean over seeds and folds (l = 0: before the first layer).
(c) the same quantity after the last layer, versus L.
E = sum over undirected edges of ||x_i/sqrt(1+d_i) - x_j/sqrt(1+d_j)||^2 (src/diagnostics.py).
"""
import os

import numpy as np

import common as C
import depth_data as D

MODELS, LS, K = ('qgnn', 'gcn', 'gin'), tuple(range(1, 9)), 5
MARK = {'qgnn': 'o', 'gcn': 's', 'gin': '^'}


def main():
    plt = C.setup_mpl()
    db = D.load()
    pending, manifest, notes = [], [], []
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(C.TEXT_W, 2.2))
    drawn = False
    for m in MODELS:
        xs, mu, sd, last = [], [], [], []
        for L in LS:
            cell = db.get((m, K, L))
            miss = D.missing(db, m, K, L)
            if miss:
                pending.append('%s L=%d: seeds %s not finished' % (C.SHORT[m], L, ', '.join(map(str, miss))))
            s = D.acc(cell)
            if s is None:
                continue
            xs.append(L); mu.append(s[0]); sd.append(0.0 if np.isnan(s[1]) else s[1])
            r = D.rayleigh(cell)
            last.append(np.nan if r is None else r[-1])
            nd = D.diverged(cell)
            if nd:
                notes.append('%s L=%d: %d folds with a non-finite loss (kept in the mean)' % (C.SHORT[m], L, nd))
            manifest.append(dict(item='F5', model=m, L=L, mean=s[0], std=s[1], n_seeds=s[2], files=[C.rel(p) for p, _ in cell.values()]))
        if not xs:
            continue
        drawn = True
        mu, sd = np.array(mu), np.array(sd)
        kw = dict(color=C.COLOR[m], marker=MARK[m], markersize=3, linewidth=1.1, label=C.SHORT[m])
        a.plot(xs, mu, **kw); a.fill_between(xs, mu - sd, mu + sd, color=C.COLOR[m], alpha=0.15, linewidth=0)
        c.plot(xs, last, **kw)
        r8 = D.rayleigh(db.get((m, K, LS[-1])))
        if r8 is not None:
            b.plot(np.arange(len(r8)), r8, **kw)
    if not drawn:
        plt.close(fig)
        C.save_manifest('F5', []); C.save_pending('F5', 'no data', ['job E running: no finished run at k=5 yet'], notes=['Depth study']); return
    a.set_xlabel('Layers $L$'); a.set_ylabel('Test accuracy (%)'); a.set_xticks(LS)
    b.set_xlabel('Layer index $l$ ($L=8$)'); b.set_ylabel(r'$E(X_l)\,/\,\|X_l\|_F^2$'); b.set_yscale('log'); b.set_xticks(range(0, 9))
    c.set_xlabel('Layers $L$'); c.set_ylabel(r'$E(X_L)\,/\,\|X_L\|_F^2$'); c.set_yscale('log'); c.set_xticks(LS)
    from matplotlib.ticker import LogLocator, FormatStrFormatter, NullFormatter
    for ax in (b, c):      # the range is well below one decade: plain tick labels
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0), numticks=12))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g')); ax.yaxis.set_minor_formatter(NullFormatter())
    for ax, t in ((a, '(a)'), (b, '(b)'), (c, '(c)')):
        ax.grid(linewidth=0.3, alpha=0.5); ax.set_title(t, loc='left', fontsize=8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.0)
    out = os.path.join(C.FIG, 'F5_depth.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F5', manifest)
    C.save_pending('F5', 'partial' if pending else 'complete', pending,
                   notes=notes + ['SQUID on cpu with 4 threads, GCN / GIN on cuda; band = std over 3 seed means',
                                  'embeddings read with forward hooks: SQUID h_l = h_{l-1} + norm(update); GCN relu(conv); GIN conv output',
                                  'Dirichlet energy at the best-validation weights, test graphs'])


if __name__ == '__main__':
    main()
