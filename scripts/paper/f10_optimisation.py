"""
F10  Optimisation diagnostics of SQUID on MUTAG (seed 0, 10 folds, run tagged 'ckpt', logged with --log_grad).
Left:  ||grad L||^2 / (L - L*) along training, per fold (thin) and median over folds (thick). L and the gradient are the
       full-training-set loss and its gradient in eval mode. L* is unknown; two choices are drawn:
       L* = lowest training loss reached in that fold (the epoch of the minimum is dropped) and L* = 0 (dashed).
Right: per-graph gradient variance of the circuit parameters versus graph size: for every logged epoch, fold and graph
       size n, the variance over the training graphs with n nodes of dL_g/dtheta, averaged over the effective circuit
       parameters; line = median over folds, for the first and the last logged epoch.
"""
import glob
import json
import os

import numpy as np

import common as C


def main():
    plt = C.setup_mpl()
    summary, found = None, {}
    for c in glob.glob(os.path.join(C.SUM, 'mutag_qgnn_kfold_*.json')):
        d = json.load(open(c))
        found[(d.get('config') or {}).get('tag')] = (c, d)
    summary = found.get('ckpt_omp4') or found.get('ckpt')      # prefer the rerun that reproduces the T1 seed-0 run
    if summary is None:
        C.save_manifest('F10', []); C.save_pending('F10', 'no data', ["no MUTAG SQUID summary tagged 'ckpt' with gradient logs (job A)"]); return
    path, d = summary
    files, pending = [], []
    for r in d['runs']:
        g = r.get('grad_file')
        p = os.path.normpath(os.path.join(C.ROOT, 'src', g)) if g else None
        if p and os.path.exists(p):
            files.append(p)
        else:
            pending.append('fold %s: gradient log missing' % r['fold'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(C.TEXT_W, 2.3))
    ratios, ratios0 = [], []
    by_size = {}
    for p in files:
        z = np.load(p, allow_pickle=True)
        L, g2, ep = z['loss'], z['grad_sq'], z['epoch']
        r = np.full(50, np.nan); r0 = np.full(50, np.nan)
        gap = L - L.min()
        ok = gap > 0
        r[ep[ok] - 1] = g2[ok] / gap[ok]; r0[ep - 1] = g2 / L
        ratios.append(r); ratios0.append(r0)
        a.plot(np.arange(1, 51), r, color=C.COLOR['qgnn'], alpha=0.25, linewidth=0.5)
        nodes, pg, pe = z['pg_nodes'], z['pg_grad'], z['pg_epoch']
        used = np.abs(pg).sum(axis=(0, 1)) > 0            # drop the circuit weights no gate uses (gradient identically 0)
        for which, ei in (('first', 0), ('last', len(pe) - 1)):
            for n in np.unique(nodes):
                sel = nodes == n
                if sel.sum() >= 3:
                    by_size.setdefault((which, int(n)), []).append(float(pg[ei][sel][:, used].var(axis=0, ddof=1).mean()))
    x = np.arange(1, 51)
    cnt = np.sum(~np.isnan(np.array(ratios)), axis=0)
    a.plot(x[cnt >= 3], np.nanmedian(np.array(ratios), axis=0)[cnt >= 3], color=C.COLOR['qgnn'], linewidth=1.4, label=r'$L^*=\min_t L_t$ (median)')
    a.plot(x, np.nanmedian(np.array(ratios0), axis=0), color='black', linestyle='--', linewidth=1.0, label=r'$L^*=0$ (median)')
    a.set_yscale('log'); a.set_xlabel('Epoch'); a.set_ylabel(r'$\|\nabla L\|^2 / (L - L^*)$'); a.legend(frameon=False)
    for which, ls, lab in (('first', ':', 'epoch 1'), ('last', '-', 'last logged epoch')):
        ns = sorted(n for w, n in by_size if w == which)
        med = [np.median(by_size[(which, n)]) for n in ns]
        lo = [np.percentile(by_size[(which, n)], 16) for n in ns]; hi = [np.percentile(by_size[(which, n)], 84) for n in ns]
        b.plot(ns, med, color=C.COLOR['qgnn'], linestyle=ls, marker='o', markersize=2.5, label=lab)
        b.fill_between(ns, lo, hi, color=C.COLOR['qgnn'], alpha=0.15, linewidth=0)
    b.set_yscale('log'); b.set_xlabel('Graph size (nodes)'); b.set_ylabel('Per-graph gradient variance\n(circuit parameters)'); b.legend(frameon=False)
    for ax in (a, b):
        ax.grid(linewidth=0.3, alpha=0.5)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    out = os.path.join(C.FIG, 'F10_optimisation.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F10', [dict(item='F10', summary=C.rel(path), grad_files=[C.rel(f) for f in files])])
    C.save_pending('F10', 'partial' if pending else 'complete', pending,
                   notes=['L* is not known: drawn for L* = per-fold minimum of the training loss and for L* = 0',
                          'graph sizes with fewer than 3 training graphs in a fold are not drawn; band = 16th-84th percentile over folds',
                          'gradients in eval mode (no dropout, BatchNorm running statistics)'])


if __name__ == '__main__':
    main()
