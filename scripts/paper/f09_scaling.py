"""
F9  Forward-pass scaling on synthetic graphs: wall-clock, peak memory and circuit executions versus the number of nodes
(top row, one line style per mean degree) and versus the mean degree (bottom row, one line style per N).
Reads results/scaling/*.json (src/scale_bench.py). When a point was measured several times, a run labelled
'idle machine' is preferred, otherwise the most recent one.
"""
import glob
import json
import os

import numpy as np

import common as C

MODELS = ['qgnn', 'gcn', 'sage']
NS, DS = [100, 1000, 10000], [4, 16, 64]


def main():
    plt = C.setup_mpl()
    best = {}
    for p in sorted(glob.glob(os.path.join(C.RES, 'scaling', '*.json'))):
        d = json.load(open(p)); d['_file'] = C.rel(p)
        k = (d['model'], d['n_nodes'], d['mean_degree'])
        rank = (d.get('label', '').startswith('idle'), d['timestamp'])
        if k not in best or rank > best[k][0]:
            best[k] = (rank, d)
    pts = {k: v[1] for k, v in best.items()}
    pending = ['%s N=%d degree=%d: no result file' % (C.LABEL[m], n, d) for m in MODELS for n in NS for d in DS if (m, n, d) not in pts]
    if not pts:
        C.save_manifest('F9', []); C.save_pending('F9', 'no data', ['no file in results/scaling/ (job D)']); return
    loaded = [k for k, v in pts.items() if not v.get('label', '').startswith('idle')]
    metrics = [('forward_s_median', 'Forward pass (s)'), ('mem', 'Peak memory above baseline (MB)'), ('circuit_executions', 'Circuit executions')]
    val = lambda d, key: (d['peak_rss_mb'] - d['rss_before_model_mb']) if key == 'mem' else d[key]
    fig, axes = plt.subplots(2, 3, figsize=(C.TEXT_W, 3.9))
    styles = ['-', '--', ':']; markers = ['o', 's', '^']
    for col, (key, title) in enumerate(metrics):
        for row, (xs, others, xl) in enumerate(((NS, DS, 'Number of nodes $N$'), (DS, NS, 'Mean degree'))):
            ax = axes[row, col]
            for m in MODELS:
                if key == 'circuit_executions' and m != 'qgnn':
                    continue
                for j, o in enumerate(others):
                    xy = [(x, val(pts[(m, x, o) if row == 0 else (m, o, x)], key)) for x in xs
                          if ((m, x, o) if row == 0 else (m, o, x)) in pts]
                    xy = [(x, max(y, 1e-4)) for x, y in xy]
                    if xy:
                        ax.plot(*zip(*xy), color=C.COLOR[m], linestyle=styles[j], marker=markers[j], markersize=2.5)
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(xl); ax.grid(linewidth=0.3, alpha=0.5)
            if row == 0:
                ax.set_title(title, pad=3)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
    q = [v for k, v in pts.items() if k[0] == 'qgnn']
    if q:
        axes[0, 2].text(0.04, 0.96, 'qubits per circuit:\nmax %d, mean %.1f--%.1f' % (
            max(v['qubits_max'] for v in q), min(v['qubits_mean'] for v in q), max(v['qubits_mean'] for v in q)),
            transform=axes[0, 2].transAxes, va='top', fontsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C.COLOR[m], label=C.SHORT[m]) for m in MODELS]
    h += [Line2D([], [], color='gray', linestyle=styles[j], marker=markers[j], markersize=2.5, label='degree %d / $N$=%d' % (DS[j], NS[j])) for j in range(3)]
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8, h_pad=0.6)
    fig.legend(handles=h, frameon=False, ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2)
    out = os.path.join(C.FIG, 'F9_scaling.pdf')
    fig.savefig(out); fig.savefig(out[:-4] + '.png', dpi=200); plt.close(fig)
    C.save_manifest('F9', [dict(item='F9', model=k[0], n_nodes=k[1], mean_degree=k[2], file=v['_file'], label=v.get('label'),
                                loadavg=v['loadavg_start'], forward_s=v['forward_s_median'], peak_rss_mb=v['peak_rss_mb'],
                                circuits=v['circuit_executions'], qubits_max=v['qubits_max'], qubits_mean=v['qubits_mean'])
                           for k, v in sorted(pts.items())])
    if loaded:
        pending.append('%d of %d points were measured while other jobs were running (wall-clock is inflated); the idle-machine rerun '
                       '(scripts/runs/run_CD_last.sh) replaces them automatically' % (len(loaded), len(pts)))
    C.save_pending('F9', 'partial' if pending else 'complete', pending,
                   notes=['synthetic graphs: uniform random edges, 7 node / 4 edge features; forward pass only, CPU, 4 threads',
                          'peak memory = peak RSS minus RSS before the model is built; line style in the top row = mean degree, in the bottom row = N'])


if __name__ == '__main__':
    main()
