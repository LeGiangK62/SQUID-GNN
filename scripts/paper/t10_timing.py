"""
T10  Timing and memory (appendix): SQUID, control, GIN on MUTAG.

No dedicated timing run exists. What exists: every training run printed 'Total execution time' to its log. This script
matches those log entries to the runs used in T1 (same timestamp, model, seed, fold) and reports
wall-clock seconds per epoch = total time of the run / epochs run (training + validation + test evaluation of every epoch).
End-to-end latency per graph and peak memory were never logged: rendered as '--' and listed as pending.
"""
import glob
import json
import os
import re

import numpy as np

import common as C

MODELS = ['qgnn', 'control', 'gin']


def parse_logs():
    """{(timestamp, model, seed, fold): seconds} from results/log/*.log (MUTAG runs only)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(C.RES, 'log', '*.log'))):
        cur = None
        for line in open(p, errors='ignore'):
            m = re.search(r'====(\d{8}-\d{6}) \| seed(\d+)_fold(\d+)====', line)
            if m:
                cur = [m.group(1), None, int(m.group(2)), int(m.group(3))]
                continue
            m = re.search(r'Training model (\w+) on (\S+)', line)
            if m and cur:
                cur[1] = m.group(1) if m.group(2).upper() == 'MUTAG' else None
                continue
            m = re.search(r'Total execution time: ([\d.]+) seconds', line)
            if m and cur and cur[1]:
                out[tuple(cur)] = (float(m.group(1)), C.rel(p))
                cur = None
    return out


def dedicated():
    """Table from the dedicated timing runs (results/timing/*.json, src/time_bench.py). Returns False when none exists."""
    best = {}
    for p in sorted(glob.glob(os.path.join(C.RES, 'timing', '*.json'))):
        d = json.load(open(p)); d['_file'] = C.rel(p)
        rank = (d.get('label', '').startswith('idle'), d['timestamp'])
        if d['model'] not in best or rank > best[d['model']][0]:
            best[d['model']] = (rank, d)
    if not best:
        return False
    header = ['Model', 'Train epoch (s)', 'Eval. pass (s)', 'Latency per graph (ms)', 'Peak memory (MB)', 'Model memory (MB)', 'Load avg.']
    rows, manifest, pending = [], [], []
    for m in MODELS:
        if m not in best:
            rows.append([C.LABEL[m]] + ['--'] * 6); pending.append('%s: no timing file' % C.LABEL[m]); continue
        d = best[m][1]
        pm = lambda a, b, f: ((f + ' $\\pm$ ' + f) % (a, b), (f + ' ± ' + f) % (a, b))
        rows.append([C.LABEL[m], pm(d['train_epoch_s_mean'], d['train_epoch_s_std'], '%.3f'), '%.3f' % d['eval_epoch_s_mean'],
                     pm(d['latency_ms_mean'], d['latency_ms_std'], '%.2f'), '%.0f' % d['peak_rss_mb'],
                     '%.0f' % (d['peak_rss_mb'] - d['rss_before_model_mb']), '%.1f' % d['loadavg_start'][0]])
        manifest.append(dict(item='T10', model=m, file=d['_file'], label=d.get('label'), loadavg=d['loadavg_start']))
        if not d.get('label', '').startswith('idle'):
            pending.append('%s: measured while other jobs were running (label: %s)' % (C.LABEL[m], d.get('label')))
    d0 = next(iter(best.values()))[1]
    comment = ("MUTAG, seed 0 / fold 0 split (%d train / %d val / %d test graphs), batch size %d, device %s (%s), %d torch threads,\n"
               "one model per process, run one after another. Train epoch = forward + backward + Adam step over the training set,\n"
               "mean +/- std over %d epochs after %d warm-up. Eval. pass = train + val + test evaluation (done after every epoch in the\n"
               "protocol). Latency = end-to-end inference of one graph (batch of 1: collate, forward, argmax), mean +/- std over the test\n"
               "graphs x 3 repetitions. Peak memory = max. resident set size of the process; model memory = peak minus the value before\n"
               "the model is built. Load avg. = 1-minute load of the machine when the measurement started (0-1 = idle)."
               % (d0['split']['n_train'], d0['split']['n_val'], d0['split']['n_test'], d0['config']['batch_size'], d0['device'],
                  d0['cpu'], d0['torch_threads'], d0['config']['timed_epochs'], d0['config']['warmup']))
    C.write_table('T10_timing', header, rows, comment, caption='T10. Timing and memory on MUTAG.', align='lrrrrrr',
                  footnotes=[comment.replace('\n', ' ')])
    C.save_manifest('T10', manifest)
    C.save_pending('T10', 'partial' if pending else 'complete', pending)
    return True


def main():
    if dedicated():
        return
    logs = parse_logs()
    cells = C.load()['cells']
    header = ['Model', 'Device', 'Runs matched', 'Time per epoch (s)', 'Latency per graph (ms)', 'Peak memory (MB)']
    rows, manifest, pending = [], [], []
    for m in MODELS:
        ent = cells.get(('mutag', m, 'shared'), {})
        per_epoch, files, dev = [], set(), set()
        for seed, e in ent.items():
            d = json.load(open(e['file'])); dev.add(str(d.get('device')))
            for fold, ep in enumerate(e['epochs_run']):
                hit = logs.get((e['timestamp'], m, seed, fold))
                if hit:
                    per_epoch.append(hit[0] / ep); files.add(hit[1])
        n_total = sum(len(e['vals']) for e in ent.values())
        t = '--' if not per_epoch else ('%.2f $\\pm$ %.2f' % (np.mean(per_epoch), np.std(per_epoch, ddof=1)),
                                        '%.2f ± %.2f' % (np.mean(per_epoch), np.std(per_epoch, ddof=1)))
        rows.append([C.LABEL[m], '/'.join(sorted(dev)) or '--', '%d / %d' % (len(per_epoch), n_total), t, '--', '--'])
        manifest.append(dict(item='T10', model=m, logs=sorted(files), summaries=sorted({C.rel(e['file']) for e in ent.values()}),
                             n_matched=len(per_epoch)))
        if len(per_epoch) < n_total:
            pending.append('%s: timing found in logs for %d of %d runs' % (C.LABEL[m], len(per_epoch), n_total))
    pending += ['devices differ between rows (SQUID and control on CPU, GIN on GPU): the rows are not directly comparable',
                'end-to-end latency per graph: never measured (needs a dedicated inference timing run on an idle machine)',
                'peak memory: never logged (needs a dedicated run recording max RSS / CUDA peak)',
                'time per epoch above is wall-clock from training logs on a shared machine with other jobs running; '
                'a dedicated timing run is needed for a publishable number']
    comment = ("Time per epoch = total wall-clock time of a training run / epochs run, mean +/- std over the matched runs\n"
               "(one run = one fold of one seed; includes validation and test evaluation after every epoch). MUTAG, batch size 32,\n"
               "152 training graphs, k=5, L=3. Measured from the training logs on a shared 16-core machine while other jobs were\n"
               "running (several folds in parallel), so the numbers are indicative only. Latency and peak memory were not measured.")
    C.write_table('T10_timing', header, rows, comment, caption='T10. Timing on MUTAG (from training logs; indicative).', align='llrrrr',
                  footnotes=[comment.replace('\n', ' ')])
    C.save_manifest('T10', manifest)
    C.save_pending('T10', 'partial', pending)


if __name__ == '__main__':
    main()
