"""
T5  Permutation tests of the trained SQUID checkpoints (saved output of src/perm_test.py, one file per checkpoint).
Rows: transformation; values pooled over the checkpoints: largest max |delta logit|, mean of the mean |delta logit|
(with the range over checkpoints), total prediction changes.
"""
import glob
import json
import os
import re

import numpy as np

import common as C

DIR = os.path.join(C.RES, 'perm_test')


def parse(path):
    txt = open(path, errors='ignore').read()
    rows = {}
    for m in re.finditer(r'^\| ([^|]+?) \| ([0-9.eE+-]+) \| ([0-9.eE+-]+) \| (\d+) / (\d+) \|', txt, re.M):
        rows[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)))
    g = re.search(r'(\d+) graphs tested, (\d+) permutations each', txt)
    s = re.search(r'Typical \|logit\| of the original graphs: mean ([0-9.]+)', txt)
    return rows, (int(g.group(1)), int(g.group(2))) if g else None, float(s.group(1)) if s else None, txt


def main():
    # Built from job A (1 CPU thread, tag 'ckpt'): invariance does not depend on which trained weights are tested.
    # The 4-thread rerun (tag 'ckpt_omp4', equal to the T1 seed-0 run) is kept for the noise / hardware work.
    tag = 'ckpt'
    files = sorted(f for f in glob.glob(os.path.join(DIR, '*_ckpt_*.txt')) if '_ckpt_omp4_' not in f)
    parsed = [(f,) + parse(f) for f in files]
    good = [p for p in parsed if p[1]]
    pending = ['%s: no result table in the file (perm_test.py failed?)' % C.rel(p[0]) for p in parsed if not p[1]]
    if not good:
        C.save_manifest('T5', [])
        C.save_pending('T5', 'no data', pending + ['no saved perm_test.py output under results/perm_test/ (job A: scripts/runs/run_A_checkpoints.sh)'])
        return
    names = list(good[0][1].keys())
    header = ['Transformation', 'Max $|\\Delta$ logit$|$', 'Mean $|\\Delta$ logit$|$ (range over checkpoints)', 'Prediction changes']
    rows = []
    for n in names:
        v = [p[1][n] for p in good if n in p[1]]
        mx, means = max(x[0] for x in v), [x[1] for x in v]
        fl, tot = sum(x[2] for x in v), sum(x[3] for x in v)
        rows.append([n, '%.2e' % mx, '%.2e (%.2e -- %.2e)' % (np.mean(means), min(means), max(means)), '%d / %d (%.1f%%)' % (fl, tot, 100.0 * fl / tot)])
    info = good[0][2]
    scale = np.mean([p[3] for p in good if p[3] is not None])
    summary = None
    cands = glob.glob(os.path.join(C.SUM, 'mutag_qgnn_kfold_*.json'))
    for c in cands:
        d = json.load(open(c))
        if (d.get('config') or {}).get('tag') == tag:
            summary = c
    comment = ("Permutation test of trained SQUID models on MUTAG: %d checkpoints (seed 0, one per fold, best-validation weights,\n"
               "run tagged '%s', trained with 1 CPU thread), %s graphs and %s random permutations per graph and transformation for each checkpoint\n"
               "(graphs with a node of degree > k-1 are skipped: neighbour sampling would be active). Logits compared in float64;\n"
               "mean |logit| of the unpermuted graphs: %.2f. 'features shuffled' is the negative control: it must change the output."
               % (len(good), tag, info[0] if info else '?', info[1] if info else '?', scale))
    C.write_table('T5_permutation', header, rows, comment, caption='T5. Permutation tests.', align='lrrr',
                  footnotes=[comment.replace('\n', ' ')])
    C.save_manifest('T5', [dict(item='T5', outputs=[C.rel(p[0]) for p in good], checkpoint_summary=C.rel(summary) if summary else None)])
    if len(good) < 10:
        pending.append('%d of 10 checkpoints have a saved permutation test' % len(good))
    C.save_pending('T5', 'partial' if pending else 'complete', pending)


if __name__ == '__main__':
    main()
