"""Performance tables T1-T3: rows = models (shared hyperparameters, plus a tuned row where tuning was run)."""
import common as C


def build(item, name, cols, caption, metric_note, na=None, extra_footnotes=()):
    """na: {(col, model): (mark, reason)} for cells that were not run on purpose."""
    na = na or {}
    header = ['Model', 'Hyperparameters'] + [C.COLUMNS[c]['title'] for c in cols]
    rows, manifest, pending, midrules = [], [], [], []
    for m in dict.fromkeys(m for col in cols for m in C.models_for(col)):
        variants = [('shared', 'shared (untuned)')]
        if any(C.cell_stat(c, m, 'tuned') for c in cols):
            variants.append(('tuned', 'tuned'))
        for hp, hp_label in variants:
            row = [C.LABEL[m], hp_label]
            for c in cols:
                mark = na.get((c, m)) if hp == 'shared' or m == 'egoqgnn_onehot' else None
                tex, md, man = C.fmt_cell(c, m, hp, na=mark[0] if mark else None)
                row.append((tex, md))
                if man:
                    man['item'] = item
                    manifest.append(man)
                elif not mark:
                    pending.append('%s / %s / %s: no result file' % (C.COLUMNS[c]['title'], C.LABEL[m], hp))
        # seed-count mismatches inside a column are visible from (n); list incomplete tuned seeds as pending
            rows.append(row)
        midrules.append(len(rows))
    foot = ['(n) = number of seeds. ' + metric_note,
            'Bold: best mean of the column. †: significantly better than SQUID; ‡: significantly worse '
            '(alpha = 0.05, Holm-corrected over all comparisons with SQUID in the column; Nadeau-Bengio corrected t-test where '
            'the split changes with the seed, Welch t-test for fixed splits; uncorrected p-values are in T4).',
            '[c=N]: N runs ended with a metric of exactly 0.5 (constant prediction); they are kept in the mean.']
    foot += ['%s: %s' % v for v in sorted(set(na.values()))]
    foot += list(extra_footnotes)
    C.write_table(name, header, rows, C.STD_COMMENT + '\n' + metric_note, caption=caption,
                  align='ll' + 'c' * len(cols), footnotes=foot, midrules=midrules[:-1])
    C.save_manifest(item, manifest)
    return pending
