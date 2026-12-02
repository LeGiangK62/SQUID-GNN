"""T4  Paired statistics (appendix): SQUID minus every other model, per dataset."""
import common as C


def main():
    header = ['Dataset', 'SQUID minus', 'Test', 'Seeds', 'n', 'Mean diff.', '95% CI', 'p', 'p (Holm)', 'Seeds won']
    rows, manifest, midrules = [], [], []
    for col in C.T1_COLS + ['reddit_deg_lr005'] + C.T2_COLS + C.T3_COLS:
        sc = C.scale_of(col)
        f = '%+.2f' if sc == 100 else '%+.3f'
        first = True
        for m in C.models_for(col)[1:]:
            for hp in ('shared', 'tuned'):
                r = C.compare(col, ('qgnn', 'shared'), (m, hp))
                if r is None:
                    continue
                ci = '[%s, %s]' % (f % (r['lo'] * sc), f % (r['hi'] * sc)) if r['lo'] is not None else '--'
                fp = lambda v: '--' if v is None else ('%.3f' % v if v >= 0.001 else '<0.001')
                ph = C.holm(col).get((m, hp))
                p, star = fp(r['p']), '*' if r['sig'] else ''
                ph_txt = fp(ph) + ('*' if ph is not None and ph < C.ALPHA else '')
                rows.append([C.COLUMNS[col]['title'] if first else '', C.LABEL[m] + (' (tuned)' if hp == 'tuned' else ''),
                             r['test'], str(r['n_seeds']), str(r['n']), f % (r['diff'] * sc), ci, p + star, ph_txt,
                             '%d/%d' % (r['wins'], r['n_seeds'])])
                first = False
                manifest.append(dict(item='T4', column=col, pair=['qgnn/shared', '%s/%s' % (m, hp)], seeds=r['seeds'],
                                     test=r['test'], diff=r['diff'], p=r['p'], p_holm=ph, ci=[r['lo'], r['hi']],
                                     files=sorted(set(C.cell_stat(col, 'qgnn')['files'] + C.cell_stat(col, m, hp)['files']))))
        midrules.append(len(rows))
    comment = ("SQUID minus other model on the seeds both have. Accuracy in percentage points, ROC-AUC and MAE in raw units\n"
               "(ZINC: negative = SQUID better). NB = Nadeau-Bengio corrected resampled t-test on paired per-fold\n"
               "(k-fold) or per-split (Geom-GCN / random node splits) differences, variance factor 1/n + n_test/n_train;\n"
               "Welch = Welch t-test over seeds for fixed splits. n = number of paired differences (NB) or seeds per model (Welch).\n"
               "'Seeds won' = seeds where SQUID's per-seed mean is better. p = uncorrected; p (Holm) = Holm-corrected over all comparisons\n"
               "with SQUID of the same dataset column (shared and tuned rows). * < 0.05. The 95% CI is not corrected. '--' = undefined (one seed).")
    C.write_table('T4_paired_statistics', header, rows, comment,
                  caption='T4. Paired statistics, SQUID minus other model.', align='lllrrrcrrr',
                  footnotes=[comment.replace('\n', ' ')], midrules=midrules[:-1])
    C.save_manifest('T4', manifest)
    C.save_pending('T4', 'complete', [], notes=['pairs with one shared seed have no CI / p-value'])


if __name__ == '__main__':
    main()
