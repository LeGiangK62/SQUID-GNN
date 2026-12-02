"""T1  Graph classification accuracy (%): MUTAG, PROTEINS, REDDIT-B constant feature, REDDIT-B one-hot degree."""
import common as C
import perf_table


def main():
    pending = perf_table.build(
        'T1', 'T1_graph_classification', C.T1_COLS,
        'T1. Graph classification, test accuracy (%), 10-fold cross-validation.',
        'Accuracy in %. REDDIT-B (const.): constant node feature, lr 0.005. REDDIT-B (degree): one-hot degree, '
        'lr 0.001 for every model in the shared rows; MUTAG and PROTEINS: lr 0.005.',
        na={(c, m): ('a', 'egoQGNN reimplementations evaluated on MUTAG only')
            for m in ('egoqgnn', 'egoqgnn_onehot') for c in C.T1_COLS if c != 'mutag'},
        extra_footnotes=['GAT with a constant node feature is structurally stuck at 50% on REDDIT-B: all nodes have '
                         'the same feature, so attention-normalised aggregation returns the same vector for every node.'])
    # tuned seeds that exist but are incomplete
    for t in C.load()['tuned_files']:
        if not t['complete']:
            pending.append('tuned %s on %s seed %d: %d of 10 folds done (%s)' % (
                C.LABEL[t['model']], t['dataset'], t['seed'], t['n_folds_done'], t['file']))
    st = {m: C.cell_stat('reddit_deg', m, 'tuned') for m in C.TUNABLE}
    for m, s in st.items():
        if s and s['n'] < 3:
            pending.append('tuned %s on REDDIT-B (degree): %d of 3 seeds complete' % (C.LABEL[m], s['n']))
    C.save_pending('T1', 'partial' if pending else 'complete', pending)


if __name__ == '__main__':
    main()
