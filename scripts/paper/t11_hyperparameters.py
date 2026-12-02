"""T11  Hyperparameters (appendix): shared values, search grid, most frequently selected configuration per baseline and dataset."""
import collections
import json

import common as C


def main():
    db = C.load()
    # (a) shared configuration: read from the configs of the files used in T1-T3 and check that it is uniform
    keys = ['batch_size', 'epochs', 'patience', 'lr', 'step_size', 'gamma', 'hidden_channels', 'num_gnn_layers',
            'graphlet_size', 'num_ent_layers', 'select_metric', 'val_frac', 'folds', 'degree_cap']
    seen = collections.defaultdict(lambda: collections.defaultdict(set))
    star = collections.defaultdict(set)
    for (col, model, hp), ent in db['cells'].items():
        if hp != 'shared' or col not in C.T1_COLS + C.T2_COLS + C.T3_COLS:
            continue
        for e in ent.values():
            c = json.load(open(e['file']))['config']
            for k in keys:
                if k in c:
                    seen[k][c[k]].add(col)
            if model in ('qgnn', 'control'):
                star[(c.get('new_agg'), c.get('no_pad'), c.get('norm'))].add(col)
    name = {'batch_size': 'Batch size', 'epochs': 'Max. epochs', 'patience': 'Early-stopping patience', 'lr': 'Learning rate (Adam)',
            'step_size': 'StepLR step', 'gamma': 'StepLR decay', 'hidden_channels': 'Hidden width', 'num_gnn_layers': 'Layers $L$',
            'graphlet_size': 'Graphlet size $k$ (SQUID, control)', 'num_ent_layers': 'Entangling layers $d_{MSG}$ (SQUID)',
            'select_metric': 'Model selection', 'val_frac': 'Validation fraction (TU datasets)', 'folds': 'Folds (TU datasets)',
            'degree_cap': 'Degree clip (REDDIT-B degree feature)'}
    rows_a = []
    for k in keys:
        vals = seen[k]
        if len(vals) == 1:
            txt = str(next(iter(vals)))
        else:
            txt = '; '.join('%s (%s)' % (v, ', '.join(C.COLUMNS[c]['title'] for c in C.COLUMNS if c in cols))
                            for v, cols in sorted(vals.items(), key=lambda x: -len(x[1])))
        if k == 'select_metric':
            txt = 'best validation accuracy epoch (ties: lower validation loss)' if set(vals) == {'acc'} else txt
        rows_a.append([name[k], txt])
    rows_a.append(['Learning-rate exception', 'REDDIT-B (degree) uses lr 0.001 for every model in the shared rows; all other columns use 0.005 '
                   '(with lr 0.005 SQUID and the control diverge on some REDDIT-B folds)'])
    rows_a.append(['Activation between message-passing layers',
                   'graph models: GCN, GAT, GraphSAGE, Transformer apply ReLU after every conv; GIN (GIN\\_Graph) and HQGNN '
                   '(HQGNN\\_Graph) apply no activation between conv layers (the non-linearity is inside each conv: the GIN MLP, '
                   'the HQGNN circuit)'])
    rows_a.append(['CPU threads', '4 for every SQUID and classical-control run (OMP\\_NUM\\_THREADS=4, torch.set\\_num\\_threads(4)); '
                   'training results depend on the thread count. Recorded in the config of runs made from 2026-11-26; '
                   'verified by exact reproduction for the MUTAG seed-0 run of T1'])
    rows_a.append(['SQUID / control pipeline', '; '.join('new_agg=%s, no_pad=%s, norm=%s' % k for k in star)])
    C.write_table('T11a_shared_hyperparameters', ['Hyperparameter', 'Value (all models unless stated)'], rows_a,
                  "Shared hyperparameters, read from the 'config' of every result file used in T1-T3. A single value means every file agrees.",
                  caption='T11a. Shared hyperparameters.', align='ll')

    # (b) grid and (c) most frequently selected configuration
    grids = collections.defaultdict(set)
    sel = collections.defaultdict(collections.Counter)
    files = collections.defaultdict(set)
    for (col, model, hp), ent in db['cells'].items():
        if hp != 'tuned':
            continue
        for e in ent.values():
            grids[json.dumps(e['grid'], sort_keys=True)].add(col)
            for cfg in e['selected']:
                sel[(col, model)][json.dumps(cfg, sort_keys=True)] += 1
            files[(col, model)].add(C.rel(e['file']))
    rows_b, pending = [], []
    if len(grids) != 1:
        pending.append('%d different search grids found in summary_tuned; table shows each' % len(grids))
    for g, cols in grids.items():
        g = json.loads(g)
        dims = collections.OrderedDict()
        for cfg in g[1:]:
            for k, v in cfg.items():
                dims.setdefault(k, [])
                if v not in dims[k]:
                    dims[k].append(v)
        for k, v in dims.items():
            rows_b.append([k.replace('_', r'\_'), ', '.join(str(x) for x in v)])
        rows_b.append(['configurations', '%d = full grid (%d) + the shared configuration %s' % (len(g), len(g) - 1, json.dumps(g[0]).replace('_', r'\_'))])
        rows_b.append(['datasets', ', '.join(C.COLUMNS[c]['title'] for c in C.COLUMNS if c in cols)])
    C.write_table('T11b_search_grid', ['Dimension', 'Values'], rows_b,
                  "Search grid of the tuned baselines (results/summary_tuned). Selection per fold: best validation accuracy\n"
                  "(ties: lower validation loss, then grid order). SQUID, the classical control and HQGNN were not tuned.",
                  caption='T11b. Search grid of the tuned baselines.', align='ll')
    header = ['Dataset', 'Model', 'Most frequent configuration (lr, hidden, layers, dropout)', 'Selected', 'Shared config. selected', 'Seeds']
    rows_c, manifest = [], []
    for col in C.T1_COLS:
        for m in C.TUNABLE:
            cnt = sel.get((col, m))
            if not cnt:
                continue
            total = sum(cnt.values())
            best, nb = cnt.most_common(1)[0]
            b = json.loads(best)
            shared = sum(v for k, v in cnt.items() if json.loads(k).get('dropout') is None)
            rows_c.append([C.COLUMNS[col]['title'], C.LABEL[m], '%g, %d, %d, %s' % (b['lr'], b['hidden_channels'], b['num_gnn_layers'], b['dropout']),
                           '%d / %d folds' % (nb, total), '%d / %d' % (shared, total), str(len(db['cells'][(col, m, 'tuned')]))])
            manifest.append(dict(item='T11', column=col, model=m, files=sorted(files[(col, m)]), selected=dict(cnt)))
    C.write_table('T11c_selected_configurations', header, rows_c,
                  "Configuration selected most often by the per-fold validation search, over all folds of all completed seeds.",
                  caption='T11c. Most frequently selected configuration per baseline and dataset.', align='lllrrr')
    C.save_manifest('T11', manifest)
    C.save_pending('T11', 'partial' if pending else 'complete', pending,
                   notes=['REDDIT-B tuned rows cover fewer seeds than the other datasets (see T1)'])


if __name__ == '__main__':
    main()
