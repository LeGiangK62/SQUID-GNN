"""
T12  Dataset statistics: graphs, average nodes / edges, feature dimensions, class balance, split, subset size.
Graph statistics are read from the datasets under data/ exactly as the training scripts load them (no download:
the script stops if a dataset is not already processed). Split sizes are read from the result files.
Cached in results/tables/cache/dataset_stats.json (delete or --refresh to recompute).
"""
import json
import os
import sys

import numpy as np

import common as C

CACHE = os.path.join(C.CACHE, 'dataset_stats.json')
D = os.path.join(C.ROOT, 'data')


def _graphs(ds, labels, node_dim, edge_dim, task):
    n = np.array([g.num_nodes for g in ds]); e = np.array([g.edge_index.shape[1] for g in ds]) / 2.0
    out = dict(graphs=len(ds), nodes=float(n.mean()), edges=float(e.mean()), node_dim=node_dim, edge_dim=edge_dim, task=task)
    if labels is not None:
        cnt = np.bincount(np.asarray(labels).astype(int))
        out['classes'] = int(len(cnt)); out['balance'] = (cnt / cnt.sum()).round(4).tolist()
    return out


def compute():
    import torch
    from torch_geometric.datasets import TUDataset, Planetoid, WebKB, WikipediaNetwork, Actor, ZINC
    from torch_geometric.utils import to_undirected
    S = {}
    for name, key in (('MUTAG', 'mutag'), ('PROTEINS', 'proteins'), ('REDDIT-BINARY', 'reddit')):
        ds = TUDataset(os.path.join(D, 'TUDataset'), name=name)
        S[key] = _graphs(ds, ds._data.y.view(-1).numpy(), ds.num_node_features, ds.num_edge_features, 'graph classification')
    S['reddit']['node_dim'] = '1 (constant) / 129 (one-hot degree, clipped at 128)'
    from ogb.graphproppred import PygGraphPropPredDataset
    orig = torch.load
    torch.load = lambda *a, **k: orig(*a, **dict(k, weights_only=k.get('weights_only', False)))
    try:
        for name, key in (('ogbg-molbace', 'molbace'), ('ogbg-molbbbp', 'molbbbp'), ('ogbg-molhiv', 'molhiv')):
            ds = PygGraphPropPredDataset(name=name, root=os.path.join(D, 'ogb'))
            S[key] = _graphs(ds, ds._data.y.view(-1).numpy(), ds._data.x.shape[1], ds._data.edge_attr.shape[1], 'binary classification')
    finally:
        torch.load = orig
    parts = [ZINC(os.path.join(D, 'ZINC'), subset=True, split=s) for s in ('train', 'val', 'test')]
    n = np.concatenate([[g.num_nodes for g in p] for p in parts]); e = np.concatenate([[g.edge_index.shape[1] for g in p] for p in parts]) / 2.0
    S['zinc'] = dict(graphs=int(len(n)), nodes=float(n.mean()), edges=float(e.mean()), node_dim='28 (one-hot atom type)',
                     edge_dim='4 (one-hot bond type)', task='regression')
    node = [('cora', Planetoid(os.path.join(D, 'Planetoid'), name='CORA'), False)]
    node += [(k, WebKB(os.path.join(D, 'WebKB'), name=k), True) for k in ('cornell', 'texas', 'wisconsin')]
    node += [(k, WikipediaNetwork(os.path.join(D, 'Wiki'), name=k, geom_gcn_preprocess=True), True) for k in ('chameleon', 'squirrel')]
    node += [('actor', Actor(os.path.join(D, 'Actor')), True)]
    for key, ds, undirect in node:
        g = ds[0]
        ei = to_undirected(g.edge_index, num_nodes=g.num_nodes) if undirect else g.edge_index
        cnt = np.bincount(g.y.view(-1).numpy())
        S[key] = dict(graphs=1, nodes=int(g.num_nodes), edges=float(ei.shape[1] / 2.0), node_dim=int(g.x.shape[1]), edge_dim=0,
                      task='node classification', classes=int(len(cnt)), balance=(cnt / cnt.sum()).round(4).tolist())
    return S


ROWS = [('mutag', 'MUTAG', ['mutag']), ('proteins', 'PROTEINS', ['proteins']), ('reddit', 'REDDIT-B', ['reddit_const', 'reddit_deg']),
        ('molbace', 'MolBACE', ['molbace']), ('molbbbp', 'MolBBBP', ['molbbbp']), ('molhiv', 'MolHIV', ['molhiv_8k', 'molhiv_full']),
        ('zinc', 'ZINC-12k', ['zinc']), ('cora', 'Cora', ['cora_public', 'cora_random']), ('cornell', 'Cornell', ['cornell']),
        ('texas', 'Texas', ['texas']), ('wisconsin', 'Wisconsin', ['wisconsin']), ('chameleon', 'Chameleon', ['chameleon']),
        ('squirrel', 'Squirrel', ['squirrel']), ('actor', 'Actor', ['actor'])]
SPLIT = {'mutag': 'stratified 10-fold CV, 10% of train as validation', 'proteins': 'stratified 10-fold CV, 10% of train as validation',
         'reddit_const': 'stratified 10-fold CV, 10% of train as validation', 'reddit_deg': None,
         'molbace': 'OGB scaffold', 'molbbbp': 'OGB scaffold', 'molhiv_8k': 'OGB scaffold, 8,000 stratified training graphs per seed',
         'molhiv_full': 'OGB scaffold, full training set', 'zinc': 'official ZINC-12k', 'cora_public': 'public Planetoid',
         'cora_random': 'stratified random 60/20/20 per seed'}


def main():
    if '--refresh' in sys.argv or not os.path.exists(CACHE):
        json.dump(compute(), open(CACHE, 'w'), indent=1)
    S = json.load(open(CACHE))
    cells = C.load()['cells']
    header = ['Dataset', 'Task', 'Graphs', 'Avg. nodes', 'Avg. edges', 'Node feat.', 'Edge feat.', 'Classes (balance %)', 'Split', 'Train / val / test']
    rows, manifest = [], []
    for key, title, cols in ROWS:
        s = S[key]
        bal = '--' if 'classes' not in s else '%d (%s)' % (s['classes'], ' / '.join('%.1f' % (100 * b) for b in s['balance']))
        splits, sizes, files = [], [], []
        for c in cols:
            if SPLIT.get(c, 'Geom-GCN splits 0-9 (48/32/20)') is None:
                continue
            ent = cells.get((c, 'gcn', 'shared')) or {}
            e0 = ent.get(min(ent)) if ent else None
            splits.append(SPLIT.get(c, 'Geom-GCN splits 0-9 (48/32/20)'))
            if e0:
                d = json.load(open(e0['file'])); r = d['runs'][0]
                sizes.append('%d / %d / %d' % (r['n_train'], r['n_val'], r['n_test'])); files.append(C.rel(e0['file']))
            else:
                sizes.append('--')
        f = lambda v: ('{:,.1f}'.format(v) if isinstance(v, float) and v != int(v) else '{:,}'.format(int(v))) if not isinstance(v, str) else v
        rows.append([title, s['task'], f(s['graphs']), f(s['nodes']), f(s['edges']), f(s['node_dim']), f(s['edge_dim']) if s['edge_dim'] else '--',
                     bal, '; '.join(splits), '; '.join(sizes)])
        manifest.append(dict(item='T12', dataset=title, stats_source='data/ (cache: %s)' % C.rel(CACHE), split_sizes_from=files))
    comment = ("Dataset statistics. Edges are counted once per undirected edge (edge_index columns / 2); the Geom-GCN node graphs are\n"
               "symmetrised first, as in training. Split sizes are those recorded in the result files (first seed / fold of the GCN run).\n"
               "Class balance: share of each class in the whole dataset, in label order.")
    C.write_table('T12_dataset_statistics', header, rows, comment, caption='T12. Dataset statistics.', align='ll' + 'r' * 3 + 'lllll',
                  footnotes=[comment.replace('\n', ' ')])
    C.save_manifest('T12', manifest)
    C.save_pending('T12', 'complete', [])


if __name__ == '__main__':
    main()
