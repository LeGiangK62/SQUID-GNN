"""
Train / validation / test protocol for the datasets that main.py still handles the old way.

  node classification   CORA, CITESEER, PUBMED
                        CORNELL, TEXAS, WISCONSIN, CHAMELEON, SQUIRREL, ACTOR   (heterophilic)
  molecules (OGB)       OGBG-MOLBACE, OGBG-MOLBBBP, OGBG-MOLHIV   binary, ROC-AUC
  regression            ZINC (12k subset)                         MAE

Same rules as the TUDataset path of main.py:
  - the seed controls everything (split where a split is drawn, batch order, model initialisation);
  - the epoch is chosen on the validation split only, with early stopping (--patience);
  - the reported number is the test metric at the best-validation epoch;
  - --results runs seeds seed, seed+1, ... (--num_seeds) and writes one JSON to ../results/summary/.

Splits
  CORA / CITESEER / PUBMED     --node_split standard: the public Planetoid split (the seed only changes the model)
  heterophilic datasets        --node_split standard: the 10 Geom-GCN splits (48/32/20), split number = seed % 10
  any node dataset             --node_split random:   stratified 60/20/20 drawn from the seed, saved to results/splits/
  OGB molecules                official scaffold split
  ZINC                         official 10k / 1k / 1k split
  --train_subset N (graph datasets): train on N graphs drawn from the official train split with the seed
                                     (stratified for the molecule datasets); validation and test stay complete.

Graph datasets: the test split is evaluated only at epochs where validation improves (the only epochs
whose test metric is ever used); the training loss is the running loss of the training pass.

All model flags (--model, --new_agg, --no_pad, --norm, --graphlet_size, ...) are those of main.py.
Run from src/, e.g.

  python main_bench.py --dataset CORA --model qgnn --new_agg --no_pad --norm batch --graphlet_size 5 \
      --hidden_channels 64 --num_gnn_layers 3 --epochs 50 --lr 0.005 --step_size 10 --gamma 0.9 \
      --results --num_seeds 10 --device cpu
"""
import copy
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork, Actor, ZINC
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_undirected

import main as M
from data import EDGE_OGB_GRAPH_DATASETS
from utils import train_node, test_node

NODE_PLANETOID = ('CORA', 'CITESEER', 'PUBMED')
NODE_GEOM = ('CORNELL', 'TEXAS', 'WISCONSIN', 'CHAMELEON', 'SQUIRREL', 'ACTOR')
NODE_DATASETS = NODE_PLANETOID + NODE_GEOM
OGB_MOL = ('OGBG-MOLBACE', 'OGBG-MOLBBBP', 'OGBG-MOLHIV')
GRAPH_DATASETS = OGB_MOL + ('ZINC',)

# metric name, True if higher is better
METRIC = {'node': ('acc', True), 'binary': ('rocauc', True), 'regression': ('mae', False)}


def get_args():
    parser = M.build_parser()
    parser.description = "Train / validation / test protocol for node classification, OGB molecules and ZINC"
    parser.add_argument('--node_split', type=str, default='standard', choices=['standard', 'random'],
                        help='node datasets. standard: public Planetoid split, or Geom-GCN split number seed %% 10. '
                             'random: stratified 60/20/20 drawn from the seed.')
    parser.add_argument('--train_subset', type=int, default=None,
                        help='graph datasets: train on this many graphs of the official train split, drawn with the '
                             'seed (stratified for molecules). Validation and test stay complete.')
    parser.add_argument('--drop_atom_feats', type=int, nargs='+', default=None,
                        help='OGB molecule datasets: indices of the atom-feature columns to remove before training '
                             '(OGB order: 0 atomic_num, 1 chirality, 2 degree, 3 formal_charge, 4 numH, 5 radical_e, '
                             '6 hybridization, 7 is_aromatic, 8 is_in_ring). Default: keep all 9.')
    return parser.parse_args()


def task_of(name):
    if name in NODE_DATASETS:
        return 'node'
    if name in OGB_MOL:
        return 'binary'
    if name == 'ZINC':
        return 'regression'
    raise SystemExit(f"main_bench.py does not know dataset '{name}'. Supported: {NODE_DATASETS + GRAPH_DATASETS}. "
                     f"The TUDataset graph datasets are run with main.py.")


def _save_json_atomic(path, obj, **kwargs):
    tmp_path = f"{path}.tmp{os.getpid()}"
    with open(tmp_path, 'w') as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp_path, path)


# ── data ──────────────────────────────────────────────────────────────────────

def random_node_split(labels, seed, val_frac=0.2, test_frac=0.2):
    """
    Stratified random split of node indices that also works when a class has very few nodes
    (TEXAS has a class with one node): every class is shuffled with the seed and cut by the same
    fractions; a class too small to be cut keeps its nodes in train.
    """
    labels = np.asarray(labels).reshape(-1)
    rng = np.random.RandomState(seed)
    out = {'train': [], 'val': [], 'test': []}
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        n_test = int(round(test_frac * len(idx)))
        n_val = int(round(val_frac * len(idx)))
        if len(idx) - n_test - n_val < 1:      # keep at least one training node per class
            n_test, n_val = (1, 0) if len(idx) == 2 else (0, 0) if len(idx) == 1 else (n_test, len(idx) - n_test - 1)
        out['test'] += idx[:n_test].tolist()
        out['val'] += idx[n_test:n_test + n_val].tolist()
        out['train'] += idx[n_test + n_val:].tolist()
    return {'fold': 0, **{k: sorted(int(i) for i in v) for k, v in out.items()}}


def load_node_data(name, seed, node_split, path='../data', split_dir='../results/splits'):
    """One graph with 1-D boolean train / val / test masks. Returns dataset, data, split description."""
    if name in NODE_PLANETOID:
        dataset = Planetoid(os.path.join(path, 'Planetoid'), name=name)
    elif name in ('CORNELL', 'TEXAS', 'WISCONSIN'):
        dataset = WebKB(os.path.join(path, 'WebKB'), name=name.lower())
    elif name in ('CHAMELEON', 'SQUIRREL'):
        dataset = WikipediaNetwork(os.path.join(path, 'Wiki'), name=name.lower(), geom_gcn_preprocess=True)
    else:
        dataset = Actor(os.path.join(path, 'Actor'))
    data = copy.copy(dataset[0])
    data.y = data.y.view(-1).long()
    if name in NODE_GEOM:
        # these graphs are stored with directed edges; message passing uses them as undirected (usual practice)
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)

    if node_split == 'standard':
        if name in NODE_PLANETOID:
            description = 'public Planetoid split'
        else:
            k = seed % data.train_mask.shape[1]
            data.train_mask, data.val_mask, data.test_mask = data.train_mask[:, k], data.val_mask[:, k], data.test_mask[:, k]
            description = f'Geom-GCN split {k} (48/32/20)'
    else:
        split_path = os.path.join(split_dir, f"{name.lower()}_node_random_seed{seed}_val0.2_test0.2.json")
        if os.path.exists(split_path):
            with open(split_path) as f:
                idx = json.load(f)
        else:
            idx = random_node_split(data.y.tolist(), seed, val_frac=0.2, test_frac=0.2)
            os.makedirs(split_dir, exist_ok=True)
            _save_json_atomic(split_path, idx)
        for key in ('train', 'val', 'test'):
            mask = torch.zeros(data.num_nodes, dtype=torch.bool)
            mask[torch.tensor(idx[key])] = True
            setattr(data, f'{key}_mask', mask)
        description = f'stratified random 60/20/20, {split_path}'
    assert not (data.train_mask & data.val_mask).any() and not (data.train_mask & data.test_mask).any() \
        and not (data.val_mask & data.test_mask).any(), "train / val / test masks overlap"
    return dataset, data, description


def _mol_transform(data):
    data.x = data.x.float()
    data.edge_attr = data.edge_attr.float()
    data.y = data.y.view(-1).long()
    return data


def _zinc_transform(data):
    data.x = F.one_hot(data.x.view(-1), 28).float()            # atom type
    data.edge_attr = F.one_hot(data.edge_attr.view(-1), 4).float()   # bond type
    data.y = data.y.view(-1, 1).float()
    return data


def load_graph_data(name, seed, batch_size, train_subset=None, path='../data', drop_atom_feats=None):
    """Official train / val / test split. Returns dataset (for input sizes), three loaders, info dict."""
    if name in OGB_MOL:
        from ogb.graphproppred import PygGraphPropPredDataset
        _orig_load = torch.load

        def _load(*args, **kwargs):          # OGB files predate torch.load(weights_only=True)
            kwargs.setdefault('weights_only', False)
            return _orig_load(*args, **kwargs)

        torch.load = _load
        try:
            transform = _mol_transform
            if drop_atom_feats:
                keep = [i for i in range(9) if i not in set(drop_atom_feats)]

                def transform(data, keep=keep):
                    data = _mol_transform(data)
                    data.x = data.x[:, keep]
                    return data
            dataset = PygGraphPropPredDataset(name=EDGE_OGB_GRAPH_DATASETS[name], root=os.path.join(path, 'ogb'),
                                              transform=transform)
            split = dataset.get_idx_split()
        finally:
            torch.load = _orig_load
        train_idx = torch.as_tensor(split['train']).long()
        labels = dataset._data.y.view(-1)[train_idx].long().numpy()
        train_set, val_set, test_set = dataset[train_idx], dataset[split['valid']], dataset[split['test']]
        description = 'official OGB scaffold split'
    else:
        root = os.path.join(path, 'ZINC')
        train_set = ZINC(root, subset=True, split='train', transform=_zinc_transform)
        val_set = ZINC(root, subset=True, split='val', transform=_zinc_transform)
        test_set = ZINC(root, subset=True, split='test', transform=_zinc_transform)
        dataset, labels = train_set, None
        description = 'official ZINC-12k split'

    n_train_full = len(train_set)
    subset_idx = None
    if train_subset is not None and train_subset < n_train_full:
        if labels is not None:
            from sklearn.model_selection import train_test_split
            subset_idx, _ = train_test_split(np.arange(n_train_full), train_size=train_subset,
                                             stratify=labels, random_state=seed)
        else:
            subset_idx = np.random.RandomState(seed).permutation(n_train_full)[:train_subset]
        subset_idx = np.sort(subset_idx)
        train_set = train_set[torch.as_tensor(subset_idx)]
        description += f', train subset {train_subset} of {n_train_full} drawn with seed {seed}'

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    info = {'split': description, 'n_train': len(train_set), 'n_val': len(val_set), 'n_test': len(test_set),
            'n_train_full': n_train_full,
            'train_subset_idx': subset_idx.tolist() if subset_idx is not None else None}
    return dataset, train_loader, val_loader, test_loader, info


# ── model ─────────────────────────────────────────────────────────────────────

def build(args, task, dataset, q_dev, w_shapes_dict, device, node_dim, edge_dim, n_out):
    if task == 'node':
        if args.model == 'control':      # main.build_model has no node version of the classical control
            model = M.QGNNNodeClassifier(
                q_dev=q_dev, w_shapes=w_shapes_dict, hidden_dim=args.hidden_channels,
                node_input_dim=node_dim, edge_input_dim=edge_dim, graphlet_size=args.node_qubit,
                hop_neighbor=args.num_gnn_layers, num_classes=n_out, one_hot=0,
                new_agg=args.new_agg, no_pad=args.no_pad, norm=args.norm, classical_control=True)
        else:
            model = M.build_model(args, 'node', None, dataset, q_dev, w_shapes_dict, device, node_dim, edge_dim, n_out)
    else:
        model = M.build_model(args, 'graph', None, dataset, q_dev, w_shapes_dict, device, node_dim, edge_dim, n_out)
        if task == 'regression':
            model.raw_output = True      # gin / gcn / hqgnn end with log_softmax unless this is set
    return model.to(device)


# ── graph-level train / eval ──────────────────────────────────────────────────

def train_graph_epoch(model, optimizer, loader, device, task):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_attr, data.edge_index, data.batch)
        loss = F.l1_loss(out.view(-1, 1), data.y) if task == 'regression' else F.cross_entropy(out, data.y)
        loss.backward()
        optimizer.step()
        total += float(loss) * data.num_graphs
    return total / len(loader.dataset)


@torch.no_grad()
def eval_graph(model, loader, device, task):
    """Returns (mean loss, metric): ROC-AUC for the molecule datasets, MAE for ZINC."""
    model.eval()
    total, scores, labels = 0.0, [], []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_attr, data.edge_index, data.batch)
        if task == 'regression':
            total += float(F.l1_loss(out.view(-1, 1), data.y, reduction='sum'))
        else:
            total += float(F.cross_entropy(out, data.y, reduction='sum'))
            scores.append(torch.softmax(out, dim=1)[:, 1].cpu())
            labels.append(data.y.cpu())
    loss = total / len(loader.dataset)
    if task == 'regression':
        return loss, loss
    return loss, float(roc_auc_score(torch.cat(labels).numpy(), torch.cat(scores).numpy()))


def better(val_metric, val_loss, best, higher_is_better):
    """Validation-only rule: better metric; ties broken by lower validation loss."""
    if best is None:
        return True
    if val_metric != best['val_metric']:
        return val_metric > best['val_metric'] if higher_is_better else val_metric < best['val_metric']
    return val_loss < best['val_loss']


# ── one run ───────────────────────────────────────────────────────────────────

def run(args, seed, q_dev, w_shapes_dict, device):
    name = args.dataset.upper()
    task = task_of(name)
    metric_name, higher = METRIC[task]
    M.set_seed(seed)

    if task == 'node':
        dataset, data, split_text = load_node_data(name, seed, args.node_split,
                                                   split_dir=os.path.join(M.result_dir, 'splits'))
        data = data.to(device)
        node_dim, edge_dim, n_out = data.x.shape[1], 0, int(data.y.max()) + 1
        sizes = {k: int(getattr(data, f'{k}_mask').sum()) for k in ('train', 'val', 'test')}
        info = {'split': split_text, 'n_train': sizes['train'], 'n_val': sizes['val'], 'n_test': sizes['test']}
    else:
        dataset, train_loader, val_loader, test_loader, info = load_graph_data(
            name, seed, args.batch_size, args.train_subset, drop_atom_feats=args.drop_atom_feats)
        sample = dataset[0]
        node_dim = sample.x.shape[1]
        edge_dim = 0 if args.no_Edge else sample.edge_attr.shape[1]
        n_out = 1 if task == 'regression' else 2

    model = build(args, task, dataset, q_dev, w_shapes_dict, device, node_dim, edge_dim, n_out)
    if args.count_params:
        M.print_param_count(model, args)
        return None

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    node_criterion = nn.CrossEntropyLoss()

    run_tag = f"seed{seed}"
    result_base = f"{M.timestamp}_{args.model}_{args.graphlet_size}_{args.epochs}_{args.lr}_{run_tag}"
    if args.no_Edge or args.drop_atom_feats or getattr(args, 'tag', None):      # ablation runs: distinct file names
        result_base += ('_noEdge' if args.no_Edge else '') + ('_drop' + '-'.join(map(str, sorted(args.drop_atom_feats)))
                                                               if args.drop_atom_feats else '') + (f'_{args.tag}' if args.tag else '')
    npz_path = os.path.join(M.result_dir, 'train_plot', f"{name.lower()}_data_{result_base}.npz")
    model_save = os.path.join(M.result_dir, 'model', f"{name.lower()}_model_{result_base}.pt")

    print(f"\n ===={M.timestamp} | {run_tag}==== ")
    print(f"Training model {args.model} on {name} ({task}, metric {metric_name}), graphlet size {args.graphlet_size}, "
          f"up to {args.epochs} epochs (patience {args.patience}), lr {args.lr}, step size {args.step_size}, gamma {args.gamma}.")
    print(f"Split: {info['split']} | train {info['n_train']} / val {info['n_val']} / test {info['n_test']}")

    hist = {k: [] for k in ('train_loss', 'val_loss', 'val_metric', 'test_metric')}
    best, best_state, early_stopped = None, None, False
    step_plot = args.epochs // 10 if args.epochs > 10 else 1
    start = time.time()

    for epoch in range(args.epochs):
        if task == 'node':
            train_loss = train_node(model, optimizer, data, node_criterion, device)
            res = test_node(model, data, node_criterion, device)
            val_loss, val_metric = res['val']['loss'], res['val']['acc']
            test_loss, test_metric = res['test']['loss'], res['test']['acc']
            is_best = better(val_metric, val_loss, best, higher)
        else:
            train_loss = train_graph_epoch(model, optimizer, train_loader, device, task)
            val_loss, val_metric = eval_graph(model, val_loader, device, task)
            is_best = better(val_metric, val_loss, best, higher)
            # the test split is only needed at the epochs that validation selects
            test_loss, test_metric = eval_graph(model, test_loader, device, task) if is_best else (float('nan'), float('nan'))
        scheduler.step()

        for key, value in zip(hist, (train_loss, val_loss, val_metric, test_metric)):
            hist[key].append(value)

        if is_best:
            best = {'best_epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss, 'val_metric': val_metric,
                    'test_loss': test_loss, 'test_metric': test_metric}
            best_state = copy.deepcopy(model.state_dict())
            if args.save_model:
                M.save_checkpoint(model, optimizer, model_save)

        np.savez_compressed(npz_path, epoch=np.arange(1, epoch + 2), metric=metric_name,
                            **{k: np.array(v) for k, v in hist.items()},
                            best_val_epoch=best['best_epoch'], test_metric_at_best_val=best['test_metric'])

        if epoch % step_plot == 0 or epoch == args.epochs - 1 or is_best:
            print(f"Epoch {epoch+1:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}, "
                  f"{metric_name}: {val_metric:.4f} | Test {metric_name}: {test_metric:.4f}" + (" *" if is_best else ""))

        if (epoch + 1) - best['best_epoch'] >= args.patience:
            early_stopped = True
            print(f"Early stopping at epoch {epoch+1}: no better validation metric for {args.patience} epochs.")
            break

    model.load_state_dict(best_state)
    seconds = time.time() - start
    print(f"Total execution time: {seconds:.6f} seconds")
    print(f"[{run_tag}] best validation epoch {best['best_epoch']} (val {metric_name} {best['val_metric']:.4f}) "
          f"-> test {metric_name} at that epoch: {best['test_metric']:.4f}")

    summary = {'seed': seed}
    summary.update(best)
    summary.update({'epochs_run': len(hist['train_loss']), 'early_stopped': early_stopped, 'seconds': seconds,
                    'curves_file': npz_path, 'checkpoint': model_save if args.save_model else None})
    summary.update(info)
    return summary


def main():
    args = get_args()
    M.apply_num_threads(args)
    name = args.dataset.upper()
    task = task_of(name)
    metric_name, higher = METRIC[task]
    if args.pre_train is not None or args.continue_train:
        raise SystemExit("--pre_train / --continue_train are not supported here: every run trains a fresh model.")
    if args.train_subset is not None and task == 'node':
        raise SystemExit("--train_subset is only for the graph datasets.")
    if args.model == 'control' and not args.new_agg and task == 'node':
        print("Note: --model control without --new_agg replaces the old circuit's layer (4 outputs).")

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    q_dev, w_shapes_dict, device = M.make_quantum_config(args)

    seeds = [args.seed + i for i in range(args.num_seeds)] if args.results else [args.seed]
    summaries = []
    for seed in seeds:
        summary = run(args, seed, q_dev, w_shapes_dict, device)
        if summary is None:      # --count_params
            return
        summaries.append(summary)
    if not args.results:
        return

    keys = ['batch_size', 'dataset', 'epochs', 'gamma', 'graphlet_size', 'hidden_channels', 'lr', 'model', 'new_agg',
            'no_Edge', 'no_pad', 'norm', 'num_ent_layers', 'num_gnn_layers', 'patience', 'step_size', 'seed', 'num_seeds']
    keys += ['node_split'] if task == 'node' else ['train_subset']
    config = {k: getattr(args, k) for k in sorted(keys)}
    config['dataset'] = name
    # options added later enter the config only when used, so earlier results keep their hash and file name
    if args.drop_atom_feats:
        if task != 'binary':
            raise SystemExit("--drop_atom_feats is only for the OGB molecule datasets.")
        config['drop_atom_feats'] = sorted(args.drop_atom_feats)
    if getattr(args, 'tag', None):
        config['tag'] = args.tag
    if getattr(args, 'num_threads', None):
        config['num_threads'] = args.num_threads
    config_hash = hashlib.sha1(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]

    values = [s['test_metric'] for s in summaries]
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    out = {
        'dataset': name, 'model': args.model, 'task': task, 'metric': metric_name,
        'higher_is_better': higher, 'config': config,
        'protocol': {
            'split': summaries[0]['split'],
            'runs': 'one per seed',
            'selection': f"epoch with the best validation {metric_name} (ties: lower validation loss)",
            'reported_metric': f"test {metric_name} at the best-validation epoch",
            'early_stopping_patience': args.patience, 'max_epochs': args.epochs,
        },
        'n_runs': len(summaries),
        f'test_{metric_name}_mean': mean, f'test_{metric_name}_std': std,
        f'test_{metric_name}': values,
        f'val_{metric_name}': [s['val_metric'] for s in summaries],
        'best_epochs': [s['best_epoch'] for s in summaries],
        'seeds': [s['seed'] for s in summaries],
        'runs': summaries, 'device': str(device), 'timestamp': M.timestamp,
    }
    summary_dir = os.path.join(M.result_dir, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    out_path = os.path.join(summary_dir, f"{name.lower()}_{args.model}_bench_{config_hash}.json")
    _save_json_atomic(out_path, out, indent=2)

    std_text = f"{std:.4f}" if std is not None else "n/a"
    print(f"\n{args.model} on {name} | {len(summaries)} seed(s)")
    print(f"Test {metric_name} at best-validation epoch: {mean:.4f} ± {std_text}")
    print(f"  per seed:    {[round(v, 4) for v in values]}")
    print(f"  best epochs: {out['best_epochs']}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
