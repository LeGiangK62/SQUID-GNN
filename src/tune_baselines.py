"""
Hyperparameter search for the classical graph baselines (gin, gcn, gat, sage, trans) on the
TUDataset graph path. Same splits, same training loop and same selection rule as main.py.

For every fold of the stratified k-fold split:
  1. every configuration of the grid is trained on the fold's train split (early stopping on validation);
  2. the configuration with the best validation accuracy is selected
     (ties: lower validation loss, then the earlier configuration in the grid);
  3. the reported number is that configuration's test accuracy at its best-validation epoch.
The test split is never used to choose a configuration or an epoch.

Grid: --grid_lr x --grid_hidden x --grid_layers x --grid_dropout, plus the untuned configuration
(--lr, --hidden_channels, --num_gnn_layers, each model's built-in dropout) so that the search can
fall back to it. All other flags are the ones of main.py.

Run from src/, e.g.

  python tune_baselines.py --dataset MUTAG --model gin --seeds 0 1 2 \
      --hidden_channels 64 --num_gnn_layers 3 --epochs 50 --patience 30 --lr 0.005 \
      --step_size 10 --gamma 0.9 --split_mode kfold

One JSON per seed is written to ../results/summary_tuned/.
"""
import copy
import argparse
import hashlib
import itertools
import json
import os
import time

import numpy as np
import torch

import main as M


def get_args():
    parser = M.build_parser()
    parser.description = "Per-fold validation search for the TU classical and egoQGNN graph baselines"
    parser.add_argument('--seeds', type=int, nargs='+', default=[0], help='one full k-fold search per seed')
    parser.add_argument('--grid_lr', type=float, nargs='+')
    parser.add_argument('--grid_epochs', type=int, nargs='+', default=argparse.SUPPRESS,
                        help='egoQGNN epoch ceilings, crossed with --grid_lr')
    parser.add_argument('--grid_hidden', type=int, nargs='+', default=[32, 64])
    parser.add_argument('--grid_layers', type=int, nargs='+', default=[2, 4])
    parser.add_argument('--grid_dropout', type=float, nargs='+', default=[0.0, 0.5])
    parser.add_argument('--no_default_config', action='store_true',
                        help='do not add the untuned configuration (--lr, --hidden_channels, --num_gnn_layers, '
                             'built-in dropout) to the grid')
    args = parser.parse_args()
    if args.grid_lr is None:
        args.grid_lr = [0.005, 0.02, 0.05, 0.1] if args.model == 'egoqgnn' else [0.01, 0.001]
    return args


def make_grid(args):
    """List of {'lr', 'hidden_channels', 'num_gnn_layers', 'dropout'}; the untuned configuration comes first."""
    grid = []
    if args.model == 'egoqgnn':
        if not args.no_default_config:
            grid.append({'lr': args.lr, 'epochs': args.epochs})
        for lr, epochs in itertools.product(args.grid_lr, getattr(args, 'grid_epochs', [50, 200])):
            cfg = {'lr': lr, 'epochs': epochs}
            if cfg not in grid:
                grid.append(cfg)
        return grid
    if not args.no_default_config:
        grid.append({'lr': args.lr, 'hidden_channels': args.hidden_channels,
                     'num_gnn_layers': args.num_gnn_layers, 'dropout': None})
    for lr, hidden, layers, dropout in itertools.product(args.grid_lr, args.grid_hidden,
                                                         args.grid_layers, args.grid_dropout):
        cfg = {'lr': lr, 'hidden_channels': hidden, 'num_gnn_layers': layers, 'dropout': dropout}
        if cfg not in grid:
            grid.append(cfg)
    return grid


def main():
    args = get_args()
    ego = args.model == 'egoqgnn'
    if not ego and args.model not in M.TU_CLASSICAL_BASELINES:
        raise SystemExit(f"Unsupported baseline '{args.model}'.")
    if ego:
        M.apply_num_threads(args)
    elif hasattr(args, 'grid_epochs'):
        raise SystemExit('--grid_epochs applies to egoQGNN.')
    if args.dataset.upper() not in M.TU_GRAPH_DATASETS:
        raise SystemExit(f"tune_baselines.py only supports the TUDataset graph datasets {M.TU_GRAPH_DATASETS}.")
    if args.split_mode != 'kfold':
        raise SystemExit("tune_baselines.py needs --split_mode kfold.")
    args.results = True        # only so that the shared argument checks see a --results run
    args.fold_ids = None
    M.check_tu_args(args)

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    q_dev, w_shapes_dict, device = M.make_quantum_config(args)

    grid = make_grid(args)
    tuned_keys = tuple(grid[0])

    # Everything that defines the search except the seed: one file name per (dataset, model, base config, grid).
    base_args = copy.copy(args)
    base_config, _ = M.tu_config(base_args)
    search_options = ('seeds', 'grid_lr', 'grid_hidden', 'grid_layers', 'grid_dropout', 'grid_epochs', 'no_default_config')
    for key in tuned_keys + ('seed',) + search_options:
        base_config.pop(key, None)
    search_hash = hashlib.sha1(json.dumps({'base': base_config, 'grid': grid}, sort_keys=True).encode()).hexdigest()[:8]

    out_dir = os.path.join(M.result_dir, 'summary_tuned')
    os.makedirs(out_dir, exist_ok=True)
    print(f"Grid search: {args.model} on {args.dataset.upper()} | {len(grid)} configurations x {args.folds} folds "
          f"x {len(args.seeds)} seed(s) | device {device}")

    for seed in args.seeds:
        out_path = os.path.join(out_dir, f"{args.dataset.lower()}_{args.model}_kfold_tuned_seed{seed}_{search_hash}.json")
        start = time.time()
        folds = []
        shared_runs = []
        run_base = copy.copy(args)
        if ego:
            for key in search_options:
                vars(run_base).pop(key, None)
            run_base.seed = seed
            cache = os.path.join(M.result_dir, 'summary_tuned', 'trials', f'{args.model}_{search_hash}_seed{seed}')
            os.makedirs(cache, exist_ok=True)
        for fold in range(args.folds):
            trials = []
            best_idx = None
            for idx, cfg in enumerate(grid):
                run_args = copy.copy(run_base)
                run_args.seed = seed
                for key in tuned_keys:
                    setattr(run_args, key, cfg[key])
                part = os.path.join(cache, f'fold{fold}_trial{idx}.json') if ego else None
                s = None
                if part and os.path.isfile(part):
                    with open(part) as f:
                        s = json.load(f)
                    if (not os.path.isfile(s['curves_file']) or
                            (args.save_model and not os.path.isfile(s.get('checkpoint') or ''))):
                        s = None
                if s is None:
                    s = M.run_tu_graph(run_args, seed, fold, q_dev, w_shapes_dict, device, save_curves=ego)
                    if part:
                        tmp = part + f'.tmp{os.getpid()}'
                        with open(tmp, 'w') as f:
                            json.dump(s, f)
                        os.replace(tmp, part)
                trial = {'config': cfg, 'val_acc': s['val_acc'], 'val_loss': s['val_loss'],
                         'test_acc': s['test_acc'], 'best_epoch': s['best_epoch'], 'epochs_run': s['epochs_run']}
                if ego:
                    trial.update({k: s[k] for k in ('train_acc', 'train_loss', 'curves_file', 'checkpoint')})
                    trial['run_file'] = part
                    if idx == 0 and not args.no_default_config:
                        shared_runs.append(s)
                trials.append(trial)
                # validation only: higher accuracy, ties -> lower loss, then the earlier configuration
                if best_idx is None or M._is_better(s['val_acc'], s['val_loss'], trials[best_idx], 'acc'):
                    best_idx = idx
            chosen = trials[best_idx]
            folds.append({
                'fold': fold,
                'selected_config': chosen['config'],
                'val_acc': chosen['val_acc'], 'val_loss': chosen['val_loss'],
                'test_acc': chosen['test_acc'], 'best_epoch': chosen['best_epoch'],
                'untuned_test_acc': None if args.no_default_config else trials[0]['test_acc'],
                'trials': trials,
            })
            if ego:
                folds[-1].update({k: chosen[k] for k in ('train_acc', 'train_loss', 'curves_file', 'checkpoint', 'run_file')})
            print(f"\n[tuned | seed {seed} | fold {fold}] selected {chosen['config']} "
                  f"(val acc {chosen['val_acc']:.4f}) -> test acc {chosen['test_acc']:.4f}")

            test_accs = [f['test_acc'] for f in folds]
            out = {
                'dataset': args.dataset.upper(),
                'model': args.model,
                'seed': seed,
                'complete': len(folds) == args.folds,
                'protocol': {
                    'split_mode': 'kfold',
                    'config_selection': 'per fold: configuration with the best validation accuracy '
                                        '(ties: lower validation loss, then grid order)',
                    'epoch_selection': 'epoch with the best validation accuracy (ties: lower validation loss)',
                    'reported_metric': "test accuracy of the selected configuration at its best-validation epoch",
                    'early_stopping_patience': args.patience,
                    'max_epochs': max(c['epochs'] for c in grid) if ego else args.epochs,
                },
                'base_config': base_config,
                'grid': grid,
                'n_folds_done': len(folds),
                'test_acc_mean': float(np.mean(test_accs)),
                'test_acc_std': float(np.std(test_accs, ddof=1)) if len(test_accs) > 1 else None,
                'test_acc': test_accs,
                'val_acc': [f['val_acc'] for f in folds],
                'selected_configs': [f['selected_config'] for f in folds],
                'untuned_test_acc': [f['untuned_test_acc'] for f in folds],
                'folds': folds,
                'device': str(device),
                'timestamp': M.timestamp,
                'seconds': time.time() - start,
            }
            tmp_path = out_path + f".tmp{os.getpid()}"
            with open(tmp_path, 'w') as f:
                json.dump(out, f, indent=2)
            os.replace(tmp_path, out_path)      # the file is rewritten after every fold

        if shared_runs:
            M.write_tu_summary(run_base, shared_runs, str(device), M.timestamp)
        std = out['test_acc_std']
        print(f"\n{args.model} on {args.dataset.upper()} | tuned | seed {seed} | {len(folds)} folds")
        print(f"Test acc of the selected configurations: {out['test_acc_mean']:.4f} ± {std:.4f}")
        if not args.no_default_config:
            print(f"Untuned configuration on the same folds:  {float(np.mean(out['untuned_test_acc'])):.4f}")
        print(f"Saved to {out_path} ({out['seconds'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
