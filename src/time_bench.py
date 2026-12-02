"""
Timing and memory of one model on MUTAG (T10). One model per process, so that the peak memory is that model's.

  python time_bench.py --model qgnn --new_agg --no_pad --norm batch --threads 4

Measures, on the seed-0 / fold-0 split of the protocol (152 train / 17 val / 19 test graphs), batch size --batch_size:
  train_epoch_s   wall-clock of one training epoch (forward + backward + Adam step over the training set)
  eval_epoch_s    wall-clock of evaluating train + val + test once (what the protocol does after every epoch)
  latency_ms      end-to-end inference time of one graph (batch of 1: collate -> device -> forward -> argmax), every test graph
  peak_rss_mb     maximum resident set size of the process; rss_before_model_mb is the value before the model is built
Writes ../results/timing/mutag_timing_<model>_<timestamp>.json with the full configuration and the machine load.
"""
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import torch

import main as M
from data import load_tu_graph_split
from torch_geometric.loader import DataLoader
from utils import train_graph, test_graph


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    parser = M.build_parser()
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--timed_epochs', type=int, default=5)
    parser.add_argument('--label', type=str, default='', help="free text stored in the file, e.g. 'idle machine'")
    parser.set_defaults(dataset='MUTAG', graphlet_size=5, hidden_channels=64, num_gnn_layers=3, num_ent_layers=1,
                        lr=0.005, batch_size=32, device='cpu', seed=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    load_start = os.getloadavg()
    M.set_seed(args.seed)
    q_dev, w_shapes, device = M.make_quantum_config(args)
    dataset, train_loader, val_loader, test_loader, split = load_tu_graph_split(
        name='MUTAG', path='../data', seed=args.seed, mode='kfold', fold=0, n_folds=10, val_frac=0.1,
        batch_size=args.batch_size, split_dir=os.path.join(M.result_dir, 'splits'))
    rss0 = rss_mb()
    model = M.build_model(args, 'graph', None, dataset, q_dev, w_shapes, device, dataset[0].x.shape[1],
                          dataset[0].edge_attr.shape[1], dataset.num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = M.make_criterion(args)

    train_t, eval_t = [], []
    for e in range(args.warmup + args.timed_epochs):
        t = time.perf_counter(); train_graph(model, optimizer, train_loader, criterion, device); a = time.perf_counter() - t
        t = time.perf_counter()
        for loader in (train_loader, val_loader, test_loader):
            test_graph(model, loader, criterion, device, dataset.num_classes)
        b = time.perf_counter() - t
        if e >= args.warmup:
            train_t.append(a); eval_t.append(b)

    model.eval()
    lat = []
    with torch.no_grad():
        for rep in range(4):                      # first repetition = warm-up
            for data in DataLoader(test_loader.dataset, batch_size=1, shuffle=False):
                t = time.perf_counter()
                data = data.to(device)
                model(data.x, data.edge_attr, data.edge_index, data.batch).argmax(-1)
                if rep:
                    lat.append((time.perf_counter() - t) * 1000)
    out = {
        'dataset': 'MUTAG', 'model': args.model, 'label': args.label,
        'config': {k: getattr(args, k) for k in ('graphlet_size', 'hidden_channels', 'num_gnn_layers', 'num_ent_layers', 'lr',
                                                 'batch_size', 'new_agg', 'no_pad', 'norm', 'seed', 'threads', 'warmup', 'timed_epochs')},
        'split': {'seed': args.seed, 'fold': 0, 'n_train': split['n_train'], 'n_val': split['n_val'], 'n_test': split['n_test']},
        'device': str(device), 'cpu': platform.processor() or platform.machine(), 'cpu_count': os.cpu_count(),
        'torch_threads': torch.get_num_threads(), 'torch': torch.__version__,
        'loadavg_start': load_start, 'loadavg_end': os.getloadavg(),
        'train_epoch_s': train_t, 'eval_epoch_s': eval_t, 'latency_ms': lat,
        'train_epoch_s_mean': float(np.mean(train_t)), 'train_epoch_s_std': float(np.std(train_t, ddof=1)),
        'eval_epoch_s_mean': float(np.mean(eval_t)),
        'latency_ms_mean': float(np.mean(lat)), 'latency_ms_median': float(np.median(lat)), 'latency_ms_std': float(np.std(lat, ddof=1)),
        'rss_before_model_mb': rss0, 'peak_rss_mb': rss_mb(), 'timestamp': M.timestamp,
        'definitions': __doc__.strip().split('Measures')[1],
    }
    os.makedirs(os.path.join(M.result_dir, 'timing'), exist_ok=True)
    path = os.path.join(M.result_dir, 'timing', f"mutag_timing_{args.model}_{M.timestamp}.json")
    json.dump(out, open(path, 'w'), indent=1)
    print(f"{args.model}: train epoch {out['train_epoch_s_mean']:.3f} s, latency {out['latency_ms_mean']:.2f} ms, "
          f"peak RSS {out['peak_rss_mb']:.0f} MB, load {load_start[0]:.1f} -> {path}")


if __name__ == '__main__':
    main()
