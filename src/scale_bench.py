"""
Forward-pass scaling on synthetic graphs (F9). One (model, N, mean degree) per process.

  python scale_bench.py --model qgnn --new_agg --no_pad --norm batch --n_nodes 1000 --mean_degree 16 --threads 4

Graph: N nodes, N * mean_degree / 2 undirected edges drawn uniformly at random (no self-loops, duplicates removed),
7 random node features and 4 random edge features (the MUTAG input sizes), generated from --seed.
Measured in eval mode under torch.no_grad(): wall-clock of one forward pass (median of --repeats after one warm-up),
peak resident memory of the process, and for the star models the number of circuit executions and their qubit counts
(read with a forward pre-hook on the circuit layers: one execution per row of each batch given to a layer).
Writes ../results/scaling/scaling_<model>_N<N>_d<deg>_<timestamp>.json.
"""
import json
import os
import platform
import resource
import time

import numpy as np
import torch
from torch_geometric.utils import to_undirected, coalesce

import main as M


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    parser = M.build_parser()
    parser.add_argument('--n_nodes', type=int, required=True)
    parser.add_argument('--mean_degree', type=int, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--label', type=str, default='')
    parser.set_defaults(graphlet_size=5, hidden_channels=64, num_gnn_layers=3, num_ent_layers=1, device='cpu', seed=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    load_start = os.getloadavg()
    M.set_seed(args.seed)
    N, d = args.n_nodes, args.mean_degree
    g = torch.Generator().manual_seed(args.seed)
    m = N * d // 2
    src = torch.randint(0, N, (int(m * 1.05) + 8,), generator=g); dst = torch.randint(0, N, (int(m * 1.05) + 8,), generator=g)
    keep = src != dst
    ei = coalesce(torch.stack([torch.minimum(src[keep], dst[keep]), torch.maximum(src[keep], dst[keep])]))[:, :m]
    edge_index = to_undirected(ei, num_nodes=N)
    x = torch.rand(N, 7, generator=g); edge_attr = torch.rand(edge_index.shape[1], 4, generator=g)
    batch = torch.zeros(N, dtype=torch.long)
    deg = torch.bincount(edge_index[1], minlength=N)

    q_dev, w_shapes, device = M.make_quantum_config(args)
    rss0 = rss_mb()
    model = M.build_model(args, 'graph', None, None, q_dev, w_shapes, device, 7, 4, 2).to(device).eval()
    circuits = []          # (rows, qubits) of every call of a circuit layer
    if hasattr(model, 'qconvs'):
        for layer in model.qconvs.values():
            layer.register_forward_pre_hook(lambda mod, inp: circuits.append((int(inp[0].shape[0]), int(inp[0].shape[1]) // 2)))
    times = []
    with torch.no_grad():
        for r in range(args.repeats + 1):
            circuits.clear()
            t = time.perf_counter()
            model(x.to(device), edge_attr.to(device), edge_index.to(device), batch.to(device))
            if r:
                times.append(time.perf_counter() - t)
    n_exec = sum(c[0] for c in circuits)
    out = {
        'model': args.model, 'n_nodes': N, 'mean_degree': d, 'n_edges_undirected': int(edge_index.shape[1] // 2),
        'realised_mean_degree': float(deg.float().mean()), 'label': args.label,
        'config': {k: getattr(args, k) for k in ('graphlet_size', 'hidden_channels', 'num_gnn_layers', 'num_ent_layers',
                                                 'new_agg', 'no_pad', 'norm', 'seed', 'threads', 'repeats')},
        'device': str(device), 'cpu': platform.processor() or platform.machine(), 'torch_threads': torch.get_num_threads(),
        'loadavg_start': load_start, 'loadavg_end': os.getloadavg(),
        'forward_s': times, 'forward_s_median': float(np.median(times)),
        'rss_before_model_mb': rss0, 'peak_rss_mb': rss_mb(),
        'circuit_executions': n_exec, 'circuit_calls': len(circuits),
        'qubits_max': max((c[1] for c in circuits), default=0),
        'qubits_mean': float(sum(c[0] * c[1] for c in circuits) / n_exec) if n_exec else 0.0,
        'qubit_histogram': {str(q): sum(c[0] for c in circuits if c[1] == q) for q in sorted({c[1] for c in circuits})},
        'timestamp': M.timestamp,
    }
    os.makedirs(os.path.join(M.result_dir, 'scaling'), exist_ok=True)
    path = os.path.join(M.result_dir, 'scaling', f"scaling_{args.model}_N{N}_d{d}_{M.timestamp}.json")
    json.dump(out, open(path, 'w'), indent=1)
    print(f"{args.model} N={N} d={d}: {out['forward_s_median']:.3f} s, peak {out['peak_rss_mb']:.0f} MB, "
          f"{n_exec} circuits, max {out['qubits_max']} qubits -> {path}")


if __name__ == '__main__':
    main()
