"""
Permutation-invariance test for a trained SQUID-GNN graph classifier (no training).

For every graph, the logits of the original graph are compared with the logits after
  1. permuting the neighbor order   (edges of edge_index / edge_attr shuffled together)
  2. relabeling the nodes           (node ids permuted, x and edge_index updated consistently)
  3. both
  4. control, NOT a symmetry        (node features shuffled without touching the edges)
and |delta logit| = max over classes of |logit_transformed - logit_original| is reported.

Run from src/, with the same model flags as the training command, e.g.

  python perm_test.py --checkpoint ../results/model/<file>.pt \
      --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --new_agg --no_pad --norm batch
"""
import argparse

import torch

from data import _load_tu_dataset
from main import make_quantum_config, build_model


def get_args():
    p = argparse.ArgumentParser(description="Permutation-invariance test of a trained SQUID-GNN")
    p.add_argument('--checkpoint', type=str, required=True, help='.pt file saved by main.py --save_model')
    p.add_argument('--dataset', type=str, default='MUTAG')
    p.add_argument('--num_perms', type=int, default=5, help='random permutations per graph and per transformation')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cpu')
    # model flags: must match the run that produced the checkpoint
    p.add_argument('--model', type=str, default='qgnn', choices=['qgnn', 'control'])
    p.add_argument('--graphlet_size', type=int, default=5)
    p.add_argument('--hidden_channels', type=int, default=64)
    p.add_argument('--num_gnn_layers', type=int, default=3)
    p.add_argument('--num_ent_layers', type=int, default=1)
    p.add_argument('--new_agg', action='store_true')
    p.add_argument('--no_pad', action='store_true')
    p.add_argument('--norm', type=str, default='layer', choices=['layer', 'batch', 'none'])
    p.add_argument('--no_Edge', action='store_true')
    return p.parse_args()


def permute_edges(x, edge_index, edge_attr, g):
    perm = torch.randperm(edge_index.shape[1], generator=g)
    return x, edge_index[:, perm], (edge_attr[perm] if edge_attr is not None else None)


def relabel_nodes(x, edge_index, edge_attr, g):
    perm = torch.randperm(x.shape[0], generator=g)      # old id i -> new id perm[i]
    new_x = torch.empty_like(x)
    new_x[perm] = x
    return new_x, perm[edge_index], edge_attr


def both(x, edge_index, edge_attr, g):
    return relabel_nodes(*permute_edges(x, edge_index, edge_attr, g), g)


def shuffle_features_only(x, edge_index, edge_attr, g):
    return x[torch.randperm(x.shape[0], generator=g)], edge_index, edge_attr


TRANSFORMS = [
    ("neighbor order permuted", permute_edges),
    ("nodes relabeled", relabel_nodes),
    ("both", both),
    ("control: node features shuffled (not a symmetry)", shuffle_features_only),
]


@torch.no_grad()
def main():
    args = get_args()
    device = torch.device(args.device)
    dataset = _load_tu_dataset(args.dataset, '../data')

    q_dev, w_shapes, _ = make_quantum_config(args)
    node_dim = dataset[0].x.shape[1]
    edge_dim = 0 if (args.no_Edge or dataset[0].edge_attr is None) else dataset[0].edge_attr.shape[1]
    model = build_model(args, 'graph', None, dataset, q_dev, w_shapes, device, node_dim, edge_dim, dataset.num_classes)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu')['model_state_dict'])
    model = model.to(device).eval()

    def logits(x, edge_index, edge_attr):
        batch = torch.zeros(x.shape[0], dtype=torch.long, device=device)
        ea = edge_attr.to(device) if edge_attr is not None else None
        return model(x.to(device), ea, edge_index.to(device), batch).double().cpu().view(-1)

    max_neighbors = args.graphlet_size - 1
    g = torch.Generator().manual_seed(args.seed)
    deltas = {name: [] for name, _ in TRANSFORMS}
    flips = {name: 0 for name, _ in TRANSFORMS}
    logit_scale, n_used, n_skipped = [], 0, 0

    for data in dataset:
        in_degree = torch.bincount(data.edge_index[1], minlength=data.num_nodes)
        if int(in_degree.max()) > max_neighbors:
            n_skipped += 1          # random neighbor sampling would be active: not a test of the circuit
            continue
        n_used += 1
        ref = logits(data.x, data.edge_index, data.edge_attr)
        logit_scale.append(ref.abs().max().item())
        for name, transform in TRANSFORMS:
            for _ in range(args.num_perms):
                out = logits(*transform(data.x, data.edge_index, data.edge_attr, g))
                deltas[name].append((out - ref).abs().max().item())
                flips[name] += int(out.argmax() != ref.argmax())

    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Dataset {args.dataset.upper()}: {n_used} graphs tested, {args.num_perms} permutations each "
          f"({n_skipped} graphs skipped: a node has more than {max_neighbors} neighbors, so neighbor sampling is random)")
    print(f"Typical |logit| of the original graphs: mean {sum(logit_scale) / len(logit_scale):.3f}, "
          f"max {max(logit_scale):.3f} (float32 model)\n")
    print("| Transformation | max abs delta logit | mean abs delta logit | prediction changes |")
    print("|---|---|---|---|")
    for name, _ in TRANSFORMS:
        d = torch.tensor(deltas[name])
        print(f"| {name} | {d.max().item():.2e} | {d.mean().item():.2e} | {flips[name]} / {len(d)} |")


if __name__ == "__main__":
    main()
