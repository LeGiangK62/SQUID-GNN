"""Reproducible MUTAG checks for the Algorithm 3 egoQGNN reconstruction. Run from src/."""
import argparse
import json
import os

import numpy as np
import pennylane as qml
import torch
from torch.nn.functional import cross_entropy
from torch_geometric.data import Batch, Data

from data import load_tu_graph_split
from ego_qgnn import EgoQGNN, center_bloch, ego_plan, entangling_pairs
from main import set_seed
from perm_test import permute_edges, relabel_nodes


def circuit_check():
    """Compare independent statevector evolution and backprop to Pauli contraction."""
    max_output = max_grad = max_full_entropy = 0.
    for width in range(1, 6):
        @qml.qnode(qml.device('default.qubit', wires=width), interface='torch', diff_method='backprop')
        def state(features, weights):
            for wire in range(width):
                qml.RY(features[wire], wires=wire)
                w = weights[int(wire != 0)]
                qml.RX(w[0], wires=wire)
                qml.RY(w[1], wires=wire)
                qml.RZ(w[2], wires=wire)
            for pair in entangling_pairs(width):
                qml.CNOT(wires=pair)
            return qml.state()

        features = torch.randn(width, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        ket = state(features, weights)
        full = ket[:, None] @ ket.conj()[None, :]
        eig = torch.linalg.eigvalsh(full).clamp_min(0)
        max_full_entropy = max(max_full_entropy, abs((-torch.special.xlogy(eig, eig).sum()).item()))
        parts = ket.reshape(2, -1)
        rho = parts @ parts.mH
        truth = torch.stack((2 * rho[1, 0].real, 2 * rho[1, 0].imag, (rho[0, 0] - rho[1, 1]).real))
        edges = torch.stack((torch.arange(1, width), torch.zeros(width - 1, dtype=torch.long)))
        for cap in (2, 5):
            plan = ego_plan(width, edges, cap)
            actual = center_bloch(features, 1., weights, plan)[0]
            max_output = max(max_output, (actual - truth).abs().max().item())
            for a, b in zip(torch.autograd.grad(actual.sum(), (weights, features)),
                            torch.autograd.grad(truth.sum(), (weights, features), retain_graph=True)):
                max_grad = max(max_grad, (a - b).abs().max().item())
    assert max_output < 1e-12 and max_grad < 1e-12 and max_full_entropy < 1e-12
    return dict(max_bloch_error=max_output, max_gradient_error=max_grad,
                max_full_projector_entropy_nats=max_full_entropy)


def small_fit(dataset, split, per_class):
    set_seed(0)
    ids = [i for y in (0, 1) for i in [j for j in split['train'] if int(dataset[j].y) == y][:per_class]]
    graphs = [dataset[i] for i in ids]
    data = Batch.from_data_list(graphs)
    model = EgoQGNN()
    model.fit_mapping(graphs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for step in range(1001):
        out = model(data.x, data.edge_attr, data.edge_index, data.batch)
        loss = cross_entropy(out, data.y)
        correct = int((out.argmax(-1) == data.y).sum())
        if step == 0:
            initial_loss, initial_correct = loss.item(), correct
        if correct == len(ids) or step == 1000:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return dict(indices=ids, steps=step, initial_loss=initial_loss, final_loss=loss.item(),
                initial_correct=initial_correct, final_correct=correct, n=len(ids),
                logits_shape=list(out.shape), node_features_shape=list(data.x.shape))


@torch.no_grad()
def permutation_check(dataset, checkpoint, mapping='scalar', readout='poles'):
    model = EgoQGNN(mapping=mapping, readout=readout)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
    model.eval()
    g = torch.Generator().manual_seed(0)
    results = {}
    for name, transform in [('neighbor_order', permute_edges), ('node_relabel', relabel_nodes)]:
        changes, flips = [], 0
        for start in range(0, len(dataset), 16):
            graphs = list(dataset[start:start + 16])
            base = Batch.from_data_list(graphs)
            ref = model(base.x, None, base.edge_index, base.batch)
            for _ in range(5):
                altered = []
                for graph in graphs:
                    x, ei, _ = transform(graph.x, graph.edge_index, graph.edge_attr, g)
                    altered.append(Data(x=x, edge_index=ei))
                batch = Batch.from_data_list(altered)
                out = model(batch.x, None, batch.edge_index, batch.batch)
                changes.extend((out - ref).abs().amax(-1).tolist())
                flips += int((out.argmax(-1) != ref.argmax(-1)).sum())
        results[name] = dict(n=len(changes), mean_max_abs_delta=np.mean(changes),
                             max_abs_delta=max(changes), prediction_changes=flips)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint')
    p.add_argument('--mapping', choices=['scalar', 'onehot'], default='scalar')
    p.add_argument('--readout', choices=['poles', 'entropy'], default='poles')
    args = p.parse_args()
    if os.environ.get('OMP_NUM_THREADS') != '4':
        p.error('use OMP_NUM_THREADS=4')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    set_seed(0)
    ds, _, _, _, split = load_tu_graph_split('MUTAG', mode='kfold', seed=0, fold=0)
    if args.checkpoint:
        result = permutation_check(ds, args.checkpoint, args.mapping, args.readout)
    else:
        degrees = torch.cat([torch.bincount(g.edge_index[1], minlength=g.num_nodes) for g in ds])
        result = dict(n_graphs=len(ds), degree_histogram=degrees.bincount().tolist(),
                      atom_histogram=torch.cat([g.x.argmax(-1) for g in ds]).bincount().tolist(),
                      supervised_quantum=EgoQGNN().weights.numel(), mapping_quantum=1, classical=0,
                      statevector=circuit_check(), overfit_eight=small_fit(ds, split, 4), overfit_four=small_fit(ds, split, 2))
    print(json.dumps(result, indent=2))
