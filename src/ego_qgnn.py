"""egoQGNN reimplementation (Ai et al., arXiv:2201.05158v3).

The operational readout follows Algorithm 3. See IMPLEMENTATION_NOTES.md for
its disagreement with the entropy equations and for the circuit conventions.
"""
import math
from functools import lru_cache

import pennylane as qml
import torch
from torch import nn


def entangling_pairs(width):
    """Fig. 1 on three wires, extended to one CNOT per unordered pair (§4.2)."""
    pairs = [(i + 1, i) for i in range(width - 1)]
    if width >= 3:
        pairs.append((0, width - 1))
    for gap in range(2, width - 1):
        pairs.extend((i + gap, i) for i in range(width - gap))
    return pairs


@lru_cache(maxsize=None)
def center_observables(width):
    """Pull the three center Pauli operators back through U_ent.

    Under CNOT, X on the control also acts on the target, and Z on the
    target also acts on the control. Y = iXZ fixes the sign of each word.
    Each word's expectation on the pre-CNOT product state factorizes.
    """
    words, signs = [], []
    for axis in ('X', 'Y', 'Z'):
        x = [axis in ('X', 'Y')] + [False] * (width - 1)
        z = [axis in ('Z', 'Y')] + [False] * (width - 1)
        for control, target in reversed(entangling_pairs(width)):
            x[target] ^= x[control]
            z[control] ^= z[target]
        # Lookup indices for the local expectation vector [I, X, Y, Z].
        words.append([((0, 3), (1, 2))[a][b] for a, b in zip(x, z)])
        n_y = sum(a and b for a, b in zip(x, z))
        signs.append((-1) ** ((n_y - int(axis == 'Y')) // 2))
    return words, signs


def ego_plan(n_nodes, edges, wire_budget):
    """Group inbound neighbors in edge-list order. Compile products once per batch."""
    src, dst = edges
    order = torch.argsort(dst, stable=True)
    degree = torch.bincount(dst, minlength=n_nodes)
    starts = degree.cumsum(0) - degree
    nodes = torch.arange(n_nodes, device=edges.device)
    neighbors = src[order]
    groups = []
    for d in degree.unique().tolist():
        centers = nodes[degree == d]
        offsets = torch.arange(d, device=edges.device)
        leaves = neighbors[starts[centers, None] + offsets]
        # Rows of local expectation table are [all centers; all neighbor roles].
        ids = torch.cat((centers[:, None], leaves + n_nodes), dim=1)
        words, signs = center_observables(d + 1)
        ops = torch.tensor(words, device=edges.device)
        index = ids[:, None, :] * 4 + ops
        groups.append((centers, index.split(wire_budget, dim=-1),
                       torch.tensor(signs, device=edges.device)))
    return groups


def center_bloch(features, mapping, weights, groups):
    """Exact analytic PennyLane gate-matrix simulation of the reduced center.

    Fuse U_cov by role and evaluate U_ent in the Heisenberg picture. This
    avoids running a statevector QNode separately for every node and hop.
    """
    angle = mapping * features
    inputs = qml.RY.compute_matrix(angle)[..., 0]
    rx, ry, rz = weights.unbind(dim=1)
    rotate_z = qml.RZ.compute_matrix(rz)
    rotation = rotate_z @ qml.RY.compute_matrix(ry).to(rotate_z.dtype) @ qml.RX.compute_matrix(rx)
    a, b = (inputs.to(rotation.dtype) @ rotation.transpose(-1, -2)).unbind(-1)
    coherence = a.conj() * b
    local = torch.stack((torch.ones_like(a.real), 2 * coherence.real,
                         2 * coherence.imag, a.abs().square() - b.abs().square()), dim=-1)
    local = local.flatten()
    blocks, ids = [], []
    for centers, chunks, signs in groups:
        value = local[chunks[0]].prod(-1)
        for chunk in chunks[1:]:
            value = value * local[chunk].prod(-1)
        blocks.append(value * signs)
        ids.append(centers)
    return torch.cat(blocks)[torch.argsort(torch.cat(ids))]


def center_entropy(bloch):
    """Eq. 11 on the reduced single-qubit density matrix, in nats."""
    p = ((1 - torch.linalg.vector_norm(bloch, dim=-1)) / 2).clamp(0, 0.5)
    # At a pure state use 0 log 0 = 0, with a finite numerical derivative.
    return -p * p.clamp_min(torch.finfo(p.dtype).eps).log() - (1 - p) * torch.log1p(-p)


class EgoQGNN(nn.Module):
    def __init__(self, layers=3, wire_budget=5, mapping='scalar', readout='poles', num_labels=7):
        super().__init__()
        if layers < 1 or wire_budget < 1:
            raise ValueError("egoQGNN needs at least one layer and one available wire")
        self.wire_budget = wire_budget
        if mapping not in ('scalar', 'onehot') or readout not in ('poles', 'entropy'):
            raise ValueError("Unsupported egoQGNN mapping or readout")
        self.categorical = mapping == 'onehot'
        shape = (num_labels,) if self.categorical else ()
        self.mapping = nn.Parameter(torch.empty(shape, dtype=torch.float64).uniform_(0, 2 * math.pi),
                                    requires_grad=False)
        self.weights = nn.Parameter(torch.empty(layers, 2, 3, dtype=torch.float64)
                                    .uniform_(0, 2 * math.pi))
        self.references = nn.Parameter(torch.zeros(2, dtype=torch.float64)) if readout == 'entropy' else None

    def fit_mapping(self, training_graphs, lr=0.005):
        """Algorithm 2, weighting pairs by their multiplicities in training nodes."""
        labels = torch.cat([g.x.argmax(-1) for g in training_graphs]).to(self.mapping.device)
        values, counts = labels.unique(return_counts=True)
        if values.numel() < 2:
            return
        gaps = (values[:, None] - values).abs().to(self.mapping.dtype)
        mask = gaps > 0
        # Distinct one-hot vectors all have Euclidean distance sqrt(2).
        distances = mask.to(gaps.dtype) if self.categorical else gaps / gaps.max()
        mass = counts[:, None] * counts
        mass = mass / counts.sum().double().square()
        angle = nn.Parameter(self.mapping.detach().clone())
        opt = torch.optim.Adam([angle], lr=lr)
        best_loss, best_angle = math.inf, angle.detach().clone()
        for step in range(51):
            # <RY(a)0|RY(b)0> = cos((a-b)/2), always real. Diagonal pairs
            # have exactly zero loss. Exclude them from the acos derivative.
            if self.categorical:
                encoded = angle[values]
                angle_gaps = (encoded[:, None] - encoded)[mask]
            else:
                angle_gaps = angle * gaps[mask]
            dot = (angle_gaps / 2).cos().clamp(-1 + 1e-15, 1 - 1e-15)
            arc = dot.acos()
            loss = (mass[mask] * (distances[mask] - arc / arc.max()).abs()).sum()
            if loss.item() < best_loss:
                best_loss, best_angle = loss.item(), angle.detach().clone()
            if step == 50 or best_loss < 1e-12:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.mapping.copy_(best_angle)

    def final_bloch(self, x, edge_index):
        # The seven RY(theta_j x_j) gates commute. With one-hot data their
        # product is precisely one RY with angle x @ theta. Later hops receive
        # a scalar entropy in radians, outside the categorical mapping domain.
        if self.categorical:
            features = x.to(self.mapping.dtype) @ self.mapping
            scale = 1.0
        else:
            features = x.argmax(-1).to(self.mapping.dtype)
            scale = self.mapping
        groups = ego_plan(len(features), edge_index, self.wire_budget)
        for i, weights in enumerate(self.weights):
            bloch = center_bloch(features, scale, weights, groups)
            if i + 1 < len(self.weights):
                features = center_entropy(bloch)
        return bloch

    @staticmethod
    def summed_entropy(bloch, batch):
        return bloch.new_zeros(int(batch.max()) + 1).index_add(0, batch, center_entropy(bloch))

    def prepare_training(self, graphs, lr):
        self.fit_mapping(graphs, lr=0.005 if self.categorical else lr)
        if self.references is not None:
            from torch_geometric.data import Batch
            data = Batch.from_data_list(list(graphs)).to(self.weights.device)
            with torch.no_grad():
                h = self.summed_entropy(self.final_bloch(data.x, data.edge_index), data.batch)
                # Eq. 19 prefers the more distant reference. Put reference 0
                # at the initial training centroid for class 1, and vice versa.
                self.references.copy_(torch.stack([h[data.y.view(-1) == y].mean() for y in (1, 0)]))

    def forward(self, x, edge_attr, edge_index, batch):
        bloch = self.final_bloch(x, edge_index)
        # Algorithm 3: H = sum_v rho_v = (N I + sum_v r_v . sigma)/2.
        if batch is None:
            batch = torch.zeros(len(x), device=x.device, dtype=torch.long)
        if self.references is not None:
            return (self.summed_entropy(bloch, batch)[:, None] - self.references).abs()
        size = torch.bincount(batch).to(bloch.dtype)
        total = bloch.new_zeros((len(size), 3)).index_add(0, batch, bloch)
        x_sum, y_sum, z_sum = total.unbind(-1)
        common = (size - 1).square() + x_sum.square() + y_sum.square()
        # Positive Frobenius distances preserve the printed >= class-0 rule.
        return (torch.stack((common + (z_sum - 1).square(),
                             common + (z_sum + 1).square()), dim=-1) / 2).sqrt()
