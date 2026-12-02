"""
Opt-in diagnostics for the training scripts (--log_grad, --log_dirichlet). Nothing here changes training:
every function runs in eval mode (no dropout, BatchNorm uses its running statistics and does not update them),
restores the random-number state of python / numpy / torch it found, clears the gradients it created and puts
the model back in the mode it was in. A run with a diagnostics flag gives the same curves as the run without it.
"""
import contextlib
import random

import numpy as np
import pennylane as qml
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader


@contextlib.contextmanager
def untouched(model):
    """Eval mode, RNG state and gradients restored on exit."""
    was_training = model.training
    py, npy, tcpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    tcuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    model.eval()
    try:
        yield
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        random.setstate(py); np.random.set_state(npy); torch.set_rng_state(tcpu)
        if tcuda is not None:
            torch.cuda.set_rng_state_all(tcuda)


def split_params(model):
    """(quantum, classical) trainable parameters: quantum = parameters of the PennyLane TorchLayers."""
    q_ids = set()
    for m in model.modules():
        if isinstance(m, qml.qnn.TorchLayer):
            q_ids.update(id(p) for p in m.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    return [p for p in params if id(p) in q_ids], [p for p in params if id(p) not in q_ids]


def _loss(model, data, criterion):
    out = model(data.x, data.edge_attr, data.edge_index, data.batch)
    return criterion(out, data.y)


def grad_diagnostics(model, dataset, criterion, device, per_graph=False, batch_size=32):
    """
    Full-batch quantities on `dataset` (the training graphs) at the current weights, eval mode:
      loss            mean loss L
      grad_sq         ||grad L||^2 over all trainable parameters; grad_sq_quantum / grad_sq_classical: the two parts
    per_graph=True adds, for every graph g, the gradient of its own loss with respect to the circuit parameters:
      pg_grad [n_graphs, n_quantum_params], pg_nodes [n_graphs], pg_loss [n_graphs]
    (the variance of pg_grad over graphs is the per-graph gradient variance; pg_nodes allows binning by graph size).
    """
    q_params, c_params = split_params(model)
    out = {}
    with untouched(model):
        model.zero_grad(set_to_none=True)
        n, total = len(dataset), 0.0
        for data in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            data = data.to(device)
            loss = _loss(model, data, criterion) * (data.num_graphs / n)
            loss.backward()
            total += float(loss)
        sq = lambda ps: float(sum((p.grad.detach() ** 2).sum() for p in ps if p.grad is not None))
        out.update(loss=total, grad_sq_quantum=sq(q_params), grad_sq_classical=sq(c_params))
        out['grad_sq'] = out['grad_sq_quantum'] + out['grad_sq_classical']
        if per_graph and q_params:
            grads, nodes, losses = [], [], []
            for data in DataLoader(dataset, batch_size=1, shuffle=False):
                data = data.to(device)
                loss = _loss(model, data, criterion)
                g = torch.autograd.grad(loss, q_params, allow_unused=True)
                grads.append(torch.cat([(torch.zeros_like(p) if x is None else x).reshape(-1)
                                        for x, p in zip(g, q_params)]).cpu().numpy())
                nodes.append(int(data.num_nodes)); losses.append(float(loss))
            out.update(pg_grad=np.array(grads), pg_nodes=np.array(nodes), pg_loss=np.array(losses))
    return out


def _energy(x, edge_index, batch, num_graphs):
    """Per-graph Dirichlet energy  sum_{(i,j) in E} || x_i / sqrt(1 + d_i) - x_j / sqrt(1 + d_j) ||^2  (each undirected
    edge once) and per-graph squared Frobenius norm of x."""
    src, dst = edge_index[0], edge_index[1]
    deg = torch.bincount(dst, minlength=x.shape[0]).to(x.dtype)
    xn = x / torch.sqrt(1.0 + deg).unsqueeze(-1)
    e = ((xn[src] - xn[dst]) ** 2).sum(-1) * 0.5          # every undirected edge appears twice in edge_index
    energy = torch.zeros(num_graphs, dtype=x.dtype, device=x.device).index_add(0, batch[src], e)
    norm = torch.zeros(num_graphs, dtype=x.dtype, device=x.device).index_add(0, batch, (x ** 2).sum(-1))
    return energy, norm


@torch.no_grad()
def dirichlet_energy(model, dataset, device, batch_size=32):
    """
    Dirichlet energy of the node embeddings after every message-passing layer (index 0 = before the first layer),
    averaged over the graphs of `dataset`. Embeddings are read with forward hooks, the model code is not touched:
      star models (SQUID / control): h_0 = input MLP output, h_l = h_{l-1} + norm_l(update_l)   (as in encode_nodes)
      GCN / GraphSAGE / GAT / Transformer graph baselines: h_l = relu(conv_l(.)) (their forward applies relu + dropout)
      GIN / HQGNN graph baselines: h_l = conv_l(.)  (their forward applies nothing between layers); h_0 = raw features
    Returns {'energy': [...], 'norm_sq': [...], 'rayleigh': [...]} with one value per layer index, where
    rayleigh = mean over graphs of energy / norm_sq (scale-free; over-smoothing drives it to 0).
    """
    star = hasattr(model, 'qconvs') and hasattr(model, 'norms')
    relu_after = type(model).__name__ in ('GCN_Graph', 'GAT_Graph', 'GraphSAGE_Graph', 'Transformer_Graph')
    captured, handles = {}, []
    if star:
        handles.append(model.input_node.register_forward_hook(lambda m, i, o: captured.__setitem__('h0', o)))
        for l in range(model.hop_neighbor):
            handles.append(model.norms[f"lay{l+1}"].register_forward_hook(
                lambda m, i, o, l=l: captured.__setitem__(l, o)))
        n_layers = model.hop_neighbor
    else:
        for l, conv in enumerate(model.convs):
            handles.append(conv.register_forward_hook(lambda m, i, o, l=l: captured.__setitem__(l, o)))
        n_layers = len(model.convs)
    sums = np.zeros((3, n_layers + 1)); count = 0
    try:
        with untouched(model):
            for data in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                data = data.to(device)
                captured.clear()
                model(data.x, data.edge_attr, data.edge_index, data.batch)
                if star:
                    embs = [captured['h0']]
                    for l in range(n_layers):
                        embs.append(embs[-1] + captured[l])
                else:
                    embs = [data.x.float()] + [F.relu(captured[l]) if relu_after else captured[l] for l in range(n_layers)]
                for l, h in enumerate(embs):
                    e, nrm = _energy(h.double(), data.edge_index, data.batch, data.num_graphs)
                    sums[0, l] += float(e.sum()); sums[1, l] += float(nrm.sum())
                    sums[2, l] += float((e / nrm.clamp(min=1e-30)).sum())
                count += data.num_graphs
    finally:
        for h in handles:
            h.remove()
    return {'energy': (sums[0] / count).tolist(), 'norm_sq': (sums[1] / count).tolist(),
            'rayleigh': (sums[2] / count).tolist(), 'n_graphs': count,
            'definition': 'E = sum over undirected edges of ||x_i/sqrt(1+d_i) - x_j/sqrt(1+d_j)||^2, mean over graphs; '
                          'index 0 = before the first layer; rayleigh = mean of E / ||X||_F^2'}
