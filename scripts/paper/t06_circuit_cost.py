"""
T6  Circuit-level cost of one SQUID message-passing layer.

Everything is derived from the circuit the model actually runs (src/model.py: qgcn_enhance_layer_new, the unbatched
twin of the batched QNode function): the tape is built with PennyLane and its gates are counted; the same gate list
is rebuilt in Qiskit and transpiled once (basis {rz, sx, x, cz}, optimization_level 3, seed 0) for the compiled depth.
Closed forms are checked against the tapes for K = 1..6, d_MSG = 1..3. No training, no simulation.

Symbols: k graphlet size, K = k - 1 neighbour slots, d = d_MSG (--num_ent_layers), N nodes, L layers.
The AGG block in the code has a fixed depth (d_AGG = 1): W_pre, one shared Rot + CNOT per neighbour, W_post.
"""
import json
import os
import sys

import numpy as np

import common as C

sys.path.insert(0, os.path.join(C.ROOT, 'src'))
K_DEF, D_DEF, L_DEF = 4, 1, 3      # default configuration: graphlet size 5, 1 entangling layer, 3 layers


def tape_for(K, d):
    import torch
    import pennylane as qml
    import model as M
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.rand(*s, generator=g) * 3.0 + 0.1
    return qml.tape.make_qscript(M.qgcn_enhance_layer_new)(r((2 * K + 1) * 2), r(d, 4), r(d, 4), r(3), r(3), r(3))


def tape_counts(tape):
    import pennylane as qml
    ops = tape.operations
    one = sum(1 for o in ops if len(o.wires) == 1)
    two = sum(1 for o in ops if len(o.wires) == 2)
    by = {}
    for o in ops:
        by[o.name] = by.get(o.name, 0) + 1
    depth = qml.specs(lambda: None) if False else tape.graph.get_depth()
    return dict(qubits=len(tape.wires), one=one, two=two, depth=depth, by=by, obs=len(tape.measurements))


def to_qiskit(tape):
    from qiskit import QuantumCircuit
    wires = sorted(tape.wires.tolist())
    qc = QuantumCircuit(len(wires))
    for o in tape.operations:
        w = [wires.index(x) for x in o.wires.tolist()]
        p = [float(x) for x in o.parameters]
        if o.name == 'RY': qc.ry(p[0], w[0])
        elif o.name == 'RZ': qc.rz(p[0], w[0])
        elif o.name == 'CRX': qc.crx(p[0], w[0], w[1])
        elif o.name == 'CNOT': qc.cx(w[0], w[1])
        elif o.name == 'Rot':                       # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
            qc.rz(p[0], w[0]); qc.ry(p[1], w[0]); qc.rz(p[2], w[0])
        else: raise ValueError('unexpected gate ' + o.name)
    return qc


def compiled(tape, coupling=None):
    from qiskit import transpile
    qc = transpile(to_qiskit(tape), basis_gates=['rz', 'sx', 'x', 'cz'], coupling_map=coupling,
                   optimization_level=3, seed_transpiler=0)
    ops = qc.count_ops()
    return dict(depth=qc.depth(), depth2q=qc.depth(lambda i: i.operation.num_qubits == 2), cz=int(ops.get('cz', 0)),
                oneq=int(sum(v for k, v in ops.items() if k != 'cz')))


def effective_weights(K=K_DEF, d=D_DEF):
    """(declared, effective) trainable weights of one PQC: effective = weights that parametrise at least one gate.
    Found on the real tape: every weight gets a distinct value and the gate parameters are searched for it."""
    import torch
    import pennylane as qml
    import model as M
    shapes = {'strong': (d, 4), 'inits': (d, 4), 'w_pre': (3,), 'agg': (3,), 'w_post': (3,)}
    n = sum(int(np.prod(v)) for v in shapes.values())
    vals = torch.arange(1, n + 1, dtype=torch.float64) * 0.001 + 5.0       # distinct, outside the input range
    w, i = {}, 0
    for k, shp in shapes.items():
        m = int(np.prod(shp)); w[k] = vals[i:i + m].reshape(shp); i += m
    tape = qml.tape.make_qscript(M.qgcn_enhance_layer_new)(torch.zeros((2 * K + 1) * 2, dtype=torch.float64),
                                                          w['strong'], w['inits'], w['w_pre'], w['agg'], w['w_post'])
    used = {round(float(x), 6) for o in tape.operations for x in o.parameters}
    unused = [(k, tuple(int(j) for j in idx)) for k in shapes for idx in np.ndindex(*shapes[k])
              if round(float(w[k][idx]), 6) not in used]
    return n, n - len(unused), unused


SIZE_CACHE = os.path.join(C.CACHE, 'circuit_sizes.json')


def circuit_sizes(refresh=False):
    """Per dataset: number of stars (= circuit executions per layer over the whole dataset) by number of neighbours
    j = min(degree, K), K = 4. A star with j neighbours is a (2j + 1)-qubit circuit (--no_pad)."""
    if os.path.exists(SIZE_CACHE) and not refresh:
        return json.load(open(SIZE_CACHE))
    import torch
    from torch_geometric.datasets import TUDataset, Planetoid, WebKB, WikipediaNetwork, Actor, ZINC
    from torch_geometric.utils import to_undirected
    D = os.path.join(C.ROOT, 'data')

    def hist(graphs, undirect=False):
        h = np.zeros(K_DEF + 1, dtype=np.int64)
        for g in graphs:
            ei = to_undirected(g.edge_index, num_nodes=g.num_nodes) if undirect else g.edge_index
            deg = torch.bincount(ei[1], minlength=g.num_nodes).clamp(max=K_DEF)
            h += np.bincount(deg.numpy(), minlength=K_DEF + 1)
        return h.tolist()          # index j = neighbours; index 0 = isolated nodes (no circuit)
    out = {}
    for name, key in (('MUTAG', 'MUTAG'), ('PROTEINS', 'PROTEINS'), ('REDDIT-BINARY', 'REDDIT-B')):
        out[key] = hist(TUDataset(os.path.join(D, 'TUDataset'), name=name))
    from ogb.graphproppred import PygGraphPropPredDataset
    orig = torch.load
    torch.load = lambda *a, **k: orig(*a, **dict(k, weights_only=k.get('weights_only', False)))
    try:
        for name, key in (('ogbg-molbace', 'MolBACE'), ('ogbg-molbbbp', 'MolBBBP'), ('ogbg-molhiv', 'MolHIV')):
            out[key] = hist(PygGraphPropPredDataset(name=name, root=os.path.join(D, 'ogb')))
    finally:
        torch.load = orig
    out['ZINC-12k'] = (np.sum([hist(ZINC(os.path.join(D, 'ZINC'), subset=True, split=s)) for s in ('train', 'val', 'test')], axis=0)).tolist()
    out['Cora'] = hist([Planetoid(os.path.join(D, 'Planetoid'), name='CORA')[0]])
    for k in ('cornell', 'texas', 'wisconsin'):
        out[k.capitalize()] = hist([WebKB(os.path.join(D, 'WebKB'), name=k)[0]], undirect=True)
    for k in ('chameleon', 'squirrel'):
        out[k.capitalize()] = hist([WikipediaNetwork(os.path.join(D, 'Wiki'), name=k, geom_gcn_preprocess=True)[0]], undirect=True)
    out['Actor'] = hist([Actor(os.path.join(D, 'Actor'))[0]], undirect=True)
    json.dump(out, open(SIZE_CACHE, 'w'), indent=1)
    return out


def closed(K, d):
    return dict(qubits=2 * K + 1, one=(4 * K + 2) + 4 * d * K + (K + 2), two=4 * d * K + K, depth=6 * d + K + 4,
                weights=8 * d + 9, weights_effective=7 * d + 9, shift_weights=24 * d * K + 6 * K + 12, shift_inputs=4 * (2 * K + 1))


def mutag_executions():
    """Circuits per forward pass on MUTAG: one circuit per node with at least one neighbour, per layer."""
    import torch
    from torch_geometric.datasets import TUDataset
    ds = TUDataset(os.path.join(C.ROOT, 'data', 'TUDataset'), name='MUTAG')
    split = json.load(open(os.path.join(C.RES, 'splits', 'mutag_kfold10_seed0_val0.1.json')))
    per_graph, sizes = [], {}
    for g in ds:
        deg = torch.bincount(g.edge_index[1], minlength=g.num_nodes)
        deg = deg[deg > 0].clamp(max=K_DEF)
        per_graph.append(int(deg.numel()))
        for k in deg.tolist():
            sizes[k] = sizes.get(k, 0) + 1
    f0 = split['folds'][0] if 'folds' in split else None
    train_idx = f0['train'] if f0 else None
    return np.array(per_graph), sizes, train_idx, float(np.mean([g.num_nodes for g in ds]))


def main():
    # 1) closed forms against the real tapes
    ok = True
    for K in range(1, 7):
        for d in range(1, 4):
            t, c = tape_counts(tape_for(K, d)), closed(K, d)
            ok &= all(t[k] == c[k] for k in ('qubits', 'one', 'two', 'depth'))
    assert ok, 'closed forms do not match the circuit in src/model.py'
    declared, effective, unused = effective_weights()
    for d in range(1, 4):
        dd, ee, _ = effective_weights(K_DEF, d)
        assert (dd, ee) == (closed(K_DEF, d)['weights'], closed(K_DEF, d)['weights_effective'])
    tape = tape_for(K_DEF, D_DEF)
    tc, cf = tape_counts(tape), closed(K_DEF, D_DEF)
    from qiskit.transpiler import CouplingMap
    full = compiled(tape)
    hh = compiled(tape, CouplingMap.from_heavy_hex(3))
    per_graph, sizes, train_idx, mean_nodes = mutag_executions()
    n_centers = int(per_graph.sum())
    mean_c = per_graph.mean()
    # exact parameter-shift cost over the real star sizes (no_pad: a centre with j neighbours runs a (2j+1)-qubit circuit)
    tot = sum(sizes.values())
    ps_w = sum(v * closed(j, D_DEF)['shift_weights'] for j, v in sizes.items()) / tot
    ps_in = sum(v * closed(j, D_DEF)['shift_inputs'] for j, v in sizes.items()) / tot
    mean_q = sum(v * (2 * j + 1) for j, v in sizes.items()) / tot
    n_train = len(train_idx) if train_idx is not None else None
    train_circ = int(per_graph[train_idx].sum()) * L_DEF if train_idx is not None else None

    rows = [
        ['Qubits', '$2K+1 = 2k-1$', str(tc['qubits'])],
        ['Declared PQC weights per layer (shared by all stars)', '$8d+9$', str(declared)],
        ['Effective PQC weights per layer (used by at least one gate)', '$7d+9$', '%d (unused: %s)' % (
            effective, ', '.join('%s[%s]' % (k, ','.join(map(str, i))) for k, i in unused))],
        ['AGG depth $d_{AGG}$', 'fixed', '1 (W_pre, one shared Rot + CNOT per neighbour, W_post; not a hyperparameter of the code)'],
        ['One-qubit gates (Rot counted as one gate)', '$4dK + 5K + 4$', str(tc['one'])],
        ['Two-qubit gates', '$4dK$ CRX $+ K$ CNOT', '%d (%d CRX + %d CNOT)' % (tc['two'], tc['by']['CRX'], tc['by']['CNOT'])],
        ['Logical depth', '$6d + K + 4$', str(tc['depth'])],
        ['Compiled depth, all-to-all', '--', str(full['depth'])],
        ['Compiled two-qubit depth, all-to-all', '--', '%d (%d CZ)' % (full['depth2q'], full['cz'])],
        ['Compiled depth, heavy-hex', '--', str(hh['depth'])],
        ['Compiled two-qubit depth, heavy-hex', '--', '%d (%d CZ)' % (hh['depth2q'], hh['cz'])],
        ['Measured observables per circuit', '3 (X, Y, Z on the centre)', '3; 3 measurement settings with shots'],
        ['Circuits per forward pass (one graph)', r'$L \cdot N_{\deg>0} \le L N$', '%.1f (mean; $N$ = %.1f, %.1f centres per graph)' % (L_DEF * mean_c, mean_nodes, mean_c)],
        ['Circuits per training epoch (forward only)', r'$L \sum_{g \in \mathrm{train}} N_{\deg>0}(g)$',
         '--' if train_circ is None else '{:,} ({} training graphs, seed 0 fold 0)'.format(train_circ, n_train)],
        ['Parameter-shift circuits per circuit, PQC weights', '$24dK + 6K + 12$', '%d at $K=4$; %.1f mean over MUTAG stars' % (cf['shift_weights'], ps_w)],
        ['Parameter-shift circuits per circuit, encoding angles', '$4(2K+1)$', '%d at $K=4$; %.1f mean over MUTAG stars' % (cf['shift_inputs'], ps_in)],
        ['Parameter-shift circuits per gradient step (one graph)', r'$L N_{\deg>0}\,(24dK + 14K + 16)$',
         '{:,.0f} (mean, weights and encoding angles)'.format(L_DEF * mean_c * (ps_w + ps_in))],
        ['Shots', '--', 'none: exact expectation values (default.qubit, analytic) in every reported run'],
    ]
    comment = ("Cost of one SQUID message-passing layer, derived from the tape of src/model.py:qgcn_enhance_layer_new.\n"
               "k graphlet size, K = k-1 neighbour slots, d = d_MSG (--num_ent_layers), N nodes, L layers; d_AGG is fixed to 1 in the code.\n"
               "Default configuration: k=5 (K=4), d=1, L=3. With --no_pad a centre with j < K neighbours runs the (2j+1)-qubit circuit;\n"
               "MUTAG star sizes: %s (mean %.2f qubits).\n"
               "Compiled: Qiskit transpile, basis {rz, sx, x, cz}, optimization_level=3, seed_transpiler=0, random angles; heavy-hex =\n"
               "CouplingMap.from_heavy_hex(3). Generic target, not a calibrated backend. Fewer CZ than logical two-qubit gates because each\n"
               "MSG block acts on one (edge, neighbour) pair and is resynthesised as a single two-qubit unitary (at most 3 CZ).\n"
               "Parameter-shift counts: 2 circuits per RY / Rot angle, 4 per CRX angle, per gate occurrence (weights are shared by the\n"
               "K neighbours, so each occurrence is shifted separately). Counts are per measured observable setting."
               % (', '.join('%d neighbours: %d' % (j, sizes[j]) for j in sorted(sizes)), mean_q))
    C.write_table('T6_circuit_cost', ['Quantity', 'Closed form', 'Default configuration on MUTAG'], rows, comment,
                  caption='T6. Circuit-level cost of one message-passing layer.', align='lll',
                  footnotes=[comment.replace('\n', ' ')])
    # T6b: circuit sizes actually executed, per dataset
    sizes_all = circuit_sizes('--refresh' in sys.argv)
    hdr = ['Dataset', 'Stars per layer', 'Mean qubits'] + ['%d qubits (%%)' % (2 * j + 1) for j in range(1, K_DEF + 1)] + ['Nodes without circuit']
    rows_b = []
    for name, h in sizes_all.items():
        tot_s = sum(h[1:])
        rows_b.append([name, '{:,}'.format(tot_s), '%.2f' % (sum(h[j] * (2 * j + 1) for j in range(1, K_DEF + 1)) / tot_s)]
                      + ['%.1f' % (100.0 * h[j] / tot_s) for j in range(1, K_DEF + 1)] + ['{:,}'.format(h[0])])
    comment_b = ("Circuit sizes actually executed with --no_pad at k=5 (K=4): a centre with j = min(degree, 4) neighbours runs a\n"
                 "(2j+1)-qubit circuit, so 9 qubits is the maximum, not the typical size. Counted over every node of every graph of the\n"
                 "dataset (node datasets: the symmetrised graph, as in training); 'stars per layer' = circuit executions of one layer for\n"
                 "one pass over the whole dataset. Nodes without neighbours run no circuit. REDDIT-B does not depend on the node feature.")
    C.write_table('T6b_circuit_sizes', hdr, rows_b, comment_b, caption='T6b. Distribution of the executed circuit sizes (qubits per star).',
                  align='l' + 'r' * (len(hdr) - 1), footnotes=[comment_b.replace('\n', ' ')])
    C.save_manifest('T6', [dict(item='T6', source=['src/model.py:qgcn_enhance_layer_new', 'data/TUDataset/MUTAG',
                                                  'results/splits/mutag_kfold10_seed0_val0.1.json'],
                                tape=tc, weights_declared=declared, weights_effective=effective, unused_weights=[list(u) for u in unused],
                                circuit_sizes_cache=C.rel(SIZE_CACHE), compiled_all_to_all=full, compiled_heavy_hex=hh, star_sizes=sizes,
                                centres_total=n_centers)])
    C.save_pending('T6', 'complete', [], notes=['compiled depth is for a generic basis / heavy-hex map, not the device used for the hardware runs',
                                                'no shot-based run exists: the shots row states that every reported run is analytic'])


if __name__ == '__main__':
    main()
