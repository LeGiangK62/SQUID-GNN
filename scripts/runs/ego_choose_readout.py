"""Fixed train-only readout comparison. Run from the repository root with qgnn Python."""
import json
import os
from pathlib import Path
import sys

import torch
from torch.nn.functional import cross_entropy
from torch_geometric.data import Batch

root = Path(__file__).resolve().parents[2]
os.chdir(root / 'src')
sys.path.insert(0, str(root / 'src'))
from data import load_tu_graph_split
from ego_qgnn import EgoQGNN
from main import set_seed

assert os.environ['OMP_NUM_THREADS'] == '4'
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
ds, _, _, _, split = load_tu_graph_split('MUTAG', mode='kfold', seed=0, fold=0)
ids = [2, 4, 8, 13, 3, 5, 7, 9]
assert set(ids) <= set(split['train'])
graphs = [ds[i] for i in ids]
b = Batch.from_data_list(graphs)
scores = []
for name in ('poles', 'entropy'):
    set_seed(0)
    model = EgoQGNN(mapping='onehot', readout=name)
    model.prepare_training(graphs, lr=0.005)
    before = model.mapping.detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(1000):
        opt.zero_grad()
        loss = cross_entropy(model(b.x, b.edge_attr, b.edge_index, b.batch), b.y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = model(b.x, b.edge_attr, b.edge_index, b.batch)
        scores.append(dict(readout=name, correct=int((logits.argmax(1)==b.y).sum()),
                           train_loss=cross_entropy(logits, b.y).item()))
    assert torch.equal(before, model.mapping) and model.mapping.grad is None
choice = min(scores, key=lambda r: (-r['correct'], r['train_loss']))['readout']
out = dict(seed=0, fold=0, train_graph_indices=ids, steps=1000, lr=0.005, scores=scores,
           selection='endpoint accuracy, then lower endpoint CE, then poles', chosen=choice)
path = root / 'results/egoqgnn_final/readout.json'
path.write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
