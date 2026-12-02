"""Audit the original scalar-mapping run from its saved artifacts, without fitting."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT / 'src')
sys.path.insert(0, str(ROOT / 'src'))
from data import _load_tu_dataset
from ego_qgnn import EgoQGNN

out = ROOT / 'results/egoqgnn_final'
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
ds = _load_tu_dataset('MUTAG')
labels = ds.y.numpy().reshape(-1)
rows = []
for path in json.loads((ROOT / 'results/egoqgnn_v3/results.json').read_text())['summaries']:
    for run in json.loads((ROOT / path).read_text())['runs']:
        fold = run['fold']
        split = json.loads(Path(run['split_file']).read_text())['folds'][fold]
        ids = split['test']
        n0, n1 = np.bincount(labels[ids], minlength=2).tolist()
        n = len(ids)
        correct = round(run['test_acc'] * n)
        # Enumerate feasible confusion matrices; accuracy fixes only their trace.
        possible = [tn + n1 - (correct - tn) for tn in range(n0 + 1) if 0 <= correct - tn <= n1]
        pred = None
        source = 'accuracy/label-count bounds'
        if run['checkpoint']:
            model = EgoQGNN()
            model.load_state_dict(torch.load(run['checkpoint'], map_location='cpu', weights_only=True)['model_state_dict'])
            b = Batch.from_data_list([ds[j] for j in ids])
            with torch.no_grad():
                yhat = model.eval()(b.x, b.edge_attr, b.edge_index, b.batch).argmax(1)
            assert int((yhat == b.y).sum()) == correct
            pred = int((yhat == 0).sum())
            assert pred in possible
            possible = [pred]
            source = 'checkpoint inference'
        elif len(possible) == 1:
            pred = possible[0]
            source = 'unique count from accuracy'
        with np.load(run['curves_file']) as curve:
            loss = curve['train_losses']
            k = run['best_epoch'] - 1
            assert loss[k] == run['train_loss'] and curve['train_accs'][k] == run['train_acc']
            at50 = len(loss) == 50
            rows.append(dict(seed=run['seed'], fold=fold, best_epoch=k+1, epochs=len(loss),
                train_acc=run['train_acc'], train_loss=run['train_loss'],
                train_majority=np.bincount(labels[split['train']]).max()/len(split['train']),
                delta49_50=loss[-1]-loss[-2] if at50 else None,
                delta45_50=loss[-1]-loss[-6] if at50 else None,
                true0=n0, true1=n1, correct=correct, n_test=n,
                pred0_fraction=None if pred is None else pred/n,
                pred1_fraction=None if pred is None else 1-pred/n, pred_source=source,
                pred0_min=min(possible), pred0_max=max(possible),
                pred1_min=n-max(possible), pred1_max=n-min(possible)))
with (out / 'original_folds.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
fifty = [r for r in rows if r['epochs']==50]
n = sum(r['n_test'] for r in rows)
a = dict(folds=len(rows), selected_train_mean=np.mean([r['train_acc'] for r in rows]),
         selected_train_loss=np.mean([r['train_loss'] for r in rows]),
         selected_train_range=[min(r['train_acc'] for r in rows),max(r['train_acc'] for r in rows)],
         at_or_below_train_majority=sum(int(r['train_acc'] <= r['train_majority']) for r in rows),
         mean_training_majority=np.mean([r['train_majority'] for r in rows]),
         n_epoch50=len(fifty), falling_49_50=sum(int(r['delta49_50']<0) for r in fifty),
         falling_45_50=sum(int(r['delta45_50']<0) for r in fifty),
         median_delta45_50=np.median([r['delta45_50'] for r in fifty]),
         test_appearances=n, pooled_possible_pred1_fraction=[sum(r[k] for r in rows)/n for k in ('pred1_min','pred1_max')],
         exact_folds=[dict(seed=r['seed'],fold=r['fold'],n=r['n_test'],pred0=r['pred0_min'],pred1=r['pred1_min'],source=r['pred_source']) for r in rows if r['pred0_fraction'] is not None])
(out/'original_diagnosis.json').write_text(json.dumps(a,indent=2))
print(json.dumps(a, indent=2))
