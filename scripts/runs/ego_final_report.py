"""Audit the bounded MUTAG sweep, report seed-level statistics and render tagged paper outputs."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
OUT = ROOT / 'results/egoqgnn_final'
os.chdir(SRC)
sys.path[:0] = [str(SRC), str(ROOT / 'scripts/paper')]
from data import _load_tu_dataset
from ego_qgnn_checks import permutation_check
import common as C
import t01_graph_classification as table
import f03_training_dynamics as figure

TAG = 'egoqgnn_final_onehot'
GRID = [dict(lr=lr, epochs=e) for lr in (0.005, 0.02, 0.05, 0.1) for e in (50, 200)]
METRICS = dict(train_acc='train_accs', train_loss='train_losses', val_acc='val_accs',
               val_loss='val_losses', test_acc='test_accs', test_loss='test_losses')


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def audit_trial(trial, seed, fold, indices, labels, files):
    r = json.loads(Path(trial['run_file']).read_text())
    assert (r['seed'], r['fold']) == (seed, fold) and r['test_graph_indices'] == indices['test']
    assert len(r['frozen_mapping']) == 7
    preds = np.asarray(r['test_predictions'])
    assert len(preds) == len(indices['test']) and np.isin(preds, [0, 1]).all()
    assert np.mean(preds == labels[indices['test']]) == r['test_acc']
    assert trial['train_acc'] == r['train_acc'] and trial['train_loss'] == r['train_loss']
    assert trial['val_acc'] == r['val_acc'] and trial['val_loss'] == r['val_loss']
    assert trial['best_epoch'] == r['best_epoch'] and trial['test_acc'] == r['test_acc']
    checkpoint = Path(r['checkpoint'])
    assert checkpoint.is_file()
    with np.load(r['curves_file']) as z:
        n = r['epochs_run']
        assert np.array_equal(z['epoch'], np.arange(1, n+1))
        assert n <= trial['config']['epochs'] and all(np.isfinite(z[k]).all() for k in METRICS.values())
        k = min(range(n), key=lambda i: (-z['val_accs'][i], z['val_losses'][i]))
        assert k+1 == int(z['best_val_epoch']) == r['best_epoch']
        assert all(z[key][k] == r[metric] for metric, key in METRICS.items())
    files.update(relative(r[key]) for key in ('curves_file', 'checkpoint'))
    files.add(relative(trial['run_file']))
    return r


def stats(rows):
    seeds = sorted({r['seed'] for r in rows})
    assert seeds == list(range(10)) and len(rows) == 100
    per_seed = []
    for seed in seeds:
        folds = [r for r in rows if r['seed'] == seed]
        assert sorted(r['fold'] for r in folds) == list(range(10))
        per_seed.append(dict(seed=seed, **{k: np.mean([100*r[k] for r in folds]) for k in ('train_acc','test_acc')}))
    result = {'n_seeds':len(seeds), 'n_folds':len(rows), 'per_seed_percent':per_seed}
    for k in ('train_acc','test_acc'):
        means = [s[k] for s in per_seed]
        result[k] = dict(mean_percent=np.mean(means), seed_sd_pp=np.std(means,ddof=1),
                         fold_sd_pp=np.std([100*r[k] for r in rows],ddof=1))
    return result


def mapping_loss(angles, counts):
    mass = np.outer(counts, counts).astype(float)
    mass /= mass.sum()
    keep = (mass > 0) & ~np.eye(len(counts),dtype=bool)
    upper = np.arccos(np.cos((angles[:,None]-angles)/2).clip(-1+1e-15,1-1e-15))[keep]
    return (mass[keep] * np.abs(1-upper/upper.max())).sum()


def main():
    assert os.environ.get('OMP_NUM_THREADS') == '4'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    ds = _load_tu_dataset('MUTAG')
    labels = ds.y.numpy().reshape(-1)
    counts = np.array([g.x.sum(0).numpy() for g in ds], dtype=int)
    choice = json.loads((OUT/'readout.json').read_text())
    cells = C.load()['cells']
    row = ('mutag', 'egoqgnn_onehot')
    assert sorted(cells[(*row, 'shared')]) == sorted(cells[(*row, 'tuned')]) == list(range(10))
    rows, files, shared_paths, tuned_paths = [], set(), [], []
    missing_labels = Counter()
    mapping_diffs = []
    equal_prefix = 0
    for seed in range(10):
        sp = Path(cells[(*row,'shared')][seed]['file'])
        tp = Path(cells[(*row,'tuned')][seed]['file'])
        shared, tuned = json.loads(sp.read_text()), json.loads(tp.read_text())
        assert tuned['complete'] and tuned['grid'] == GRID and shared['n_runs'] == 10
        for cfg in (shared['config'], tuned['base_config']):
            assert cfg['tag'] == TAG and cfg['ego_mapping'] == 'onehot' and cfg['ego_readout'] == choice['chosen']
            assert cfg['num_threads'] == 4 and cfg['patience'] == 30 and cfg['select_metric'] == 'acc'
        shared_paths.append(relative(sp)); tuned_paths.append(relative(tp))
        split = json.loads((ROOT / 'results/splits' / f'mutag_kfold10_seed{seed}_val0.1.json').read_text())['folds']
        assert sorted(j for f in split for j in f['test']) == list(range(188))
        for fold, selected in enumerate(tuned['folds']):
            trials = selected['trials']
            assert selected['fold'] == fold and [t['config'] for t in trials] == GRID
            indices = split[fold]
            assert sorted(indices['train'] + indices['val'] + indices['test']) == list(range(188))
            runs = [audit_trial(t,seed,fold,indices,labels,files) for t in trials]
            assert runs[0] == shared['runs'][fold]
            assert all(r['frozen_mapping'] == runs[0]['frozen_mapping'] for r in runs)
            ct = counts[indices['train']].sum(0)
            missing_labels.update(np.where(ct==0)[0].tolist())
            gen = torch.Generator().manual_seed(seed)
            initial = torch.empty(7,dtype=torch.float64).uniform_(0,2*np.pi,generator=gen).numpy()
            fitted = np.array(runs[0]['frozen_mapping'])
            # Inactive components never participate in the fold's map loss.
            assert np.array_equal(initial[ct==0],fitted[ct==0])
            mapping_diffs.append(float(mapping_loss(initial,ct)-mapping_loss(fitted,ct)))
            for i in range(0, len(GRID), 2):
                with np.load(runs[i]['curves_file']) as a, np.load(runs[i+1]['curves_file']) as b:
                    n = len(a['epoch'])
                    equal_prefix += int(all(np.array_equal(a[k], b[k][:n]) for k in METRICS.values()))
            best = min(range(8),key=lambda i:(-trials[i]['val_acc'],trials[i]['val_loss'],i))
            assert selected['selected_config'] == GRID[best] and selected['run_file'] == trials[best]['run_file']
            for kind,i in [('shared',0),('tuned',best)]:
                r = runs[i]
                rows.append(dict(variant=kind,seed=seed,fold=fold,**GRID[i],
                                 **{k:r[k] for k in ['best_epoch','epochs_run',*METRICS]},
                                 n_test=r['n_test'],pred1=sum(r['test_predictions']),
                                 checkpoint=relative(r['checkpoint']),curves=relative(r['curves_file']),
                                 fold_file=relative(trials[i]['run_file'])))
    assert len(files) == 800*3 and len(rows)==200
    with (OUT/'final_folds.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    outcome = {}
    for variant in ('shared','tuned'):
        group=[r for r in rows if r['variant']==variant]
        t=stats(group)
        freq=Counter((r['lr'],r['epochs']) for r in group)
        t['config_counts']=[dict(lr=k[0],epochs=k[1],folds=n) for k,n in freq.most_common()]
        t['pred1']=sum(r['pred1'] for r in group)
        t['test_appearances']=sum(r['n_test'] for r in group)
        t['selected_after_epoch50']=sum(r['best_epoch']>50 for r in group)
        outcome[variant]=t
    result=dict(tag=TAG,n_trials=800,verified_curve_prefixes=equal_prefix,expected_prefixes=400,
                absent_label_fold_counts=dict(missing_labels),mean_train_mapping_loss_decrease=np.mean(mapping_diffs),
                min_train_mapping_loss_decrease=min(mapping_diffs),maximum_train_mapping_loss_decrease=max(mapping_diffs),
                results=outcome,shared_summaries=shared_paths,tuned_summaries=tuned_paths)
    dump(OUT/'results.json',result)
    perm = {}
    for name in ('shared','tuned'):
        r=next(r for r in rows if r['variant']==name and r['seed']==r['fold']==0)
        ckpt=str(Path('..')/r['checkpoint'])
        perm[name]=dict(seed=0,fold=0,checkpoint=ckpt,config={k:r[k] for k in ('lr','epochs')},
                        transforms=permutation_check(ds,ckpt,'onehot',choice['chosen']))
    dump(OUT/'permutation.json',perm)
    C.TAB, C.FIG=str(OUT/'tables'),str(OUT/'figures')
    for d in ('tables/manifest','tables/pending','figures'):
        (OUT/d).mkdir(parents=True,exist_ok=True)
    table.main()
    figure.main()
    figure_manifest=json.loads((OUT/'tables/manifest/F3.json').read_text())
    assert next(m for m in figure_manifest if m['model']=='egoqgnn_onehot')['n_runs']==100
    files.update(shared_paths+tuned_paths)
    files.update(relative(p) for p in OUT.iterdir() if p.suffix in ('.json','.csv','.sh','.log'))
    files.update(relative(p) for p in (OUT/'tables').rglob('*') if p.is_file())
    files.update(relative(p) for p in (OUT/'figures').iterdir())
    files.add('IMPLEMENTATION_NOTES.md')
    with ZipFile(OUT/'final_evidence.zip','w',compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.write(ROOT/name,name)
    with ZipFile(OUT/'final_evidence.zip') as z:
        assert z.testzip() is None
    print(json.dumps(outcome,indent=2))


if __name__ == '__main__':
    main()
