"""
Shared code of the paper table / figure generators.

Reads results/ (never writes there except results/tables and results/figures).
Conventions used by every generator:
  * a "cell" is (column, model, hp) with hp in {'shared', 'tuned'};
  * one value per seed = mean over the 10 folds (k-fold) or the single run of that seed;
  * reported number = mean over seeds +/- std over the per-seed means (ddof = 1), with the seed count;
  * significance against SQUID on the seeds both models have:
      - k-fold datasets and node datasets whose split changes with the seed:
        Nadeau-Bengio corrected resampled t-test on the paired differences;
      - fixed splits (Cora public, OGB scaffold, ZINC): Welch t-test over seeds;
    two-sided, alpha = 0.05; p-values are Holm-corrected within each dataset column (family = every comparison
    of SQUID with another row of that column); T4 lists corrected and uncorrected values.
"""
import collections
import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')
SUM = os.path.join(RES, 'summary')
TUNED = os.path.join(RES, 'summary_tuned')
TAB = os.path.join(RES, 'tables')
FIG = os.path.join(RES, 'figures')
CACHE = os.path.join(TAB, 'cache')
for _d in (TAB, FIG, CACHE, os.path.join(TAB, 'manifest'), os.path.join(TAB, 'pending')):
    os.makedirs(_d, exist_ok=True)

ALPHA = 0.05
MODELS = ['qgnn', 'control', 'gin', 'gcn', 'sage', 'gat', 'trans', 'hqgnn']
LABEL = {'qgnn': 'SQUID', 'control': 'Classical control', 'gin': 'GIN', 'gcn': 'GCN', 'sage': 'GraphSAGE',
         'gat': 'GAT', 'trans': 'Graph Transformer', 'hqgnn': 'HQGNN'}
SHORT = {'qgnn': 'SQUID', 'control': 'Control', 'gin': 'GIN', 'gcn': 'GCN', 'sage': 'SAGE',
         'gat': 'GAT', 'trans': 'Transf.', 'hqgnn': 'HQGNN'}
TUNABLE = ['gin', 'gcn', 'sage', 'gat', 'trans']
# Okabe-Ito colourblind-safe palette, one fixed colour per model in every figure
COLOR = {'qgnn': '#D55E00', 'control': '#000000', 'gin': '#0072B2', 'gcn': '#009E73', 'sage': '#56B4E9',
         'gat': '#E69F00', 'trans': '#CC79A7', 'hqgnn': '#999999'}
LABEL['egoqgnn'] = 'egoQGNN (reimpl., Algorithm 3)'
SHORT['egoqgnn'] = 'egoQGNN (reimpl.)'
COLOR['egoqgnn'] = '#009E73'
LABEL['egoqgnn_onehot'] = 'egoQGNN (reimpl., one-hot, entropy)'
SHORT['egoqgnn_onehot'] = 'egoQGNN (one-hot)'
COLOR['egoqgnn_onehot'] = '#7B3294'
COL_W, TEXT_W = 3.5, 7.16      # IEEE column / text width in inches

# column key -> (title, kind, selector). kind: 'kfold' (main.py) or 'bench' (main_bench.py)
COLUMNS = collections.OrderedDict([
    ('mutag',        dict(title='MUTAG', ds='MUTAG', kind='kfold', feat=None, lr=0.005)),
    ('proteins',     dict(title='PROTEINS', ds='PROTEINS', kind='kfold', feat=None, lr=0.005)),
    ('reddit_const', dict(title='REDDIT-B (const.)', ds='REDDIT-BINARY', kind='kfold', feat=None, lr=0.005)),
    ('reddit_deg',   dict(title='REDDIT-B (degree)', ds='REDDIT-BINARY', kind='kfold', feat='degree', lr=0.001)),
    ('reddit_deg_lr005', dict(title='REDDIT-B (degree, lr 0.005)', ds='REDDIT-BINARY', kind='kfold', feat='degree', lr=0.005)),
    ('molbace',      dict(title='MolBACE', ds='OGBG-MOLBACE', kind='bench', subset=None)),
    ('molbbbp',      dict(title='MolBBBP', ds='OGBG-MOLBBBP', kind='bench', subset=None)),
    ('molhiv_8k',    dict(title='MolHIV (8k)', ds='OGBG-MOLHIV', kind='bench', subset=8000)),
    ('molhiv_full',  dict(title='MolHIV (full)', ds='OGBG-MOLHIV', kind='bench', subset=None)),
    ('zinc',         dict(title='ZINC-12k', ds='ZINC', kind='bench', subset=None)),
    ('cora_public',  dict(title='Cora (public)', ds='CORA', kind='bench', split='standard')),
    ('cora_random',  dict(title='Cora (random)', ds='CORA', kind='bench', split='random')),
    ('cornell',      dict(title='Cornell', ds='CORNELL', kind='bench', split='standard')),
    ('texas',        dict(title='Texas', ds='TEXAS', kind='bench', split='standard')),
    ('wisconsin',    dict(title='Wisconsin', ds='WISCONSIN', kind='bench', split='standard')),
    ('chameleon',    dict(title='Chameleon', ds='CHAMELEON', kind='bench', split='standard')),
    ('squirrel',     dict(title='Squirrel', ds='SQUIRREL', kind='bench', split='standard')),
    ('actor',        dict(title='Actor', ds='ACTOR', kind='bench', split='standard')),
])
T1_COLS = ['mutag', 'proteins', 'reddit_const', 'reddit_deg']
T2_COLS = ['molbace', 'molbbbp', 'molhiv_8k', 'molhiv_full', 'zinc']
T3_COLS = ['cora_public', 'cora_random', 'cornell', 'texas', 'wisconsin', 'chameleon', 'squirrel', 'actor']
# code fixes that make earlier files stale: (models, kinds/datasets, first valid timestamp, reason)
ACTIVATION_FIX = '20261116-100000'   # GNN_Node.forward: ReLU after every conv (gin/gcn/sage/trans node baselines)


def rel(p):
    return os.path.relpath(p, ROOT)


def _is_star(c):
    return bool(c.get('new_agg')) and bool(c.get('no_pad')) and c.get('norm') == 'batch'


def models_for(column):
    return MODELS + ['egoqgnn', 'egoqgnn_onehot'] if column == 'mutag' else MODELS


def paper_model(model, config):
    if model == 'egoqgnn' and config.get('tag') == 'egoqgnn_final_onehot':
        return 'egoqgnn_onehot'
    return model


def classify(path, d):
    """Return (column key or None, reason when the file is not used by any column)."""
    name = os.path.basename(path)
    c = d.get('config') or {}
    m = d['model']
    if name.endswith('_OLD.json'):
        return None, 'superseded: renamed _OLD when the run was repeated'
    if m == 'egoqgnn':
        required = dict(tag='egoqgnn_v3_alg3', dataset='MUTAG', split_mode='kfold', folds=10,
                        val_frac=0.1, num_threads=4, patience=30, batch_size=32, step_size=10,
                        gamma=0.9, criterion='crossentropy')
        if paper_model(m, c) == 'egoqgnn_onehot':
            required.update(tag='egoqgnn_final_onehot', ego_mapping='onehot', ego_readout='entropy')
        if any(c.get(k) != v for k, v in required.items()):
            return None, 'outside the MUTAG egoQGNN reimplementation protocol'
    elif c.get('tag') is not None or c.get('drop_atom_feats') is not None:
        return None, 'auxiliary run (tag / ablation): used by its own table or figure, not by T1-T3'
    if c.get('dropout') is not None or c.get('grad_clip') is not None:
        return None, 'diagnostic variant (dropout / grad_clip)'
    if c.get('epochs') != 50 or c.get('graphlet_size') != 5 or c.get('num_gnn_layers') != 3 or c.get('hidden_channels') != 64:
        return None, 'not the protocol configuration (epochs / k / L / hidden)'
    if m in ('qgnn', 'control') and not _is_star(c):
        return None, 'old circuit (not --new_agg --no_pad --norm batch)'
    kind = 'kfold' if '_kfold_' in name else 'bench'
    if kind == 'kfold' and c.get('select_metric') != 'acc':
        return None, 'written before --select_metric existed (pre-protocol run)'
    if kind == 'kfold' and d.get('n_runs') != c.get('folds', 10):
        return None, 'incomplete: %s of %s folds' % (d.get('n_runs'), c.get('folds', 10))
    for key, col in COLUMNS.items():
        if col['kind'] != kind or col['ds'] != d['dataset']:
            continue
        if kind == 'kfold':
            if c.get('node_feat') == col['feat'] and abs(c['lr'] - col['lr']) < 1e-12:
                return key, ''
        else:
            if c['lr'] != 0.005:
                continue
            if 'split' in col and c.get('node_split') != col['split']:
                continue
            if 'subset' in col and c.get('train_subset') != col['subset']:
                continue
            return key, ''
    return None, 'no column uses this variant'


_DB = None


def load():
    """
    Returns dict with
      cells[(col, model, hp)] = {seed: {'vals': [...], 'file': path, 'ntr':, 'nte':, 'timestamp':, 'curves': [...]}}
      unused = [(path, reason)], dups = [(col, model, hp, seed, kept, dropped)]
      files = every summary file with its classification (for the inventory)
    """
    global _DB
    if _DB is not None:
        return _DB
    cells = collections.defaultdict(dict)
    unused, dups, files = [], [], []

    def put(key, seed, entry):
        old = cells[key].get(seed)
        if old is not None:
            keep, drop = (entry, old) if entry['timestamp'] >= old['timestamp'] else (old, entry)
            dups.append(key + (seed, rel(keep['file']), rel(drop['file'])))
            entry = keep
        cells[key][seed] = entry

    for p in sorted(glob.glob(os.path.join(SUM, '*.json'))):
        d = json.load(open(p))
        col, why = classify(p, d)
        c = d.get('config') or {}
        mk = [k for k in d if k.startswith('test_') and not k.endswith(('_mean', '_std'))][0]
        kind = 'kfold' if '_kfold_' in os.path.basename(p) else 'bench'
        stale = ''
        if (kind == 'bench' and d.get('task') == 'node' and d['model'] in ('gin', 'gcn', 'sage', 'trans')
                and d.get('timestamp', '') < ACTIVATION_FIX):
            stale = 'node baseline produced before the activation fix'
            if col is not None:
                col, why = None, stale
        files.append(dict(file=rel(p), dataset=d['dataset'], model=d['model'], kind=kind, column=col, reason=why,
                          seeds=sorted(set(d['seeds'])), n_runs=d['n_runs'], timestamp=d.get('timestamp'),
                          device=d.get('device'), lr=c.get('lr'), node_feat=c.get('node_feat'), stale=stale,
                          mean=float(np.mean(d[mk]))))
        if col is None:
            unused.append((rel(p), why))
            continue
        runs = d['runs']
        if kind == 'kfold':
            order = np.argsort([r['fold'] for r in runs])
            put((col, paper_model(d['model'], c), 'shared'), c['seed'], dict(
                vals=[runs[i]['test_acc'] for i in order], file=p, ntr=runs[0]['n_train'], nte=runs[0]['n_test'],
                timestamp=d.get('timestamp', ''), curves=[runs[i].get('curves_file') for i in order],
                best_epochs=[runs[i]['best_epoch'] for i in order], epochs_run=[runs[i]['epochs_run'] for i in order]))
        else:
            for r in runs:
                put((col, d['model'], 'shared'), r['seed'], dict(
                    vals=[r['test_metric']], file=p, ntr=r['n_train'], nte=r['n_test'], timestamp=d.get('timestamp', ''),
                    curves=[r.get('curves_file')], split=r.get('split', ''), seconds=r.get('seconds'),
                    epochs_run=[r.get('epochs_run')], metric=d['metric'], task=d['task']))

    tuned_files = []
    for p in sorted(glob.glob(os.path.join(TUNED, '*.json'))):
        d = json.load(open(p))
        b = d['base_config']
        model = paper_model(d['model'], b)
        col = {'MUTAG': 'mutag', 'PROTEINS': 'proteins'}.get(d['dataset'])
        if d['dataset'] == 'REDDIT-BINARY':
            col = 'reddit_deg' if b.get('node_feat') == 'degree' else 'reddit_const'
        tuned_files.append(dict(file=rel(p), dataset=d['dataset'], model=model, column=col, seed=d['seed'],
                                complete=d['complete'], n_folds_done=d['n_folds_done'], timestamp=d.get('timestamp'),
                                mean=float(np.mean(d['test_acc'])) if d['test_acc'] else None))
        if not d['complete']:
            unused.append((rel(p), 'tuned run incomplete: %d of 10 folds' % d['n_folds_done']))
            continue
        ref = cells.get((col, model, 'shared'), {})
        any_ref = next(iter(ref.values()), {})
        put((col, model, 'tuned'), d['seed'], dict(
            vals=list(d['test_acc']), file=p, ntr=any_ref.get('ntr'), nte=any_ref.get('nte'),
            timestamp=d.get('timestamp', ''), selected=d['selected_configs'], grid=d['grid'],
            untuned=d['untuned_test_acc'], seconds=d.get('seconds')))
    _DB = dict(cells=cells, unused=unused, dups=dups, files=files, tuned_files=tuned_files)
    return _DB


# ── statistics ────────────────────────────────────────────────────────────────

def metric_of(col):
    ds = COLUMNS[col]['ds']
    if ds == 'ZINC':
        return 'mae'
    return 'rocauc' if ds.startswith('OGBG') else 'acc'


def scale_of(col):
    return 100.0 if metric_of(col) == 'acc' else 1.0


def resampled(col):
    """True when every seed uses a different data split (paired, Nadeau-Bengio); False for a fixed split (Welch)."""
    c = COLUMNS[col]
    if c['kind'] == 'kfold':
        return True
    return c.get('split') is not None and not (c['ds'] == 'CORA' and c['split'] == 'standard')


def cell_stat(col, model, hp='shared'):
    """None when there is no data, else dict(mean, std, n, seeds, files, collapsed, n_runs)."""
    ent = load()['cells'].get((col, model, hp))
    if not ent:
        return None
    seeds = sorted(ent)
    per_seed = np.array([np.mean(ent[s]['vals']) for s in seeds])
    allv = np.concatenate([ent[s]['vals'] for s in seeds])
    collapsed = int(np.sum(np.abs(allv - 0.5) < 1e-9)) if metric_of(col) != 'mae' else 0
    return dict(mean=float(per_seed.mean()), std=float(per_seed.std(ddof=1)) if len(seeds) > 1 else None,
                n=len(seeds), seeds=seeds, files=sorted({rel(ent[s]['file']) for s in seeds}),
                collapsed=collapsed, n_runs=int(len(allv)), per_seed=per_seed.tolist())


def compare(col, a=('qgnn', 'shared'), b=('control', 'shared')):
    """a minus b on the shared seeds. None when either side is missing or no seed is shared."""
    cells = load()['cells']
    A, B = cells.get((col, a[0], a[1])), cells.get((col, b[0], b[1]))
    if not A or not B:
        return None
    seeds = sorted(set(A) & set(B))
    if not seeds:
        return None
    sign = -1.0 if metric_of(col) == 'mae' else 1.0
    ma = np.array([np.mean(A[s]['vals']) for s in seeds]); mb = np.array([np.mean(B[s]['vals']) for s in seeds])
    wins = int(np.sum(sign * (ma - mb) > 0))
    out = dict(seeds=seeds, n_seeds=len(seeds), wins=wins, diff=float(ma.mean() - mb.mean()), p=None, lo=None, hi=None)
    if resampled(col):
        d = np.concatenate([np.array(A[s]['vals']) - np.array(B[s]['vals']) for s in seeds])
        n = len(d)
        ntr, nte = A[seeds[0]]['ntr'], A[seeds[0]]['nte']
        out['test'] = 'NB'
        out['n'] = n
        if n > 1 and d.var(ddof=1) > 0:
            se = np.sqrt((1.0 / n + nte / ntr) * d.var(ddof=1))
            t = d.mean() / se
            h = stats.t.ppf(1 - ALPHA / 2, n - 1) * se
            out.update(p=float(2 * stats.t.sf(abs(t), n - 1)), lo=float(d.mean() - h), hi=float(d.mean() + h))
    else:
        out['test'] = 'Welch'
        out['n'] = len(seeds)
        if len(seeds) > 1:
            va, vb = ma.var(ddof=1) / len(ma), mb.var(ddof=1) / len(mb)
            if va + vb > 0:
                se = np.sqrt(va + vb)
                df = (va + vb) ** 2 / (va ** 2 / (len(ma) - 1) + vb ** 2 / (len(mb) - 1))
                t = (ma.mean() - mb.mean()) / se
                h = stats.t.ppf(1 - ALPHA / 2, df) * se
                out.update(p=float(2 * stats.t.sf(abs(t), df)), lo=float(out['diff'] - h), hi=float(out['diff'] + h))
    out['better'] = (sign * out['diff'] > 0)        # True when a is better than b
    out['sig'] = out['p'] is not None and out['p'] < ALPHA
    return out


_HOLM = {}


def holm(col):
    """{(model, hp): Holm-adjusted p} over every SQUID-vs-other comparison of one column that has a p-value."""
    if col not in _HOLM:
        ps = {}
        for m in models_for(col):
            for hp in ('shared', 'tuned'):
                if (m, hp) == ('qgnn', 'shared'):
                    continue
                r = compare(col, ('qgnn', 'shared'), (m, hp))
                if r and r['p'] is not None:
                    ps[(m, hp)] = r['p']
        order = sorted(ps, key=ps.get)
        adj, running = {}, 0.0
        for i, k in enumerate(order):
            running = max(running, min(1.0, (len(order) - i) * ps[k]))
            adj[k] = running
        _HOLM[col] = adj
    return _HOLM[col]


def best_in_column(col):
    """(model, hp) with the best mean in the column over every row that has data."""
    sign = -1.0 if metric_of(col) == 'mae' else 1.0
    cand = {(m, hp): cell_stat(col, m, hp) for m in models_for(col) for hp in ('shared', 'tuned')}
    cand = {k: sign * v['mean'] for k, v in cand.items() if v}
    return max(cand, key=cand.get) if cand else None


# ── formatting ────────────────────────────────────────────────────────────────

def fmt_cell(col, model, hp='shared', na=None):
    """
    Returns (latex, markdown, manifest entry).
    Bold = best mean of the column. Dagger = significantly better than SQUID, double dagger = significantly worse
    (Holm-corrected p < alpha). '[c=N]' = N runs with a metric of exactly 0.5 (constant prediction).
    """
    st = cell_stat(col, model, hp)
    if st is None:
        txt = 'n/a' if na else '--'
        return txt + (r'\textsuperscript{%s}' % na if na else ''), txt + ('^%s' % na if na else ''), None
    sc = scale_of(col)
    dec = 2 if sc == 100 else 3
    mean = ('%.' + str(dec) + 'f') % (st['mean'] * sc)
    std = ('%.' + str(dec) + 'f') % (st['std'] * sc) if st['std'] is not None else None
    best = best_in_column(col) == (model, hp)
    tex = (r'\textbf{' + mean + '}' if best else mean) + (r' $\pm$ ' + std if std else '')
    md = ('**' + mean + '**' if best else mean) + (' ± ' + std if std else '')
    mark, p_raw, p_holm = '', None, None
    if not (model == 'qgnn' and hp == 'shared'):
        cmp_ = compare(col, ('qgnn', 'shared'), (model, hp))
        if cmp_ and cmp_['p'] is not None:
            p_raw, p_holm = cmp_['p'], holm(col)[(model, hp)]
            if p_holm < ALPHA:
                if cmp_['better']:
                    tex += r'$^{\ddagger}$'; md += '‡'; mark = 'worse'
                else:
                    tex += r'$^{\dagger}$'; md += '†'; mark = 'better'
    tex += r' {\scriptsize(%d)}' % st['n']
    md += ' (%d)' % st['n']
    if st['collapsed'] and (COLUMNS[col]['ds'] == 'REDDIT-BINARY' or metric_of(col) == 'rocauc'):
        tex += r' {\scriptsize[c=%d]}' % st['collapsed']
        md += ' [c=%d]' % st['collapsed']
    man = dict(column=col, model=model, hp=hp, seeds=st['seeds'], n_runs=st['n_runs'], files=st['files'],
               mean=st['mean'], std=st['std'], collapsed=st['collapsed'], vs_squid=mark, p_uncorrected=p_raw,
               p_holm=p_holm, best_in_column=best)
    return tex, md, man


def write_table(name, header, rows, comment, caption='', align=None, footnotes=(), midrules=()):
    """rows: list of lists of (latex, markdown) tuples or plain strings. Writes name.tex and name.md."""
    def tex_of(x): return x if isinstance(x, str) else x[0]
    def md_of(x): return x if isinstance(x, str) else x[1]
    align = align or ('l' + 'c' * (len(header) - 1))
    lines = ['% ' + l for l in comment.strip().splitlines()]
    lines += [r'% generated file -- do not edit by hand (python scripts/paper/make_all.py)',
              r'\begin{tabular}{' + align + '}', r'\toprule', ' & '.join(tex_of(h) for h in header) + r' \\', r'\midrule']
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r'\midrule')
        lines.append(' & '.join(tex_of(x) for x in r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    for f in footnotes:
        lines.append('% footnote: ' + f)
    open(os.path.join(TAB, name + '.tex'), 'w').write('\n'.join(lines) + '\n')
    md = ['<!-- ' + comment.strip().replace('\n', ' | ') + ' -->', '', '**' + caption + '**' if caption else '', '',
          '| ' + ' | '.join(md_of(h) for h in header) + ' |', '|' + '---|' * len(header)]
    for r in rows:
        md.append('| ' + ' | '.join(md_of(x) for x in r) + ' |')
    md += [''] + ['- ' + f for f in footnotes]
    open(os.path.join(TAB, name + '.md'), 'w').write('\n'.join(md) + '\n')
    return os.path.join(TAB, name + '.tex')


def save_manifest(item, entries):
    json.dump(entries, open(os.path.join(TAB, 'manifest', item + '.json'), 'w'), indent=1)


def save_pending(item, status, pending, notes=()):
    """status: 'complete' | 'partial' | 'no data'."""
    json.dump(dict(item=item, status=status, pending=list(pending), notes=list(notes)),
              open(os.path.join(TAB, 'pending', item + '.json'), 'w'), indent=1)
    print('[%s] %s' % (item, status) + ''.join('\n    pending: ' + p for p in pending))


def stub(item, title, needs):
    """Generator of an item whose input data does not exist yet: records what is missing, renders nothing."""
    for ext in ('.tex', '.md', '.pdf'):
        pass
    save_manifest(item, [])
    save_pending(item, 'no data', needs, notes=[title])


STD_COMMENT = ("mean +/- std over the per-seed means (ddof=1); (n) = number of seeds.\n"
               "Bold = best mean of the column. Dagger = significantly better than SQUID, double dagger = significantly worse\n"
               "(two-sided, alpha=0.05, Holm-corrected within the column), on the seeds both models share.")


def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 8,
                         'ytick.labelsize': 8, 'legend.fontsize': 8, 'font.family': 'serif', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
                         'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
    return plt
