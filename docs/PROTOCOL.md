# Evaluation protocol (2026-11-16, amended 2026-11-26)

The protocol of 2026-11-16 is unchanged. The amendment of 2026-11-26 adds section 4 (CPU thread count) and nothing else.
Every statement below is implemented in `src/main.py` (TU datasets), `src/main_bench.py` (node datasets, OGB molecules,
ZINC) and `src/tune_baselines.py` (tuned baselines); every result file stores its own `config` and `protocol`.

## 1. Training and model selection

| | |
|---|---|
| Optimiser | Adam, learning rate 0.005 (REDDIT-B with degree features: 0.001 for every model) |
| Schedule | StepLR, step 10, decay 0.9 |
| Epochs | at most 50, early stopping with patience 30 |
| Batch size | 32 |
| Width / depth | hidden 64, 3 message-passing layers |
| SQUID and classical control | `--new_agg --no_pad --norm batch`, graphlet size 5 (at most 4 neighbours, 9 qubits), 1 entangling layer |
| Model selection | epoch with the best validation metric (ties: lower validation loss) |
| Reported number | test metric at that epoch; a fresh model per run |

## 2. Splits

- **TU graph datasets** (MUTAG, PROTEINS, REDDIT-B): stratified 10-fold cross-validation, 10% of the training part as
  validation set; the folds are stored in `results/splits/` and shared by all models. One result = mean over the 10 folds.
- **Node datasets**: public Planetoid split, or Geom-GCN split number `seed % 10` (`--node_split standard`); stratified
  60/20/20 from the seed with `--node_split random`.
- **OGB molecules, ZINC**: official splits.

## 3. Seeds and statistics

- One summary file per (dataset, model, config, seed); tables use the per-seed means, std over seeds with ddof = 1.
- SQUID versus another model: corrected resampled t-test (Nadeau-Bengio) for k-fold and seed-dependent splits, Welch test
  for fixed splits; Holm correction within each dataset column; significance level 0.05.
- Collapsed or diverged runs are counted and stay in the means.
- Tuned baselines: grid search per fold on the validation set (`results/summary_tuned/`), reported next to the
  shared-hyperparameter rows.

## 4. CPU thread count (added 2026-11-26)

CPU training is bit-reproducible only at a fixed thread count: the floating-point summation order changes with the
number of threads and training amplifies the difference (MUTAG, SQUID, seed 0: 86.75% at 4 threads, 82.46% at 1 thread,
same code, same seed, same splits).

- **Every SQUID and classical-control run uses 4 CPU threads**, set explicitly in both places:
  `export OMP_NUM_THREADS=4` in the shell and `--num_threads 4` on the command line (calls `torch.set_num_threads(4)`
  and stops if the environment variable does not agree). `num_threads` is stored in the `config` of the result file.
- The launch scripts also set `OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0` (idle threads sleep instead of
  spinning). This changes only the speed on a loaded machine, not the result (checked on a full MUTAG fold).
- Result files made before 2026-11-26 do not record the thread count. Checked by exact reproduction at 4 threads:
  MUTAG SQUID seed 0 (all 10 folds, `mutag_qgnn_kfold_6f483bb0.json` = rerun `mutag_qgnn_kfold_7eb8de23.json`) and
  OGBG-MolBACE SQUID seed 0 (see `results/log/F_threadcheck.md`).
- The numbers of T1 are the 4-thread results. A 1-thread run never replaces a T1 number; 1-thread runs exist only as
  a tagged auxiliary run (job A checkpoints, tag `ckpt`).

## 5. Auxiliary runs

Runs that are not part of T1-T3 carry `--tag <name>`: the tag is part of the config, so the run has its own summary file
and never overwrites an untagged result. Logging options (`--log_grad`, `--log_dirichlet`, `--save_model`) are not part
of the config and do not change training (checked: identical curves with and without them at the same thread count).
