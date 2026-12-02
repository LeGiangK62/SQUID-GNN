#!/bin/bash
# E. Depth / graphlet-size study for F4 and F5: MUTAG, SQUID, k = graphlet_size in {2..5} x L = num_gnn_layers in {1..5},
#    plus L in {6,7,8} at k = 5; seeds 0,1,2; 10 folds each. 69 jobs (one job = one (k, L, seed), 10 folds in sequence),
#    4 jobs at a time, 4 CPU threads each (protocol: OMP_NUM_THREADS=4 and --num_threads 4, stored in the config).
#    Tagged 'depth' -> own summary files; Dirichlet energy logged (does not change training).
#    A failed job is recorded in results/log/E_failures.log and the queue continues.
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
# Idle OpenMP threads sleep instead of spinning: on this oversubscribed machine spinning made a fold about 30x slower.
# Only the waiting behaviour changes, not the arithmetic (checked: identical epoch-by-epoch log of a full fold).
export OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0
job() {
  k=$1; L=$2; s=$3
  log=../results/log/E_depth_mutag_qgnn_k${k}_L${L}_s${s}.log
  echo "start k=$k L=$L seed=$s $(date +%F_%T)" >> ../results/log/E_progress.log
  python -u main.py --dataset MUTAG --graphlet_size $k --hidden_channels 64 --num_gnn_layers $L --num_ent_layers 1 \
      --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9 --split_mode kfold --results --device cpu \
      --model qgnn --new_agg --no_pad --norm batch --seed $s --num_threads 4 --tag depth --log_dirichlet > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "FAILED k=$k L=$L seed=$s exit=$rc $(date +%F_%T): $(tail -n 1 "$log")" >> ../results/log/E_failures.log
  fi
  echo "end   k=$k L=$L seed=$s exit=$rc $(date +%F_%T)" >> ../results/log/E_progress.log
}
export -f job
{
  for s in 0 1 2; do
    for L in 1 2 3 4 5; do for k in 2 3 4 5; do echo "$k $L $s"; done; done
    for L in 6 7 8; do echo "5 $L $s"; done
  done
} | xargs -P 4 -n 3 bash -c 'job "$@"' _
echo "E finished $(date)" >> ../results/log/E_done.log
