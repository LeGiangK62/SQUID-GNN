#!/bin/bash
# F. Edge / node-feature ablation for F6: OGBG-MolBACE and OGBG-MolBBBP, SQUID, seeds 0..9, the three cells that do not
#    exist yet of {node features: all 9 / degree, is_aromatic, is_in_ring removed (OGB columns 2, 7, 8)}
#                x {edge attributes: real / constant (--no_Edge)}.
#    The fourth cell (all features, real edges) is the existing T2 run, reused because 4 threads reproduce it exactly
#    (results/log/F_threadcheck.md). 60 runs, 4 at a time, 4 CPU threads each; tagged 'f6'.
#    Starts when the thread check is recorded as passed (final task list of 2026-11-26: no other start condition).
#    A failed run is recorded in results/log/F_failures.log and the queue continues.
LOG="$(cd "$(dirname "$0")/../../results/log" && pwd)"
while [ ! -f "$LOG/F_threadcheck_ok.log" ]; do sleep 120; done
echo "F started $(date), load $(cat /proc/loadavg)" >> "$LOG/F_progress.log"
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
# Idle OpenMP threads sleep instead of spinning: on this oversubscribed machine spinning made a fold about 30x slower.
# Only the waiting behaviour changes, not the arithmetic (checked: identical epoch-by-epoch log of a full fold).
export OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0
job() {
  ds=$1; cell=$2; s=$3
  case $cell in
    drop_real)  extra="--drop_atom_feats 2 7 8" ;;
    full_const) extra="--no_Edge" ;;
    drop_const) extra="--drop_atom_feats 2 7 8 --no_Edge" ;;
  esac
  log=../results/log/F_f6_${ds}_${cell}_s${s}.log
  python -u main_bench.py --dataset $ds --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 \
      --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9 --batch_size 32 --results --device cpu \
      --model qgnn --new_agg --no_pad --norm batch --seed $s --num_seeds 1 --num_threads 4 --tag f6 $extra > "$log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "FAILED $ds $cell seed=$s exit=$rc $(date +%F_%T): $(tail -n 1 "$log")" >> ../results/log/F_failures.log
  fi
  echo "end $ds $cell seed=$s exit=$rc $(date +%F_%T)" >> ../results/log/F_progress.log
}
export -f job
for s in 0 1 2 3 4 5 6 7 8 9; do for ds in ogbg-molbace ogbg-molbbbp; do for cell in drop_real full_const drop_const; do
  echo "$ds $cell $s"
done; done; done | xargs -P 4 -n 3 bash -c 'job "$@"' _
echo "F finished $(date)" >> "$LOG/F_done.log"
