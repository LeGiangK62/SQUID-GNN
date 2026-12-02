#!/bin/bash
# E (baselines). MUTAG, GCN and GIN at L = num_gnn_layers in {1..8}, seeds 0,1,2, 10 folds; tagged 'depth', Dirichlet
#    energy logged. Same device as the T1 baseline runs (cuda), one job at a time. The GPU memory is full while the
#    tuned REDDIT-B jobs (B) run, so this waits for them to finish. Failures go to results/log/E_failures.log.
while pgrep -f '[t]une_baselines.py' > /dev/null; do sleep 120; done
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
for s in 0 1 2; do for m in gcn gin; do for L in 1 2 3 4 5 6 7 8; do
  log=../results/log/E_depth_mutag_${m}_L${L}_s${s}.log
  python -u main.py --dataset MUTAG --graphlet_size 5 --hidden_channels 64 --num_gnn_layers $L --num_ent_layers 1 \
      --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9 --split_mode kfold --results --device cuda \
      --model $m --seed $s --num_threads 4 --tag depth --log_dirichlet > "$log" 2>&1 \
    || echo "FAILED $m L=$L seed=$s $(date +%F_%T): $(tail -n 1 "$log")" >> ../results/log/E_failures.log
done; done; done
echo "E baselines finished $(date)" >> ../results/log/E_baselines_done.log
