#!/bin/bash
# B. Tuned REDDIT-B (one-hot degree): bring gin, gcn, sage, gat, trans to seeds 0-2.
#    tune_baselines.py has no resume: gcn seed 1 and gin seed 2 (2 of 10 folds each) are rerun from fold 0 and their files
#    rewritten; the partial files are kept in results/summary_tuned/superseded/.
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=1
BASE="--dataset REDDIT-BINARY --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9 --split_mode kfold --node_feat degree --device cuda"
for job in "gin 2" "gcn 1" "gcn 2" "sage 2" "gat 1" "gat 2" "trans 1" "trans 2"; do
  set -- $job
  python -u tune_baselines.py $BASE --model $1 --seeds $2 > ../results/log/B_tuned_reddit_deg_$1_s$2.log 2>&1 \
      || echo "FAILED $1 seed $2" >> ../results/log/B_failures.log &
done
wait
echo "B finished $(date)" >> ../results/log/B_done.log
