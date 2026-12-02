#!/bin/bash
# A. MUTAG, SQUID, seed 0, 10 folds, with checkpoints, gradient logging and Dirichlet energy; then the permutation test
#    on every saved checkpoint. Tagged 'ckpt' -> own summary file (results/summary/mutag_qgnn_kfold_5cf767ff.json);
#    the untagged seed-0 result (6f483bb0) is not touched.
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=1
BASE="--dataset MUTAG --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9"
STAR="--model qgnn --new_agg --no_pad --norm batch"
for pair in "0 1" "2 3" "4 5" "6 7" "8 9"; do
  python -u main.py $BASE --split_mode kfold --results --device cpu $STAR --seed 0 --tag ckpt --save_model --log_grad --log_dirichlet \
      --fold_ids $pair > ../results/log/A_ckpt_mutag_qgnn_s0_f${pair// /-}.log 2>&1 &
done
wait
for ck in ../results/model/mutag_model_*_qgnn_5_50_0.005_seed0_fold*_ckpt_5cf767ff.pt; do
  f=$(basename "$ck" .pt)
  python -u perm_test.py --checkpoint "$ck" --dataset MUTAG --num_perms 5 --seed 0 --device cpu $STAR \
      --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 > ../results/perm_test/${f}.txt 2>&1 \
      || echo "perm_test FAILED for $ck" >> ../results/log/A_failures.log
done
echo "A finished $(date)" >> ../results/log/A_done.log
