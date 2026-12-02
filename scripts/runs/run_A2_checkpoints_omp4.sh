#!/bin/bash
# A2. Same as run_A_checkpoints.sh but with OMP_NUM_THREADS=4, the thread count of the seed-0 run reported in T1
#     (results/summary/mutag_qgnn_kfold_6f483bb0.json). Training results depend on the thread count (floating-point
#     summation order), so only this run reproduces the reported seed-0 folds exactly. Tagged 'ckpt_omp4'.
#     Waits for run_A_checkpoints.sh to finish first.
while [ ! -f "$(dirname "$0")/../../results/log/A_done.log" ]; do sleep 30; done
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
BASE="--dataset MUTAG --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 --epochs 50 --patience 30 --lr 0.005 --step_size 10 --gamma 0.9"
STAR="--model qgnn --new_agg --no_pad --norm batch"
for pair in "0 1" "2 3" "4 5" "6 7" "8 9"; do
  python -u main.py $BASE --split_mode kfold --results --device cpu $STAR --seed 0 --tag ckpt_omp4 --save_model --log_grad --log_dirichlet \
      --fold_ids $pair > ../results/log/A2_ckpt_omp4_mutag_qgnn_s0_f${pair// /-}.log 2>&1 &
done
wait
for ck in ../results/model/mutag_model_*_qgnn_5_50_0.005_seed0_fold*_ckpt_omp4_*.pt; do
  f=$(basename "$ck" .pt)
  python -u perm_test.py --checkpoint "$ck" --dataset MUTAG --num_perms 5 --seed 0 --device cpu $STAR \
      --graphlet_size 5 --hidden_channels 64 --num_gnn_layers 3 --num_ent_layers 1 > ../results/perm_test/${f}.txt 2>&1 \
      || echo "perm_test FAILED for $ck" >> ../results/log/A2_failures.log
done
echo "A2 finished $(date)" >> ../results/log/A2_done.log
