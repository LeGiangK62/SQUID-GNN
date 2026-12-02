#!/bin/bash
# D. Forward-pass scaling on synthetic graphs: N in {1e2, 1e3, 1e4} x mean degree in {4, 16, 64}; SQUID, GCN, GraphSAGE.
#    One process per point (peak memory per point). Usage: run_D_scaling.sh "<label stored in the files>"
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
LABEL="${1:-unspecified}"
for n in 100 1000 10000; do for d in 4 16 64; do
  for m in "qgnn --new_agg --no_pad --norm batch" "gcn" "sage"; do
    python -u scale_bench.py --model $m --n_nodes $n --mean_degree $d --threads 4 --label "$LABEL" 2>&1 | tail -1 \
        || echo "FAILED $m N=$n d=$d" >> ../results/log/D_failures.log
    sleep 1
  done
done; done
echo "D ($LABEL) finished $(date)" >> ../results/log/D_done.log
