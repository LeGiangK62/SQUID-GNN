#!/bin/bash
# C. T10 timing: SQUID, classical control, GIN on MUTAG, same device (CPU, 4 threads), batch size 32, one after another.
#    Usage: run_C_timing.sh "<label stored in the files>"
cd "$(dirname "$0")/../../src" || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate qgnn
export OMP_NUM_THREADS=4
LABEL="${1:-unspecified}"
for m in "qgnn --new_agg --no_pad --norm batch" "control --new_agg --no_pad --norm batch" "gin"; do
  python -u time_bench.py --model $m --threads 4 --batch_size 32 --device cpu --label "$LABEL" 2>&1 | tail -1 \
      || echo "FAILED $m" >> ../results/log/C_failures.log
  sleep 1
done
echo "C ($LABEL) finished $(date)" >> ../results/log/C_done.log
