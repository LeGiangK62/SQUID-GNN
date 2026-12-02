#!/bin/bash
# C (T10 timing) and the clean re-measurement of D (F9 scaling), last in the queue: after E, the E baselines and F,
# and only when the machine is quiet (no python job of this project, no run_v5.py, 1-minute load below 2.5).
DIR="$(cd "$(dirname "$0")" && pwd)"; LOG="$DIR/../../results/log"
for f in E_done E_baselines_done F_done; do while [ ! -f "$LOG/$f.log" ]; do sleep 120; done; done
while pgrep -f '[r]un_v5.py|python -u (main|main_bench|tune_baselines|perm_test|scale_bench)[.]py' > /dev/null \
      || awk '{exit !($1 >= 2.5)}' /proc/loadavg; do sleep 120; done
echo "machine idle at $(date), load $(cat /proc/loadavg)" >> "$LOG/CD_idle.log"
"$DIR/run_C_timing.sh" "idle machine" >> "$LOG/C_timing_idle.log" 2>&1
"$DIR/run_D_scaling.sh" "idle machine" >> "$LOG/D_scaling_idle.log" 2>&1
echo "CD finished $(date)" >> "$LOG/CD_done.log"
