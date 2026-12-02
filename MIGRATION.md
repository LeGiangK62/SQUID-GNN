# Migration to the new RTX 5090 machine

Written 2026-12-02 on the old machine (RTX 4090, driver 580.178.04, 32 CPU threads)
just before moving. The old machine will not be used again. Claude Code on the new
machine: **read this first and do the setup steps below.**

## What came over, and how

| What | How | Notes |
|---|---|---|
| Code (`src/`, `scripts/`, `docs/`, ...) | `git pull` from GitHub | everything tracked |
| `data/` (~1.1 GB), `results/` (~157 MB, 927 `.pt` checkpoints) | rsync | gitignored |
| `src/IBM_Giang*.ipynb` (4 notebooks) | rsync | **contain a real IBM API key; gitignored, never commit** |
| `~/.qiskit/qiskit-ibm.json` | rsync | IBM Quantum credentials, outside the repo |
| Claude memory | rsync | see "Claude memory" below |

## Environment: keep torch 2.7.0, switch CUDA build cu126 -> cu128

The old env (`conda` env `qgnn`) used **torch 2.7.0+cu126**, whose arch list stops
at `sm_90`. The RTX 5090 is Blackwell (**sm_120**) and needs a **cu128** build,
so the old env cannot be copied as-is (conda-pack would fail on GPU with
"no kernel image is available").

Decision by the user: **keep every package version the same; only change the
CUDA flavour of torch (and the compiled extension torch_scatter) to cu128.**
Do not upgrade Python/torch/PyG/PennyLane as part of the migration.

Reference snapshots of the old env (in `env/`):
- `env/pip-freeze-qgnn.txt`: exact pip versions (133 pkgs), the source of truth
- `env/conda-env-qgnn.yml`: full conda export (old prefix, for reference only)
- `env/conda-env-qgnn-history.yml`: what was explicitly conda-installed (python 3.9.21, ipykernel)

Key pins: python 3.9.21, torch 2.7.0, torch-geometric 2.6.1, torch_scatter 2.1.2,
PennyLane 0.38.0 (+ Lightning 0.38.0, PennyLane-qiskit 0.41.0), qiskit 2.2.3,
qiskit-aer 0.16.0, qiskit-ibm-runtime 0.43.1, ogb 1.3.6, numpy 1.26.4,
scipy 1.13.1, scikit-learn 1.6.1, torchmetrics 1.8.2.

Suggested setup (verify each step, adapt if a wheel is missing):
1. Check that the NVIDIA driver is >= 570 (`nvidia-smi`); a 5090 with CUDA 12.8 needs it.
2. `conda create -n qgnn python=3.9.21 ipykernel`
3. `pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128`
4. `pip install torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.7.0+cu128.html`
   (only `src/test.py` imports torch_scatter directly; PyG 2.6 uses it opportunistically
   and falls back to pure torch. If no prebuilt wheel exists, skipping it is acceptable.)
5. Install the rest from `env/pip-freeze-qgnn.txt`, **excluding** `torch`,
   `torch_scatter` and all `nvidia-*-cu12` lines (those come with the cu128 torch wheel).
6. Verify:
   - `python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list(), torch.cuda.get_device_name())"`: must show `+cu128` and `sm_120`
   - `import torch_geometric, torch_scatter, pennylane, qiskit, ogb` all succeed
   - a small tensor op and a torch_scatter op on `cuda`

## Reproducibility

- CPU results depend on `OMP_NUM_THREADS`. The MUTAG T1 runs used **4**
  (see `scripts/runs/run_A2_checkpoints_omp4.sh`). Always set it explicitly.
- After setup, re-run one configuration that already has results in `results/`
  (e.g. one MUTAG fold) and compare. Small numeric drift from the new hardware is
  expected, but the result should land at the same level.
- Load old checkpoints with `torch.load(..., map_location=...)`.

## Claude memory

The old memory lived in
`~/.claude/projects/-home-wine-4-Documents-Giang-SQUID-GNN/memory/`.
Claude Code keys this directory by the project's absolute path (`/` -> `-`).
If the repo path on the new machine is different, move the copied `memory/`
folder into `~/.claude/projects/<new-path-with-dashes>/memory/`.
