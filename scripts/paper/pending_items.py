"""
Items of the brief for which no usable result data exists. Each entry names the input the generator would need.
Nothing is rendered for them; make_all.py lists them as pending. When the data exists, replace the entry by a
real generator (same naming: tNN_*.py / fNN_*.py with a main()).
"""
import glob
import os

import common as C

DEFERRED = 'DEFERRED (noise / hardware round, to be redone with the new circuit; the April 2026 hardware files and '\
           'old-circuit noise results must not be reused)'
ITEMS = {
    'T8': ('Hardware evaluation', [DEFERRED, 'needed: per-graph expectation values and logits for noiseless / shot-based / '
           'fake backend / real device from the current circuit and the job A2 (4-thread) checkpoints, with job ids']),
    'T9': ('Hardware metadata', [DEFERRED, 'needed: calibration data, physical qubits, transpilation and resilience settings, '
           'circuits, shots of those jobs']),
    'F7': ('Noise robustness on MUTAG', [DEFERRED, 'needed: accuracy versus depolarising probability, exact and finite-shot, '
           'with and without ZNE, from the job A2 (4-thread) checkpoints']),
    'F8': ('ZNE detail', [DEFERRED, 'needed: expectation values per noise-scaling factor and the extrapolation fit']),
    'F11': ('Hardware scatter: margin vs deviation from noiseless output', [DEFERRED, 'same data as T8']),
}


def main():
    for item, (title, needs) in ITEMS.items():
        C.stub(item, title, needs)


if __name__ == '__main__':
    main()
