"""T2  Molecules: MolBACE, MolBBBP, MolHIV (8k training subset), MolHIV (full) as ROC-AUC; ZINC-12k as MAE."""
import common as C
import perf_table


def main():
    na = {('molhiv_full', m): ('a', 'not run on the full MolHIV training set (40k graphs): simulation cost; '
                                    'the 8k subset column is the comparison that includes these models')
          for m in ('qgnn', 'control', 'hqgnn')}
    pending = perf_table.build(
        'T2', 'T2_molecules', C.T2_COLS,
        'T2. Molecular property prediction. ROC-AUC (higher is better) for MolBACE, MolBBBP, MolHIV; '
        'MAE (lower is better) for ZINC-12k.',
        'ROC-AUC for the OGB datasets (official scaffold split), test MAE for ZINC-12k (official split). '
        'Fixed split: seeds differ only in initialisation (and in the 8k subset draw for MolHIV).', na=na)
    C.save_pending('T2', 'partial' if pending else 'complete', pending,
                   notes=['MolHIV (full) has no SQUID / control / HQGNN run: rendered n/a'])


if __name__ == '__main__':
    main()
