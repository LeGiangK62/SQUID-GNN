"""T3  Node classification accuracy (%)."""
import common as C
import perf_table


def main():
    pending = perf_table.build(
        'T3', 'T3_node_classification', C.T3_COLS,
        'T3. Node classification, test accuracy (%).',
        'Accuracy in %. Cora (public): Planetoid split, 10 seeds. Cora (random): stratified 60/20/20 per seed. '
        'Others: Geom-GCN splits 0-9 (48/32/20), one split per seed.')
    C.save_pending('T3', 'partial' if pending else 'complete', pending)


if __name__ == '__main__':
    main()
