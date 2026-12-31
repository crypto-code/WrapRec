"""Create a small, deterministic interaction/feature fixture for wrapper development."""

import argparse
from pathlib import Path

import numpy as np


DATASET = 'wrapper_demo'


def make_demo_data(parent):
    """Timestamped leave-one-out fixture with enough history for the collaborative wrappers."""
    folder = Path(parent) / DATASET
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    reference = [(u, i, t) for u in range(96) for t, i in enumerate(rng.choice(64, 10, replace=False))]
    later = [(u, rng.integers(64), t) for u in range(96) for t in range(10, 17)]
    # A known repeat, an exact duplicate, a true timestamp tie and a test-only item.
    probe = [(96, i, t) for i, t in [(0, 0), (0, 0), (2, 1), (3, 1), (4, 2), (0, 3),
                                     (7, 4), (5, 5), (0, 6)]]
    probe.extend((97, i, t) for t, i in enumerate((1, 4, 2, 64)))
    with (folder / f'{DATASET}.inter').open('w', encoding='utf-8') as stream:
        stream.write('userID\titemID\tx_label\ttimestamp\n')
        for user, item, t in reversed(reference + later + probe):
            # Deliberately incorrect split labels: the leave-one-out loader ignores them.
            stream.write(f'{user}\t{item}\t{2 - t % 3}\t{t}\n')
    for name, width in [('image', 12), ('text', 8)]:
        np.save(folder / f'{name}_feat.npy', rng.normal(size=(65, width)).astype(np.float32))
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    args = parser.parse_args()
    print(make_demo_data(args.data_dir))
