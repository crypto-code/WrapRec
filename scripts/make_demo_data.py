"""Create a small, deterministic interaction/feature fixture for wrapper development."""

import argparse
from pathlib import Path

import numpy as np


DATASET = 'wrapper_demo'
USERS, ITEMS = 16, 64
SEQ_CUTOFFS = (10, 13, 15)


def make_demo_data(parent):
    """Small fixture for the original fixed-label benchmark."""
    folder = Path(parent) / DATASET
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / f'{DATASET}.inter').open('w', encoding='utf-8') as stream:
        stream.write('userID\titemID\tx_label\ttimestamp\n')
        for user in range(USERS):
            # Each user has train, validation, and test items. Some train
            # histories overlap; all 64 item IDs appear in training.
            for time, offset in enumerate((0, 1, 2, 3, 13, 4, 8)):
                item = (4 * user + offset) % ITEMS
                split = 0 if time < 5 else time - 4
                stream.write(f'{user}\t{item}\t{split}\t{time}\n')
    rng = np.random.default_rng(42)
    np.save(folder / 'text_feat.npy', rng.normal(size=(ITEMS, 8)).astype(np.float32))
    np.save(folder / 'image_feat.npy', rng.normal(size=(ITEMS, 12)).astype(np.float32))
    return folder


def make_sequential_demo(parent):
    """Timestamped fixture with enough earlier histories for the collaborative wrappers."""
    folder = Path(parent) / DATASET
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    reference = [(u, i, t) for u in range(96) for t, i in enumerate(rng.choice(64, 10, replace=False))]
    later = [(u, rng.integers(64), t) for u in range(96) for t in range(10, 17)]
    # A known repeat, an exact duplicate, a true timestamp tie and a test-only item.
    probe = [(96, i, t) for i, t in [(0, 0), (0, 0), (2, 1), (3, 1), (4, 2), (0, 10),
                                     (7, 13), (0, 14), (5, 15), (0, 16), (64, 17)]]
    with (folder / f'{DATASET}.inter').open('w', encoding='utf-8') as stream:
        stream.write('userID\titemID\tx_label\ttimestamp\n')
        for user, item, t in reversed(reference + later + probe):
            # Deliberately non-chronological split labels: sequential preparation ignores them.
            stream.write(f'{user}\t{item}\t{2 - t % 3}\t{t}\n')
    for name, width in [('image', 12), ('text', 8)]:
        np.save(folder / f'{name}_feat.npy', rng.normal(size=(65, width)).astype(np.float32))
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--protocol', choices=('static', 'sequential'), default='sequential')
    args = parser.parse_args()
    make = make_sequential_demo if args.protocol == 'sequential' else make_demo_data
    print(make(args.data_dir))
