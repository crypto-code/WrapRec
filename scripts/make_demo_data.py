"""Create a small, deterministic interaction/feature fixture for wrapper development."""

import argparse
from pathlib import Path

import numpy as np


DATASET = 'wrapper_demo'
USERS, ITEMS = 16, 64


def make_demo_data(parent):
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    args = parser.parse_args()
    print(make_demo_data(args.data_dir))
