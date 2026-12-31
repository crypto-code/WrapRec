"""Chronological leave-one-out data with native backbone interaction views."""

from copy import copy
from hashlib import sha256
from logging import getLogger
from pathlib import Path

import numpy as np
import pandas as pd


def _update_hash(digest, frame, fields):
    digest.update(f'{len(frame)}:'.encode())
    for name in fields:
        values = frame[name].to_numpy()
        values = values.astype('<f8' if values.dtype.kind == 'f' else '<i8', copy=False)
        digest.update(values.tobytes())


class InteractionView:
    """Interactions visible to one backbone snapshot, using original user and item IDs."""

    def __init__(self, source, frame, *, reference, validation=None):
        self.config = source.config
        self.dataset_name, self.dataset_path = source.dataset_name, source.dataset_path
        self.uid_field, self.iid_field, self.time_field = source.uid_field, source.iid_field, source.time_field
        self.user_num, self.item_num = source.user_num, source.item_num
        self.catalog = source.catalog
        self.df = self.history = frame
        self.inter_num = len(frame)
        self.reference = reference  # train prefix only, even when scoring with the extended test history
        self.validation = validation
        digest = sha256(f'loo-graph-v1:{self.user_num}:{self.item_num}'.encode())
        _update_hash(digest, frame, (self.uid_field, self.iid_field, self.time_field))
        self.graph_signature = digest.hexdigest()[:24]

    def copy(self, new_df):
        view = copy(self)
        view.df, view.inter_num = new_df, len(new_df)
        return view

    def get_user_num(self):
        return self.user_num

    def get_item_num(self):
        return self.item_num

    def shuffle(self):
        self.df = self.df.sample(frac=1, ignore_index=True)

    def reference_sequences(self, limit):
        if limit < 3:
            raise ValueError('wrapper_history must be at least 3')
        return [tuple(items.tail(limit)) for _, items in self.reference.groupby(self.uid_field)[self.iid_field]
                if len(items) >= 3]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.df.iloc[idx]


class RecDataset:
    """Keep the final two ordered events per eligible user out of fitting."""

    def __init__(self, config):
        self.config = config
        self.dataset_name = config['dataset']
        self.dataset_path = str(Path(config['data_path']) / self.dataset_name)
        uid, iid, time = (config[key] for key in ('USER_ID_FIELD', 'ITEM_ID_FIELD', 'TIME_FIELD'))
        self.uid_field, self.iid_field, self.time_field = uid, iid, time
        path = Path(self.dataset_path) / config['inter_file_name']
        frame = pd.read_csv(path, sep=config['field_separator'], usecols=[uid, iid, time])
        for field in (uid, iid):
            if not pd.api.types.is_integer_dtype(frame[field]) or frame[field].isna().any() or frame[field].lt(0).any():
                raise ValueError(f'{path.name}: {field} must contain nonnegative integer IDs')
        frame[time] = pd.to_numeric(frame[time], errors='raise')
        if frame.empty or not np.isfinite(frame[time]).all():
            raise ValueError(f'{path.name}: expected numeric finite timestamps and at least one event')
        self.user_num = int(frame[uid].max()) + 1
        self.item_num = int(frame[iid].max()) + 1

        distinct = frame.drop_duplicates([uid, iid, time])
        # A timestamp containing multiple distinct items does not identify a unique next item.
        ordered = distinct.drop_duplicates([uid, time], keep=False).sort_values([uid, time])
        dropped_ties = len(distinct) - len(ordered)
        enough = ordered.groupby(uid)[iid].transform('size') >= 3
        ordered = ordered.loc[enough]
        if ordered.empty:
            raise ValueError('Leave-one-out needs users with at least three strictly ordered events')
        tail = ordered.groupby(uid).cumcount(ascending=False)
        train = ordered.loc[tail >= 2]
        valid_events, test_events = ordered.loc[tail == 1], ordered.loc[tail == 0]
        self.catalog = np.unique(train[iid].to_numpy(dtype=np.int64))
        valid = valid_events.loc[valid_events[iid].isin(self.catalog)]
        test = test_events.loc[test_events[iid].isin(self.catalog)]
        if valid.empty or test.empty:
            raise ValueError('Leave-one-out has no warm targets in validation or test')

        self.train = InteractionView(self, train, reference=train, validation=valid)
        self.valid, self.test = valid, test
        # Every penultimate observation is available at test time, even if it was not scored at validation.
        self.test_context = InteractionView(self, ordered.loc[tail >= 1], reference=train)
        digest = sha256(f'timestamp-loo-v1:{self.user_num}:{self.item_num}'.encode())
        _update_hash(digest, ordered, (uid, iid, time))
        self.signature = digest.hexdigest()
        getLogger().info('%s leave-one-out: %d train events, %d validation and %d test queries; '
                         '%d warm catalog items, %d ambiguous events dropped, %d cold validation and %d cold test targets',
                         self.dataset_name, len(train), len(valid), len(test), len(self.catalog), dropped_ties,
                         len(valid_events) - len(valid), len(test_events) - len(test))

    def split(self):
        return self.train, self.valid, self.test
