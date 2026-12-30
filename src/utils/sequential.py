"""Global temporal splits and target-specific batches for next-item recommendation."""

from hashlib import sha256
from logging import getLogger
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .device import evaluation_batch_size


def time_cutoffs(times, fractions, explicit=None):
    """Cut at observed timestamps. Every event at a boundary goes to the later phase."""
    if explicit is None:
        fractions = np.asarray(fractions, dtype=float)
        if fractions.shape != (3,) or not 0 < fractions[0] < fractions[1] < fractions[2] < 1:
            raise ValueError('seq_split needs three increasing cumulative fractions strictly inside (0, 1)')
        sorted_times = np.sort(times)
        cuts = sorted_times[np.minimum((fractions * len(times)).astype(np.int64), len(times) - 1)]
    else:
        cuts = np.asarray(explicit)
    if (cuts.shape != (3,) or cuts.dtype.kind not in 'iuf' or not np.isfinite(cuts).all()
            or not cuts[0] < cuts[1] < cuts[2]):
        raise ValueError('The reference, train and validation cutoffs must be distinct and increasing; set seq_cutoffs')
    return cuts


class NextItemDataset:
    """One sorted event table shared by the reference, training, validation and test views."""

    def __init__(self, config):
        self.max_len = int(config.get('seq_max_len', 24))
        if self.max_len < 1:
            raise ValueError('seq_max_len must be positive')
        uid, iid, time = (config[key] for key in ('USER_ID_FIELD', 'ITEM_ID_FIELD', 'TIME_FIELD'))
        path = Path(config['data_path']) / config['dataset'] / config['inter_file_name']
        frame = pd.read_csv(path, sep=config['field_separator'], usecols=[uid, iid, time])
        for field in (uid, iid):
            if not pd.api.types.is_integer_dtype(frame[field]) or frame[field].isna().any() or frame[field].lt(0).any():
                raise ValueError(f'{path.name}: {field} must contain nonnegative integer IDs')
        frame[time] = pd.to_numeric(frame[time], errors='raise')
        if frame.empty or not np.isfinite(frame[time]).all():
            raise ValueError(f'{path.name}: expected finite numeric timestamps and at least one event')
        self.n_users = int(frame[uid].max()) + 1
        self.n_items = int(frame[iid].max()) + 1

        frame = frame.drop_duplicates([uid, iid, time])
        # Different items at one timestamp do not determine a total order. Drop the whole group.
        ordered = frame.drop_duplicates([uid, time], keep=False).sort_values([uid, time])
        if ordered.empty:
            raise ValueError('No strictly ordered events after removing ambiguous user–timestamp groups')
        self.users = ordered[uid].to_numpy(dtype=np.int64)
        self.items = ordered[iid].to_numpy(dtype=np.int64)
        self.times = ordered[time].to_numpy()
        self.cutoffs = time_cutoffs(self.times, config.get('seq_split', (0.4, 0.8, 0.9)), config['seq_cutoffs'])
        self.phase = np.searchsorted(self.cutoffs, self.times, side='right')
        counts = np.bincount(self.phase, minlength=4)
        if not counts.all():
            raise ValueError(f'Every phase needs events after filtering timestamp ties; counts: {counts.tolist()}')

        rows = np.arange(len(ordered))
        starts = np.r_[True, self.users[1:] != self.users[:-1]]
        self.start = np.maximum.accumulate(np.where(starts, rows, 0))

        # Release order is defined only from the reference and supervision periods.
        older = self.phase <= 1
        last_possible = np.iinfo(self.times.dtype).max if self.times.dtype.kind in 'iu' else np.inf
        first = np.full(self.n_items, last_possible, dtype=self.times.dtype)
        np.minimum.at(first, self.items[older], self.times[older])
        self.catalog = np.unique(self.items[older])
        self.release_order = self.catalog[np.argsort(first[self.catalog], kind='stable')]
        self.release_rank = np.full(self.n_items, -1, dtype=np.int64)
        self.release_rank[self.release_order] = np.arange(len(self.release_order))

        train = rows[(self.phase == 1) & ~starts]
        n_older = np.searchsorted(first[self.release_order], self.times[train], side='left')
        target_rank = self.release_rank[self.items[train]]
        n_negative = n_older - (target_rank < n_older)
        self.train_rows = train[n_negative > 0]
        self.n_negative = n_negative[n_negative > 0]
        self.train_degree = np.bincount(self.items[older], minlength=self.n_items)

        def held_out(part):
            eligible = rows[(self.phase == part) & ~starts & (self.release_rank[self.items] >= 0)]
            users = self.users[eligible]
            # At most one next-item target per user: the last eligible event in this phase.
            return eligible[np.r_[users[1:] != users[:-1], True]] if len(eligible) else eligible

        self.valid_rows, self.test_rows = held_out(2), held_out(3)
        queries = [len(self.train_rows), len(self.valid_rows), len(self.test_rows)]
        if not all(queries):
            raise ValueError(f'No eligible next-item targets in a phase (train/validation/test: {queries}); '
                             'adjust seq_cutoffs or seq_split')

        # Saved with checkpoints; a pair must rebuild exactly the same events and prefix definition.
        digest = sha256(f'next-item-v1:{self.max_len}:{self.n_users}:{self.n_items}'.encode())
        for values in (self.users, self.items, self.times, self.cutoffs):
            digest.update(values.astype(values.dtype.newbyteorder('<'), copy=False).tobytes())
        self.signature = digest.hexdigest()
        getLogger().info('Sequential data: cutoffs %s, %s ambiguous events dropped, phase events %s; '
                         'train/validation/test queries %s, %d eligible catalog items',
                         self.cutoffs.tolist(), len(frame) - len(ordered), counts.tolist(), queries, len(self.catalog))

    def get_user_num(self):
        return self.n_users

    def get_item_num(self):
        return self.n_items

    def prefixes(self, rows):
        """Last L strictly earlier events for each target, left-padded with -1."""
        positions = rows[:, None] + np.arange(-self.max_len, 0)
        return np.where(positions >= self.start[rows, None], self.items[np.maximum(positions, 0)], -1)

    def reference_sequences(self, limit):
        """One history per user, truncated before the first global cutoff."""
        if limit < 3:
            raise ValueError('wrapper_history must be at least 3')
        ref = np.flatnonzero(self.phase == 0)
        users = self.users[ref]
        last_rows = ref[np.r_[users[1:] != users[:-1], True]]
        return [tuple(self.items[max(self.start[end], end + 1 - limit):end + 1])
                for end in last_rows if end - self.start[end] >= 2]


class NextItemTrainLoader:
    """Yield [B, L+2] tensors: strict prefix, positive, one strictly available negative."""

    def __init__(self, dataset, batch_size, device):
        self.dataset = dataset
        self.batch_size, self.device = batch_size, device

    def pretrain_setup(self):
        pass

    def reference_sequences(self, limit):
        return self.dataset.reference_sequences(limit)

    def __len__(self):
        return (len(self.dataset.train_rows) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        d = self.dataset
        order = np.random.permutation(len(d.train_rows))
        for start in range(0, len(order), self.batch_size):
            indices = order[start:start + self.batch_size]
            rows = d.train_rows[indices]
            pos = d.items[rows]
            neg_rank = np.random.randint(0, d.n_negative[indices])
            # The positive is omitted if it was already released; never censor future positives.
            neg = d.release_order[neg_rank + (neg_rank >= d.release_rank[pos])]
            batch = np.column_stack((d.prefixes(rows), pos, neg))
            yield torch.as_tensor(batch, dtype=torch.long, device=self.device)


class NextItemEvalLoader:
    """Yield only [B, L] prefixes; the evaluator holds targets separately."""

    def __init__(self, dataset, rows, batch_size, device):
        self.dataset, self.rows = dataset, rows
        self.batch_size, self.device = batch_size, device
        self.catalog = torch.as_tensor(dataset.catalog, dtype=torch.long, device=device)

    def __len__(self):
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for start in range(0, len(self.rows), self.batch_size):
            rows = self.rows[start:start + self.batch_size]
            yield torch.as_tensor(self.dataset.prefixes(rows), dtype=torch.long, device=self.device)

    def get_eval_users(self):
        return self.dataset.users[self.rows]

    def get_eval_items(self):
        return self.dataset.items[self.rows, None]

    def get_eval_len_list(self):
        return np.ones(len(self.rows), dtype=np.int64)


def sequential_loaders(config):
    dataset = NextItemDataset(config)
    if config['sequence_signature'] not in (None, dataset.signature):
        raise ValueError('Checkpoint sequential data or prefix settings do not match the current dataset')
    config['sequence_signature'] = dataset.signature
    config['seq_resolved_cutoffs'] = dataset.cutoffs.tolist()
    topk = config['topk']
    if isinstance(topk, int):
        topk = config['topk'] = [topk]
    if max(topk) > len(dataset.catalog):
        raise ValueError(f'topk exceeds the {len(dataset.catalog)} eligible items in the training catalog')
    batch_size = int(config['train_batch_size'] or 256)
    eval_size = evaluation_batch_size(config, dataset.n_items)
    if config['eval_batch_size'] is None:
        eval_size = min(eval_size, max(1, 4_194_304 // dataset.n_items))
    if batch_size < 1 or eval_size < 1:
        raise ValueError('Training and evaluation batch sizes must be positive')
    config['eval_batch_size'] = eval_size
    device = config['device']
    return (NextItemTrainLoader(dataset, batch_size, device),
            NextItemEvalLoader(dataset, dataset.valid_rows, eval_size, device),
            NextItemEvalLoader(dataset, dataset.test_rows, eval_size, device))
