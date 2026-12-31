"""User histories and tuning labels from the leave-one-out interaction view."""
import numpy as np
import scipy.sparse as sp
import torch


def train_histories(dataset, n_users, length=24):
    """Last visible items in chronological order, left-aligned and padded with -1."""
    uid, iid = dataset.uid_field, dataset.iid_field
    df = dataset.history
    seq = np.full((n_users, length), -1, dtype=np.int64)
    tail = df.groupby(uid).tail(length)
    slot = tail.groupby(uid).cumcount()
    seq[tail[uid].to_numpy(dtype=np.int64), slot.to_numpy()] = tail[iid].to_numpy(dtype=np.int64)
    return torch.from_numpy(seq), len(df)


def valid_positives(dataset, n_users, n_items):
    """Validation-only targets; the expanded test context has no tuning labels."""
    uid, iid, df = dataset.uid_field, dataset.iid_field, dataset.validation
    if df is None:
        raise ValueError('Validation targets are not available in the test context')
    r, c = df[uid].to_numpy(), df[iid].to_numpy()
    return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n_users, n_items))
