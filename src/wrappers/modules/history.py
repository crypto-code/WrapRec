# coding: utf-8
"""User histories for the pseudo-user wrappers, read from ``<dataset>.inter``.

``RecDataset`` keeps only (user, item, split) columns, so the time order is re-read from the interaction file itself
(``timestamp`` column when present, file order otherwise). Only ``x_label == 0`` (train) rows feed the histories;
``x_label == 1`` (validation) rows are exposed separately for the validation-only selection of the fusion weight.
Test rows are never read."""
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


def _read_inter(config, columns):
    path = os.path.join(os.path.abspath(config['data_path'] + config['dataset']), config['inter_file_name'])
    sep = config['field_separator'] or '\t'
    header = pd.read_csv(path, sep=sep, nrows=0).columns
    return pd.read_csv(path, sep=sep, usecols=[c for c in columns if c in header])


def train_histories(config, n_users, length=24):
    """Last ``length`` train items per user in time order, left-aligned, ``-1`` padded: LongTensor [n_users, length].
    Also returns the number of train interactions in the file (to cross-check against the dataloader)."""
    uid, iid, lab = config['USER_ID_FIELD'], config['ITEM_ID_FIELD'], config['inter_splitting_label']
    df = _read_inter(config, [uid, iid, 'timestamp', lab])
    df = df[df[lab] == 0]
    n_train = len(df)
    order = [uid, 'timestamp'] if 'timestamp' in df.columns else [uid]
    df = df.sort_values(order, kind='stable')
    from_end = df.groupby(uid).cumcount(ascending=False)
    df = df[from_end < length]
    slot = df.groupby(uid).cumcount()
    seq = np.full((n_users, length), -1, dtype=np.int64)
    seq[df[uid].values.astype(np.int64), slot.values.astype(np.int64)] = df[iid].values.astype(np.int64)
    return torch.from_numpy(seq), n_train


def valid_positives(config, n_users, n_items):
    """Validation interactions (``x_label == 1``) as a CSR matrix [n_users, n_items]."""
    uid, iid, lab = config['USER_ID_FIELD'], config['ITEM_ID_FIELD'], config['inter_splitting_label']
    df = _read_inter(config, [uid, iid, lab])
    df = df[df[lab] == 1]
    r, c = df[uid].values.astype(np.int64), df[iid].values.astype(np.int64)
    return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n_users, n_items))
