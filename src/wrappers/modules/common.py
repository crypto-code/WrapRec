# coding: utf-8
"""Small helpers shared by the wrappers: score normalisation, train-set membership, candidate sampling."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def rowz(x, detach_stats=False, floor=1e-6):
    """Row z-score of a [B, n_items] score matrix. ``detach_stats`` keeps gradients as 1/sigma * plain gradient
    (no z-score gradient amplification); ``floor`` bounds sigma from below."""
    x = x.float()
    mu = x.mean(1, keepdim=True)
    # Clamp variance before sqrt: std's backward can divide by zero for a
    # constant row on MPS even when the upstream gradient through the floor is zero.
    sd = x.var(1, keepdim=True).clamp_min(floor * floor).sqrt()
    if detach_stats:
        mu, sd = mu.detach(), sd.detach()
    return (x - mu) / sd


def contains_sorted(keys, queries):
    """Exact int64 membership using lower bounds (including on Intel MPS)."""
    if not keys.numel():
        return torch.zeros_like(queries, dtype=torch.bool)
    q = queries.reshape(-1)
    idx = torch.searchsorted(keys, q).clamp(max=keys.numel() - 1)
    return (keys[idx] == q).view_as(queries)


def validation_pairs(train, positives, users, device):
    """Sparse mask coordinates and sorted positive keys for one validation tile."""
    seen = train[users].tocoo()
    held_out = positives[users].tocoo()
    to_ids = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
    keys = held_out.row.astype(np.int64) * train.shape[1] + held_out.col
    counts = np.bincount(held_out.row, minlength=len(users))
    return to_ids(seen.row), to_ids(seen.col), to_ids(np.sort(keys)), to_ids(counts).clamp(min=1)


def validation_recall(scores, pairs):
    seen_row, seen_col, positive_keys, counts = pairs
    scores[seen_row, seen_col] = -float('inf')
    top = scores.topk(20, dim=1).indices
    keys = torch.arange(top.size(0), device=top.device)[:, None] * scores.size(1) + top
    return (contains_sorted(positive_keys, keys).sum(dim=1).float() / counts).sum()


class TrainSet(nn.Module):
    """Sorted ``user * n_items + item`` keys of the training interactions: O(log n) membership, no dense matrix."""

    def __init__(self, interaction_matrix, n_items):
        super().__init__()
        coo = interaction_matrix.tocoo()
        keys = np.sort(coo.row.astype(np.int64) * n_items + coo.col.astype(np.int64))
        self.register_buffer('keys', torch.from_numpy(keys), persistent=False)
        self.n_items = int(n_items)

    def contains(self, users, items):
        """Boolean tensor shaped like ``items`` ([B, K]); ``users`` is [B]."""
        q = users.long()[:, None] * self.n_items + items.long()
        return contains_sorted(self.keys, q)

    def sample_nontrain(self, users, n):
        """``n`` uniformly sampled items per user plus a mask of the ones that are the user's train items
        (callers mask those out of their softmax)."""
        cand = torch.randint(0, self.n_items, (len(users), n), device=users.device)
        return cand, self.contains(users, cand)


def kl_distill(teacher_z, student_z, bad, temperature=1.0):
    """Per-row KL(softmax(teacher/T) || softmax(student/T)) * T^2 over candidates, ``bad`` entries removed."""
    ls = F.log_softmax((student_z / temperature).masked_fill(bad, -1e9), 1)
    pt = F.softmax((teacher_z / temperature).masked_fill(bad, -1e9), 1)
    return (pt * (torch.log(pt + 1e-9) - ls)).sum(1) * temperature ** 2
