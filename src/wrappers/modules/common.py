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
    sd = x.std(1, keepdim=True)
    if detach_stats:
        mu, sd = mu.detach(), sd.detach()
    return (x - mu) / sd.clamp(min=floor)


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
        idx = torch.searchsorted(self.keys, q.reshape(-1)).clamp(max=len(self.keys) - 1)
        return (self.keys[idx] == q.reshape(-1)).view_as(q)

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
