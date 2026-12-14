# coding: utf-8
"""Archetype bank and top-k router of the COMPASS wrapper.

An archetype is a direction in a FIXED content space: the first ``prof_dim`` PCA coordinates of the items (no
training, no interaction data). A user's profile is the mean of those coordinates over the visible history. The
router scores the profile against ``K`` unit prototypes by cosine similarity (learnable temperature), adds Gaussian
noise during training, keeps the ``top_k`` best archetypes and softmaxes over them, so a user is explained by a few
archetypes and the rest get exactly zero weight. ``K`` is deliberately over-provisioned and never tuned: archetypes
nobody is routed to simply stay unused, which is how the effective number of clusters is learned. Prototypes start
from spherical K-means on the profiles of all users and are trained afterwards.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def history_profile(X, seq, keep):
    """Mean of the fixed item coordinates ``X`` [N, D] over the visible history: [B, D] (zeros without history)."""
    m = keep.float()
    p = (X[seq.clamp(min=0)] * m.unsqueeze(-1)).sum(1)
    return p / m.sum(1, keepdim=True).clamp(min=1.0)


@torch.no_grad()
def spherical_kmeans(x, k, iters=15, seed=0, chunk=8192):
    """Cosine K-means; returns unit centres [k, D]. Empty clusters are re-seeded from random points."""
    x = F.normalize(x, dim=1)
    k = min(k, x.shape[0])
    gen = torch.Generator().manual_seed(seed)
    centres = x[torch.randperm(x.shape[0], generator=gen)[:k].to(x.device)].clone()
    for _ in range(iters):
        assign = torch.cat([(x[i:i + chunk] @ centres.T).argmax(1) for i in range(0, x.shape[0], chunk)])
        sums = torch.zeros_like(centres).index_add_(0, assign, x)
        empty = torch.bincount(assign, minlength=k) == 0
        centres = F.normalize(sums, dim=1)
        if empty.any():
            pick = torch.randint(0, x.shape[0], (int(empty.sum()),), generator=gen).to(x.device)
            centres[empty] = x[pick]
    return centres


class ArchetypeRouter(nn.Module):
    def __init__(self, centres, top_k=8, noise=0.5, scale=10.0):
        super().__init__()
        self.protos = nn.Parameter(centres.clone())
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale)))
        self.k = centres.shape[0]
        self.top_k = min(int(top_k), self.k)
        self.noise = float(noise)

    def forward(self, prof, has_history):
        """(pi [B, K] with at most ``top_k`` non-zeros per row and zero rows without history,
        full softmax over all archetypes [B, K] for the balance loss)."""
        logits = self.log_scale.exp() * F.normalize(prof, dim=1) @ F.normalize(self.protos, dim=1).T
        full = F.softmax(logits, 1)
        noisy = logits + self.noise * torch.randn_like(logits) if (self.training and self.noise > 0) else logits
        vals, idx = noisy.topk(self.top_k, 1)
        pi = torch.zeros_like(logits).scatter(1, idx, F.softmax(vals, 1))
        return pi * has_history.float().unsqueeze(1), full

    def balance(self, full, has_history):
        """log K - H(mean assignment) over users with history: zero when the archetypes are used evenly."""
        m = has_history.float()
        if m.sum() < 1:
            return full.sum() * 0.0
        mean = (full * m.unsqueeze(1)).sum(0) / m.sum()
        return math.log(self.k) + (mean * torch.log(mean + 1e-9)).sum()
