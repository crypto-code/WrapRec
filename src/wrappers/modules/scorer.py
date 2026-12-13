# coding: utf-8
"""Residual scorer, orthogonal projection and frequency gate of the ROAR wrapper."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def orth_project(g, zb, floor=1e-6):
    """``g - <g, zb> / <zb, zb> * zb`` per row over the whole catalogue. Rows where ``zb`` is (near) constant keep ``g``."""
    den = (zb * zb).sum(1, keepdim=True)
    proj = g - (g * zb).sum(1, keepdim=True) / den.clamp(min=floor) * zb
    return torch.where(den > floor, proj, g)


class ResidualScorer(nn.Module):
    """``g(u, j) = <q_u, r_j> / sqrt(rank)``.

    q_u = W_q [ z_u ; emb(floor(log2(n_visible + 1))) ]
    r_j = W_up GELU(W_i (AttnPool(W_m code_m,j) + h_j))      (``W_up`` zero-initialised, so g = 0 at step 0)
    lam_j = softplus(b + w * phi_j)                          (phi_j = clip(log 30 - log f_j, -2, 2); b gives lam = .5)"""

    def __init__(self, modalities, shared, dim, rank=64, n_buckets=8, bucket_dim=16):
        super().__init__()
        self.rank, self.n_buckets = int(rank), int(n_buckets)
        self.keys = list(modalities)
        self.tok = nn.ModuleDict({k: nn.Linear(shared, dim) for k in self.keys})
        self.att = nn.MultiheadAttention(dim, 1, batch_first=True)
        self.item_in = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.item_up = nn.Linear(dim, self.rank)
        nn.init.zeros_(self.item_up.weight)
        nn.init.zeros_(self.item_up.bias)
        self.bucket = nn.Embedding(self.n_buckets, bucket_dim)
        self.user_q = nn.Sequential(nn.Linear(dim + bucket_dim, dim), nn.GELU(), nn.Linear(dim, self.rank))
        self.gate_b = nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1.0)))
        self.gate_w = nn.Parameter(torch.tensor(0.0))

    def item_vectors(self, codes, h):
        toks = torch.stack([self.tok[k](codes[k]) for k in self.keys], 1)
        a, _ = self.att(toks, toks, toks, need_weights=False)
        return self.item_up(self.item_in(a.mean(1) + h))

    def user_vectors(self, z, n_visible):
        b = torch.log2(n_visible.float() + 1).floor().long().clamp(max=self.n_buckets - 1)
        return self.user_q(torch.cat([z, self.bucket(b)], 1))

    def scores(self, q, r):
        return q @ r.T / math.sqrt(self.rank)

    def lam(self, phi):
        return F.softplus(self.gate_b + self.gate_w * phi)
