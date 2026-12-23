# coding: utf-8
"""ContentHead: a small ID-free content scorer shared by the fusion / distill wrappers.

item vector   c_i = LayerNorm(Linear(concat_m L2norm(x_m,i)))                       (dim ``wrapper_head_dim``)
user vector   mean of the c_i over the user's train history (leave-one-out for the positive of a BPR triple)
score         cos(u, c_j) / tau
It never sees user/item IDs, so it carries information the ID-based backbone cannot overfit away."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.common import TrainSet
from utils.graph_ops import edge_mm


class ContentHead(nn.Module):
    def __init__(self, features, interaction_matrix, n_users, n_items, device, dim=64, tau=0.1):
        super().__init__()
        self.tau = float(tau)
        self.keys = [k for k, v in features.items() if v is not None]
        for k in self.keys:
            self.register_buffer(f'raw_{k}', F.normalize(features[k].detach().float(), dim=1), persistent=False)
        in_dim = sum(features[k].shape[1] for k in self.keys)
        self.proj = nn.Linear(in_dim, dim)
        self.norm = nn.LayerNorm(dim)
        coo = interaction_matrix.tocoo()
        idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
        R = torch.sparse_coo_tensor(idx, torch.ones(coo.nnz), (n_users, n_items)).coalesce()
        self.register_buffer('R_idx', R.indices(), persistent=False)
        self.register_buffer('R_val', R.values(), persistent=False)
        self.n_users, self.n_items = int(n_users), int(n_items)
        self.register_buffer('deg', torch.from_numpy(np.asarray(interaction_matrix.tocsr().sum(1)).ravel()).float(),
                             persistent=False)
        self.train_set = TrainSet(interaction_matrix, n_items)

    def item_vectors(self):
        x = torch.cat([getattr(self, f'raw_{k}') for k in self.keys], dim=1)
        return self.norm(self.proj(x))

    def _hist_sum(self, C):
        if C.device.type == 'mps':
            return edge_mm(self.R_idx, self.R_val, C, self.n_users)
        R = torch.sparse_coo_tensor(self.R_idx, self.R_val, (self.n_users, self.n_items))
        return torch.sparse.mm(R, C)

    def logits(self, users, C=None):
        """[B, n_items] scores for ``users`` from their full train history."""
        C = self.item_vectors() if C is None else C
        U = self._hist_sum(C)[users] / self.deg[users].clamp(min=1)[:, None]
        return F.normalize(U, dim=1) @ F.normalize(C, dim=1).T / self.tau

    def bpr_loss(self, users, pos, neg):
        """BPR on (user, pos, neg); the positive is left out of the user's own history vector."""
        C = self.item_vectors()
        S = self._hist_sum(C)[users]
        n = (self.deg[users] - 1).clamp(min=1)[:, None]
        U = F.normalize((S - C[pos]) / n, dim=1)
        Cn = F.normalize(C, dim=1)
        s_pos = (U * Cn[pos]).sum(1) / self.tau
        s_neg = (U * Cn[neg]).sum(1) / self.tau
        has_hist = self.deg[users] > 1
        loss = F.softplus(s_neg - s_pos)
        return (loss * has_hist).sum() / has_hist.sum().clamp(min=1)
