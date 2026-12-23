# coding: utf-8
"""Train-only co-purchase graphs, cross-fitted over user folds, for the COMPASS wrapper.

Edge weight between items i and j (users u of the allowed set, ``|I_u|`` = the user's train items):

    C_ij  = sum_u  R_ui R_uj / log(2 + |I_u|)          (a light user always counts for more than a heavy one)
    A_ij  = C_ij / sqrt(C_ii C_jj),   A_ii = 0,         then only the ``topm`` largest entries of each row are kept.

Cross-fitting. With ``folds`` = F, every user belongs to one fold. Graph ``f < F`` is built from the users OUTSIDE
fold f and is the only graph a user of fold f sees while the wrapper is trained, so no edge was created by the
user's own interactions (otherwise the held-out positive would be "similar" to the history only because the same
user bought both). Graph ``F`` uses all train users and serves validation and test, where the held-out items are
never in anybody's train set. Only train interactions are read.

Two views of each graph are kept as padded neighbour tables (``nbr`` [G, N, m], ``val`` [G, N, m]):
  * ``evidence``  e_u(j) = sum_{i in visible history of u} A_ij, scatter-added from the tables (cost B * L * m);
  * ``propagate`` the row-normalised adjacency (mean over neighbours) as a sparse matrix, for the graph filter.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from utils.graph_ops import sparse_mm


def user_folds(n_users, n_folds, seed=0):
    """Deterministic balanced fold id per user."""
    perm = np.random.RandomState(seed).permutation(n_users)
    fold = np.empty(n_users, dtype=np.int64)
    fold[perm] = np.arange(n_users) % n_folds
    return fold


def histories_to_csr(seq, n_items):
    """[U, L] -1-padded item ids -> binary CSR [U, n_items]."""
    seq = np.asarray(seq)
    rows, cols = np.nonzero(seq >= 0)
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, seq[rows, cols])), shape=(seq.shape[0], n_items))


def prune_topm(a, m):
    """Keep the ``m`` largest entries of every row of a CSR matrix."""
    a = a.tocsr()
    n = a.shape[0]
    counts = np.diff(a.indptr)
    if counts.max(initial=0) <= m:
        return a
    rows, cols, vals = [], [], []
    for i in range(n):
        lo, hi = a.indptr[i], a.indptr[i + 1]
        if hi == lo:
            continue
        d = a.data[lo:hi]
        c = a.indices[lo:hi]
        if hi - lo > m:
            sel = np.argpartition(d, -m)[-m:]
            d, c = d[sel], c[sel]
        rows.append(np.full(len(d), i, dtype=np.int64))
        cols.append(c)
        vals.append(d)
    if not rows:
        return sp.csr_matrix(a.shape, dtype=np.float32)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=a.shape)


def cooc_adjacency(R, weight, user_mask, topm):
    """Normalised, pruned co-purchase adjacency (CSR, float32) from the users selected by ``user_mask``."""
    Rm = R[user_mask]
    Rw = sp.diags(weight[user_mask].astype(np.float32)) @ Rm
    C = (Rm.T @ Rw).tocsr().astype(np.float32)
    d = C.diagonal().copy()
    C.setdiag(0)
    C.eliminate_zeros()
    inv = (1.0 / np.sqrt(np.maximum(d, 1e-12))).astype(np.float32)
    A = (sp.diags(inv) @ C @ sp.diags(inv)).tocsr()
    return prune_topm(A, topm)


def to_tables(a, m):
    """CSR with at most ``m`` entries per row -> (nbr [N, m] int32, val [N, m] float32), padded with (0, 0)."""
    a = a.tocsr()
    n = a.shape[0]
    nbr = np.zeros((n, m), dtype=np.int32)
    val = np.zeros((n, m), dtype=np.float32)
    counts = np.diff(a.indptr)
    rows = np.repeat(np.arange(n), counts)
    pos = np.arange(a.nnz) - np.repeat(a.indptr[:-1], counts)
    nbr[rows, pos] = a.indices
    val[rows, pos] = a.data
    return nbr, val


class CooccurrenceGraphs(nn.Module):
    """``folds`` cross-fitted graphs plus the all-user graph (index ``folds``) as padded tables."""

    def __init__(self, seq, n_items, folds=4, topm=32, seed=0):
        super().__init__()
        seq = np.asarray(seq)
        R = histories_to_csr(seq, n_items)
        weight = 1.0 / np.log(2.0 + np.asarray(R.sum(1)).ravel())
        fold = user_folds(seq.shape[0], folds, seed)
        nbrs, vals = [], []
        for f in range(folds + 1):
            mask = (fold != f) if f < folds else np.ones(len(fold), dtype=bool)
            nb, vl = to_tables(cooc_adjacency(R, weight, mask, topm), topm)
            nbrs.append(nb)
            vals.append(vl)
        self.folds, self.topm, self.n_items = int(folds), int(topm), int(n_items)
        self.register_buffer('fold_of_user', torch.from_numpy(fold), persistent=False)
        self.register_buffer('nbr', torch.from_numpy(np.stack(nbrs)), persistent=False)     # [G, N, m] int32
        self.register_buffer('val', torch.from_numpy(np.stack(vals)), persistent=False)     # [G, N, m]
        self._sparse = {}

    def evidence(self, g, seq, keep):
        """e_u(j) = sum over visible history items i of A_g[i, j]: [B, n_items]."""
        idx = seq.clamp(min=0)
        ids = self.nbr[g][idx].long()                                           # [B, L, m]
        w = self.val[g][idx] * keep.unsqueeze(-1).float()
        B = seq.shape[0]
        return torch.zeros(B, self.n_items, device=seq.device).scatter_add_(1, ids.reshape(B, -1), w.reshape(B, -1))

    def _matrix(self, g):
        if g not in self._sparse:
            # Only the sparse representation is on CPU; propagation is native MPS edge sums.
            nbr, val = self.nbr[g].cpu(), self.val[g].cpu()
            mask = val > 0
            rows = torch.arange(self.n_items, device=val.device)[:, None].expand_as(nbr)[mask]
            cols = nbr[mask].long()
            v = val[mask]
            rs = torch.zeros(self.n_items, device=val.device).index_add_(0, rows, v).clamp(min=1e-12)
            self._sparse[g] = torch.sparse_coo_tensor(torch.stack([rows, cols]), v / rs[rows],
                                                      (self.n_items, self.n_items)).coalesce()
        return self._sparse[g]

    def propagate(self, g, x):
        """Mean of the neighbours' rows of ``x`` ([n_items, d]) under graph ``g``."""
        return sparse_mm(self._matrix(g), x)
