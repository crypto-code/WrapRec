# coding: utf-8
"""COMPASS: a content scorer that also knows who bought what together and which kind of user it is looking at.

COMPASS keeps the CHASE construction (untouched backbone, scorer trained beside it, ranking ``z(s_B) + c z(g)`` with
``c`` validated per cell, ``c = 0`` always available) and changes what the scorer ``g`` knows. Three pieces of
information are added, all computed from TRAIN interactions only:

  1. Co-purchase-aware item codes. Items that were bought by the same users are linked in a graph
     (``modules/copurchase.py``). The content code ``h_j`` is replaced by a graph-filtered code
     ``h'_j = h_j + W_1 (A h)_j + W_2 (A^2 h)_j`` (A = mean over co-purchase neighbours, ``W`` zero-initialised), so
     image/text codes carry collaborative information, and an item without neighbours keeps its content code.
     A second, direct channel adds ``beta * z(log(1 + e_u))`` with ``e_u(j) = sum_{i in history(u)} A_ij``.
  2. Archetype conditioning. A user's history profile is routed by a top-k cosine router to a few of ``K``
     archetypes (``modules/archetypes.py``). The archetypes (a) supply an empirical item prior (how often their
     users bought each item), (b) pull a user with little evidence toward that prior, and (c) select low-rank
     expert transforms of the item codes.
  3. Evidence-gated shrinkage. The final scorer is ``a_u z(g_u) + (1 - a_u) z(prior_u)`` with
     ``a_u = n_u / (n_u + kappa)`` (``n_u`` = visible history length, ``kappa`` learned), so the prior matters
     most exactly where the history says least.

Leakage control (cross-fitting). A user's own purchases must not create the graph edges that are then used to
"predict" that user's held-out item. Users are split into ``folds`` folds; while training, a user of fold f sees the
graph, and the item codes filtered by it, built from the other folds only. Validation and test use the graph of all
train users. The archetype prior of the batch positive is computed leave-one-out. Validation and test interactions
are never read for any of this.

Components, fixed role (``--cfg wrapper_<key>=VALUE``; default first)
  cop        1 | 0     graph-filtered codes + direct co-purchase channel   folds 4, cop_m 32, cop_cap 50, hops 2
  route      1 | 0     archetype router, prior, shrinkage and experts       archetypes 64, top_k 8, route_noise 0.5,
                                                                            prof_dim 256, prior 1, rank 4, kappa 1
  bal_weight 0.01      archetype load-balance loss
  kd_weight  0         optional score distillation of MUSE (off: the backbone stays untouched)
  plus every ``chase`` key (c, dim, encoder, hist_len, ce_*, view_*, feat_weight, wrapper_lr, ...).

With ``cop=0 route=0`` the scorer is CHASE's. The user path of CHASE is not available (``user`` is forced to none), so
the backbone's own training is exactly the baseline's whenever ``kd_weight = 0``.

Notes: standalone. ``archetypes`` is an upper bound that is not tuned; unused archetypes cost nothing at scoring
time. Building the graphs happens once at start-up and takes seconds on the smaller datasets.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import register_wrapper
from .modules.archetypes import ArchetypeRouter, history_profile, spherical_kmeans
from .modules.common import rowz
from .modules.copurchase import CooccurrenceGraphs, user_folds
from .modules.history import train_histories
from .muse import MuseWrapper
from .chase import _flag
from utils.graph_ops import edge_mm


@register_wrapper('compass')
class CompassWrapper(MuseWrapper):
    """Content scorer with co-purchase-aware item codes, top-k archetype conditioning and evidence-gated shrinkage."""
    tag = 'compass'
    side = 'output'

    def __init__(self, config, dataloader, backbone):
        if config['wrapper_user'] is None:
            config['wrapper_user'] = 'none'
        super().__init__(config, dataloader, backbone)
        if self.user_mode != 'none':
            raise ValueError(f'{self.tag} does not use the user path (wrapper_user must be none)')
        hp = self.hp
        self.kd_weight = float(hp('kd_weight', 0.0))
        if self.kd_weight > 0:
            self.side = 'both'
        dim, dev = int(hp('dim', 256)), self.device
        self.use_cop, self.use_route = _flag(hp('cop', 1)), _flag(hp('route', 1))
        self.use_prior, self.rank = _flag(hp('prior', 1)), int(hp('rank', 4))
        self.bal_weight = float(hp('bal_weight', 0.01))
        self.n_folds = int(hp('folds', 4))
        self._fh, self._hv = {}, {}
        self.register_buffer('fold', torch.from_numpy(user_folds(self.n_users, self.n_folds)), persistent=False)

        # ---- 1. co-purchase graphs, graph-filtered item codes, direct evidence channel ------------------
        if self.use_cop:
            cap = int(hp('cop_cap', 50))
            seq, _ = train_histories(dataloader.dataset, self.n_users, cap)
            self.graphs = CooccurrenceGraphs(seq.numpy(), self.n_items, folds=self.n_folds, topm=int(hp('cop_m', 32)))
            self.cop_w = nn.ModuleList()
            for _ in range(int(hp('hops', 2))):
                lin = nn.Linear(dim, dim, bias=False)
                nn.init.zeros_(lin.weight)
                self.cop_w.append(lin)
            self.cop_beta = nn.Parameter(torch.tensor(0.5))     # not `beta`: MVGAE already owns that attribute

        # ---- 2./3. archetypes: router, empirical prior, shrinkage, low-rank experts --------------------
        if self.use_route:
            per = max(1, int(hp('prof_dim', 256)) // len(self.content.keys))
            self.profile_width = per
            self.register_buffer('prof_item', self._profile_items().to(dev), persistent=False)
            K = int(hp('archetypes', 64))
            self.to(dev)
            users = (self.hseq >= 0).any(1)
            profs = torch.cat([history_profile(self.prof_item, self.hseq[a:a + 8192], self.hseq[a:a + 8192] >= 0)
                               for a in range(0, self.n_users, 8192)])[users]
            self.router = ArchetypeRouter(spherical_kmeans(profs, K), top_k=int(hp('top_k', 8)),
                                          noise=float(hp('route_noise', 0.5)))
            K = self.router.k
            self.kappa_raw = nn.Parameter(torch.tensor(float(np.log(np.expm1(float(hp('kappa', 1.0)))))))
            if self.rank > 0:
                self.exp_V = nn.Parameter(torch.randn(dim, K * self.rank) * dim ** -0.5)
                self.exp_U = nn.Parameter(torch.zeros(dim, K * self.rank))
            if self.use_prior:
                self.register_buffer('prior', torch.zeros(K, self.n_items), persistent=False)
                self.register_buffer('Wc', torch.zeros(self.n_users, K), persistent=False)
                self.register_buffer('inv_mass', torch.ones(K), persistent=False)
                coo = self._train_csr.tocoo()
                self.register_buffer('prior_edges', torch.from_numpy(np.stack([coo.col, coo.row]).astype(np.int64)),
                                     persistent=False)
                self.register_buffer('prior_weights', torch.ones(coo.nnz), persistent=False)
        self.to(dev)
        if self.use_route and self.use_prior:
            self._refresh_prior()
        self._reset()

    # ------------------------------------------------------------------ caches
    def _reset(self):
        super()._reset()
        self._fh, self._hv = {}, {}

    def _fold_h(self, f):
        """Item codes seen by users of fold ``f`` (``f == folds``: the all-user graph used at evaluation)."""
        if f not in self._fh:
            _, h = self.lat()
            out = h
            if self.use_cop:
                with self._grad_ctx():
                    x = h
                    for lin in self.cop_w:
                        x = self.graphs.propagate(f, x)
                        out = out + lin(x)
            self._fh[f] = out
        return self._fh[f]

    def _expert_items(self, f, hf):
        if f not in self._hv:
            self._hv[f] = hf @ self.exp_V                                           # [N, K * rank]
        return self._hv[f]

    # ------------------------------------------------------------------ archetype prior (non-parametric)
    def _profile_items(self):
        return torch.cat([getattr(self.content, f'z0_{k}')[:, :self.profile_width]
                          for k in self.content.keys], dim=1).float()

    @torch.no_grad()
    def _refresh_prior(self):
        """prior[k, j] = (weighted count of archetype-k users who bought j) / (archetype mass + 1), from the current
        router with full histories, train interactions only."""
        was = self.router.training
        self.router.eval()
        K = self.router.k
        Wc = torch.zeros(self.n_users, K, device=self.hseq.device)
        for a in range(0, self.n_users, 8192):
            seq = self.hseq[a:a + 8192]
            keep = seq >= 0
            Wc[a:a + 8192] = self.router(history_profile(self.prof_item, seq, keep), keep.any(1))[0]
        mass = Wc.sum(0)
        counts = edge_mm(self.prior_edges, self.prior_weights, Wc, self.n_items)
        self.prior.copy_(counts.T / (mass[:, None] + 1.0))
        self.Wc.copy_(Wc)
        self.inv_mass.copy_(1.0 / (mass + 1.0))
        self.router.train(was)

    def _prior(self, pi, users, pos):
        P = pi @ self.prior                                                         # [B, N]
        if pos is not None:                                                         # leave the positive out
            own = (pi * self.Wc[users] * self.inv_mass).sum(1)
            rows = torch.arange(len(pos), device=pos.device)
            P[rows, pos] = P[rows, pos] - own
        return P

    def pre_epoch_processing(self):
        super().pre_epoch_processing()
        if self.use_route and self.use_prior:
            self._refresh_prior()

    def post_epoch_processing(self):
        # Tune the blend and score validation with the current router, as a
        # fresh checkpoint load will. The previous training prior is stale.
        if self.use_route and self.use_prior:
            self._refresh_prior()
        return super().post_epoch_processing()

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        if self.use_route:
            self.prof_item.copy_(self._profile_items())
            if self.use_prior:
                self._refresh_prior()
        return out

    # ------------------------------------------------------------------ the scorer
    def _compose(self, f, users, pos, seq, keep):
        """(g [b, N], z_u [b, d], full-softmax routing [b, K or 1]) of ``users`` with graph/fold ``f``."""
        hf = self._fold_h(f)
        z, sigma, w = self.gate(hf, seq, keep)
        g = self._scores(sigma, w, hf)                                              # lam_j h'_j . (sigma_u * w_u)
        has = keep.any(1)
        pi = full = None
        if self.use_route:
            pi, full = self.router(history_profile(self.prof_item, seq, keep), has)
            if self.rank > 0:
                K, r = self.router.k, self.rank
                q = (z @ self.exp_U).view(-1, K, r) * pi.unsqueeze(-1)
                g = g + q.reshape(-1, K * r) @ self._expert_items(f, hf).T
        if not (self.use_cop or (self.use_route and self.use_prior)):
            return g, z, g.new_zeros(g.shape[0], 1)
        out = rowz(g, floor=self.g_floor)
        if self.use_cop:
            out = out + self.cop_beta * rowz(torch.log1p(self.graphs.evidence(f, seq, keep)), floor=1e-2)
        if self.use_route and self.use_prior:
            n = keep.sum(1, keepdim=True).float()
            a = n / (n + F.softplus(self.kappa_raw))
            out = a * out + (1.0 - a) * rowz(self._prior(pi, users, pos), floor=1e-2)
        return out, z, (full if full is not None else g.new_zeros(g.shape[0], 1))

    def _by_fold(self, users, fn):
        """Apply ``fn(fold, rows) -> tuple of tensors`` to the users of each fold and restore the batch order."""
        fold = self.fold[users]
        rows, parts = [], []
        for f in torch.unique(fold).tolist():
            idx = (fold == f).nonzero(as_tuple=True)[0]
            rows.append(idx)
            parts.append(fn(f, idx))
        inv = torch.argsort(torch.cat(rows))
        return tuple(torch.cat([p[i] for p in parts])[inv] for i in range(len(parts[0])))

    def _user_scores(self, users, h):
        """Evaluation scores: every user sees the all-user graph (index ``folds``)."""
        seq = self.hseq[users]
        keep = seq >= 0
        return self._compose(self.n_folds, users, None, seq, keep)[0], keep.any(1)

    # ------------------------------------------------------------------ training
    def calculate_loss(self, interaction):
        users, pos = interaction[0].long(), interaction[1].long()
        B, dev = users.shape[0], users.device
        # BM3 and SELFCFED_LGN train without negative sampling (batch = (user, positive)); draw one here
        neg = interaction[2].long() if len(interaction) > 2 else torch.randint(0, self.n_items, (B,), device=dev)
        self._reset()
        self.steps += 1
        _, h = self.lat()
        seq_b = self.hseq[users]
        base = (seq_b >= 0) & (seq_b != pos[:, None])                              # the positive is never visible
        keep1 = base & (torch.rand(seq_b.shape, device=dev) > self.hist_drop)
        keep2 = base & (torch.rand(seq_b.shape, device=dev) > self.hist_drop)
        ok = keep1.any(1).float()
        denom = ok.sum().clamp(min=1)

        bl = self.backbone_loss(interaction)                                       # the backbone's own loss, unchanged
        terms = list(bl) if isinstance(bl, (tuple, list)) else [bl]
        names = ['backbone'] if len(terms) == 1 else [f'backbone {i + 1}' for i in range(len(terms))]

        def one(f, idx):
            g_, z_, full_ = self._compose(f, users[idx], pos[idx], seq_b[idx], keep1[idx])
            z2_ = self.gate(self._fold_h(f).detach(), seq_b[idx], keep2[idx])[0] if self.view_weight > 0 else z_
            return g_, z_, z2_, full_

        g, z_u, z2, full = self._by_fold(users, one)
        cand = torch.cat([pos[:, None], neg[:, None],
                          torch.randint(0, self.n_items, (B, self.ce_cand), device=dev)], 1)
        bad = self.train_set.contains(users, cand)
        bad[:, 0] = False
        logits = (self.ce_temp * rowz(g, floor=self.g_floor).gather(1, cand)).masked_fill(bad, -1e9)
        ce = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev), reduction='none')
        terms.append(self.ce_weight * (ce * ok).sum() / denom)
        names.append('scorer CE')
        if self.view_weight > 0:
            terms.append(self.view_weight * self.cluster(z_u, z2, ok))
            names.append('two-view')
        if self.feat_weight > 0:
            m = ok.bool()
            terms.append(self.feat_weight * (F.mse_loss(self.feat_pred(z_u)[m], h[pos].detach()[m])
                                             if m.any() else self.feat_pred(z_u).sum() * 0.0))
            names.append('feature pred')
        if self.use_route and self.bal_weight > 0:
            terms.append(self.bal_weight * self.router.balance(full, ok.bool()))
            names.append('archetype balance')
        extra = self._extra_terms(interaction, g, ok, denom)
        terms += extra
        en = list(getattr(self, 'extra_term_names', ()))
        names += (en + [f'extra {i + 1}' for i in range(len(extra))])[:len(extra)]
        self.term_names = names
        self._reset()
        return tuple(terms)
