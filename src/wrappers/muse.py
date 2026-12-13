# coding: utf-8
"""MUSE: Mamba-based User Selective Encoding.

MUSE wraps any multimodal recommender backbone and trains jointly with it under a composite loss.
It introduces three tightly coupled mechanisms, each addressing a distinct weakness identified by
the ROAR live-training analysis:

  1 Bilinear gate scorer  - a personalized linear scorer in content-code space.
  2 Content-only pseudo-user (user_mode='repl') - replaces the backbone's user-ID embedding
    entirely with a content-derived prototype representation.  No item-ID embeddings are used
    in the user encoder; the SSM operates purely over item content codes.
  3 Two-view behavior clustering loss - NT-Xent over independently-masked history views pushes
    same-user representations together and separates different users, clustering the pseudo-user
    space by sequential behavior patterns.

Design highlights
-----------------
  Scorer (bilinear gate):
    z_u     = Mamba_scan(h[history])        [B, d]  -- SSM over content codes only
    sigma_u = sigmoid(W_gate · z_u)         [B, d]  -- content-dimension gate  (W_gate = 0 init)
    w_u     = W_user · z_u                  [B, d]  -- user query              (W_user = 0 init)
    lam_j   = softplus(b + w·phi_j)         [N]     -- item frequency gate
    g(u,j)  = lam_j · h_j · (sigma_u ⊙ w_u)        -- bilinear gate scorer

    At step 0: W_gate=0 -> sigma_u=0.5; W_user=0 -> w_u=0 -> sigma_u ⊙ w_u=0 -> g=0 (identity).

  Full-sort evaluation (fast):
    g = lam * h @ (sigma_u * w_u).T        [B, N]  -- ONE batched matmul; no per-user item MLP.

  Pseudo-user:
    pi_u = PrototypeBank(z_u)              [B, proto_dim]
    backbone user_emb[u] <- W_proj(pi_u)   -- fully replaced via parametrize (UserDelta 'repl')

  Feature-space improvement:
    L_feat = lambda_feat · MSE(W_pred(z_u), h[pos].detach())
    The SSM must learn to predict the target item's content code from the user's history.
    This gradient trains z_u to encode content-space knowledge without creating a cycle.

  Interest alignment (SSM <-> backbone):
    KD: distil bilinear-gate scores g into the backbone via KL divergence over non-train
    candidates.  Warmup 100 steps (< 2 Baby epochs; vs ROAR's 1500) so KD is active early.

Loss terms (5):
  term 1  backbone BPR (backbone sees pi_u via UserDelta)
  term 2  CE 64-way sampled softmax on g
  term 3  KD  kd_weight * ramp(step, kd_warmup) * KL(z(g) || z(s_B))
  term 4  cluster  view_weight * NT-Xent(z1, z2) + bal_weight * balance(a_u)
  term 5  feat_align  feat_weight * MSE(W_pred(z_u), h[pos].detach())

Hyper-parameters (wrapper_<key>):
  encoder mamba|gru|mean, inner 128, state 8, dim 256, shared_dim 1024,
  hist_len 24, hist_drop 0.3, protos 64, proto_dim 64, proto_tau 1,
  ce_weight 1, ce_cand 62, ce_temp 2,
  kd_weight 0.5, kd_warmup 100, kd_n 256, kd_temp 1, kd_floor 1e-3, g_floor 1e-2,
  view_weight 0.1, view_proj 64, view_tau 0.2, bal_weight 0.01,
  feat_weight 0.1, rotate 1, c_every 1, c_users 4096.

Notes:
  MUSE is standalone (bundles input, user, and output sides) and cannot be stacked.
  The backbone must expose at least one modal feature tensor (modal_features).
  Backbones whose full_sort_predict reads a stale cache (MMGCN, GRCN, DualGNN, DRAGON,
  MVGAE, SLMRec) are evaluated from that cache; pseudo-user rows are written at the end of
  each training step and persist in the parametrised table until the next step.
"""
import math
import warnings
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from . import register_wrapper
from .base import GeneralRecommenderWrapper
from .modules.common import TrainSet, kl_distill, rowz
from .modules.content import ContentCode
from .modules.gate_ssm import BehaviorCluster, ContentGateSSM
from .modules.history import train_histories, valid_positives
from .modules.pseudo_user import PrototypeBank
from .modules.scorer import orth_project

# Blending-coefficient search grid (same as ROAR for consistent comparison)
C_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def _flag(v):
    return str(v).strip().lower() not in ('0', 'false', 'no', 'off', 'none', '')


# ------------------------------------------------------------------------------- UserDelta parametrization

class UserDelta(nn.Module):
    """Parametrizes a backbone user-ID table so MUSE can fully REPLACE its rows with
    content-derived prototype representations.

    ``mode='repl'``: table rows = W_proj(pi_u) for every user u.  The backbone sees NO learned
    ID embedding - only the content-driven pseudo-user.

    The forward is called by PyTorch's parametrize framework whenever the backbone accesses
    the parametrized attribute (e.g., ``model.u_embedding.weight[u]``).  The wrapper stores
    the current-step pseudo-user matrix in ``_st[2]`` and projects it here.
    """

    def __init__(self, owner, index: int, n_users: int):
        super().__init__()
        self._owner = [owner]          # list to avoid module cycle
        self.index = index
        self.n_users = n_users

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        pi = self._owner[0].user_delta(self.index)   # [n_users, user_dim]
        n = self.n_users
        # Some backbones append extra sentinel rows; preserve them unchanged.
        if X.shape[0] == n:
            return pi
        return torch.cat([pi, X[n:]], 0)


# ------------------------------------------------------------------------------- MUSE wrapper

@register_wrapper('muse')
class MuseWrapper(GeneralRecommenderWrapper):
    """MUSE: Mamba-based User Selective Encoding.

    See module docstring for the full design description.
    """
    standalone = True
    side = 'both'

    @classmethod
    def supports(cls, backbone, config):
        if not any(v is not None for v in backbone.modal_features.values()):
            return False, 'muse needs at least one modality feature tensor'
        return True, ''

    # ------------------------------------------------------------------ construction

    def __init__(self, config, dataloader, backbone):
        if isinstance(backbone, GeneralRecommenderWrapper):
            raise ValueError('muse is standalone and cannot be stacked on another wrapper')
        super().__init__(config, dataloader, backbone)

        self._lc = self._st = self._keep1 = self._keep2 = None
        self.steps = self._epoch = 0
        self._val = None
        hp = self.hp

        # Wrapper optimiser defaults (mirror ROAR)
        if config['wrapper_lr'] is None:
            config['wrapper_lr'] = 2e-3
        if config['wrapper_wd'] is None:
            config['wrapper_wd'] = 1e-4

        feats = backbone.modal_features
        self.has_params = any(p.requires_grad for p in backbone.parameters())

        # ---- content code -------------------------------------------------------
        dim      = int(hp('dim', 256))
        shared   = int(hp('shared_dim', 1024))
        self.content = ContentCode(feats, shared=shared, dim=dim,
                                   rotate=_flag(hp('rotate', 1)))

        # ---- gate SSM -----------------------------------------------------------
        enc_kind = str(hp('encoder', 'mamba')).lower()
        inner    = int(hp('inner', 128))
        state    = int(hp('state', 8))
        self.gate = ContentGateSSM(dim, kind=enc_kind, inner=inner, state=state)

        # ---- prototype bank (pseudo-user) ----------------------------------------
        n_protos   = int(hp('protos', 64))
        proto_dim  = int(hp('proto_dim', 64))
        proto_tau  = float(hp('proto_tau', 1.0))
        self.bank  = PrototypeBank(dim, k=n_protos, dim=proto_dim, tau=proto_tau)

        # ---- behavior clustering loss --------------------------------------------
        view_proj = int(hp('view_proj', 64))
        view_tau  = float(hp('view_tau', 0.2))
        self.cluster = BehaviorCluster(dim, proj_dim=view_proj, tau=view_tau)
        self.view_weight = float(hp('view_weight', 0.1))
        self.bal_weight  = float(hp('bal_weight', 0.01))

        # ---- feature-space alignment (SSM predicts target content code) ----------
        self.feat_weight = float(hp('feat_weight', 0.1))
        self.feat_pred   = nn.Linear(dim, dim)   # trained to predict h[pos] from z_u

        # ---- frequency gate on scorer (item popularity inverse weighting) --------
        # lam_j = softplus(b + w * phi_j), phi_j = clip(log30 - log freq_j, -2, 2)
        # Same as ROAR's FrequencyGate; b init so softplus(b) ~= 0.5
        self.freq_b = nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1.0)))
        self.freq_w = nn.Parameter(torch.tensor(0.0))

        # ---- training loss weights ----------------------------------------------
        self.ce_weight = float(hp('ce_weight', 1.0))
        self.ce_temp   = float(hp('ce_temp', 2.0))
        self.ce_cand   = int(hp('ce_cand', 62))
        self.kd_weight = float(hp('kd_weight', 0.5))
        self.kd_n      = int(hp('kd_n', 256))
        self.kd_warmup = max(1, int(hp('kd_warmup', 100)))
        self.kd_temp   = float(hp('kd_temp', 1.0))
        self.kd_floor  = float(hp('kd_floor', 1e-3))
        self.g_floor   = float(hp('g_floor', 1e-2))

        # ---- history buffers ----------------------------------------------------
        self.hist_drop = float(hp('hist_drop', 0.3))
        seq, n_train   = train_histories(config, self.n_users, int(hp('hist_len', 24)))
        if n_train != dataloader.inter_matrix(form='coo').nnz:
            warnings.warn(f'muse: {n_train} train rows in .inter but '
                          f'{dataloader.inter_matrix(form="coo").nnz} in the dataloader')
        self.register_buffer('hseq', seq, persistent=False)   # [U, L]

        # ---- train-set membership (CE / KD candidate masking) -------------------
        coo = dataloader.inter_matrix(form='coo')
        self.train_set = TrainSet(coo, self.n_items)
        self._train_csr = coo.tocsr()

        # ---- item frequency for freq gate ---------------------------------------
        freq = np.asarray(self._train_csr.sum(0)).ravel()
        phi  = np.clip(np.log(30) - np.log(np.maximum(freq, 1)), -2, 2).astype(np.float32)
        self.register_buffer('phi', torch.from_numpy(phi), persistent=False)   # [N]

        # ---- blending coefficient c (validation-selected) -----------------------
        c = hp('c', 'auto')
        self.auto_c   = str(c).lower() == 'auto'
        self.c_every  = max(1, int(hp('c_every', 1)))
        self.c_users  = int(hp('c_users', 4096))
        self.register_buffer('c_val', torch.tensor(0.0 if self.auto_c else float(c)))

        # ---- pseudo-user injection into backbone --------------------------------
        tables = backbone.user_tables() if self.has_params else []
        if not tables:
            warnings.warn('muse: backbone exposes no user table; pseudo-user will not be '
                          'injected (backbone trains with its own ID embeddings)')
        self.user_proj = nn.ModuleList()
        for owner, attr in tables:
            user_dim = getattr(owner, attr).shape[1]
            lin = nn.Linear(proto_dim, user_dim)
            # 'repl' mode: initialise projection to zero so pseudo-user starts near zero.
            # The backbone quickly adapts through its BPR loss.
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.user_proj.append(lin)
        self._tables = list(tables)

        self.to(self.device)
        with torch.no_grad():
            for i, (owner, attr) in enumerate(self._tables):
                parametrize.register_parametrization(
                    owner, attr, UserDelta(self, i, self.n_users))

        self._reset()

    # ------------------------------------------------------------------ per-step state helpers

    def _reset(self):
        """Clear cached per-step tensors."""
        self._lc = self._st = self._keep1 = self._keep2 = None

    def train(self, mode=True):
        self._reset()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        self._reset()
        return out

    def _grad_ctx(self):
        return nullcontext() if self.training else torch.no_grad()

    # ------------------------------------------------------------------ content codes

    def lat(self):
        """Shared content codes - computed once per training step (or per eval call)."""
        if self._lc is None:
            with self._grad_ctx():
                self._lc = self.content()   # (codes dict, h [N, d])
        return self._lc

    # ------------------------------------------------------------------ history keep masks

    def _make_keep(self, users: torch.Tensor,
                   pos: torch.Tensor) -> torch.Tensor:
        """Random LOO-dropout keep mask for the full user table (shape [U, L]).
        Leave-one-out: the batch positive is never visible.  Random dropout: each history
        position is kept with probability (1 - hist_drop) independently.
        """
        N, dev = self.n_items, self.hseq.device
        key     = torch.arange(self.n_users, device=dev)[:, None] * N + self.hseq.clamp(min=0)
        hit     = torch.isin(key, users * N + pos)
        keep    = (torch.rand(self.hseq.shape, device=dev) > self.hist_drop) & ~hit
        return keep   # [U, L]

    # ------------------------------------------------------------------ whole-table SSM state

    def _state(self):
        """Compute (z_u, n_u, pi_u, a_u) for the WHOLE user table, cached for one step/eval.

        z_u  [U, d]         raw SSM output (content history encoding)
        n_u  [U]            number of visible history positions
        pi_u [U, proto_dim] prototype-routed pseudo-user
        a_u  [U, K]         soft prototype assignment weights
        """
        if self._st is None:
            with self._grad_ctx():
                _, h = self.lat()
                keep  = self.hseq >= 0   # [U, L]  base validity
                if self.training and self._keep1 is not None:
                    keep = keep & self._keep1
                z, sigma, w = self.gate(h, self.hseq, keep)      # [U, d] each
                nv = keep.sum(1)                                  # [U]
                pi, a = self.bank(z, nv > 0)                     # [U, proto_dim], [U, K]
                self._st = (z, nv, pi, a)
        return self._st

    def user_delta(self, index: int) -> torch.Tensor:
        """Called by UserDelta.forward(): return [U, user_dim] pseudo-user projection."""
        return self.user_proj[index](self._state()[2])

    # ------------------------------------------------------------------ frequency gate

    def _lam(self) -> torch.Tensor:
        """Item frequency gate lam_j = softplus(b + w * phi_j), shape [N]."""
        return F.softplus(self.freq_b + self.freq_w * self.phi)

    # ------------------------------------------------------------------ bilinear gate scorer

    def _scorer_scores(self, sigma_u: torch.Tensor,
                       w_u: torch.Tensor,
                       h: torch.Tensor) -> torch.Tensor:
        """Compute g(u, j) = lam_j * h_j · (sigma_u ⊙ w_u) for all items j.

        Efficient form:  g = lam * h @ (sigma_u * w_u).T
          h            : [N, d]
          sigma_u * w_u: [B, d]
          h @ (...).T  : [N, B]  -> transpose -> [B, N]  then * lam[None, :]
        """
        eff = sigma_u * w_u                               # [B, d]  effective query
        g   = (h @ eff.T).T                               # [B, N]
        return g * self._lam()[None, :]                   # [B, N]

    # ------------------------------------------------------------------ wrapper API

    def forward(self, interaction):
        """Return (backbone_scores, gate_scores) for the batch - used by the dashboard."""
        users = interaction[0].long()
        _, h  = self.lat()
        seq   = self.hseq[users]
        keep  = (seq >= 0)
        z, sigma, w = self.gate(h, seq, keep)
        g = self._scorer_scores(sigma, w, h)
        return self.backbone_scores(interaction), g

    def pre_epoch_processing(self):
        self._epoch += 1
        self.backbone.pre_epoch_processing()

    def calculate_loss(self, interaction):
        users, pos, neg = (interaction[0].long(),
                           interaction[1].long(),
                           interaction[2].long())
        B   = users.shape[0]
        dev = users.device
        self._reset()
        self.steps += 1

        # ---- build two independent history keep masks for clustering views ------
        # View 1 is used for the whole-table _state(); view 2 is batch-only.
        self._keep1 = self._make_keep(users, pos)   # [U, L] - primary (also feeds _state)
        # View 2: a fresh independent mask for the same batch users only
        seq_b     = self.hseq[users]                # [B, L]
        keep2_b   = (torch.rand(seq_b.shape, device=dev) > self.hist_drop) & \
                    (seq_b != pos[:, None]) & (seq_b >= 0)

        # ---- shared content codes (computed once) --------------------------------
        _, h = self.lat()     # h: [N, d]  (gradient flows through content rotation)

        # ---- whole-table state (view 1) - caches z_u, pi_u for all users --------
        z_all, nv_all, pi_all, a_all = self._state()

        # Batch slices
        z_u    = z_all[users]      # [B, d]
        nv_u   = nv_all[users]     # [B]
        a_u    = a_all[users]      # [B, K]
        ok     = (nv_u > 0).float()
        denom  = ok.sum().clamp(min=1)

        # ---- batch gate outputs (view 1) ----------------------------------------
        sigma_u = torch.sigmoid(self.gate.gate_proj(z_u))   # [B, d]
        w_u     = self.gate.user_proj(z_u)                  # [B, d]

        # ---- backbone loss (backbone sees pi_u replaces user emb) ---------------
        bl     = self.backbone_loss(interaction)
        terms  = list(bl) if isinstance(bl, (tuple, list)) else [bl]

        # ---- CE on bilinear gate scorer -----------------------------------------
        g       = self._scorer_scores(sigma_u, w_u, h)   # [B, N]
        cand    = torch.cat([pos[:, None], neg[:, None],
                             torch.randint(0, self.n_items, (B, self.ce_cand), device=dev)], 1)
        bad     = self.train_set.contains(users, cand)
        bad[:, 0] = False
        g_cand  = rowz(g, floor=self.g_floor).gather(1, cand)
        logits  = (self.ce_temp * g_cand).masked_fill(bad, -1e9)
        ce      = F.cross_entropy(logits,
                                  torch.zeros(B, dtype=torch.long, device=dev),
                                  reduction='none')
        terms.append(self.ce_weight * (ce * ok).sum() / denom)

        # ---- KD: distil bilinear gate scores into backbone ----------------------
        if self.kd_weight > 0 and self.has_params:
            ramp    = min(1.0, self.steps / self.kd_warmup)
            student = self.backbone.full_sort_predict(interaction)
            cm, bm  = self.train_set.sample_nontrain(users, self.kd_n)
            zs      = rowz(student, detach_stats=True,
                           floor=self.kd_floor).gather(1, cm)
            with torch.no_grad():
                zt = rowz(g.detach(), floor=self.g_floor).gather(1, cm)
            kl = kl_distill(zt, zs, bm, self.kd_temp)
            terms.append(self.kd_weight * ramp * (kl * ok).sum() / denom)

        # ---- two-view behavior clustering loss ----------------------------------
        # View 2: encode only the batch users with an independent dropout mask
        z_u2, _, _ = self.gate(h.detach(), seq_b, keep2_b)   # [B, d]; h detached to avoid
        # double-gradient on content code from the cluster path (CE already trains it)
        L_view = self.cluster(z_u, z_u2, ok)
        L_bal  = self.bank.balance(a_u)
        cluster_loss = self.view_weight * L_view + self.bal_weight * L_bal
        terms.append(cluster_loss)

        # ---- feature-space alignment (z_u predicts target content code) ---------
        if self.feat_weight > 0:
            pred_h   = self.feat_pred(z_u)                   # [B, d]
            h_target = h[pos].detach()                       # [B, d]
            if ok.sum() > 0:
                L_feat = F.mse_loss(pred_h[ok.bool()], h_target[ok.bool()])
            else:
                L_feat = pred_h.sum() * 0.0
            terms.append(self.feat_weight * L_feat)

        self._reset()
        return tuple(terms)

    # ------------------------------------------------------------------ evaluation

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        """Score all N items for each user in the batch.

        Pipeline:
          1. Recompute whole-table state (pseudo-user pi_u injected into backbone).
          2. Backbone full_sort_predict -> s_b [B, N].
          3. Compute bilinear gate scores g [B, N] via fast matmul.
          4. Orthogonal residual: extra = sd * c * lam * orth_project(g, z(s_b)).
          5. Return s_b + extra.
        """
        users = interaction[0].long()

        # Inject pseudo-user into backbone table (full-table recompute, no dropout)
        _, h      = self.lat()
        keep_all  = self.hseq >= 0                            # [U, L]  no dropout at eval
        z_all, nv_all, pi_all, a_all = self._state_eval(h, keep_all)
        self._st  = (z_all, nv_all, pi_all, a_all)           # make user_delta() work

        s_b = self.backbone.full_sort_predict(interaction)    # [B, N]

        c = float(self.c_val)
        if c == 0.0:
            self._reset()
            return s_b

        # Batch SSM for query users (no dropout)
        seq_u  = self.hseq[users]
        keep_u = (seq_u >= 0)
        z_u, sigma_u, w_u = self.gate(h, seq_u, keep_u)      # [B, d]
        n_u = keep_u.sum(1)

        g = self._scorer_scores(sigma_u, w_u, h)              # [B, N]  fast matmul

        # Orthogonal residual (same fuse logic as ROAR)
        sd    = s_b.std(1, keepdim=True).clamp(min=1e-6)
        s_z   = (s_b - s_b.mean(1, keepdim=True)) / sd
        g_perp = orth_project(g, s_z)
        lam    = self._lam()                                  # [N]
        extra  = sd * c * lam[None, :] * g_perp * (n_u > 0).float()[:, None]

        self._reset()
        return s_b + extra

    @torch.no_grad()
    def _state_eval(self, h: torch.Tensor,
                    keep: torch.Tensor):
        """Whole-table state without gradient - for use inside full_sort_predict."""
        z, sigma, w = self.gate(h, self.hseq, keep)
        nv = keep.sum(1)
        pi, a = self.bank(z, nv > 0)
        return z, nv, pi, a

    # ------------------------------------------------------------------ c selection (validation)

    @torch.no_grad()
    def _validation(self):
        if self._val is None:
            vcsr  = valid_positives(self.config, self.n_users, self.n_items)
            users = np.flatnonzero(vcsr.getnnz(axis=1) > 0)
            if len(users) > self.c_users:
                users = np.sort(
                    np.random.RandomState(0).choice(users, self.c_users, replace=False))
            self._val = (users, vcsr)
        return self._val

    @torch.no_grad()
    def _select_c(self):
        users_np, vcsr = self._validation()
        self.eval()

        _, h      = self.lat()
        keep_all  = self.hseq >= 0
        z_all, nv_all, pi_all, a_all = self._state_eval(h, keep_all)
        self._st  = (z_all, nv_all, pi_all, a_all)

        grid = C_GRID
        rec  = torch.zeros(len(grid), device=self.hseq.device)

        for a in range(0, len(users_np), 1024):
            un   = users_np[a:a + 1024]
            u    = torch.as_tensor(un, device=self.hseq.device)
            s_b  = self.backbone.full_sort_predict([u]).float()

            # Bilinear gate scores
            seq_u  = self.hseq[u]
            keep_u = (seq_u >= 0)
            z_u, sigma_u, w_u = self.gate(h, seq_u, keep_u)
            n_u    = keep_u.sum(1)
            g      = self._scorer_scores(sigma_u, w_u, h)   # [B, N]

            sd    = s_b.std(1, keepdim=True).clamp(min=1e-6)
            s_z   = (s_b - s_b.mean(1, keepdim=True)) / sd
            g_perp = orth_project(g, s_z)
            lam    = self._lam()
            base   = sd * lam[None, :] * g_perp * (n_u > 0).float()[:, None]

            seen = torch.from_numpy(self._train_csr[un].toarray() > 0).to(s_b.device)
            pos  = torch.from_numpy(vcsr[un].toarray() > 0).to(s_b.device)
            n_pos = pos.sum(1).clamp(min=1).float()

            for i, cv in enumerate(grid):
                top = (s_b + cv * base).masked_fill(seen, float('-inf')).topk(20, 1).indices
                rec[i] += (pos.gather(1, top).sum(1).float() / n_pos).sum()

        best = int(rec.argmax().item())
        return grid[best], (rec / max(len(users_np), 1)).tolist()

    def post_epoch_processing(self):
        info = self.backbone.post_epoch_processing()
        if self.auto_c and self._epoch % self.c_every == 0:
            c, scores = self._select_c()
            self.c_val.fill_(c)
            tag = (f'muse c={c:g} (valid R@20 subsample: '
                   f'c=0 {scores[0]:.4f}, chosen {scores[C_GRID.index(c)]:.4f})')
            return tag if info is None else f'{info} | {tag}'
        return info
