# coding: utf-8
"""ROAR: one wrapper with three roles over one shared content code ``h`` (scratchpad_v2.md section 5).

  item side    ``ContentCode`` (PCA-isometry + trainable rotation + MLP -> h) feeds zero-initialised residual feature
               deltas ``x~ = x + s * U(h)`` into the backbone (identity at step 0; kNN graphs follow the deltas).
  user side    a Mamba / GRU / mean encoder reads the user's last <=24 time-ordered train items (leave-one-out of the
               batch positive + history dropout), a prototype bank turns it into ``p_u`` and a zero-initialised
               projection adds it to the backbone's user table(s) (``user=aug``), replaces the user rows (``repl``) or is
               skipped (``none``).
  output side  a residual bilinear scorer ``g`` with the ``z(s_B)``-orthogonal projection and the frequency gate:
               deployed score ``S = s_B + c * lam(f) * sigma_B * g_perp`` (== ``z(s_B) + c * lam * g_perp`` up to the
               per-row affine map, so rankings are the same), ``c`` chosen on validation positives only (``auto``).

Training is decoupled, one optimiser, one backward: the backbone keeps its own loss untouched, the scorer is trained
by its own sampled-softmax CE, and the scorer teaches the backbone through KL on random NON-train candidates
(``L = L_backbone + a_R * CE(g) + a_D(t) * KL(z(g) || z(s_B))``). No fused-loss gradient reaches the backbone.
Wrapper parameters train in their own optimiser group (``wrapper_lr`` 2e-3, ``wrapper_wd`` 1e-4 unless overridden).

Hyper-parameters (``wrapper_<key>``): encoder mamba|gru|mean, user aug|repl|none, c auto|<number>, inject 1|0,
dim 256, shared_dim 1024, score_rank 64, inject_rank 64, history 24, hist_dropout 0.2, protos 128, proto_dim 64,
proto_tau 1, mamba_inner 128, mamba_state 8, ce_weight 1, ce_temp 2, ce_cand 62, kd_weight 0.5, kd_n 256,
kd_warmup 1500, kd_temp 1, kd_floor 1.0, g_floor 0.01, aln 0, div 0, balance 0, rotate 1, graph_refresh 5,
c_every 1, c_users 4096.

Notes: ROAR is stand-alone (it bundles the input, user and output sides) and cannot be stacked. Backbones that
compute their representations in the training forward and only read a cache in ``full_sort_predict`` (MMGCN, GRCN,
DualGNN, DRAGON, MVGAE, SLMRec) are evaluated from that cache, i.e. from the last training step's (masked) user table.
"""
import warnings
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from . import register_wrapper
from .base import GeneralRecommenderWrapper
from .modules.common import TrainSet, contains_sorted, kl_distill, rowz, validation_pairs, validation_recall
from .modules.content import ContentCode
from .modules.features import MISSING_SCORER_FEATURES, has_scorer_features, load_scorer_features
from .modules.history import train_histories, valid_positives
from .modules.injector import FeatureInjector
from .modules.graph_state import FeatureGraphState
from .modules.pseudo_user import PseudoUser
from .modules.scorer import ResidualScorer, orth_project

C_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def _flag(v):
    return str(v).strip().lower() not in ('0', 'false', 'no', 'off', 'none', '')


class UserDelta(nn.Module):
    """Parametrization of a user-ID table: ``table -> table + delta`` (aug) or ``delta`` on the user rows (repl).
    The delta comes from the wrapper (held by a plain list so no module cycle is created)."""

    def __init__(self, owner, index, n_users, mode):
        super().__init__()
        self._owner = [owner]
        self.index, self.n_users, self.mode = index, n_users, mode

    def forward(self, X):
        delta = self._owner[0].user_delta(self.index)
        n = self.n_users
        if self.mode == 'aug':
            return X + delta if X.shape[0] == n else torch.cat([X[:n] + delta, X[n:]], 0)
        return delta if X.shape[0] == n else torch.cat([delta, X[n:]], 0)


@register_wrapper('roar')
class RoarWrapper(FeatureGraphState, GeneralRecommenderWrapper):
    """ROAR: content encoder + feature injector + pseudo-user encoder + residual scorer around the backbone, trained jointly with it by one custom loss."""
    standalone = True
    side = 'both'

    @classmethod
    def supports(cls, backbone, config):
        if not has_scorer_features(backbone, config):
            return False, MISSING_SCORER_FEATURES
        if config['use_neg_sampling'] and config['use_full_sampling']:
            return False, 'roar needs user and positive item IDs in each training batch'
        return True, ''

    # ------------------------------------------------------------------ construction
    def __init__(self, config, dataloader, backbone):
        if isinstance(backbone, GeneralRecommenderWrapper):
            raise ValueError('roar bundles input, user and output sides and cannot be stacked on another wrapper')
        super().__init__(config, dataloader, backbone)
        self._lc = self._st = self._keep_mask = self._batch_keep = None
        self.steps = self._epoch = 0
        self._val = None
        hp = self.hp
        if config['wrapper_lr'] is None:
            config['wrapper_lr'] = 2e-3
        if config['wrapper_wd'] is None:
            config['wrapper_wd'] = 1e-4

        backbone_feats = backbone.modal_features
        dim, shared = int(hp('dim', 256)), int(hp('shared_dim', 1024))
        self.has_params = any(p.requires_grad for p in backbone.parameters())
        self.hist_dropout = float(hp('hist_dropout', 0.2))
        self.ce_weight, self.ce_temp, self.ce_cand = float(hp('ce_weight', 1.0)), float(hp('ce_temp', 2.0)), int(hp('ce_cand', 62))
        self.kd_weight, self.kd_n = float(hp('kd_weight', 0.5)), int(hp('kd_n', 256))
        self.kd_warmup, self.kd_temp = max(1, int(hp('kd_warmup', 1500))), float(hp('kd_temp', 1.0))
        self.kd_floor, self.g_floor = float(hp('kd_floor', 1.0)), float(hp('g_floor', 1e-2))
        self.aln, self.div, self.balance = float(hp('aln', 0.0)), float(hp('div', 0.0)), float(hp('balance', 0.0))
        self.refresh = int(hp('graph_refresh', 5))
        self.c_every, self.c_users = max(1, int(hp('c_every', 1))), int(hp('c_users', 4096))

        self.content = ContentCode(load_scorer_features(backbone, config), shared=shared, dim=dim,
                                   rotate=_flag(hp('rotate', 1)))
        self.scorer = ResidualScorer(self.content.keys, shared, dim, rank=int(hp('score_rank', 64)))
        self.pu = PseudoUser(self.n_items, dim, kind=str(hp('encoder', 'mamba')).lower(),
                             inner=int(hp('mamba_inner', 128)), state=int(hp('mamba_state', 8)),
                             protos=int(hp('protos', 128)), proto_dim=int(hp('proto_dim', 64)),
                             tau=float(hp('proto_tau', 1.0)))
        self.injector = None
        if _flag(hp('inject', 1)) and self.has_params and any(v is not None for v in backbone_feats.values()):
            self.injector = FeatureInjector(backbone_feats, rank=int(hp('inject_rank', 64)), cond_dim=dim)
            # Install the identity slots before the optimizer or strict checkpoint load.
            self.backbone.set_modal_features({k: self.injector.raw(k) for k in self.injector.keys})

        coo = dataloader.inter_matrix(form='coo')
        self.train_set = TrainSet(coo, self.n_items)
        self._train_csr = coo.tocsr()
        freq = np.asarray(self._train_csr.sum(0)).ravel()
        self.register_buffer('phi', torch.as_tensor(np.clip(np.log(30) - np.log(np.maximum(freq, 1)), -2, 2),
                                                    dtype=torch.float32), persistent=False)
        self.interaction_view = dataloader.dataset
        self.register_buffer('validation_catalog', torch.from_numpy(self.interaction_view.catalog), persistent=False)
        seq, n_train = train_histories(self.interaction_view, self.n_users, int(hp('history', 24)))
        if n_train != coo.nnz:
            warnings.warn(f'roar: {n_train} train rows in the .inter file but {coo.nnz} in the dataloader')
        self.register_buffer('hseq', seq, persistent=False)

        c = hp('c', 'auto')
        self.auto_c = str(c).lower() == 'auto'
        self.register_buffer('c_val', torch.tensor(0.0 if self.auto_c else float(c)))

        self.user_mode = str(hp('user', 'aug')).lower()
        if self.user_mode not in ('aug', 'repl', 'none'):
            raise ValueError(f"wrapper_user must be aug|repl|none, got {self.user_mode!r}")
        tables = backbone.user_tables() if self.user_mode != 'none' and self.has_params else []
        if self.user_mode != 'none' and not tables:
            warnings.warn(f'roar: {type(backbone).__name__} exposes no user table; running with user=none')
            self.user_mode = 'none'
        self.user_proj = nn.ModuleList()
        for owner, attr in tables:
            lin = nn.Linear(self.pu.proto_dim, getattr(owner, attr).shape[1])
            if self.user_mode == 'aug':
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.user_proj.append(lin)
        self._tables = list(tables)

        self.to(self.device)
        with torch.no_grad():
            for i, (owner, attr) in enumerate(self._tables):
                parametrize.register_parametrization(owner, attr, UserDelta(self, i, self.n_users, self.user_mode),
                                                     unsafe=True)
        self._reset()

    # ------------------------------------------------------------------ per-step state
    def _reset(self):
        self._lc = self._st = None

    def train(self, mode=True):
        self._reset()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        self._reset()
        if self.refresh > 0 and not self._loaded_feature_graph:
            self._refresh_graphs()
        return out

    def _grad_ctx(self):
        return nullcontext() if self.training else torch.no_grad()

    def lat(self):
        """(codes, h): the shared content code, computed once per step (or once per evaluation)."""
        if self._lc is None:
            with self._grad_ctx():
                self._lc = self.content()
        return self._lc

    def _new_step(self, users, pos):
        """Training visibility: history dropout and leave-one-out of the batch positive(s)."""
        N, dev = self.n_items, self.hseq.device
        if self.user_mode != 'none':
            key = torch.arange(self.n_users, device=dev)[:, None] * N + self.hseq.clamp(min=0)
            hit = contains_sorted((users * N + pos).sort().values, key)
            self._keep_mask = (torch.rand(self.hseq.shape, device=dev) > self.hist_dropout) & ~hit
        else:
            seq = self.hseq[users]
            self._batch_keep = (torch.rand(seq.shape, device=dev) > self.hist_dropout) & (seq != pos[:, None])

    def _state(self):
        """(z [U, d], n_visible [U], p [U, proto_dim], a [U, K]) for the whole user table, once per step/evaluation."""
        if self._st is None:
            with self._grad_ctx():
                _, h = self.lat()
                keep = self.hseq >= 0
                if self.training and self._keep_mask is not None:
                    keep = keep & self._keep_mask
                z = self.pu.encode(self.pu.tokens(h), self.hseq, keep)
                nv = keep.sum(1)
                p, a = self.pu.bank(z, nv > 0)
                self._st = (z, nv, p, a)
        return self._st

    def user_delta(self, index):
        return self.user_proj[index](self._state()[2])

    def _user_vec(self, users):
        if self.user_mode != 'none':
            z, nv, _, _ = self._state()
            z_u, n_u = z[users], nv[users]
        else:
            _, h = self.lat()
            seq = self.hseq[users]
            keep = seq >= 0
            if self.training and self._batch_keep is not None:
                keep = keep & self._batch_keep
            z_u, n_u = self.pu.encode(self.pu.tokens(h), seq, keep), keep.sum(1)
        return self.scorer.user_vectors(z_u, n_u), n_u

    def _scorer(self, users):
        """(g [B, n_items], n_visible [B])"""
        codes, h = self.lat()
        q, n_u = self._user_vec(users)
        return self.scorer.scores(q, self.scorer.item_vectors(codes, h)), n_u

    def _push(self):
        if self.injector is not None:
            self.backbone.set_modal_features(self.eval_embedding(lambda: self.injector(self.lat()[1])))

    def _refresh_graphs(self):
        if self.injector is None:
            return
        self.clear_eval_embedding()
        self._reset()
        with torch.no_grad():
            self.backbone.set_modal_features(self.injector(self.lat()[1]))
            self.backbone.rebuild_feature_graphs()
        self._reset()

    # ------------------------------------------------------------------ the wrapper API
    def forward(self, interaction):
        """(backbone scores, residual-scorer scores g) for the batch users, both [B, n_items]."""
        return self.backbone_scores(interaction), self._scorer(interaction[0].long())[0]

    def pre_epoch_processing(self):
        if self.refresh > 0 and self._epoch > 0 and self._epoch % self.refresh == 0:
            self._refresh_graphs()
        self._epoch += 1
        self.backbone.pre_epoch_processing()

    def calculate_loss(self, interaction):
        users, pos = interaction[0].long(), interaction[1].long()
        B = users.shape[0]
        # BM3 and SELFCFED_LGN train without negative sampling (batch = (user, positive)); draw one here
        neg = interaction[2].long() if len(interaction) > 2 else torch.randint(0, self.n_items, (B,), device=users.device)
        self._reset()
        self.steps += 1
        self._new_step(users, pos)
        codes, h = self.lat()
        if self.user_mode != 'none':
            self._state()
        self._push()
        bl = self.backbone_loss(interaction)
        terms = list(bl) if isinstance(bl, (tuple, list)) else [bl]

        g, n_u = self._scorer(users)
        ok = (n_u > 0).float()
        denom = ok.sum().clamp(min=1)
        cand = torch.cat([pos[:, None], neg[:, None], torch.randint(0, self.n_items, (B, self.ce_cand), device=g.device)], 1)
        bad = self.train_set.contains(users, cand)
        bad[:, 0] = False
        logits = (self.ce_temp * rowz(g, floor=self.g_floor).gather(1, cand)).masked_fill(bad, -1e9)
        ce = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=g.device), reduction='none')
        terms.append(self.ce_weight * (ce * ok).sum() / denom)

        if self.kd_weight > 0 and self.has_params:
            student = self.backbone.full_sort_predict(interaction)
            cm, bm = self.train_set.sample_nontrain(users, self.kd_n)
            zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cm)
            with torch.no_grad():
                zt = rowz(g.detach(), floor=self.g_floor).gather(1, cm)
            kl = kl_distill(zt, zs, bm, self.kd_temp)
            terms.append(self.kd_weight * min(1.0, self.steps / self.kd_warmup) * (kl * ok).sum() / denom)

        terms += list(self.content.aux_losses(codes, h, self.aln, self.div).values())
        if self.balance > 0 and self.user_mode != 'none':
            terms.append(self.balance * self.pu.bank.balance(self._st[3]))
        self._reset()
        return tuple(terms)

    def _fuse(self, users, s_b, c):
        """``s_B + c * lam(f) * sigma_B * g_perp`` with g_perp orthogonal to z(s_B) over the whole catalogue."""
        g, n_u = self._scorer(users)
        s = s_b.float()
        sd = s.std(1, keepdim=True).clamp(min=1e-6)
        gp = orth_project(g, (s - s.mean(1, keepdim=True)) / sd)
        extra = sd * c * self.scorer.lam(self.phi)[None, :] * gp
        return s_b + extra * (n_u > 0).float()[:, None]

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        users = interaction[0].long()
        self._push()
        s_b = self.backbone.full_sort_predict(interaction)
        c = float(self.c_val)
        return s_b if c == 0.0 else self._fuse(users, s_b, c)

    # ------------------------------------------------------------------ validation-only choice of c
    def _validation(self):
        if self._val is None:
            csr = valid_positives(self.interaction_view, self.n_users, self.n_items)
            users = np.flatnonzero(csr.getnnz(axis=1) > 0)
            if len(users) > self.c_users:
                users = np.sort(np.random.RandomState(0).choice(users, self.c_users, replace=False))
            self._val = (users, csr)
        return self._val

    @torch.no_grad()
    def _select_c(self):
        users_np, vcsr = self._validation()
        self.eval()
        self._push()
        grid = C_GRID
        rec = torch.zeros(len(grid), device=self.hseq.device)
        block = min(1024, max(1, 4_194_304 // self.n_items))
        for a in range(0, len(users_np), block):
            un = users_np[a:a + block]
            u = torch.as_tensor(un, device=self.hseq.device)
            s_b = self.backbone.full_sort_predict([u]).float()
            g, n_u = self._scorer(u)
            sd = s_b.std(1, keepdim=True).clamp(min=1e-6)
            base = sd * self.scorer.lam(self.phi)[None, :] * orth_project(g, (s_b - s_b.mean(1, keepdim=True)) / sd)
            base = base * (n_u > 0).float()[:, None]
            pairs = validation_pairs(vcsr, un, s_b.device)
            for i, c in enumerate(grid):
                rec[i] += validation_recall(s_b + c * base, pairs, self.validation_catalog)
        best = 0
        for i in range(1, len(grid)):
            if rec[i] > rec[best]:
                best = i
        return grid[best], (rec / max(len(users_np), 1)).tolist()

    def post_epoch_processing(self):
        info = self.backbone.post_epoch_processing()
        if self.auto_c and self._epoch % self.c_every == 0:
            c, rec = self._select_c()
            self.c_val.fill_(c)
            tag = f'roar c={c:g} (valid recall@20 subsample: c=0 {rec[0]:.4f}, chosen {rec[C_GRID.index(c)]:.4f})'
            return tag if info is None else f'{info} | {tag}'
        return info
