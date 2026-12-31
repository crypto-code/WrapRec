# coding: utf-8
"""CHASE: a Content-History Auxiliary Scorer, Evaluation-gated.

A recommender backbone (any ``GeneralRecommender``) is built and trained exactly as in the baseline. Beside it CHASE
trains a small scorer that sees only item *content* and the user's time-ordered history of content, and serves the
ranking ``z(backbone) + c * z(scorer)``. The weight ``c`` is chosen on validation data and ``c = 0`` (the plain
backbone) is always among the candidates, so the wrapper can switch itself off.

Components
----------
  content code   ``ContentCode``: PCA-isometry of the raw text / image features, a learnable exact rotation
                 (identity at init), LayerNorm + MLP -> h_j in R^dim for every item. Shared by all wrapper losses.
  user encoder   a selective state-space scan (Mamba; ``gru`` / ``mean`` available) over the content codes of the
                 user's last ``hist_len`` train items in time order (no item-ID tokens) -> summary z_u.
  scorer         g(u, j) = lam_j * h_j . (sigma_u * w_u),  sigma_u = sigmoid(W_g z_u),  w_u = W_u z_u,
                 lam_j = softplus(b + w * phi_j) with phi_j a clipped log-frequency of item j. W_g, W_u start at zero,
                 so g = 0 before training. One matmul scores the whole catalogue.
  scorer losses  (all gradients stay inside the wrapper)
                 * sampled-softmax cross-entropy over 64 candidates: the batch positive, the sampled negative and
                   ``ce_cand`` random items (the user's other train items are masked), on row z-scored g;
                 * two-view NT-Xent: two dropout views of the history, a projection head, temperature ``view_tau``
                   (``view_weight``);
                 * next-content prediction: z_u -> stop-gradient content code of the positive (``feat_weight``).
  blend          score = z(s_B) + c * z(g), z = row z-score over the catalogue (std floor 1e-6). Users with no history
                 keep z(s_B). ``c`` is re-chosen after every epoch from a grid {0, .1, .25, .5, .75, 1, 1.5, 2, 3, 4,
                 6, 8} on up to ``c_users`` validation users. A value c > 0 is accepted only if its validation
                 Recall@20 beats c = 0 by ``c_margin`` (relative), and moving away from the previous c needs a gain
                 of ``c_hyst``; so c does not wander between near-equal values. The test split is never read.
                 With c = 0, ``full_sort_predict`` returns the backbone's raw scores unchanged.
  user path      optional (``user=auto|none|repl``). ``repl`` replaces the backbone's user-ID table rows by
                 W_proj(pi_u), where pi_u is the prototype-bank mixture (``protos`` archetypes) computed from z_u and
                 W_proj is a zero-initialised linear map; the backbone's own loss trains it. Users without history
                 get the mean prototype. ``auto`` enables it only for backbones whose user-ID table is the weak link
                 (VBPR, MVGAE); every other backbone is left untouched, and normalised multi-table backbones such as
                 GRCN are never rewritten. A prototype-balance loss (``bal_weight``) keeps the archetypes in use.

Backbone isolation
------------------
Without the user path no wrapper loss depends on backbone parameters and the backbone loss depends on no wrapper
parameter, so the backbone's parameter updates are those of the baseline. The wrapper parameters form their own
optimiser group (``wrapper_lr`` / ``wrapper_wd``, defaults 2e-3 / 1e-4).

Hyper-parameters (``--cfg wrapper_<key>=VALUE``; default first)
  user          auto | none | repl
  c             auto | <number>             c_margin 0.005, c_hyst 0.003, c_users 20000
  encoder       mamba | gru | mean          inner 128, state 8, dim 256, shared_dim 1024, rotate 1
  history       hist_len 24, hist_drop 0.3
  cross-entropy ce_weight 1, ce_temp 2, ce_cand 62, g_floor 0.01
  auxiliaries   view_weight 0.1, view_proj 64, view_tau 0.2, feat_weight 0.1
  user path     protos 64, proto_dim 64, proto_tau 1, bal_weight 0.01
  optimiser     wrapper_lr 2e-3, wrapper_wd 1e-4

Notes: standalone (cannot be stacked). Needs at least one modality feature tensor. Backbones whose
``full_sort_predict`` reads a cache written by the training forward (MMGCN, GRCN, DualGNN, DRAGON, MVGAE, SLMRec)
are used exactly as the baseline uses them (no extra forward in eval). Subclasses can add loss terms by overriding
``_extra_terms`` (see ``muse.py``).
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
from .modules.common import TrainSet, contains_sorted, rowz, validation_pairs, validation_recall
from .modules.content import ContentCode
from .modules.features import MISSING_SCORER_FEATURES, has_scorer_features, load_scorer_features
from .modules.gate_ssm import BehaviorCluster, ContentGateSSM
from .modules.history import train_histories, valid_positives
from .modules.pseudo_user import PrototypeBank
from .modules.user_delta import UserDelta

# blend-weight grid: 0 = backbone alone; the large values matter for backbones that are weak on their own
C_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def _flag(v):
    return str(v).strip().lower() not in ('0', 'false', 'no', 'off', 'none', '')


@register_wrapper('chase')
class ChaseWrapper(GeneralRecommenderWrapper):
    """Content-only Mamba scorer blended with the untouched backbone via z(s_B) + c * z(g), with c validated per cell."""
    standalone = True
    tag = 'chase'
    side = 'output'                                   # becomes 'both' when the optional user path is on
    WEAK_ID_BACKBONES = ('VBPR', 'MVGAE')             # user=auto turns the user path on for these only

    @classmethod
    def supports(cls, backbone, config):
        if not has_scorer_features(backbone, config):
            return False, MISSING_SCORER_FEATURES
        if config['use_neg_sampling'] and config['use_full_sampling']:
            return False, f'{cls.tag} needs user and positive item IDs in each training batch'
        return True, ''

    # ------------------------------------------------------------------ construction
    def __init__(self, config, dataloader, backbone):
        if isinstance(backbone, GeneralRecommenderWrapper):
            raise ValueError(f'{self.tag} is standalone and cannot be stacked on another wrapper')
        super().__init__(config, dataloader, backbone)
        hp = self.hp
        self._lc = self._st = self._keep1 = None
        self.steps = self._epoch = 0
        self._val = None
        if config['wrapper_lr'] is None:
            config['wrapper_lr'] = 2e-3
        if config['wrapper_wd'] is None:
            config['wrapper_wd'] = 1e-4

        self.has_params = any(p.requires_grad for p in backbone.parameters())
        dim = int(hp('dim', 256))

        # ---- scorer: content code -> content-only SSM -> bilinear gate ----------------
        self.content = ContentCode(load_scorer_features(backbone, config), shared=int(hp('shared_dim', 1024)), dim=dim,
                                   rotate=_flag(hp('rotate', 1)))
        self.gate = ContentGateSSM(dim, kind=str(hp('encoder', 'mamba')).lower(), inner=int(hp('inner', 128)),
                                   state=int(hp('state', 8)))
        self.freq_b = nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1.0)))   # lam_j = softplus(b + w phi_j)
        self.freq_w = nn.Parameter(torch.tensor(0.0))
        self.cluster = BehaviorCluster(dim, proj_dim=int(hp('view_proj', 64)), tau=float(hp('view_tau', 0.2)))
        self.feat_pred = nn.Linear(dim, dim)
        self.view_weight, self.feat_weight = float(hp('view_weight', 0.1)), float(hp('feat_weight', 0.1))
        self.ce_weight, self.ce_temp, self.ce_cand = float(hp('ce_weight', 1.0)), float(hp('ce_temp', 2.0)), int(hp('ce_cand', 62))
        self.g_floor = float(hp('g_floor', 1e-2))

        # ---- history and train-set membership ------------------------------------------
        self.hist_drop = float(hp('hist_drop', 0.3))
        self.interaction_view = dataloader.dataset
        self.register_buffer('validation_catalog', torch.from_numpy(self.interaction_view.catalog), persistent=False)
        seq, n_train = train_histories(self.interaction_view, self.n_users, int(hp('hist_len', 24)))
        coo = dataloader.inter_matrix(form='coo')
        if n_train != coo.nnz:
            warnings.warn(f'{self.tag}: {n_train} visible rows but {coo.nnz} in the interaction matrix')
        self.register_buffer('hseq', seq, persistent=False)                       # [U, L], -1 padded, time ordered
        self.train_set = TrainSet(coo, self.n_items)
        self._train_csr = coo.tocsr()
        freq = np.asarray(self._train_csr.sum(0)).ravel()
        phi = np.clip(np.log(30) - np.log(np.maximum(freq, 1)), -2, 2).astype(np.float32)
        self.register_buffer('phi', torch.from_numpy(phi), persistent=False)

        # ---- blend weight ---------------------------------------------------------------
        c = hp('c', 'auto')
        self.auto_c = str(c).lower() == 'auto'
        self.c_margin, self.c_hyst = float(hp('c_margin', 0.005)), float(hp('c_hyst', 0.003))
        self.c_users = int(hp('c_users', 20000))
        self.register_buffer('c_val', torch.tensor(0.0 if self.auto_c else float(c)))

        # ---- optional user path (weak ID-based backbones only) ---------------------------
        mode = str(hp('user', 'auto')).lower()
        if mode == 'auto':
            mode = 'repl' if type(backbone).__name__ in self.WEAK_ID_BACKBONES else 'none'
        if mode not in ('none', 'repl'):
            raise ValueError(f'{self.tag}: wrapper_user must be auto|none|repl, got {mode!r}')
        tables = backbone.user_tables() if (mode == 'repl' and self.has_params) else []
        if mode == 'repl' and not tables:
            warnings.warn(f'{self.tag}: backbone exposes no user table; running without the user path')
        self.user_mode = 'repl' if tables else 'none'
        self.user_proj = nn.ModuleList()
        self._tables = list(tables)
        if self.user_mode == 'repl':
            self.side = 'both'
            proto_dim = int(hp('proto_dim', 64))
            self.bank = PrototypeBank(dim, k=int(hp('protos', 64)), dim=proto_dim, tau=float(hp('proto_tau', 1.0)))
            self.bal_weight = float(hp('bal_weight', 0.01))
            for owner, attr in tables:
                lin = nn.Linear(proto_dim, getattr(owner, attr).shape[1])
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
                self.user_proj.append(lin)
        self.to(self.device)
        for i, (owner, attr) in enumerate(self._tables):
            parametrize.register_parametrization(owner, attr, UserDelta(self, i, self.n_users), unsafe=True)
        self._reset()

    # ------------------------------------------------------------------ per-step caches
    def _reset(self):
        self._lc = self._st = self._keep1 = None

    def train(self, mode=True):
        self._reset()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        self._reset()
        return out

    def _grad_ctx(self):
        return nullcontext() if self.training else torch.no_grad()

    def lat(self):
        """(codes, h) shared content codes, computed once per step / eval call."""
        if self._lc is None:
            with self._grad_ctx():
                self._lc = self.content()
        return self._lc

    def _lam(self):
        return F.softplus(self.freq_b + self.freq_w * self.phi)

    # ------------------------------------------------------------------ scorer
    def _heads(self, z):
        return torch.sigmoid(self.gate.gate_proj(z)), self.gate.user_proj(z)

    def _scores(self, sigma, w, h):
        """g(u, j) = lam_j * h_j . (sigma_u * w_u), [B, N], one matmul."""
        return (h @ (sigma * w).T).T * self._lam()[None, :]

    def _user_scores(self, users, h):
        """Full-history scores of ``users`` (no dropout): (g [B, N], has_history [B])."""
        seq = self.hseq[users]
        keep = seq >= 0
        z, sigma, w = self.gate(h, seq, keep)
        return self._scores(sigma, w, h), keep.any(1)

    # ------------------------------------------------------------------ optional user path (whole table)
    def _make_keep(self, users, pos):
        """[U, L] keep mask: leave-one-out for the batch (user, positive) pairs + random history dropout."""
        N, dev = self.n_items, self.hseq.device
        key = torch.arange(self.n_users, device=dev)[:, None] * N + self.hseq.clamp(min=0)
        hit = contains_sorted((users * N + pos).sort().values, key)
        return (torch.rand(self.hseq.shape, device=dev) > self.hist_drop) & ~hit

    def _state(self):
        """(z, n_visible, pi, a) of the whole user table, cached for one step / eval call (user path only)."""
        if self._st is None:
            with self._grad_ctx():
                _, h = self.lat()
                keep = self.hseq >= 0
                if self.training and self._keep1 is not None:
                    keep = keep & self._keep1
                z, _, _ = self.gate(h, self.hseq, keep)
                nv = keep.sum(1)
                pi, a = self.bank(z, nv > 0)
                self._st = (z, nv, pi, a)
        return self._st

    def user_delta(self, index):
        """Called by UserDelta: the [U, user_dim] replacement rows of table ``index``."""
        return self.user_proj[index](self._state()[2])

    @torch.no_grad()
    def _eval_state(self, h):
        """Whole-table state without dropout; installs it so the backbone reads it through UserDelta."""
        z, _, _ = self.gate(h, self.hseq, self.hseq >= 0)
        nv = (self.hseq >= 0).sum(1)
        pi, a = self.bank(z, nv > 0)
        self._st = (z, nv, pi, a)

    # ------------------------------------------------------------------ wrapper API
    def forward(self, interaction):
        """(backbone scores, scorer scores) for the batch users, both [B, n_items] (dashboard / inspection)."""
        _, h = self.lat()
        return self.backbone_scores(interaction), self._user_scores(interaction[0].long(), h)[0]

    def pre_epoch_processing(self):
        self._epoch += 1
        self.backbone.pre_epoch_processing()

    def calculate_loss(self, interaction):
        users, pos = interaction[0].long(), interaction[1].long()
        B, dev = users.shape[0], users.device
        # BM3 and SELFCFED_LGN train without negative sampling (batch = (user, positive)); draw one here
        neg = interaction[2].long() if len(interaction) > 2 else torch.randint(0, self.n_items, (B,), device=dev)
        self._reset()
        self.steps += 1
        _, h = self.lat()

        # two history views of the batch users; the batch positive is never visible (leave-one-out)
        seq_b = self.hseq[users]
        base = (seq_b >= 0) & (seq_b != pos[:, None])
        keep2 = base & (torch.rand(seq_b.shape, device=dev) > self.hist_drop)
        if self.user_mode == 'repl':
            self._keep1 = self._make_keep(users, pos)
            z_all, nv_all, _, a_all = self._state()                     # also what the backbone reads
            z_u, ok = z_all[users], (nv_all[users] > 0).float()
        else:
            keep1 = base & (torch.rand(seq_b.shape, device=dev) > self.hist_drop)
            z_u, _, _ = self.gate(h, seq_b, keep1)
            ok = keep1.any(1).float()
        denom = ok.sum().clamp(min=1)

        bl = self.backbone_loss(interaction)                             # the backbone's own loss, unchanged
        terms = list(bl) if isinstance(bl, (tuple, list)) else [bl]
        names = ['backbone'] if len(terms) == 1 else [f'backbone {i + 1}' for i in range(len(terms))]

        sigma, w = self._heads(z_u)
        g = self._scores(sigma, w, h)
        cand = torch.cat([pos[:, None], neg[:, None],
                          torch.randint(0, self.n_items, (B, self.ce_cand), device=dev)], 1)
        bad = self.train_set.contains(users, cand)
        bad[:, 0] = False
        logits = (self.ce_temp * rowz(g, floor=self.g_floor).gather(1, cand)).masked_fill(bad, -1e9)
        ce = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev), reduction='none')
        terms.append(self.ce_weight * (ce * ok).sum() / denom)
        names.append('scorer CE')

        if self.view_weight > 0:
            z2, _, _ = self.gate(h.detach(), seq_b, keep2)
            terms.append(self.view_weight * self.cluster(z_u, z2, ok))
            names.append('two-view')
        if self.user_mode == 'repl' and self.bal_weight > 0:
            terms.append(self.bal_weight * self.bank.balance(a_all[users]))
            names.append('prototype balance')
        if self.feat_weight > 0:
            m = ok.bool()
            terms.append(self.feat_weight * (F.mse_loss(self.feat_pred(z_u)[m], h[pos].detach()[m])
                                             if m.any() else self.feat_pred(z_u).sum() * 0.0))
            names.append('feature pred')
        extra = self._extra_terms(interaction, g, ok, denom)
        terms += extra
        en = list(getattr(self, 'extra_term_names', ()))
        names += (en + [f'extra {i + 1}' for i in range(len(extra))])[:len(extra)]
        self.term_names = names                                         # read by the dashboard (trainer -> live state)
        self._reset()
        return tuple(terms)

    def _extra_terms(self, interaction, g, ok, denom):
        """Hook for subclasses: additional loss terms (``g`` = scorer scores of the batch, ``ok`` = has history).
        CHASE adds none, so nothing of the scorer ever reaches the backbone."""
        return []

    # ------------------------------------------------------------------ deployed score
    @staticmethod
    def _blend(s_b, g, has, c):
        """z(s_B) + c * z(g) over the catalogue; users without history keep z(s_B)."""
        zb = rowz(s_b, floor=1e-6)
        zg = rowz(g, floor=1e-6) * has.float()[:, None]
        return zb + c * zg

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        users = interaction[0].long()
        c = float(self.c_val)
        if self.user_mode == 'repl' and self._st is None:
            self._eval_state(self.lat()[1])
        s_b = self.backbone.full_sort_predict(interaction)
        if c == 0.0:
            return s_b
        g, has = self._user_scores(users, self.lat()[1])
        return self._blend(s_b, g, has, c)

    # ------------------------------------------------------------------ choosing c (validation only)
    @torch.no_grad()
    def _validation(self):
        if self._val is None:
            vcsr = valid_positives(self.interaction_view, self.n_users, self.n_items)
            users = np.flatnonzero(vcsr.getnnz(axis=1) > 0)
            if len(users) > self.c_users:
                users = np.sort(np.random.RandomState(0).choice(users, self.c_users, replace=False))
            self._val = (users, vcsr)
        return self._val

    @torch.no_grad()
    def _select_c(self):
        users_np, vcsr = self._validation()
        self.eval()
        dev = self.hseq.device
        _, h = self.lat()
        if self.user_mode == 'repl':
            self._eval_state(h)
        rec = torch.zeros(len(C_GRID), device=dev)
        block = min(1024, max(1, 4_194_304 // self.n_items))
        for a in range(0, len(users_np), block):
            un = users_np[a:a + block]
            u = torch.as_tensor(un, device=dev)
            s_b = self.backbone.full_sort_predict([u]).float()
            g, has = self._user_scores(u, h)
            zb, zg = rowz(s_b, floor=1e-6), rowz(g, floor=1e-6) * has.float()[:, None]
            pairs = validation_pairs(vcsr, un, dev)
            for i, cv in enumerate(C_GRID):
                rec[i] += validation_recall(zb + cv * zg, pairs, self.validation_catalog)
        rec = (rec / max(len(users_np), 1)).tolist()
        prev = min(range(len(C_GRID)), key=lambda i: abs(C_GRID[i] - float(self.c_val)))
        best = int(np.argmax(rec))
        if best != prev and rec[best] <= rec[prev] * (1 + self.c_hyst):    # a change must be worth it
            best = prev
        if best != 0 and rec[best] < rec[0] * (1 + self.c_margin):          # c > 0 must beat the backbone alone
            best = 0
        return C_GRID[best], rec

    def post_epoch_processing(self):
        info = self.backbone.post_epoch_processing()
        if self.auto_c:
            c, rec = self._select_c()
            self.c_val.fill_(c)
            tag = f'{self.tag} c={c:g} (valid R@20: c=0 {rec[0]:.4f}, chosen {rec[C_GRID.index(c)]:.4f})'
            return tag if info is None else f'{info} | {tag}'
        return info
