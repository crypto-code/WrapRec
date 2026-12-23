# coding: utf-8
"""History-archetype pseudo-user of the ROAR wrapper: history encoder + prototype bank.

tokens        x_j = e_id,j + h_j                       (free per-item residual + shared content code)
encoder       Mamba (selective SSM) | GRU | masked mean over the <=L time-ordered visible history items -> z_u
prototypes    a_u = softmax(W_r z_u / tau),  p_u = sum_k a_uk pi_k   (K archetypes; cold users get the mean archetype)
Positions that are not visible (padding, history dropout, the batch positive) are skipped exactly: for Mamba the
step size is 0 there, so the state is carried through unchanged."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


def _layer_norm(layer, x):
    if x.device.type != 'mps':
        return layer(x)
    # The fused affine backward can return non-finite reductions for tiny
    # per-fold batches on Intel MPS. Compute the same FP32 row normalization.
    value = x.float()
    centered = value - value.mean(dim=-1, keepdim=True)
    unit = centered * (centered.square().mean(dim=-1, keepdim=True) + layer.eps).rsqrt()
    return (unit * layer.weight + layer.bias).to(x.dtype)


class MambaEnc(nn.Module):
    """Pure-PyTorch Mamba (S6) sequence encoder (mamba_ssm is not required).

    token -> LayerNorm -> in_proj (x, z) -> causal depthwise conv (k=4) -> SiLU -> selective scan
      h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t ;  y_t = C_t h_t + D x_t    (A = -exp(A_log); dt, B, C input dependent)
    -> y * SiLU(z) -> out_proj -> read-out at the last visible position. The scan runs step-wise with per-step
    activation checkpointing so passes over the whole user table stay cheap in memory."""

    def __init__(self, d, inner=128, state=8, kernel=4):
        super().__init__()
        self.di, self.n, self.k = inner, state, kernel
        self.norm = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * inner)
        self.conv = nn.Conv1d(inner, inner, kernel, groups=inner, padding=kernel - 1)
        self.dtr = max(inner // 16, 4)
        self.xp = nn.Linear(inner, self.dtr + 2 * state)
        self.dtp = nn.Linear(self.dtr, inner)
        with torch.no_grad():                                    # dt initialised in [1e-3, 1e-1] (Mamba reference)
            dt = torch.exp(torch.rand(inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
            self.dtp.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1).float()).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, d)
        self.onorm = nn.LayerNorm(d)

    @staticmethod
    def _step(h, dt, Bt, Ct, xt, A):
        h = torch.exp(dt[..., None] * A) * h + (dt * xt)[..., None] * Bt[:, None, :]
        return h, (h * Ct[:, None, :]).sum(-1)

    def forward(self, tok, keep):                                # tok [B, T, d]; keep [B, T] bool -> [B, d]
        B, T, _ = tok.shape
        m = keep.float()[..., None]
        x, z = self.inp(_layer_norm(self.norm, tok)).chunk(2, -1)
        x = F.silu(self.conv((x * m).transpose(1, 2))[..., :T].transpose(1, 2))
        dtr, Bm, Cm = self.xp(x).split([self.dtr, self.n, self.n], -1)
        dt = F.softplus(self.dtp(dtr)) * m                       # dt = 0 on skipped positions
        A = -torch.exp(self.A_log)
        h = torch.zeros(B, self.di, self.n, device=tok.device, dtype=tok.dtype)
        ys = []
        for t in range(T):
            args = (h, dt[:, t], Bm[:, t], Cm[:, t], x[:, t], A)
            if torch.is_grad_enabled():
                h, y = torch.utils.checkpoint.checkpoint(self._step, *args, use_reentrant=False)
            else:
                h, y = self._step(*args)
            ys.append(y * m[:, t])
        o = self.out((torch.stack(ys, 1) + x * self.D) * F.silu(z))
        last = (torch.arange(T, device=tok.device)[None, :] * keep.long()).argmax(1)
        anyv = keep.any(1, keepdim=True).float()
        return _layer_norm(self.onorm, o[torch.arange(B, device=tok.device), last] * anyv) * anyv


class HistoryEncoder(nn.Module):
    """``kind``: ``mamba`` | ``gru`` | ``mean``. ``forward(X, seq, keep)``: X [N, d] item tokens, seq [B, L] item ids
    (-1 padded), keep [B, L] visibility -> [B, d]. Rows are processed in chunks (checkpointed when differentiating)."""

    def __init__(self, kind, d, inner=128, state=8, chunk=4096):
        super().__init__()
        if kind not in ('mamba', 'gru', 'mean'):
            raise ValueError(f"wrapper_encoder must be mamba|gru|mean, got {kind!r}")
        self.kind, self.d, self.chunk = kind, d, int(chunk)
        if kind == 'mamba':
            self.core = MambaEnc(d, inner, state)
        elif kind == 'gru':
            self.cell = nn.GRUCell(d, d)

    def _run(self, X, seq, keep):
        keep = keep & (seq >= 0)
        if self.kind == 'mamba':
            return self.core(X[seq.clamp(min=0)], keep)
        if self.kind == 'gru':
            hs = torch.zeros(seq.shape[0], self.d, device=X.device, dtype=X.dtype)
            for t in range(seq.shape[1]):
                m = keep[:, t]
                hs = torch.where(m[:, None], self.cell(X[seq[:, t].clamp(min=0)], hs), hs)
            return hs
        m = keep.float()
        return (X[seq.clamp(min=0)] * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)

    def forward(self, X, seq, keep):
        if seq.shape[0] <= self.chunk:
            return self._run(X, seq, keep)
        outs = []
        for a in range(0, seq.shape[0], self.chunk):
            args = (X, seq[a:a + self.chunk], keep[a:a + self.chunk])
            if torch.is_grad_enabled():
                outs.append(torch.utils.checkpoint.checkpoint(self._run, *args, use_reentrant=False))
            else:
                outs.append(self._run(*args))
        return torch.cat(outs, 0)


class PrototypeBank(nn.Module):
    def __init__(self, d, k=128, dim=64, tau=1.0):
        super().__init__()
        self.router = nn.Linear(d, k)
        self.protos = nn.Parameter(torch.randn(k, dim) * 0.1)
        self.tau, self.k = float(tau), int(k)

    def forward(self, z, has_history):
        a = F.softmax(self.router(z) / self.tau, dim=1)
        p = a @ self.protos
        cold = self.protos.mean(0, keepdim=True).expand_as(p)
        return torch.where(has_history[:, None], p, cold), a

    def balance(self, a):
        """log K - H(mean assignment): zero when the archetypes are used evenly."""
        m = a.mean(0)
        return math.log(self.k) + (m * torch.log(m + 1e-9)).sum()


class PseudoUser(nn.Module):
    def __init__(self, n_items, dim, kind='mamba', inner=128, state=8, protos=128, proto_dim=64, tau=1.0):
        super().__init__()
        self.item_id = nn.Embedding(n_items, dim)
        nn.init.normal_(self.item_id.weight, std=0.02)
        self.encoder = HistoryEncoder(kind, dim, inner, state)
        self.bank = PrototypeBank(dim, protos, proto_dim, tau)
        self.proto_dim = int(proto_dim)

    def tokens(self, h):
        return self.item_id.weight + h

    def encode(self, X, seq, keep):
        return self.encoder(X, seq, keep)
