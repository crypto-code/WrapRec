# coding: utf-8
"""Zero-initialised residual feature maps: the 'identity at step 0' building block of the feature-side wrappers."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZeroInitResidual(nn.Module):
    """``scale * B(A(inp))`` with ``B`` zero-initialised (rank 0 -> a single zero-initialised dense layer)."""

    def __init__(self, in_dim, out_dim, rank=64, scale=1.0):
        super().__init__()
        if rank and rank > 0:
            self.A = nn.Linear(in_dim, rank, bias=False)
            self.B = nn.Linear(rank, out_dim, bias=False)
            nn.init.zeros_(self.B.weight)
        else:
            self.A = nn.Identity()
            self.B = nn.Linear(in_dim, out_dim, bias=False)
            nn.init.zeros_(self.B.weight)
        self.scale = float(scale)

    def forward(self, inp):
        return self.scale * self.B(self.A(inp))


class FeatureInjector(nn.Module):
    """Per-modality ``x' = x + scale_m * B(A(cond))`` over the (frozen) raw features ``raw = {'v': Tensor, 't': Tensor}``.

    ``cond`` defaults to ``LayerNorm(x)`` (the feature adapter); ROAR passes its shared content code ``h``
    (``cond_dim`` = its width). ``scale_m`` is the mean per-row std of the raw features, so the residual lives on
    the same scale as the features. Output equals the raw features exactly at initialisation.
    Raw tensors are non-persistent buffers: they never enter checkpoints."""

    def __init__(self, raw, rank=64, cond_dim=None):
        super().__init__()
        self.keys = [k for k, v in raw.items() if v is not None]
        self.cond_dim = cond_dim
        self.maps = nn.ModuleDict()
        for k in self.keys:
            x = raw[k].detach()
            self.register_buffer(f'raw_{k}', x.clone(), persistent=False)
            scale = float(x.std(dim=1).mean())
            self.maps[k] = ZeroInitResidual(cond_dim or x.shape[1], x.shape[1], rank, scale).to(x.device)

    def raw(self, k):
        return getattr(self, f'raw_{k}')

    def forward(self, cond=None):
        out = {}
        for k in self.keys:
            x = self.raw(k)
            c = cond if cond is not None else F.layer_norm(x, x.shape[-1:])
            out[k] = x + self.maps[k](c)
        return out
