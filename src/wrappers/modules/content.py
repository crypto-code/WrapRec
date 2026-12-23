# coding: utf-8
"""Shared content code of the ROAR wrapper.

Per modality the centred raw table is expressed in its PCA basis (a fixed, interaction-free isometry onto the top
``shared`` principal directions; tables narrower than ``shared`` are zero-padded, which is an isometric embedding),
rotated by a trainable exact rotation ``Q = exp(A - A^T)`` (``A = 0`` at init, so ``Q = I``), and the concatenated
codes go through LayerNorm + MLP to the item token ``h`` (``dim``). Every trained step before the MLP is an
isometry, so the rotation can align the modalities but never collapse information.

The PCA basis is stored in the checkpoint (persistent buffers); the per-item coordinates are rebuilt from it on load,
so a reloaded model sees exactly the basis it was trained with."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def pca_basis(x, k):
    """(P [d, k], mean [d], scale, retained-variance fraction): top-k principal directions of the centred table."""
    x = x.float()
    mu = x.mean(0, keepdim=True)
    xc = x - mu
    cov = xc.T @ xc / max(x.shape[0] - 1, 1)
    # Intel MPS lacks eigh. Keep covariance/projection on-device and move only the solve.
    evals, evecs = torch.linalg.eigh(cov.cpu() if cov.device.type == 'mps' else cov)
    kk = min(k, x.shape[1])
    P = evecs[:, -kk:].flip(1).contiguous().to(x.device)
    retained = float(evals[-kk:].clamp(min=0).sum() / evals.clamp(min=0).sum().clamp(min=1e-12))
    z = xc @ P
    scale = (z.pow(2).sum(1).mean() / kk).sqrt().clamp(min=1e-12)
    return P, mu.squeeze(0), scale, retained


class ContentCode(nn.Module):
    def __init__(self, features, shared=1024, dim=256, rotate=True):
        super().__init__()
        self.keys = [k for k, v in features.items() if v is not None]
        self.shared, self.dim, self.rotate = int(shared), int(dim), bool(rotate)
        self.retained = {}
        self.rot = nn.ParameterDict()
        for k in self.keys:
            x = features[k].detach()
            P, mu, scale, ret = pca_basis(x, self.shared)
            self.retained[k] = ret
            self.register_buffer(f'raw_{k}', x.clone(), persistent=False)
            self.register_buffer(f'P_{k}', P)
            self.register_buffer(f'mu_{k}', mu)
            self.register_buffer(f'scale_{k}', scale.reshape(()))
            self.register_buffer(f'z0_{k}', torch.zeros(0), persistent=False)
            if self.rotate:
                self.rot[k] = nn.Parameter(torch.zeros(self.shared, self.shared))
            self._build_z0(k)
        n = len(self.keys)
        self.readout = nn.Sequential(nn.LayerNorm(n * self.shared), nn.Linear(n * self.shared, self.dim),
                                     nn.GELU(), nn.Linear(self.dim, self.dim))
        self.register_load_state_dict_post_hook(lambda module, incompatible: module._rebuild_all())

    @torch.no_grad()
    def _build_z0(self, k):
        x, P, mu, scale = (getattr(self, f'{n}_{k}') for n in ('raw', 'P', 'mu', 'scale'))
        z = (x - mu) @ P / scale
        out = torch.zeros(z.shape[0], self.shared, device=z.device, dtype=z.dtype)
        out[:, :z.shape[1]] = z
        setattr(self, f'z0_{k}', out)

    def _rebuild_all(self):
        for k in self.keys:
            self._build_z0(k)

    def rotation(self, k):
        A = self.rot[k]
        skew = A - A.T
        if skew.device.type == 'mps':
            # Both copies remain in autograd, including the matrix-exp backward on CPU.
            return torch.matrix_exp(skew.cpu()).to(A.device)
        return torch.matrix_exp(skew)

    def forward(self):
        """({modality: [N, shared] isometric code}, h [N, dim])"""
        codes = {}
        for k in self.keys:
            z0 = getattr(self, f'z0_{k}')
            codes[k] = z0 @ self.rotation(k) if self.rotate else z0
        h = self.readout(torch.cat([codes[k] for k in self.keys], dim=1))
        return codes, h

    def aux_losses(self, codes, h, aln=0.1, div=0.01, n=1024, tau=0.1):
        """Cross-modal InfoNCE on the two isometric codes (rotation-only alignment) and an off-diagonal covariance
        penalty on ``h``."""
        out = {}
        if aln > 0 and len(self.keys) == 2:
            idx = torch.randperm(h.shape[0], device=h.device)[:n]
            a, b = (F.normalize(codes[k][idx], dim=1) for k in self.keys)
            logits = a @ b.T / tau
            lab = torch.arange(len(idx), device=h.device)
            out['aln'] = aln * 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        if div > 0:
            hh = h - h.mean(0, keepdim=True)
            cov = hh.T @ hh / h.shape[0]
            off = cov - torch.diag(torch.diag(cov))
            out['div'] = div * off.pow(2).sum() / h.shape[1]
        return out
