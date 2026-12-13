# coding: utf-8
"""MUSE modules: ContentGateSSM and BehaviorCluster.

ContentGateSSM
--------------
Runs a Mamba / GRU / mean-pool encoder over a user's chronological content-code history (no item-ID
embeddings - pure content only) and produces two outputs from the same SSM hidden state z_u:

  sigma_u = sigmoid(W_gate · z_u)   ∈ (0, 1)^d   -- content-dimension gate
  w_u     = W_user · z_u            ∈ R^d          -- user query in content space

Both W_gate and W_user are zero-initialised, so at step 0:
  sigma_u = sigmoid(0) = 0.5  and  w_u = 0  =>  sigma_u * w_u = 0.5 * 0 = 0.
The bilinear gate scorer h @ (sigma_u * w_u).T therefore evaluates to exactly zero at the first
training step - the wrapper starts as a pure pass-through (identity on the backbone output).

BehaviorCluster
---------------
Two-view NT-Xent (SimCLR-style) loss for self-supervised behavior clustering.  Given two
independently-masked views z1 and z2 of the same user's history SSM output, the loss pushes the
projected representations of the SAME user together and those of DIFFERENT users apart.  A linear
projection head (not zero-init) maps z -> p before the cosine similarity is computed, following the
SimCLR recommendation that projecting before the contrastive loss avoids collapsing the z space.

Formula (NT-Xent over a batch of M valid users):
  L_cluster = -1/M * sum_i log[ exp(p1_i · p2_i / tau) / sum_j exp(p1_i · p2_j / tau) ]
  symmetrised: 0.5 * (L(p1->p2) + L(p2->p1))
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pseudo_user import HistoryEncoder


# ------------------------------------------------------------------------------- ContentGateSSM

class ContentGateSSM(nn.Module):
    """Mamba/GRU/mean scan over item content codes (NO item-ID tokens) -> (z_u, sigma_u, w_u).

    Parameters
    ----------
    d        : int   -- content code dimension (same as ContentCode dim)
    kind     : str   -- 'mamba' | 'gru' | 'mean'
    inner    : int   -- Mamba inner projection dim
    state    : int   -- Mamba SSM state size
    chunk    : int   -- batch chunk size for the HistoryEncoder (memory cap)
    """

    def __init__(self, d: int, kind: str = 'mamba', inner: int = 128,
                 state: int = 8, chunk: int = 4096):
        super().__init__()
        self.d = int(d)
        self.encoder = HistoryEncoder(kind, d, inner, state, chunk=chunk)

        # Gate projection: z_u -> sigma_u in (0,1)^d
        # Zero-init so sigmoid(W_gate*0 + 0) = 0.5 -> gate is neutral at step 0.
        self.gate_proj = nn.Linear(d, d)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

        # User-query projection: z_u -> w_u in R^d
        # Zero-init so w_u = 0 at step 0 -> sigma_u * w_u = 0 -> scorer g = 0.
        self.user_proj = nn.Linear(d, d)
        nn.init.zeros_(self.user_proj.weight)
        nn.init.zeros_(self.user_proj.bias)

    def forward(self, h: torch.Tensor, seq: torch.Tensor,
                keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        h    : [N, d]  item content codes (used as SSM input tokens, NOT item ID embs)
        seq  : [B, L]  item-id indices into h, -1-padded
        keep : [B, L]  boolean visibility mask (LOO dropout applied upstream)

        Returns
        -------
        z_u     : [B, d]  raw SSM output (used for prototype routing + feature alignment)
        sigma_u : [B, d]  content-dimension gate ∈ (0, 1)
        w_u     : [B, d]  user query in content space
        """
        z = self.encoder(h, seq, keep)                 # [B, d]
        sigma = torch.sigmoid(self.gate_proj(z))       # [B, d]  ∈ (0, 1)
        w = self.user_proj(z)                          # [B, d]
        return z, sigma, w

    def encode_full(self, h: torch.Tensor, hseq: torch.Tensor,
                    keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode the WHOLE user table (all U users) without gradient - called by _state()."""
        with torch.no_grad():
            return self.forward(h, hseq, keep)


# ------------------------------------------------------------------------------- BehaviorCluster

class BehaviorCluster(nn.Module):
    """Two-view NT-Xent for self-supervised behavior clustering in z_u space.

    Architecture follows SimCLR (Chen et al., 2020): a 2-layer projection head maps z_u -> p_u
    before the contrastive loss, so the learned representation z_u is not forced into a
    unit-sphere geometry directly.

    Parameters
    ----------
    d        : int   -- SSM output dimension (same as ContentGateSSM.d)
    proj_dim : int   -- projection head output dimension
    tau      : float -- NT-Xent temperature (SimCLR default 0.07; we use 0.2 for stability)
    """

    def __init__(self, d: int, proj_dim: int = 64, tau: float = 0.2):
        super().__init__()
        self.tau = float(tau)
        # 2-layer projection head - NOT zero-init (would cause gradient vanishing at step 0)
        self.proj = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, proj_dim),
        )

    def forward(self, z1: torch.Tensor, z2: torch.Tensor,
                ok: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z1, z2 : [B, d]  SSM outputs from view 1 and view 2 (independent dropout masks)
        ok     : [B]     float mask - 1.0 for users with >=1 visible history item, else 0.0
                         (users with empty history contribute zero to both views and are excluded)

        Returns
        -------
        loss : scalar - symmetrised NT-Xent over valid pairs; 0 if fewer than 2 valid users.

        Implementation note
        -------------------
        For a batch of M valid users (ok == 1), the NT-Xent loss is:
          L = -1/M sum_i log [ exp(sim(p1_i, p2_i)/tau) / sum_j exp(sim(p1_i, p2_j)/tau) ]
        where sim(a, b) = a·b / (||a|| ||b||).  Positive pair: (p1_i, p2_i) = same user, two
        augmented views.  Negative pairs: (p1_i, p2_j) for j != i (different users).
        """
        idx = ok.nonzero(as_tuple=False)[:, 0]
        if idx.shape[0] < 2:
            # Fewer than 2 valid users - return zero but keep the graph alive.
            return z1.sum() * 0.0

        p1 = F.normalize(self.proj(z1[idx]), dim=1)   # [M, proj_dim]
        p2 = F.normalize(self.proj(z2[idx]), dim=1)   # [M, proj_dim]

        # Cosine similarity matrix: [M, M]
        sim = p1 @ p2.T / self.tau

        labels = torch.arange(idx.shape[0], device=z1.device)

        # Symmetrised cross-entropy: treat (p1_i, p2_i) as the positive for BOTH directions.
        loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
        return loss
