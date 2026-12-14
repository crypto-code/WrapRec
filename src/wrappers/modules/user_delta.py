# coding: utf-8
"""``UserDelta``: parametrization that lets a wrapper REPLACE the rows of a backbone's user-ID table."""
import torch
import torch.nn as nn


class UserDelta(nn.Module):
    """Parametrizes a backbone user table so a wrapper can replace its rows with content-derived vectors.

    PyTorch's parametrize framework calls ``forward`` whenever the backbone reads the parametrized attribute
    (e.g. ``model.u_embedding.weight[u]``). The owner wrapper provides the current whole-table replacement through
    ``owner.user_delta(index)`` (``[n_users, user_dim]``); extra sentinel rows some backbones append are kept as is.
    """

    def __init__(self, owner, index: int, n_users: int):
        super().__init__()
        self._owner = [owner]          # list: no module cycle
        self.index = index
        self.n_users = n_users

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        rep = self._owner[0].user_delta(self.index)
        if X.shape[0] == self.n_users:
            return rep
        return torch.cat([rep, X[self.n_users:]], 0)
