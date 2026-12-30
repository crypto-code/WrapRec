"""Multimodal next-item recommendation with causal GRU or Mamba prefixes."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from wrappers.modules.pseudo_user import HistoryEncoder


class MMSeq(GeneralRecommender):
    """A shared ID + modality projection for history tokens and scored items."""

    batch_protocol = 'sequential'
    supports_feature_lookup = True

    def __init__(self, config, dataloader):
        if config.get('protocol', 'sequential') != self.batch_protocol:
            raise ValueError('MMSeq needs --protocol sequential')
        super().__init__(config, dataloader)
        dim = int(config['embedding_size'])
        self.item_id = nn.Embedding(self.n_items, dim)
        nn.init.normal_(self.item_id.weight, std=0.02)
        self.projections = nn.ModuleDict()
        for key, table in self.modal_features.items():
            if table is None:
                continue
            if table.ndim != 2 or table.shape[0] < self.n_items or not table.shape[1]:
                raise ValueError(f'{key}: expected one feature row for each item ID')
            attr = f'{key}_feat'
            delattr(self, attr)
            self.register_buffer(attr, table[:self.n_items], persistent=False)
            self.projections[key] = nn.Linear(table.shape[1], dim, bias=False)
        if not self.projections:
            raise ValueError('MMSeq needs at least one image or text feature file')
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.encoder = HistoryEncoder(config.get('seq_encoder', 'gru'), dim,
                                      inner=int(config.get('seq_mamba_inner', 64)),
                                      state=int(config.get('seq_mamba_state', 8)))
        self.dropout = nn.Dropout(float(config.get('seq_dropout', 0.1)))

    def _item_tokens(self, ids, feature_lookup):
        rows = feature_lookup(ids) if feature_lookup is not None else {
            'v': None if self.v_feat is None else self.v_feat.index_select(0, ids),
            't': None if self.t_feat is None else self.t_feat.index_select(0, ids),
        }
        tokens = self.item_id(ids)
        for key, project in self.projections.items():
            tokens = tokens + project(F.normalize(rows[key], dim=1, eps=1e-6))
        return self.norm(tokens)

    def calculate_loss(self, interaction, *, feature_lookup=None):
        # Only project the items in this batch, once per ID. Intel MPS lacks torch.unique.
        source = interaction.cpu() if interaction.device.type == 'mps' else interaction
        ids, lookup = torch.unique(source.clamp_min(0).flatten(), return_inverse=True)
        lookup = lookup.to(interaction.device).view_as(interaction)
        tokens = self._item_tokens(ids.to(interaction.device), feature_lookup)
        keep = interaction[:, :-2] >= 0
        query = self.dropout(self.encoder(tokens, lookup[:, :-2], keep))
        difference = tokens[lookup[:, -2]] - tokens[lookup[:, -1]]
        return F.softplus(-(query * difference).sum(1)).mean()

    def full_sort_predict(self, interaction, *, feature_lookup=None):
        def build():
            ids = torch.arange(self.n_items, device=interaction.device)
            return torch.cat([self._item_tokens(chunk, feature_lookup) for chunk in ids.split(2048)])

        tokens = self.eval_embedding(build)
        query = self.encoder(tokens, interaction, interaction >= 0)
        return query @ tokens.T
