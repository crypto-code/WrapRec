# coding: utf-8
# @email: enoche.chow@gmail.com
r"""
ItemKNNCBF
################################################
Reference:
    https://github.com/CRIPAC-DIG/LATTICE
    Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches, ACM RecSys'19
"""


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from utils.graph_ops import topk_neighbors


class ItemKNNCBF(GeneralRecommender):
    def __init__(self, config, dataset):
        super(ItemKNNCBF, self).__init__(config, dataset)

        self.knn_k = config['knn_k'][0] if isinstance(config['knn_k'], list) else config['knn_k']
        self.shrink = config['shrink'][0] if isinstance(config['shrink'], list) else config['shrink']

        self.interactions = dataset.inter_matrix(form='csr').astype(np.float32)

        # The raw image rows have L2 norm ~77 and the text rows ~1, so the cosine of the plain
        # concatenation is ~99.98% image (the weaker modality). modality_norm puts every modality
        # on the unit sphere and mixes them as cos = w*cos_image + (1-w)*cos_text.
        first = lambda x: x[0] if isinstance(x, list) else x   # bool([False]) would be True
        modality_norm = bool(first(config['modality_norm'])) if 'modality_norm' in config else False
        w = float(first(config['image_weight'])) if 'image_weight' in config else 0.5
        if modality_norm and self.v_feat is not None and self.t_feat is not None:
            item_fea = torch.cat((F.normalize(self.v_feat, dim=1) * w ** 0.5,
                                  F.normalize(self.t_feat, dim=1) * (1.0 - w) ** 0.5), -1)
        elif modality_norm:
            item_fea = F.normalize(self.v_feat if self.v_feat is not None else self.t_feat, dim=1)
        elif self.v_feat is not None and self.t_feat is not None:
            item_fea = torch.cat((self.v_feat, self.t_feat), -1)
        elif self.v_feat is not None:
            item_fea = self.v_feat
        else:
            item_fea = self.t_feat

        # Retain the legacy checkpoint key without advertising a trainable scorer.
        self.dummy_embeddings = nn.Parameter(torch.tensor([0.5, 0.5]), requires_grad=False)
        if item_fea is not None:
            neighbors, weights = topk_neighbors(item_fea, self.knn_k, shrink=self.shrink)
        else:
            neighbors = torch.empty((self.n_items, 0), dtype=torch.long)
            weights = torch.empty((self.n_items, 0))
        self.register_buffer('neighbors', neighbors, persistent=False)
        self.register_buffer('neighbor_weights', weights, persistent=False)

    def calculate_loss(self, interaction):
        return self.neighbor_weights.new_zeros(())

    def full_sort_predict(self, interaction):
        user = interaction[0]
        scores = self.neighbor_weights.new_zeros((len(user), self.n_items))
        k = self.neighbors.size(1)
        if not k:
            return scores
        history = self.interactions[user.cpu().numpy()]
        rows = np.repeat(np.arange(len(user)), np.diff(history.indptr))
        step = max(1, 262_144 // k)
        for lo in range(0, rows.size, step):
            end = lo + step
            items = torch.as_tensor(history.indices[lo:end], device=user.device, dtype=torch.long)
            batch_rows = torch.as_tensor(rows[lo:end], device=user.device)
            counts = torch.as_tensor(history.data[lo:end], device=user.device)
            flat_ids = batch_rows[:, None] * self.n_items + self.neighbors[items]
            messages = self.neighbor_weights[items] * counts[:, None]
            scores.flatten().index_add_(0, flat_ids.flatten(), messages.flatten())
        return scores
