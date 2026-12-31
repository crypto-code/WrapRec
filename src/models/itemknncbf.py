# coding: utf-8
# @email: enoche.chow@gmail.com
r"""
ItemKNNCBF
################################################
Reference:
    https://github.com/CRIPAC-DIG/LATTICE
    Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches, ACM RecSys'19
"""


import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from utils.graph_ops import topk_neighbors


class ItemKNNCBF(GeneralRecommender):
    feature_graph_attributes = ('neighbors', 'neighbor_weights')

    def __init__(self, config, dataset):
        super(ItemKNNCBF, self).__init__(config, dataset)

        self.knn_k = config['knn_k'][0] if isinstance(config['knn_k'], list) else config['knn_k']
        self.shrink = config['shrink'][0] if isinstance(config['shrink'], list) else config['shrink']

        self.interactions = dataset.inter_matrix(form='csr').astype(np.float32)

        # The raw image rows have L2 norm ~77 and the text rows ~1, so the cosine of the plain
        # concatenation is ~99.98% image (the weaker modality). modality_norm puts every modality
        # on the unit sphere and mixes them as cos = w*cos_image + (1-w)*cos_text.
        first = lambda x: x[0] if isinstance(x, list) else x   # bool([False]) would be True
        self.modality_norm = bool(first(config['modality_norm'])) if 'modality_norm' in config else False
        self.image_weight = float(first(config['image_weight'])) if 'image_weight' in config else 0.5
        self._dataset_path = dataset.dataset.dataset_path

        # Retain the legacy checkpoint key without advertising a trainable scorer.
        self.dummy_embeddings = nn.Parameter(torch.tensor([0.5, 0.5]), requires_grad=False)
        self.learn_feature_weights = False
        self.register_buffer('neighbors', torch.empty((self.n_items, 0), dtype=torch.long), persistent=False)
        self.register_buffer('neighbor_weights', torch.empty((self.n_items, 0)), persistent=False)
        self.rebuild_feature_graphs(use_cache=True)

    def _features(self):
        if self.v_feat is not None and self.t_feat is not None:
            if self.modality_norm:
                w = self.image_weight
                return torch.cat((F.normalize(self.v_feat, dim=1) * w ** 0.5,
                                  F.normalize(self.t_feat, dim=1) * (1.0 - w) ** 0.5), dim=-1)
            return torch.cat((self.v_feat, self.t_feat), dim=-1)
        features = self.v_feat if self.v_feat is not None else self.t_feat
        return F.normalize(features, dim=1) if self.modality_norm and features is not None else features

    def rebuild_feature_graphs(self, use_cache=False):
        cache_file = os.path.join(self.cache_dir(self._dataset_path),
                                  f'neighbors_{self.knn_k}_{self.shrink}_{self.modality_norm}_'
                                  f'{self.image_weight}{self.feature_cache_suffix()}.pt')
        if use_cache and os.path.isfile(cache_file):
            neighbors, weights = torch.load(cache_file, map_location='cpu', weights_only=True)
            self.neighbors, self.neighbor_weights = neighbors.to(self.device), weights.to(self.device)
        else:
            item_fea = self._features()
            if item_fea is not None:
                self.neighbors, self.neighbor_weights = topk_neighbors(item_fea, self.knn_k, shrink=self.shrink)
                if use_cache:
                    self.save_graph_cache(cache_file, (self.neighbors.cpu(), self.neighbor_weights.cpu()))
        self.clear_eval_embedding()

    def calculate_loss(self, interaction):
        return self.neighbor_weights.new_zeros(())

    def _weights(self, features, norms, sources, candidates):
        prod = (features[sources, None] * features[candidates]).sum(-1)
        return prod / (norms[sources, None] * norms[candidates] + self.shrink)

    def calculate_feature_loss(self, interaction):
        """Fit a wrapped input with sampled cosine scores; the raw kNN stays closed-form."""
        users, pos, neg = interaction[:3]
        features = self._features()
        norms = features.norm(dim=1).clamp_min(1e-12)
        history = self.interactions[users.cpu().numpy()]
        rows = np.repeat(np.arange(len(users)), np.diff(history.indptr))
        targets = torch.stack((pos, neg), dim=1)
        scores = features.new_zeros((len(users), 2))
        block = max(1, 2_097_152 // (2 * features.shape[1]))
        for start in range(0, len(rows), block):
            sl = slice(start, start + block)
            row = torch.as_tensor(rows[sl], dtype=torch.long, device=features.device)
            items = torch.as_tensor(history.indices[sl], dtype=torch.long, device=features.device)
            counts = torch.as_tensor(history.data[sl], device=features.device)
            # Leave the training positive out of its own profile (kNN can include self edges).
            weight = counts * (items != pos[row])
            scores = scores.index_add(0, row, self._weights(features, norms, items, targets[row]) * weight[:, None])
        return F.softplus(scores[:, 1] - scores[:, 0]).mean()

    def _live_neighbor_weights(self):
        features = self._features()
        norms = features.norm(dim=1).clamp_min(1e-12)
        block = max(1, 4_194_304 // (self.neighbors.shape[1] * features.shape[1]))
        values = []
        for start in range(0, self.n_items, block):
            ids = torch.arange(start, min(start + block, self.n_items), device=features.device)
            values.append(self._weights(features, norms, ids, self.neighbors[ids]))
        return torch.cat(values)

    def full_sort_predict(self, interaction):
        user = interaction[0]
        scores = self.neighbor_weights.new_zeros((len(user), self.n_items))
        k = self.neighbors.size(1)
        if not k:
            return scores
        weights = self.eval_embedding(self._live_neighbor_weights) if self.learn_feature_weights else self.neighbor_weights
        history = self.interactions[user.cpu().numpy()]
        rows = np.repeat(np.arange(len(user)), np.diff(history.indptr))
        step = max(1, 262_144 // k)
        for lo in range(0, rows.size, step):
            end = lo + step
            items = torch.as_tensor(history.indices[lo:end], device=user.device, dtype=torch.long)
            batch_rows = torch.as_tensor(rows[lo:end], device=user.device)
            counts = torch.as_tensor(history.data[lo:end], device=user.device)
            flat_ids = batch_rows[:, None] * self.n_items + self.neighbors[items]
            messages = weights[items] * counts[:, None]
            scores.flatten().index_add_(0, flat_ids.flatten(), messages.flatten())
        return scores
