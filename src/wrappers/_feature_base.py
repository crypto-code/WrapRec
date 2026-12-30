# coding: utf-8
"""Jointly trained input residuals computed from a fixed, earlier reference period."""
from logging import getLogger

import numpy as np
import torch

from . import WrapperNotSupported
from .base import GeneralRecommenderWrapper


def triples(row):
    for a, b, i in zip(row, row[1:], row[2:]):
        if len({a, b, i}) == 3:
            yield a, b, i


class FeatureTransformWrapper(GeneralRecommenderWrapper):
    """Correct catalog rows when the sequential backbone requests them."""

    side = 'input'
    protocols = ('sequential',)
    standalone = True

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        features = backbone.modal_features
        self.keys = [k for k, v in features.items() if v is not None]
        if 'wrapper_reference_file' in config:
            raise ValueError('wrapper_reference_file was replaced by the first phase of --protocol sequential')
        if not hasattr(dataloader, 'reference_sequences'):
            raise WrapperNotSupported('Requires causal sequential batches with a historical reference phase')
        for k in self.keys:
            self.register_buffer(f'raw_{k}', features[k].detach(), persistent=False)
        histories = dataloader.reference_sequences(int(self.hp('history', 24)))
        if not histories:
            raise WrapperNotSupported('No reference histories with at least three ordered events')
        shuffle_seed = self.hp('history_shuffle_seed', None)
        if shuffle_seed is not None:
            rng = np.random.default_rng(int(shuffle_seed))
            histories = [tuple(rng.permutation(row)) for row in histories]
        self.reference_items = np.array(sorted({i for row in histories for i in row}), dtype=np.int64)
        self.fit_evidence(histories)
        evidence = {name: value for name, value in self.named_buffers(recurse=False)
                    if name.startswith(('delta_', 'responses_', 'evidence_'))}
        coverage = {}
        for name, value in evidence.items():
            active = value.ne(0).any(-1)
            coverage[name] = int((active.any(0) if active.ndim == 2 else active).sum().item())
        getLogger().info('%s: %d reference histories, %d reference items, nonzero item rows %s out of %d',
                         self.name, len(histories), len(self.reference_items), coverage, self.n_items)
        if not any(coverage.values()):
            raise WrapperNotSupported('No nonzero corrections in the reference sequences')
        self.backbone.clear_eval_embedding()

    # ------------------------------------------------------------------ feature plumbing
    @classmethod
    def supports(cls, backbone, config):
        if not getattr(backbone, 'supports_feature_lookup', False):
            return False, 'needs a prefix-aware backbone with on-demand item features (MMSeq)'
        if not any(v is not None for v in backbone.modal_features.values()):
            return False, 'needs at least one item modality'
        return True, ''

    def _raw(self, k):
        return getattr(self, f'raw_{k}')

    def fit_evidence(self, histories):
        raise NotImplementedError

    def fixed(self, name, value, *, persistent=False):
        value = torch.as_tensor(value, dtype=torch.float32)
        if not torch.isfinite(value).all():
            raise ValueError(f'{self.name}: nonfinite {name}; check the input features and settings')
        self.register_buffer(name, value.to(self.device), persistent=persistent)

    def scalar_residuals(self, evidence):
        self.gains = torch.nn.ParameterDict()
        for key, delta in evidence.items():
            self.fixed(f'delta_{key}', delta)
            self.gains[key] = torch.nn.Parameter(self._raw(key).new_zeros(()))

    def correction(self, key, ids):
        return self.gains[key] * getattr(self, f'delta_{key}').index_select(0, ids)

    def forward(self, ids=None):
        """Correct only requested rows, or the full catalog when called without IDs."""
        if ids is None:
            ids = torch.arange(self.n_items, device=self._raw(self.keys[0]).device)
        return {k: self._raw(k).index_select(0, ids) + self.correction(k, ids) for k in self.keys}

    def calculate_loss(self, interaction):
        return self.backbone.calculate_loss(interaction, feature_lookup=self.forward)

    def full_sort_predict(self, interaction):
        return self.backbone.full_sort_predict(interaction, feature_lookup=self.forward)
