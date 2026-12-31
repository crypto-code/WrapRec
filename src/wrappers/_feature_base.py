# coding: utf-8
"""Jointly trained input residuals derived from leave-one-out training prefixes."""
from logging import getLogger

import numpy as np
import torch

from . import WrapperNotSupported
from .base import GeneralRecommenderWrapper
from .modules.graph_state import FeatureGraphState


def triples(row):
    for a, b, i in zip(row, row[1:], row[2:]):
        if len({a, b, i}) == 3:
            yield a, b, i


class FeatureTransformWrapper(FeatureGraphState, GeneralRecommenderWrapper):
    """Install additive corrections before the backbone's native loss and scoring calls."""

    side = 'input'
    standalone = True

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        features = backbone.modal_features
        self.keys = [k for k, v in features.items() if v is not None]
        self.refresh = int(self.hp('graph_refresh', 0))
        if self.refresh < 0:
            raise ValueError('wrapper_graph_refresh must be nonnegative')
        self._epoch = 0
        for k in self.keys:
            raw = features[k].detach()
            if backbone.modal_parameter(k) is not None:
                raw = raw.clone()  # evidence and graph refresh use the original features, not updated weights
            self.register_buffer(f'raw_{k}', raw, persistent=False)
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
        self.backbone.set_modal_features({k: self._raw(k) for k in self.keys}, preserve_weights=True)
        if callable(getattr(self.backbone, 'calculate_feature_loss', None)):
            self.backbone.learn_feature_weights = True
        self.register_load_state_dict_post_hook(self._after_load)

    # ------------------------------------------------------------------ feature plumbing
    @classmethod
    def supports(cls, backbone, config):
        if not any(v is not None for v in backbone.modal_features.values()):
            return False, 'needs at least one item modality'
        if not any(p.requires_grad for p in backbone.parameters()) and not callable(
                getattr(backbone, 'calculate_feature_loss', None)):
            return False, 'backbone has no trainable feature objective'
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

    def correction(self, key):
        return self.gains[key] * getattr(self, f'delta_{key}')

    def forward(self, *, initial=False):
        out = {}
        for key in self.keys:
            base = None if initial else self.backbone.modal_parameter(key)
            out[key] = (self._raw(key) if base is None else base) + self.correction(key)
        return out

    def _push(self):
        self.backbone.set_modal_features(self.eval_embedding(self.forward))

    @torch.no_grad()
    def _refresh_graphs(self):
        self.clear_eval_embedding()
        self.backbone.set_modal_features(self.forward(initial=True))
        self.backbone.rebuild_feature_graphs()
        self.backbone.set_modal_features(self.forward())

    def pre_epoch_processing(self):
        if self.refresh and self._epoch and self._epoch % self.refresh == 0:
            self._refresh_graphs()
        self._epoch += 1
        self.backbone.pre_epoch_processing()

    def calculate_loss(self, interaction):
        self._push()
        if callable(getattr(self.backbone, 'calculate_feature_loss', None)):
            return self.backbone.calculate_feature_loss(interaction)
        return self.backbone_loss(interaction)

    def full_sort_predict(self, interaction):
        self._push()
        return self.backbone_scores(interaction)

    def _after_load(self, module, incompatible_keys):
        self.clear_eval_embedding()
        if self.refresh and not self._loaded_feature_graph:
            self._refresh_graphs()
