# coding: utf-8
import torch

from . import register_wrapper
from .base import GeneralRecommenderWrapper
from .modules.injector import FeatureInjector


@register_wrapper('adapter')
class FeatureAdapterWrapper(GeneralRecommenderWrapper):
    """Trainable feature adapter in front of the backbone: per modality ``x' = x + s * B(A(LayerNorm(x)))``
    (low rank, ``B`` zero-initialised, so training starts exactly at the backbone's raw-feature solution).

    The adapted, differentiable features are pushed into the backbone before every loss/prediction call, so
    the backbone's own loss trains the adapter end-to-end. Item-item kNN graphs the backbone derives from the
    features are rebuilt from the adapted features every ``wrapper_graph_refresh`` epochs, so the adapted
    features reach every part of the model, not only its projections.

    hp: wrapper_rank (64; 0 = dense), wrapper_graph_refresh (5; 0 = never)."""
    side = 'input'

    @classmethod
    def supports(cls, backbone, config):
        if config['req_training'] is False and not any(p.requires_grad for p in backbone.parameters()):
            return False, 'backbone has no gradient path to train an adapter (non-gradient model)'
        return True, ''

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.injector = FeatureInjector(backbone.modal_features, rank=int(self.hp('rank', 64)))
        self.refresh = int(self.hp('graph_refresh', 5))
        self._epoch = 0
        self.backbone.set_modal_features(self.injector())  # identity now; fixes the module structure

    def forward(self):
        """Adapted features as ``{'v': ..., 't': ...}``."""
        return self.injector()

    def _push(self):
        self.backbone.set_modal_features(self.forward())

    def _refresh_graphs(self):
        with torch.no_grad():
            self.backbone.set_modal_features(self.injector())
            self.backbone.rebuild_feature_graphs()

    def pre_epoch_processing(self):
        if self.refresh > 0 and self._epoch > 0 and self._epoch % self.refresh == 0:
            self._refresh_graphs()
        self._epoch += 1
        self.backbone.pre_epoch_processing()

    def calculate_loss(self, interaction):
        self._push()
        return self.backbone_loss(interaction)

    def full_sort_predict(self, interaction):
        self._push()
        return self.backbone_scores(interaction)

    def load_state_dict(self, state_dict, strict=True):
        out = super().load_state_dict(state_dict, strict)
        if self.refresh > 0:
            self._refresh_graphs()
        return out
