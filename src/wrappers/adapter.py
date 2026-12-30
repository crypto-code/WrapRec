# coding: utf-8
import torch

from . import register_wrapper
from .base import GeneralRecommenderWrapper
from .modules.injector import FeatureInjector
from .modules.graph_state import FeatureGraphState


@register_wrapper('adapter')
class FeatureAdapterWrapper(FeatureGraphState, GeneralRecommenderWrapper):
    """Trainable feature adapter in front of the backbone: per modality ``x' = x + s * B(A(LayerNorm(x)))``
    (low rank, ``B`` zero-initialised, so training starts exactly at the backbone's raw-feature solution).

    The adapted, differentiable features are pushed into the backbone before every loss/prediction call, so
    the backbone's own loss trains the adapter end-to-end. Item-item kNN graphs the backbone derives from the
    features are rebuilt from the adapted features every ``wrapper_graph_refresh`` epochs, so the adapted
    features reach every part of the model, not only its projections.

    hp: wrapper_rank (64; 0 = dense), wrapper_graph_refresh (5; 0 = never)."""
    side = 'input'
    protocols = ('static', 'sequential')

    @classmethod
    def supports(cls, backbone, config):
        if not any(v is not None for v in backbone.modal_features.values()):
            return False, 'adapter needs at least one item modality'
        if config['req_training'] is False and not any(p.requires_grad for p in backbone.parameters()):
            return False, 'backbone has no gradient path to train an adapter (non-gradient model)'
        return True, ''

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.injector = FeatureInjector(backbone.modal_features, rank=int(self.hp('rank', 64)))
        self.refresh = int(self.hp('graph_refresh', 5))
        self._epoch = 0
        self.backbone.set_modal_features({k: self.injector.raw(k) for k in self.injector.keys})
        self.register_load_state_dict_post_hook(self._after_load)

    def forward(self):
        """Adapted features as ``{'v': ..., 't': ...}``."""
        return self.injector()

    def _push(self):
        self.backbone.set_modal_features(self.eval_embedding(self.forward))

    def _refresh_graphs(self):
        self.clear_eval_embedding()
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

    def _after_load(self, module, incompatible_keys):
        if self.refresh > 0 and not self._loaded_feature_graph:
            self._refresh_graphs()
