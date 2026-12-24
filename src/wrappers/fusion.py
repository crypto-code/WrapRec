# coding: utf-8
import torch

from . import register_wrapper
from .base import GeneralRecommenderWrapper
from .content_head import ContentHead
from .modules.common import rowz
from .modules.features import MISSING_SCORER_FEATURES, has_scorer_features, load_scorer_features


class HeadWrapper(GeneralRecommenderWrapper):
    """Shared plumbing for wrappers that carry a ContentHead trained standalone next to the backbone."""

    @classmethod
    def supports(cls, backbone, config):
        if not has_scorer_features(backbone, config):
            return False, MISSING_SCORER_FEATURES
        if not config['use_neg_sampling'] or config['use_full_sampling']:
            return False, 'the content head needs (user, positive, negative) training batches'
        return True, ''

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.head = ContentHead(load_scorer_features(backbone, config), dataloader.inter_matrix(form='coo'),
                                self.n_users, self.n_items, self.device,
                                dim=int(self.hp('head_dim', 64)), tau=float(self.hp('head_tau', 0.1)))

    def head_loss(self, interaction):
        return self.head.bpr_loss(interaction[0], interaction[1], interaction[2])


@register_wrapper('fusion')
class ScoreFusionWrapper(HeadWrapper):
    """Output-level fusion: ``score = z(backbone) + gamma * z(head)`` (row z-scores).

    The head is a small content scorer (see content_head.py) trained with its own BPR loss; the fused score
    never feeds a loss, so the backbone trains exactly as it would alone (a fused loss that reaches the
    backbone hurt it in the lab). ``gamma`` is a hyper-parameter, not learned in-sample.

    hp: wrapper_gamma (0.5), wrapper_head_dim (64), wrapper_head_tau (0.1)."""

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.gamma = float(self.hp('gamma', 0.5))

    def forward(self, interaction):
        """(backbone scores, head scores), both [B, n_items]."""
        return self.backbone_scores(interaction), self.head.logits(interaction[0])

    def calculate_loss(self, interaction):
        bl = self.backbone_loss(interaction)
        parts = tuple(bl) if isinstance(bl, (tuple, list)) else (bl,)
        return parts + (self.head_loss(interaction),)

    def full_sort_predict(self, interaction):
        sb, sh = self.forward(interaction)
        return rowz(sb) + self.gamma * rowz(sh)
