# coding: utf-8
from . import register_wrapper
from .base import GeneralRecommenderWrapper


@register_wrapper('trivial')
class TrivialWrapper(GeneralRecommenderWrapper):
    """Pass-through control: every call goes straight to the backbone. It must reproduce the baseline
    numbers, which makes it the parity test for the whole wrapper plumbing and the template for new wrappers."""
    side = 'none'
    protocols = ('static', 'sequential')

    def forward(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)

    def calculate_loss(self, interaction):
        return self.backbone_loss(interaction)

    def full_sort_predict(self, interaction):
        return self.backbone_scores(interaction)
