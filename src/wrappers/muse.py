# coding: utf-8
"""MUSE (Mamba-based User Selective Encoding): WEAVE plus distillation of the content scorer into the backbone.

MUSE is ``weave`` (``src/wrappers/weave.py``: untouched-by-default backbone, content-only Mamba scorer, validated
blend ``z(s_B) + c * z(g)``, optional user path) with exactly one added loss term that couples the two models:

  L_KD = kd_weight * ramp(step / kd_warmup) * mean_u KL( softmax(z(g_u)) || softmax(z(s_B,u)) )

taken over ``kd_n`` random items per user that are NOT in the user's training set (the region where held-out positives
live). ``g`` is the scorer (detached: it is the teacher), ``s_B`` the backbone's own full-catalogue score (the student,
with gradient). The teacher is row z-scored with the scorer's floor ``g_floor``; the student is row z-scored with
detached mean / std and the std floor ``kd_floor``. Only users with at least one visible history item contribute, and
the weight ramps linearly from 0 to ``kd_weight`` over ``kd_warmup`` steps so the teacher is informative before it is
imitated.

Why ``kd_floor`` matters: the derivative of the KL with respect to a raw student score is scaled by
1 / max(std_student, kd_floor). A tiny floor therefore multiplies the gradient entering the backbone whenever its scores
are tightly spread and can overwhelm the backbone's own loss; with ``kd_floor = 1`` the multiplier never exceeds 1 and
the term stays a mild regulariser that adds content information about non-training items.

Relation to WEAVE: the backbone is no longer independent of the scorer, so ``c = 0`` is no longer guaranteed to equal a
baseline-trained backbone. ``--cfg wrapper_kd_weight=0`` removes the term and gives WEAVE exactly, so running both
wrappers on the same cells measures what the coupling is worth.

Hyper-parameters (``--cfg wrapper_<key>=VALUE``): every ``weave`` key plus
  kd_weight 0.5, kd_warmup 100, kd_n 256, kd_temp 1, kd_floor 1.0.

Notes: standalone (cannot be stacked). The backbone must have trainable parameters for KD to apply (ItemKNNCBF runs as
WEAVE). Backbones whose ``full_sort_predict`` reads a cache written by the training forward are used exactly as the
baseline uses them.
"""
import torch

from . import register_wrapper
from .modules.common import kl_distill, rowz
from .weave import WeaveWrapper


@register_wrapper('muse')
class MuseWrapper(WeaveWrapper):
    """WEAVE plus score distillation of the content scorer into the backbone on non-training items."""
    tag = 'muse'
    side = 'both'
    extra_term_names = ('score KD',)

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        hp = self.hp
        self.kd_weight, self.kd_n = float(hp('kd_weight', 0.5)), int(hp('kd_n', 256))
        self.kd_warmup, self.kd_temp = max(1, int(hp('kd_warmup', 100))), float(hp('kd_temp', 1.0))
        self.kd_floor = float(hp('kd_floor', 1.0))

    def _extra_terms(self, interaction, g, ok, denom):
        if self.kd_weight <= 0 or not self.has_params:
            return []
        users = interaction[0].long()
        ramp = min(1.0, self.steps / self.kd_warmup)
        student = self.backbone.full_sort_predict(interaction)
        cm, bm = self.train_set.sample_nontrain(users, self.kd_n)
        zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cm)
        with torch.no_grad():
            zt = rowz(g.detach(), floor=self.g_floor).gather(1, cm)
        kl = kl_distill(zt, zs, bm, self.kd_temp)
        return [self.kd_weight * ramp * (kl * ok).sum() / denom]
