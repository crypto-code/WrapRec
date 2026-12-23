# coding: utf-8
import torch

from . import register_wrapper
from .fusion import HeadWrapper
from .modules.common import kl_distill, rowz


@register_wrapper('distill')
class HeadDistillWrapper(HeadWrapper):
    """Content head as a *teacher* of the backbone: the deployed score is the backbone's own.

    Training adds ``kd_weight * ramp * KL(softmax(z(head)/T) || softmax(z(backbone)/T))`` on ``kd_n`` random
    candidate items per user that are NOT in the user's training set. Out-of-sample distillation lets the ID-free
    content head pass knowledge about unseen items to the backbone without double-counting in-sample positives.
    Teacher scores carry no gradient; the student uses detached row statistics (floored at ``kd_floor``).
    The head itself trains with its own BPR loss.

    hp: wrapper_kd_weight (0.5), wrapper_kd_n (256), wrapper_kd_warmup (1500 steps), wrapper_kd_temp (1.0),
        wrapper_kd_floor (1.0), wrapper_head_dim (64), wrapper_head_tau (0.1)."""

    @classmethod
    def supports(cls, backbone, config):
        ok, reason = super().supports(backbone, config)
        if not ok:
            return ok, reason
        if not any(p.requires_grad for p in backbone.parameters()):
            return False, 'backbone has no trainable parameters to distil into'
        return True, ''

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.kd_weight = float(self.hp('kd_weight', 0.5))
        self.kd_n = int(self.hp('kd_n', 256))
        self.kd_warmup = max(1, int(self.hp('kd_warmup', 1500)))
        self.kd_temp = float(self.hp('kd_temp', 1.0))
        self.kd_floor = float(self.hp('kd_floor', 1.0))
        self.steps = 0

    def forward(self, interaction):
        """Student (backbone) and teacher (head) scores over the full catalogue."""
        return self.backbone_scores(interaction), self.head.logits(interaction[0])

    def calculate_loss(self, interaction):
        bl = self.backbone_loss(interaction)
        parts = tuple(bl) if isinstance(bl, (tuple, list)) else (bl,)
        head_loss = self.head_loss(interaction)
        if self.kd_weight <= 0:
            return parts + (head_loss, head_loss.detach() * 0)
        users = interaction[0]
        self.steps += 1
        student, teacher = self.forward(interaction)
        cand, bad = self.head.train_set.sample_nontrain(users, self.kd_n)
        zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cand)
        with torch.no_grad():
            zt = rowz(teacher).gather(1, cand)
        kd = kl_distill(zt, zs, bad, self.kd_temp).mean()
        ramp = min(1.0, self.steps / self.kd_warmup)
        return parts + (head_loss, self.kd_weight * ramp * kd)

    def full_sort_predict(self, interaction):
        return self.backbone_scores(interaction)
