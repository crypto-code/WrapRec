# coding: utf-8
"""GeneralRecommenderWrapper: a GeneralRecommender that is built *around* another GeneralRecommender.

A wrapper owns ``self.backbone`` (any GeneralRecommender, or another wrapper when stacking) and decides what
``calculate_loss`` and ``full_sort_predict`` do. The Trainer sees one ordinary model, so wrapper and backbone are
trained from scratch together with the same optimiser, early stopping and evaluation as a plain backbone.

Writing a wrapper = subclass this, decorate with ``@register_wrapper("name")`` and define

    forward(...)               the wrapper's own differentiable computation (optional but conventional)
    calculate_loss(inter)      scalar tensor, or a tuple of tensors (the trainer sums and logs the parts)
    full_sort_predict(inter)   [n_batch_users, n_items] scores; return a tensor you own (the trainer masks it)

Everything else (epoch hooks, ``n_users``, ``device``, ``v_feat`` ...) is forwarded to the backbone.
"""
import torch
import torch.nn as nn

from common.abstract_recommender import AbstractRecommender, GeneralRecommender


class GeneralRecommenderWrapper(GeneralRecommender):
    name = None  # set by @register_wrapper
    protocols = ('static',)
    standalone = False  # True: cannot be combined with other wrappers (``--wrapper a+b``)
    side = 'output'  # where it acts, for the dashboard diagram: 'input' (features), 'output' (scores), 'both', 'none'

    def __init__(self, config, dataloader, backbone):
        # Deliberately skips GeneralRecommender.__init__: features are already loaded by the backbone.
        AbstractRecommender.__init__(self)
        self.backbone = backbone
        self.config = config
        for attr in ('n_users', 'n_items', 'device', 'USER_ID', 'ITEM_ID', 'NEG_ITEM_ID', 'batch_size'):
            setattr(self, attr, getattr(backbone, attr))

    # ---------------------------------------------------------------- attribute / hook forwarding
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == 'backbone' or name.startswith('__'):
                raise
            return getattr(self.backbone, name)

    @property
    def modal_features(self):
        return self.backbone.modal_features

    def set_modal_features(self, feats):
        self.backbone.set_modal_features(feats)

    def rebuild_feature_graphs(self, use_cache=False):
        self.backbone.rebuild_feature_graphs(use_cache)

    def user_tables(self):
        return self.backbone.user_tables()

    def pre_epoch_processing(self):
        self.backbone.pre_epoch_processing()

    def post_epoch_processing(self):
        return self.backbone.post_epoch_processing()

    # ---------------------------------------------------------------- what a wrapper must define
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f'{type(self).__name__} must define forward')

    def calculate_loss(self, interaction):
        raise NotImplementedError(f'{type(self).__name__} must define calculate_loss')

    def full_sort_predict(self, interaction):
        raise NotImplementedError(f'{type(self).__name__} must define full_sort_predict')

    # ---------------------------------------------------------------- helpers for subclasses
    def backbone_loss(self, interaction):
        return self.backbone.calculate_loss(interaction)

    def backbone_scores(self, interaction):
        return self.backbone.full_sort_predict(interaction)

    def hp(self, key, default):
        """Wrapper hyper-parameter ``wrapper_<key>`` from the config (``--cfg wrapper_<key>=...``)."""
        value = self.config['wrapper_' + key]
        return default if value is None else value

    @classmethod
    def supports(cls, backbone, config):
        """(ok, reason). Return ``(False, why)`` for backbones this wrapper cannot act on; the cell is then
        recorded as SKIPPED instead of failing."""
        return True, ''

    def wrapper_params(self):
        """Parameters owned by wrappers anywhere in the stack (everything outside the real backbone).
        Modules a wrapper keeps as children (not ``backbone``) count as its own even if it also hooks them into
        the backbone (e.g. through ``parametrize``)."""
        out = list(self._parameters.values())
        for n, m in self.named_children():
            if n != 'backbone':
                out += list(m.parameters())
        if isinstance(self.backbone, GeneralRecommenderWrapper):
            out += self.backbone.wrapper_params()
        seen, uniq = set(), []
        for p in out:
            if p is not None and id(p) not in seen:
                seen.add(id(p))
                uniq.append(p)
        return uniq

    def inner_backbone(self):
        """The real (non-wrapper) model at the bottom of a stack."""
        m = self.backbone
        while isinstance(m, GeneralRecommenderWrapper):
            m = m.backbone
        return m


def loss_to_tensor(loss):
    """Sum a scalar-or-tuple training loss into one tensor."""
    if isinstance(loss, (tuple, list)):
        return sum(loss)
    return loss
