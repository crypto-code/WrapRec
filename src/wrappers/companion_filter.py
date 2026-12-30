"""Polynomial filter on excess pairing of the two items preceding an anchor."""
from collections import defaultdict

import numpy as np
import torch

from . import register_wrapper
from ._feature_base import FeatureTransformWrapper, triples


def excess_action(a, b, v):
    """Apply observed minus cross-user outer products without materializing D x D."""
    n = len(a)
    observed = (a.T @ (b @ v) + b.T @ (a @ v)) / (2 * n)
    means = (a + b) / 2
    total = means.sum(0)
    null = (total * (total @ v) - means.T @ (means @ v)) / (n * (n - 1))
    return observed - null


@register_wrapper('companion_filter')
class CompanionFilter(FeatureTransformWrapper):
    def fit_evidence(self, histories):
        order = int(self.hp('order', 2))
        if order < 1:
            raise ValueError('wrapper_order must be positive')
        pairs = defaultdict(list)
        for row in histories:
            # One vote per user and anchor, using the latest eligible occurrence.
            for i, pair in {i: (a, b) for a, b, i in triples(row)}.items():
                pairs[i].append(pair)
        self.coeff = torch.nn.ParameterDict()
        slot = np.full(self.n_items, -1, dtype=np.int64)
        slot[self.reference_items] = np.arange(len(self.reference_items))
        for key in self.keys:
            x = self._raw(key).cpu().numpy()
            y = x[self.reference_items]
            y -= y.mean(0)
            y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
            responses = np.zeros((order, *x.shape), dtype=y.dtype)
            for i, group in pairs.items():
                if len(group) < 2:
                    continue
                j, k = np.asarray(group).T
                a, b, v = y[slot[j]], y[slot[k]], y[slot[i]]
                for layer in responses:
                    v = excess_action(a, b, v)
                    layer[i] = v
            self.fixed(f'responses_{key}', responses)
            self.coeff[key] = torch.nn.Parameter(self._raw(key).new_zeros(order))

    def correction(self, key, ids):
        responses = getattr(self, f'responses_{key}').index_select(1, ids)
        return torch.einsum('l,lnd->nd', self.coeff[key], responses)
