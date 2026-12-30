"""Reconstruct an item's content from robust projections of its consumers' earlier choices."""
from collections import defaultdict

import numpy as np

from . import register_wrapper
from ._feature_base import FeatureTransformWrapper


def reconstruct(x, histories, anchor, cutoff, floor, steps, reference_items=None):
    # Each witness uses a prefix before the first occurrence of its anchor.
    prefixes = defaultdict(list)
    for row in histories:
        seen = set()
        for t, i in enumerate(row):
            if i not in seen and t >= 5:
                prefixes[i].append((row, t))
            seen.add(i)
    delta = np.zeros_like(x)
    if reference_items is None:
        reference_items = sorted({i for row in histories for i in row})
    total = x[reference_items].sum(0)
    for i, rows in prefixes.items():
        center = (total - x[i]) / max(len(reference_items) - 1, 1)
        directions, offsets, scales = [], [], []
        for row, end in rows:
            split = end // 2
            p = x[list(row[:split])].mean(0) - center
            norm = np.linalg.norm(p)
            if norm < 1e-8:
                continue
            p /= norm
            scores = x[list(row[split:end])] @ p
            median = np.median(scores)
            directions.append(p)
            offsets.append(median)
            scales.append(max(floor, 1.4826 * np.median(np.abs(scores - median))))
        if not directions:
            continue
        # Solve for displacement rather than the feature: all updates stay in span(P).
        scales = np.asarray(scales)
        design = np.asarray(directions) / scales[:, None]
        target = np.asarray(offsets) / scales - design @ x[i]
        lr = 1.0 / np.mean(1.0 / scales**2)
        d = delta[i]
        for _ in range(steps):
            error = np.clip(design @ d - target, -cutoff, cutoff)
            d -= lr * (design.T @ error) / len(error)
            # Proximal operator for the unsquared Euclidean anchor penalty.
            d *= max(0.0, 1.0 - lr * anchor / max(np.linalg.norm(d), 1e-12))
    return delta


@register_wrapper('preference_tomography')
class PreferenceTomography(FeatureTransformWrapper):
    def fit_evidence(self, histories):
        anchor = float(self.hp('anchor', 0.1))
        cutoff = float(self.hp('huber', 1.0))
        floor = float(self.hp('mad_floor', 0.1))
        steps = int(self.hp('steps', 16))
        if not np.isfinite([anchor, cutoff, floor]).all() or min(anchor, cutoff, floor, steps) <= 0:
            raise ValueError('Tomography requires positive anchor, huber, mad_floor and steps')
        self.scalar_residuals({m: reconstruct(self._raw(m).cpu().numpy(), histories, anchor, cutoff, floor, steps,
                                              self.reference_items)
                               for m in self.keys})
