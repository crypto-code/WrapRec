"""Homology-changing versus redundant missing triples in local consumption windows."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from . import register_wrapper
from ._feature_base import FeatureTransformWrapper, triples


def reduce_boundary(face, basis):
    """Sparse binary elimination. Each nonempty remainder has a new maximum edge."""
    column = set(combinations(sorted(face), 2))
    while column and max(column) in basis:
        column ^= basis[max(column)]
    return column


def closure_groups(histories, cap):
    faces = {tuple(sorted(t)) for row in histories for t in triples(row)}
    neighbors, incident = defaultdict(Counter), defaultdict(list)
    for face in sorted(faces):
        for i in face:
            incident[i].append(face)
            neighbors[i].update(j for j in face if j != i)
    for i, counts in neighbors.items():
        adjacent = sorted(counts, key=lambda j: (-counts[j], j))[:cap]
        local = {i, *adjacent}
        # Include faces away from the anchor: they can complete a boundary chain.
        basis = {}
        for vertex in local:
            for face in incident[vertex]:
                if vertex == face[0] and local.issuperset(face):
                    column = reduce_boundary(face, basis)
                    if column:
                        basis[max(column)] = column
        groups = ([], [])
        for j, k in combinations(adjacent, 2):
            candidate = tuple(sorted((i, j, k)))
            if k in neighbors[j] and candidate not in faces:
                # Test independently: never add a hypothetical face to the basis.
                groups[bool(reduce_boundary(candidate, basis))].append((j, k))
        if all(groups):
            yield i, groups


@register_wrapper('homology_closure')
class HomologyClosure(FeatureTransformWrapper):
    def fit_evidence(self, histories):
        cap = int(self.hp('neighbors', 24))
        if cap < 3:
            raise ValueError('wrapper_neighbors must be at least 3')
        raw = {m: self._raw(m).cpu().numpy() for m in self.keys}
        y = {m: x[self.reference_items] for m, x in raw.items()}
        y = {m: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12) for m, x in y.items()}
        delta = {m: np.zeros_like(x) for m, x in raw.items()}
        slot = np.full(self.n_items, -1, dtype=np.int64)
        slot[self.reference_items] = np.arange(len(self.reference_items))
        for i, groups in closure_groups(histories, cap):
            for sign, pairs in zip((-1, 1), groups):
                j, k = np.asarray(pairs).T
                for m, x in y.items():
                    delta[m][i] += sign * (x[slot[j]] * x[slot[k]]).mean(0)
        self.scalar_residuals(delta)
