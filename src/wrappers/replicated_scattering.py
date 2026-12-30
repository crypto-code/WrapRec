"""Second-order diffusion scattering replicated across disjoint reference audiences."""
from itertools import combinations

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from torch import nn

from . import WrapperNotSupported, register_wrapper
from ._feature_base import FeatureTransformWrapper, triples
from .modules.injector import ZeroInitResidual


def incidence(rows, n_items):
    ids = np.asarray(rows).reshape(-1)
    return sp.csr_matrix((np.ones(len(ids), dtype=np.float32), (np.repeat(np.arange(len(rows)), 3), ids)),
                         shape=(len(rows), n_items))


def rewire(windows, rng):
    """Swap window endpoints, preserving item degrees and three distinct items per window."""
    rows = windows.copy()
    for a, b in rng.integers(rows.size, size=(5 * rows.size, 2)):
        i, j = a // 3, b // 3
        u, v = rows.flat[a], rows.flat[b]
        if i != j and u not in rows[j] and v not in rows[i]:
            rows.flat[a], rows.flat[b] = v, u
    return rows


def scatter(r, z, levels):
    # Windows all have degree three. Isolated rows use identity diffusion.
    degree = np.asarray(r.sum(0)).T
    rt = r.T.tocsr()

    def diffuse(x, count):
        for _ in range(count):
            avg = (rt @ (r @ x)) / (3 * np.maximum(degree, 1))
            x = np.where(degree > 0, (x + avg) / 2, x)
        return x

    def wave(x, scale):
        low = diffuse(x, 2**scale)
        return low - diffuse(low, 2**scale)

    first = [np.abs(wave(z, j)) for j in range(levels - 1)]
    paths = []
    for j, k in combinations(range(levels), 2):
        second = np.abs(wave(first[j], k))
        paths.append(diffuse(second, 2**levels))
    return np.concatenate(paths, axis=1)


@register_wrapper('replicated_scattering')
class ReplicatedScattering(FeatureTransformWrapper):
    def fit_evidence(self, histories):
        levels = int(self.hp('levels', 3))
        draws = int(self.hp('surrogates', 4))
        width = int(self.hp('pca_dim', 32))
        rank = int(self.hp('lift_rank', 16))
        if not 2 <= levels <= 6 or min(draws, width) < 1 or rank < 0:
            raise ValueError('Expected levels in [2,6], positive surrogates and pca_dim, nonnegative lift_rank')
        rng = np.random.default_rng(int(self.hp('split_seed', 0)))
        halves = np.array_split(rng.permutation(len(histories)), 2)
        windows_by_half = [np.asarray([t for u in half for t in triples(histories[u])]) for half in halves]
        if any(not len(windows) for windows in windows_by_half):
            raise WrapperNotSupported('Each scattering half needs eligible three-item windows')
        # Fit coordinates only on reference-visible rows; use the same null draws across modalities.
        codes, widths = [], []
        for m in self.keys:
            x = self._raw(m).cpu().numpy()[self.reference_items]
            x -= x.mean(0)
            d = min(width, x.shape[1], len(x) - 1)
            _, _, vt = randomized_svd(x, n_components=d, random_state=0)
            projected = x @ vt.T
            scale = max(float(np.sqrt(np.mean(projected**2))), 1e-12)
            code = np.zeros((self.n_items, d), dtype=np.float32)
            code[self.reference_items] = projected / scale
            codes.append(code)
            widths.append(d)
            self.fixed(f'lift_{m}', vt * scale, persistent=True)
        z = np.concatenate(codes, axis=1)
        product = None
        for windows in windows_by_half:
            observed = incidence(windows, self.n_items)
            excess = scatter(observed, z, levels)
            for _ in range(draws):
                null = incidence(rewire(windows, rng), self.n_items)
                excess -= scatter(null, z, levels) / draws
            excess[np.asarray(observed.sum(0)).ravel() == 0] = 0
            product = excess if product is None else product * excess
        paths = product.reshape(self.n_items, -1, z.shape[1])
        self.maps = nn.ModuleDict()
        for m, block, d in zip(self.keys, np.split(paths, np.cumsum(widths)[:-1], axis=2), widths):
            features = block.reshape(self.n_items, -1)
            self.fixed(f'evidence_{m}', features, persistent=True)
            self.maps[m] = ZeroInitResidual(features.shape[1], d, rank=rank).to(self.device)

    def correction(self, key, ids):
        rows = getattr(self, f'evidence_{key}').index_select(0, ids)
        return self.maps[key](rows) @ getattr(self, f'lift_{key}')
