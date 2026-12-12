#!/usr/bin/env python3
# coding: utf-8
"""Visualize CRAFT's OC-BASA feature spaces, learned behaviour clusters, beta_k profile and Freq-SAPF gate.

Reads (all optional, a panel whose inputs are missing is skipped with a message):
  data/<ds>/{text,image}_feat.npy            raw features
  data/<ds>/craft/features/{text,image}_feat_ocbasa.npy   OC-BASA features exported by `main.py --align`
  data/<ds>/craft/features/{text,image}_feat_bapca.npy    BaPCA features (`--align --bapca`)
  data/<ds>/craft/craft_features.json                      sidecar: beta, clusters (K, K_eig, probe grid), beta_profile
  data/<ds>/craft/features/behavior_clusters.npy           learned behaviour-cluster labels (K > 1)
  data/<ds>/craft/prior/craft_W_*.npy                      frozen temporal collective-EASE prior
  data/<ds>/<ds>.inter, i_id_mapping.csv, meta_*.json   train degrees, ASINs, titles
  reports/benchmark_history.json             learned Freq-SAPF gate (alpha, omega) of CRAFT runs

Figures (--figures): spherical (raw vs OC-BASA geometry per modality), shared (behavioural item sphere,
cluster sweep), clusters (OC-BASA space coloured by the learned behaviour clusters, K and its probe),
beta (beta_k = beta (1 - S_k^2 / S_1^2) vs direction k), alpha (tail-vs-head alpha(f) of the Freq-SAPF
gate), align3d (3D globes + alignment metrics, opt-in).
"""

import argparse
import ast
import csv
import html
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT = ROOT / "images" / "ocbasa_feature_exploration"
DEFAULT_HISTORY = ROOT / "reports" / "benchmark_history.json"
# generated files live in data/<ds>/craft/ (see common/ocbasa_aligner.py); paths relative to data/<ds>/
SIDECAR = "craft/craft_features.json"
CLUSTER_FILE = "craft/features/behavior_clusters.npy"
MODALITIES = ("text", "image")
RAW_FILES = {"text": "text_feat.npy", "image": "image_feat.npy"}
OCBASA_FILES = {m: f"craft/features/{m}_feat_ocbasa.npy" for m in MODALITIES}
BAPCA_FILES = {m: f"craft/features/{m}_feat_bapca.npy" for m in MODALITIES}
STATE_LABELS = {"raw": "raw", "ocbasa": "OC-BASA", "bapca": "BaPCA"}
STATE_COLORS = {"raw": "#F59E0B", "ocbasa": "#2563EB", "bapca": "#059669"}
FIGURES = ("spherical", "shared", "clusters", "beta", "alpha", "align3d")
DEFAULT_FIGURES = ("spherical", "shared", "clusters", "beta", "alpha")
FREQ_REF = 30.0  # alpha(f): phi = 0 at an item degree of 30 (common/prior_fusion.FREQ_REF)
C_PHI = math.log(30.0)
BETA_GRID = (0.25, 0.5, 0.75, 1.0)
ENERGY = 0.999
TEXT_DARK = "#111827"
TEXT_MUTED = "#374151"
GRID_COLOR = "#94A3B8"
BUCKET_COLORS = {0: "#F59E0B", 1: "#2563EB", 2: "#DB2777"}
BUCKET_NAMES = {0: "Tail <=5", 1: "Mid", 2: "Head top 20%"}
MOD_COLORS = {"text": "#2563EB", "image": "#DB2777"}

# heavy libraries, imported by load_libs() so that `--help` and importing this module stay cheap
np = pd = sp = plt = None


def load_libs():
    """Import numpy / pandas / scipy / matplotlib / scikit-learn on demand (module globals)."""
    global np, pd, sp, plt
    if np is not None:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    import numpy as _np
    import pandas as _pd
    import scipy.sparse as _sp

    np, pd, sp, plt = _np, _pd, _sp, _plt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="clothing")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="folder holding <dataset>/ (default: data/)")
    parser.add_argument("--metadata", default=None, help="Amazon meta_*.json (titles/categories); optional")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--figures", nargs="+", choices=FIGURES, default=list(DEFAULT_FIGURES),
        help=f"figures to draw (default: {' '.join(DEFAULT_FIGURES)}; align3d is opt-in)",
    )
    parser.add_argument("--sample-size", type=int, default=3500)
    parser.add_argument("--svd-dim", type=int, default=128)
    parser.add_argument("--space", choices=["ppmi", "prior"], default="prior",
                        help="shared item sphere built from the frozen CRAFT prior or the train PPMI")
    parser.add_argument("--prior-file", default=None, help="craft/prior/craft_W_*.npy (default: the sidecar's / newest)")
    parser.add_argument("--perplexity", type=int, default=25)
    parser.add_argument("--clusters", type=int, nargs="+", default=[8, 12, 16, 20],
                        help="K sweep of the shared sphere (the learned K is added)")
    parser.add_argument("--force-k", type=int, default=None)
    parser.add_argument("--align3d-clusters", type=int, default=12,
                        help="KMeans K of the 3D figure when no learned clusters (K > 1) exist")
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history", default=str(DEFAULT_HISTORY),
                        help="benchmark_history.json with the learned gate (alpha, omega) of CRAFT runs")
    parser.add_argument("--gate-alpha", type=float, default=0.5,
                        help="alpha at phi = 0 (an item with 30 train interactions) of the illustrative curves")
    parser.add_argument("--omega", type=float, nargs="+", default=[0.5, 1.0, -0.5],
                        help="illustrative slopes omega of the alpha(f) curve (omega = 0 is always drawn)")
    parser.add_argument("--learned-omega", type=float, nargs="+", default=None,
                        help="learned slope(s) omega to draw (overrides the history file)")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def note(msg):
    print(msg, flush=True)


def load_interactions(path, dataset):
    df = pd.read_csv(path, sep="\t")
    n_users = int(df["userID"].max()) + 1
    n_items = int(df["itemID"].max()) + 1
    train = df[df["x_label"] == 0]
    rows = train["userID"].to_numpy(np.int64)
    cols = train["itemID"].to_numpy(np.int64)
    R = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_users, n_items)
    )
    degree = np.asarray((R > 0).sum(axis=0)).ravel().astype(np.float64)
    if "rating" in train:
        ratings = (
            train.groupby("itemID")["rating"].mean().reindex(np.arange(n_items)).fillna(0.0).to_numpy(np.float64)
        )
    else:
        ratings = np.zeros(n_items)
    return R, degree, ratings


def build_ppmi(R):
    R = R.copy().tocsr()
    R.data[:] = 1.0
    C = (R.T @ R).tocsr().astype(np.float64)
    C.setdiag(0)
    C.eliminate_zeros()
    total = C.sum()
    s = np.asarray(C.sum(axis=1)).ravel() + 1e-12
    coo = C.tocoo()
    pmi = np.log(coo.data * total / (s[coo.row] * s[coo.col]))
    keep = pmi > 0
    return sp.csr_matrix((pmi[keep], (coo.row[keep], coo.col[keep])), shape=C.shape)


def stratified_sample(degree, size, rng):
    positive = degree[degree > 0]
    q80 = float(np.quantile(positive, 0.8)) if positive.size else 0.0
    buckets = {
        0: np.flatnonzero(degree <= 5),
        1: np.flatnonzero((degree > 5) & (degree < q80)),
        2: np.flatnonzero(degree >= q80) if q80 > 0 else np.empty(0, dtype=int),
    }
    quotas = {0: int(size * 0.4), 1: int(size * 0.35), 2: int(size * 0.25)}
    chosen = []
    for bucket, quota in quotas.items():
        pool = buckets[bucket]
        take = min(quota, len(pool))
        if take:
            chosen.extend(rng.choice(pool, size=take, replace=False).tolist())
    remaining = size - len(chosen)
    if remaining > 0:
        used = np.zeros(len(degree), dtype=bool)
        used[chosen] = True
        pool = np.flatnonzero(~used)
        remaining = min(remaining, len(pool))
        if remaining:
            chosen.extend(rng.choice(pool, size=remaining, replace=False).tolist())
    chosen = np.array(sorted(set(chosen)), dtype=int)
    rng.shuffle(chosen)
    return chosen[:size], q80


def degree_buckets(degree, q80):
    out = np.ones(len(degree), dtype=int)
    out[degree <= 5] = 0
    if q80 > 0:
        out[degree >= q80] = 2
    return out


def raw_mean(path, chunk=4096):
    arr = np.load(path, mmap_mode="r")
    total = np.zeros(arr.shape[1], dtype=np.float64)
    for start in range(0, len(arr), chunk):
        block = np.asarray(arr[start : start + chunk], dtype=np.float32)
        total += block.sum(axis=0, dtype=np.float64)
    return (total / len(arr)).astype(np.float32)


def centred_sphere(path, mu, indices, chunk=512):
    """Rows `indices` of a feature file: centred by `mu`, unit-normalised (zero rows stay zero)."""
    arr = np.load(path, mmap_mode="r")
    out = np.empty((len(indices), arr.shape[1]), dtype=np.float32)
    for start in range(0, len(indices), chunk):
        stop = min(start + chunk, len(indices))
        block = np.array(arr[indices[start:stop]], dtype=np.float32)
        block -= mu
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        block /= np.maximum(norms, 1e-12)
        out[start:stop] = block
    return out


def load_asin_map(path, indices):
    if not path.exists():
        return {int(i): str(i) for i in indices}
    df = pd.read_csv(path, sep="\t", dtype={"asin": str, "itemID": np.int64})
    lookup = dict(zip(df["itemID"].to_numpy(), df["asin"].astype(str).to_numpy()))
    return {int(i): lookup.get(int(i), str(i)) for i in indices}


def discover_metadata(data_dir):
    candidates = list(data_dir.glob("meta_*.json"))
    if not candidates:
        return None
    copies = [p for p in candidates if "copy" in p.name.lower()]
    return max(copies or candidates, key=lambda p: p.stat().st_size)


def discover_prior(data_dir, sidecar):
    cache = ((sidecar.get("prior") or {}).get("cache")) if sidecar else None
    if cache and (data_dir / cache).exists():
        return data_dir / cache
    candidates = [
        p for p in data_dir.glob("craft/prior/craft_W_*.npy") if not p.name.endswith("_diagP.npy")
    ]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def extract_json_asin(line):
    for marker in ('"asin"', "'asin'"):
        pos = line.find(marker)
        if pos < 0:
            continue
        quote = marker[0]
        colon = line.find(":", pos + len(marker))
        if colon < 0:
            continue
        q1 = line.find(quote, colon + 1)
        q2 = line.find(quote, q1 + 1) if q1 >= 0 else -1
        if q1 >= 0 and q2 > q1:
            return line[q1 + 1 : q2]
    return None


def _cat_path(obj):
    categories = obj.get("categories")
    if isinstance(categories, list) and categories and isinstance(categories[0], list):
        return [c for c in categories[0] if isinstance(c, str)]
    category = obj.get("category")
    if isinstance(category, list):
        return [c for c in category if isinstance(c, str)]
    return []


def first_category(obj):
    path = _cat_path(obj)
    return path[0] if path else "Unknown"


def amazon_class(obj):
    path = _cat_path(obj)
    return path[1] if len(path) > 1 else (path[0] if path else "Unknown")


def amazon_subclass(obj):
    path = _cat_path(obj)
    return path[2] if len(path) > 2 else "Unknown"


def stream_metadata(path, wanted_asins):
    wanted = set(wanted_asins)
    found = {}
    if path is None or not path.exists():
        return found
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if '"asin"' not in line and "'asin'" not in line:
                continue
            asin = extract_json_asin(line)
            if asin not in wanted:
                continue
            try:
                obj = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                try:
                    obj = ast.literal_eval(line)
                except (SyntaxError, ValueError):
                    continue
            if not isinstance(obj, dict):
                continue
            found[asin] = {
                "title": html.unescape(str(obj.get("title") or "")),
                "brand": html.unescape(str(obj.get("brand") or "")),
                "category": amazon_class(obj),
                "subcategory": amazon_subclass(obj),
                "top_category": first_category(obj),
            }
            if len(found) == len(wanted):
                break
            if line_no % 1_000_000 == 0:
                note(f"  metadata scan: {line_no:,} lines, {len(found):,} matched")
    return found


def title_for(item, asin, meta):
    rec = meta.get(asin, {})
    return rec.get("title") or f"Item {item} / ASIN {asin}"


def choose_anchors(indices, asins, meta, degree, n=8):
    if degree is None:
        return []
    candidates = [int(i) for i in indices if asins.get(int(i)) in meta]
    candidates.sort(key=lambda i: degree[i], reverse=True)
    anchors, seen = [], set()
    for i in candidates:
        category = meta[asins[i]]["category"]
        if category not in seen:
            anchors.append(i)
            seen.add(category)
            if len(anchors) >= n:
                break
    for i in candidates:
        if len(anchors) >= n:
            break
        if i not in anchors:
            anchors.append(i)
    return anchors


# ---------------------------------------------------------------------------
# Projections and small helpers
# ---------------------------------------------------------------------------
def project_sphere(X, seed, perplexity=30):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    pca_dim = min(50, X.shape[0] - 1, X.shape[1])
    z = PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed).fit_transform(X)
    perplexity = min(perplexity, max(5, (len(X) - 1) // 3))
    tsne = TSNE(
        n_components=2, perplexity=perplexity, metric="cosine", init="pca",
        learning_rate="auto", random_state=seed,
    ).fit_transform(z)
    pca2 = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit_transform(X)
    return pca2, tsne


def cluster_colors(k):
    """RGBA colour per cluster id: tab20 for K <= 20, an hsv ramp beyond."""
    if k <= 20:
        cmap = plt.get_cmap("tab20")
        return [cmap(c / 19.0) for c in range(k)]
    cmap = plt.get_cmap("hsv")
    return [cmap(c / k) for c in range(k)]


def style_axis(ax, grid_axis="x"):
    ax.set_facecolor("none")
    ax.grid(axis=grid_axis, color=GRID_COLOR, alpha=0.35, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_DARK)


def title_axis(ax, text, size=12):
    ax.set_title(text, fontsize=size, color=TEXT_DARK, fontweight="bold")


def save_figure(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", transparent=True, facecolor="none")
    plt.close(fig)
    return path


def annotate_points(ax, coords, anchors, positions, asins, meta, color=TEXT_DARK):
    for item in anchors:
        if item not in positions or not np.isfinite(coords[positions[item], 0]):
            continue
        j = positions[item]
        text = title_for(item, asins[item], meta)
        text = text if len(text) <= 34 else text[:31] + "..."
        ax.annotate(
            text, (coords[j, 0], coords[j, 1]), fontsize=7, color=color, xytext=(4, 4),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID_COLOR, alpha=0.88),
        )


def softplus(x):
    return np.logaddexp(0.0, x)


def inv_softplus(y):
    return float(y + math.log(-math.expm1(-y)))


def phi_of(f, c=C_PHI):
    return np.clip(math.log(FREQ_REF) - np.log(np.maximum(np.asarray(f, dtype=np.float64), 1.0)), -c, c)


def alpha_of(f, b, omega, c=C_PHI):
    """Freq-SAPF gate alpha(f) = softplus(b + omega * clip(log 30 - log max(f, 1), -c, c))."""
    return softplus(float(b) + float(omega) * phi_of(f, c))


# ---------------------------------------------------------------------------
# Context: everything read from disk, with caches
# ---------------------------------------------------------------------------
class Context:
    def __init__(self, args):
        self.args = args
        self.dataset = args.dataset.lower()
        self.dir = Path(args.data_dir) / self.dataset
        self.out_dir = Path(args.output_dir)
        self.rng = np.random.default_rng(args.seed)
        path = self.dir / SIDECAR
        self.sidecar = {}
        if path.exists():
            try:
                self.sidecar = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as err:
                note(f"  could not read {path.name}: {err}")
        else:
            note(f"  no {SIDECAR} under {self.dir} (run main.py --align); beta/K information unavailable")
        self.R = self.degree = self.ratings = None
        inter = self.dir / f"{self.dataset}.inter"
        if inter.exists():
            self.R, self.degree, self.ratings = load_interactions(inter, self.dataset)
        else:
            note(f"  no {inter.name}: item degrees, PPMI and shared-sphere panels unavailable")
        self.n_items = self._n_items()
        self._sample = None
        self._meta = None
        self._spheres, self._proj, self._labels = {}, {}, {}
        self._ppmi = None

    # -- basics ---------------------------------------------------------------------------------------
    def _n_items(self):
        if self.R is not None:
            return self.R.shape[1]
        for m in MODALITIES:
            for state in ("ocbasa", "raw"):
                p = self.feature_path(m, state)
                if p.exists():
                    return int(np.load(p, mmap_mode="r").shape[0])
        return None

    @property
    def beta(self):
        return self.sidecar.get("beta") or {}

    @property
    def clusters_info(self):
        return self.sidecar.get("clusters") or {}

    @property
    def k_learned(self):
        k = self.clusters_info.get("k")
        return int(k) if k is not None else None

    def feature_path(self, modality, state):
        if state == "raw":
            return self.dir / RAW_FILES[modality]
        if state == "ocbasa":
            name = ((self.sidecar.get("files") or {}).get(modality) or {}).get("name")
            return self.dir / (name or OCBASA_FILES[modality])
        name = (((self.sidecar.get("bapca") or {}).get("files") or {}).get(modality) or {}).get("name")
        return self.dir / (name or BAPCA_FILES[modality])

    def beta_label(self):
        parts = [f"{m}={self.beta[m]:g}" for m in MODALITIES if m in self.beta]
        return ", ".join(parts) if parts else "beta unknown"

    # -- sample ---------------------------------------------------------------------------------------
    @property
    def sample(self):
        """(sample_idx, buckets, anchors-ready dicts); stratified by train degree when it is known."""
        if self._sample is None:
            if self.n_items is None:
                raise FileNotFoundError("no features or interactions to size the item catalogue")
            size = min(self.args.sample_size, self.n_items)
            if self.degree is not None:
                idx, q80 = stratified_sample(self.degree, size, self.rng)
                buckets = degree_buckets(self.degree, q80)
            else:
                idx = np.sort(self.rng.choice(self.n_items, size=size, replace=False))
                buckets = np.ones(self.n_items, dtype=int)
            asins = load_asin_map(self.dir / "i_id_mapping.csv", idx)
            self._sample = (idx, buckets, asins)
        return self._sample

    @property
    def meta(self):
        if self._meta is None:
            idx, _, asins = self.sample
            path = Path(self.args.metadata) if self.args.metadata else discover_metadata(self.dir)
            self._meta = stream_metadata(path, set(asins.values())) if path else {}
            note(f"metadata matched {len(self._meta):,} / {len(asins):,} sampled ASINs")
        return self._meta

    @property
    def ppmi(self):
        if self._ppmi is None and self.R is not None:
            self._ppmi = build_ppmi(self.R)
        return self._ppmi

    # -- feature spheres --------------------------------------------------------------------------------
    def sphere(self, modality, state):
        """Centred, unit-normalised sample rows of one modality/state, or None (message printed)."""
        key = (modality, state)
        if key in self._spheres:
            return self._spheres[key]
        out = None
        path = self.feature_path(modality, state)
        if not path.exists():
            note(f"  {modality} {STATE_LABELS[state]} features missing ({path.name})")
        else:
            arr = np.load(path, mmap_mode="r")
            if arr.ndim != 2 or (self.n_items is not None and arr.shape[0] != self.n_items):
                note(f"  {path.name}: shape {arr.shape} does not match {self.n_items} items")
            else:
                raw = self.feature_path(modality, "raw")
                mu = raw_mean(raw if raw.exists() and np.load(raw, mmap_mode="r").shape[1] == arr.shape[1] else path)
                out = centred_sphere(path, mu, self.sample[0])
        self._spheres[key] = out
        return out

    def projection(self, modality, state):
        """(pca2, tsne2) of a sphere over its non-degenerate rows (NaN elsewhere), or None."""
        key = (modality, state)
        if key not in self._proj:
            Y = self.sphere(modality, state)
            result = None
            if Y is not None:
                ok = np.linalg.norm(Y, axis=1) > 1e-6
                if ok.sum() >= 12:
                    pca2, tsne2 = project_sphere(Y[ok], self.args.seed, self.args.perplexity)
                    result = []
                    for c in (pca2, tsne2):
                        full = np.full((len(Y), 2), np.nan)
                        full[ok] = c
                        result.append(full)
                else:
                    note(f"  {modality} {STATE_LABELS[state]}: fewer than 12 usable rows")
            self._proj[key] = result
        return self._proj[key]

    # -- learned behaviour clusters ---------------------------------------------------------------------
    def cluster_labels(self):
        """Learned behaviour-cluster labels of all items (int array) and K, or (None, None)."""
        if "labels" in self._labels:
            return self._labels["labels"]
        labels, k = None, self.k_learned
        path = self.dir / CLUSTER_FILE
        if k is not None and k <= 1:
            if self.n_items is not None:
                labels = np.zeros(self.n_items, dtype=np.int32)
        elif path.exists():
            labels = np.load(path)
            if labels.ndim != 1 or (self.n_items is not None and len(labels) != self.n_items):
                note(f"  {path.name}: length {labels.shape} does not match {self.n_items} items")
                labels = None
            elif k is not None and len(np.unique(labels)) != k:
                note(f"  {path.name} holds {len(np.unique(labels))} clusters but the sidecar says K={k} (stale?)")
                labels = self._recompute_labels(k)
        elif k is not None:
            labels = self._recompute_labels(k)
        if labels is not None:
            labels = np.asarray(labels, dtype=np.int64)
            k = int(labels.max()) + 1
        else:
            k = None
            note("  no learned behaviour clusters (no sidecar K / behavior_clusters.npy)")
        self._labels["labels"] = (labels, k)
        return labels, k

    def _recompute_labels(self, k):
        if self.ppmi is None:
            note("  cannot recompute behaviour clusters without the .inter file")
            return None
        try:
            sys.path.insert(0, str(ROOT / "src"))
            from common.ocbasa_aligner import behavior_clusters

            note(f"  recomputing K={k} behaviour clusters from the train PPMI")
            return behavior_clusters(self.ppmi, k)[0]
        except Exception as err:  # torch / scipy missing, tiny graph, ...
            note(f"  could not recompute behaviour clusters: {type(err).__name__}: {err}")
            return None


# ---------------------------------------------------------------------------
# Figure: raw vs OC-BASA spherical-direction spaces
# ---------------------------------------------------------------------------
def draw_spherical(ctx):
    idx, buckets, asins = ctx.sample
    positions = {int(item): j for j, item in enumerate(idx)}
    rows = []
    for modality in MODALITIES:
        if ctx.projection(modality, "ocbasa") is None:
            note(f"  spherical: skipping {modality} row (no OC-BASA features)")
            continue
        rows.append(modality)
    if not rows:
        note("skip spherical: no OC-BASA feature files")
        return None
    anchors = choose_anchors(idx, asins, ctx.meta, ctx.degree) if ctx.degree is not None else []
    fig, axes = plt.subplots(len(rows), 3, figsize=(22, 6 * len(rows)), squeeze=False)
    fig.patch.set_facecolor("none")
    for r, modality in enumerate(rows):
        raw_proj = ctx.projection(modality, "raw")
        oc_proj = ctx.projection(modality, "ocbasa")
        panels = [
            (raw_proj[0] if raw_proj else None, f"{modality.capitalize()} raw directions - PCA"),
            (oc_proj[0], f"{modality.capitalize()} OC-BASA sphere - PCA"),
            (oc_proj[1], f"{modality.capitalize()} OC-BASA sphere - t-SNE / cosine"),
        ]
        for c, (coords, label) in enumerate(panels):
            ax = axes[r, c]
            ax.set_facecolor("none")
            if coords is None:
                ax.text(0.5, 0.5, "raw features not available", ha="center", va="center",
                        color=TEXT_MUTED, transform=ax.transAxes)
            else:
                for bucket, color in BUCKET_COLORS.items():
                    mask = buckets[idx] == bucket
                    if mask.any():
                        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, c=color, alpha=0.82,
                                   edgecolors="white", linewidths=0.15)
                if c > 0:
                    annotate_points(ax, coords, anchors, positions, asins, ctx.meta)
            title_axis(ax, label)
            ax.axis("off")
    if ctx.degree is not None:
        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", color=color, label=BUCKET_NAMES[b], markersize=8)
            for b, color in BUCKET_COLORS.items()
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=TEXT_DARK)
    k = ctx.k_learned
    fig.suptitle(
        "CRAFT OC-BASA spherical-direction spaces: raw vs aligned (per modality)\n"
        f"{ctx.dataset} beta: {ctx.beta_label()}" + (f", learned K={k}" if k else "")
        + "; axes are projections of the same unit-norm directions within each modality",
        fontsize=15, color=TEXT_DARK, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return save_figure(fig, ctx.out_dir / f"{ctx.dataset}_ocbasa_spherical_space{ctx.args.name_suffix}.png")


# ---------------------------------------------------------------------------
# Figure: cluster-aware OC-BASA space coloured by the learned behaviour clusters
# ---------------------------------------------------------------------------
def draw_clusters(ctx):
    from matplotlib.gridspec import GridSpec

    labels_all, k = ctx.cluster_labels()
    if labels_all is None:
        note("skip clusters: no learned behaviour clusters")
        return None
    idx = ctx.sample[0]
    colors = cluster_colors(k)
    labels = labels_all[idx]
    mods = [m for m in MODALITIES if ctx.projection(m, "ocbasa") is not None]
    if not mods:
        note("skip clusters: no OC-BASA feature files")
        return None

    fig = plt.figure(figsize=(22, 12))
    fig.patch.set_facecolor("none")
    gs = GridSpec(2, 3, wspace=0.18, hspace=0.28)
    for c, modality in enumerate(MODALITIES):
        ax = fig.add_subplot(gs[0, c])
        ax.set_facecolor("none")
        proj = ctx.projection(modality, "ocbasa")
        if proj is None:
            ax.text(0.5, 0.5, f"{modality} OC-BASA features not available", ha="center", va="center",
                    color=TEXT_MUTED, transform=ax.transAxes)
            ax.axis("off")
            continue
        coords = proj[1]
        ax.scatter(coords[:, 0], coords[:, 1], s=16, c=[colors[int(l)] for l in labels], alpha=0.88,
                   edgecolors="white", linewidths=0.15)
        if 1 < k <= 24:
            for cl in range(k):
                pts = coords[(labels == cl) & np.isfinite(coords[:, 0])]
                if len(pts):
                    ctr = np.median(pts, axis=0)
                    ax.text(ctr[0], ctr[1], f"C{cl}", fontsize=8, ha="center", va="center", color=TEXT_DARK,
                            fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colors[cl], alpha=0.85))
        beta = ctx.beta.get(modality)
        title_axis(ax, f"{modality.capitalize()} OC-BASA (t-SNE), coloured by cluster\nK = {k}"
                   + (f", beta = {beta:g}" if beta is not None else ""), 11)
        ax.axis("off")

    ax = fig.add_subplot(gs[0, 2])
    style_axis(ax, "y")
    sizes = np.bincount(labels_all, minlength=k)
    order = np.argsort(-sizes)
    ax.bar(np.arange(k), sizes[order], color=[colors[int(c)] for c in order], edgecolor="white")
    ax.set_xticks(np.arange(k))
    ax.set_xticklabels([f"C{int(c)}" for c in order], fontsize=7, rotation=90)
    ax.set_ylabel("items", color=TEXT_DARK, fontweight="bold")
    title_axis(ax, f"Cluster sizes (all {len(labels_all):,} items)")

    info = ctx.clusters_info
    ax = fig.add_subplot(gs[1, 0])
    style_axis(ax, "y")
    eig = info.get("eigenvalues")
    if eig:
        ax.plot(np.arange(1, len(eig) + 1), eig, marker="o", markersize=3.5, color="#2563EB", linewidth=1.4)
        if info.get("k_eig"):
            ax.axvline(info["k_eig"] + 0.5, color="#DB2777", linestyle="--", linewidth=1.2,
                       label=f"largest eigengap: K_eig = {info['k_eig']}")
        ax.axvline(k + 0.5, color="#059669", linestyle=":", linewidth=1.6, label=f"learned K = {k}")
        ax.set_xlabel("spectral index", color=TEXT_DARK, fontweight="bold")
        ax.set_ylabel("eigenvalue of D^-1/2 M D^-1/2", color=TEXT_DARK, fontweight="bold")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_DARK)
    else:
        ax.text(0.5, 0.5, "no eigenvalues in sidecar", ha="center", va="center", color=TEXT_MUTED,
                transform=ax.transAxes)
    title_axis(ax, "PPMI spectrum and eigengap")

    ax = fig.add_subplot(gs[1, 1])
    style_axis(ax, "y")
    grid = info.get("grid") or {}
    if grid:
        ks = sorted(grid, key=int)
        rec = [grid[x][0] for x in ks]
        err = [(grid[x][2] if len(grid[x]) > 2 and grid[x][2] is not None else 0.0) for x in ks]
        cols = ["#059669" if int(x) == k else "#94A3B8" for x in ks]
        ax.bar(np.arange(len(ks)), rec, yerr=err, color=cols, edgecolor="white", capsize=3)
        ax.set_xticks(np.arange(len(ks)))
        ax.set_xticklabels([f"K={x}" for x in ks], color=TEXT_DARK)
        lo, hi = min(rec), max(rec)
        pad = max(hi - lo, 1e-4)
        ax.set_ylim(max(lo - 1.5 * pad, 0), hi + 1.5 * pad)
        ax.set_ylabel("held-out train Recall@20 (probe)", color=TEXT_DARK, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "no K probe in sidecar", ha="center", va="center", color=TEXT_MUTED,
                transform=ax.transAxes)
    title_axis(ax, "K probe: smallest K within one SE of the best")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lines = [
        f"dataset: {ctx.dataset}",
        f"learned K: {k}" + (" (K = 1: global OC-BASA)" if k == 1 else ""),
        f"K_eig (eigengap): {info.get('k_eig', '-')}",
        f"beta: {ctx.beta_label()}",
        "behaviour target = within-cluster block",
        "of the train PPMI; one content basis U is",
        "shared, so cosines across clusters stay",
        "comparable",
    ]
    ax.text(0.02, 0.95, "\n".join(lines), va="top", ha="left", fontsize=11, color=TEXT_DARK,
            transform=ax.transAxes, linespacing=1.7)
    fig.suptitle(
        f"Cluster-aware OC-BASA: learned behavioural clusters, K = {k}",
        fontsize=15, color=TEXT_DARK, fontweight="bold", y=0.97,
    )
    return save_figure(fig, ctx.out_dir / f"{ctx.dataset}_ocbasa_clusters{ctx.args.name_suffix}.png")


# ---------------------------------------------------------------------------
# Figure: beta_k profile
# ---------------------------------------------------------------------------
def estimate_ratio(ctx, modality):
    """S_k^2 / S_1^2 of the preprocessed raw features of the item sample (a fallback estimate)."""
    path = ctx.feature_path(modality, "raw")
    if not path.exists():
        return None
    X = np.array(np.load(path, mmap_mode="r")[ctx.sample[0]], dtype=np.float64)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    X -= X.mean(axis=0, keepdims=True)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    S = np.linalg.svd(X, compute_uv=False)
    S = S[S > 1e-6 * S[0]]
    cum = np.cumsum(S**2) / np.sum(S**2)
    rank = min(int((cum < ENERGY).sum()) + 1, len(S))
    return S[:rank] ** 2 / (S[0] ** 2 + 1e-12)


def beta_profile_data(ctx):
    """{modality: dict(k, ratio, beta, rank, source)} with ratio = S_k^2 / S_1^2 (beta_k = beta (1 - ratio))."""
    out = {}
    for modality in MODALITIES:
        beta = ctx.beta.get(modality)
        prof = (ctx.sidecar.get("beta_profile") or {}).get(modality)
        if prof and beta:  # beta_k / beta = 1 - S_k^2 / S_1^2 is recoverable only for beta > 0
            k = np.asarray(prof["index"], dtype=float) + 1.0
            ratio = 1.0 - np.asarray(prof["value"], dtype=float) / beta
            out[modality] = dict(k=k, ratio=ratio, beta=float(beta), rank=int(prof["rank"]), source="sidecar")
            continue
        ratio = estimate_ratio(ctx, modality)
        if ratio is not None:
            out[modality] = dict(
                k=np.arange(1, len(ratio) + 1, dtype=float), ratio=ratio,
                beta=float(beta) if beta is not None else 1.0, rank=len(ratio), source="sample estimate",
            )
    return out


def draw_beta(ctx):
    data = beta_profile_data(ctx)
    if not data:
        note("skip beta: no beta_profile in the sidecar and no raw features to estimate it from")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("none")
    ax = axes[0]
    style_axis(ax, "both")
    for modality, d in data.items():
        color = MOD_COLORS[modality]
        label = f"{modality}: beta = {d['beta']:g}, r = {d['rank']}" + (
            "" if d["source"] == "sidecar" else " (item-sample estimate)")
        ax.plot(d["k"], d["beta"] * (1.0 - d["ratio"]), marker="o", markersize=4.5, color=color,
                linewidth=2.0, label=label)
        for b in BETA_GRID:
            if abs(b - d["beta"]) > 1e-9:
                ax.plot(d["k"], b * (1.0 - d["ratio"]), color=color, linewidth=0.8, linestyle=":", alpha=0.45)
        ax.axvline(d["rank"], color=color, linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("content direction k (1 = leading)", color=TEXT_DARK, fontweight="bold")
    ax.set_ylabel(r"$\beta_k = \beta\,(1 - S_k^2 / S_1^2)$", color=TEXT_DARK, fontweight="bold")
    ax.legend(frameon=False, fontsize=10, labelcolor=TEXT_DARK, loc="lower right")
    title_axis(ax, "OC-BASA per-direction blend weight (dotted: other beta of the grid; dashed: rank r)")
    ax = axes[1]
    style_axis(ax, "both")
    for modality, d in data.items():
        ax.plot(d["k"], np.maximum(d["ratio"], 1e-6), marker="o", markersize=4.5, color=MOD_COLORS[modality], linewidth=2.0,
                label=modality)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("content direction k (1 = leading)", color=TEXT_DARK, fontweight="bold")
    ax.set_ylabel(r"$S_k^2 / S_1^2$", color=TEXT_DARK, fontweight="bold")
    ax.legend(frameon=False, fontsize=10, labelcolor=TEXT_DARK)
    title_axis(ax, "Content energy per direction: behaviour enters where it is small")
    fig.suptitle(
        f"OC-BASA beta_k profile ({ctx.dataset}): the leading content direction is kept exactly (beta_1 = 0), "
        "weak directions get the full beta",
        fontsize=14, color=TEXT_DARK, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_figure(fig, ctx.out_dir / f"{ctx.dataset}_ocbasa_beta_profile{ctx.args.name_suffix}.png")


# ---------------------------------------------------------------------------
# Figure: Freq-SAPF gate alpha(f)
# ---------------------------------------------------------------------------
def load_gate_history(path, dataset):
    """[(model, alpha, omega)] of the learned gate of CRAFT runs on `dataset` (benchmark_history.json)."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for r in records if isinstance(records, list) else []:
        if str(r.get("dataset", "")).lower() == dataset and r.get("omega") is not None:
            out.append((str(r.get("model", "?")), r.get("alpha"), float(r["omega"])))
    return out


def draw_alpha(ctx):
    a = ctx.args
    b0 = inv_softplus(a.gate_alpha)
    f = np.logspace(0, math.log10(max(1e4, float(ctx.degree.max()) if ctx.degree is not None else 1e4)), 400)

    curves = [("omega = 0 (single alpha, 'sapf' gate)", b0, 0.0, "#374151", "-", 2.2)]
    palette = ["#2563EB", "#F59E0B", "#DB2777", "#059669", "#7C3AED"]
    for i, w in enumerate(a.omega):
        if w != 0:
            curves.append((f"omega = {w:g} (illustrative)", b0, w, palette[i % len(palette)], "--", 1.6))
    learned = []
    if a.learned_omega:
        learned = [("CLI", a.gate_alpha, w) for w in a.learned_omega]
    else:
        learned = [(m, al if al is not None else a.gate_alpha, w) for m, al, w in load_gate_history(a.history, ctx.dataset)]
    if not learned:
        note("  alpha: no learned gate (no omega in the history file / --learned-omega); drawing illustrative curves only")
    mean_curve = None
    if learned:
        mw = float(np.mean([w for _, _, w in learned]))
        mb = float(np.mean([inv_softplus(max(al, 1e-6)) for _, al, _ in learned]))
        label = (f"learned (mean of {len(learned)} runs): omega = {mw:+.2f}" if len(learned) > 1
                 else f"learned: omega = {mw:+.2f}")
        mean_curve = (label, mb, mw)

    degree = ctx.degree
    two = degree is not None
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(17 if two else 10, 6.5), squeeze=False)
    fig.patch.set_facecolor("none")
    ax = axes[0, 0]
    style_axis(ax, "both")
    ax.axvspan(1, FREQ_REF, color="#F59E0B", alpha=0.08, label="tail items (f < 30)")
    ax.axvspan(FREQ_REF, f.max(), color="#2563EB", alpha=0.05, label="head items (f >= 30)")
    ax.axvline(FREQ_REF, color=GRID_COLOR, linewidth=1.0, linestyle="-.")
    for _, al, w in learned[:20]:
        ax.plot(f, alpha_of(f, inv_softplus(max(al, 1e-6)), w), color="#059669", linewidth=0.7, alpha=0.3)
    for label, b, w, color, ls, lw in curves:
        ax.plot(f, alpha_of(f, b, w), color=color, linestyle=ls, linewidth=lw, label=label)
    if mean_curve:
        ax.plot(f, alpha_of(f, mean_curve[1], mean_curve[2]), color="#059669", linewidth=2.6, label=mean_curve[0])
    ax.set_xscale("log")
    ax.set_xlabel("item train degree f", color=TEXT_DARK, fontweight="bold")
    ax.set_ylabel(r"$\alpha(f) = \mathrm{softplus}(b + \omega\,\phi(f))$", color=TEXT_DARK, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_DARK, loc="best")
    title_axis(ax, r"Freq-SAPF gate: $\phi = \mathrm{clip}(\log 30 - \log\max(f,1), \pm\log 30)$, "
               f"alpha(30) = {a.gate_alpha:g}", 11)

    if two:
        ax = axes[0, 1]
        style_axis(ax, "y")
        tail = degree < FREQ_REF
        groups = [(label, b, w, color) for label, b, w, color, _, _ in curves]
        if mean_curve:
            groups.append((mean_curve[0], mean_curve[1], mean_curve[2], "#059669"))
        width = 0.8 / len(groups)
        for gi, (label, b, w, color) in enumerate(groups):
            vals = [
                float(alpha_of(degree[m], b, w).mean()) if m.any() else float("nan")
                for m in (tail, ~tail)
            ]
            bars = ax.bar(np.arange(2) - 0.4 + width * (gi + 0.5), vals, width=width * 0.92, color=color,
                          alpha=0.9, edgecolor="white", label=label)
            for rect, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=7.5, color=TEXT_DARK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"tail (f < 30), {int(tail.sum()):,} items",
                            f"head (f >= 30), {int((~tail).sum()):,} items"], color=TEXT_DARK)
        ax.set_ylabel("mean alpha_i over items", color=TEXT_DARK, fontweight="bold")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_DARK, loc="upper right")
        title_axis(ax, f"Tail vs head alpha on the real {ctx.dataset} train degrees", 11)
    fig.suptitle(
        "Freq-SAPF: omega > 0 lets the temporal collective-EASE prior count more for tail items",
        fontsize=14, color=TEXT_DARK, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save_figure(fig, ctx.out_dir / f"{ctx.dataset}_freqsapf_alpha_curve{ctx.args.name_suffix}.png")


# ---------------------------------------------------------------------------
# Figure: shared behavioural item sphere (clusters of the frozen prior / PPMI)
# ---------------------------------------------------------------------------
def weighted_category_purity(labels, categories):
    if not len(categories) or all(c == "Unknown" for c in categories):
        return 0.0
    values, cats = np.asarray(labels), np.asarray(categories)
    correct = total = 0
    for cluster in np.unique(values):
        subset = cats[values == cluster]
        if len(subset):
            correct += Counter(subset.tolist()).most_common(1)[0][1]
            total += len(subset)
    return correct / total if total else 0.0


def cluster_sweep(X, categories, sizes, seed, force_k=None):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    rows, results = [], {}
    for k in sizes:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        sil = silhouette_score(X, labels, metric="cosine")
        counts = Counter(labels.tolist())
        tiny = sum(1 for count in counts.values() if count < len(X) / (4 * k))
        purity = weighted_category_purity(labels, categories)
        rows.append({"k": k, "silhouette": sil, "category_purity": purity, "tiny_clusters": tiny})
        results[k] = (sil, purity, tiny)
    if not results:
        return rows, None
    best_sil = max(r[0] for r in results.values())
    candidates = [k for k, r in results.items() if r[0] >= best_sil - 0.01]
    chosen = (
        force_k if force_k in results
        else max(candidates, key=lambda k: (results[k][1], -results[k][2], results[k][0], -k))
    )
    for row in rows:
        row["selected"] = row["k"] == chosen
    return rows, chosen


def polish_keywords(terms):
    return [t for t in terms if not any(t != o and t in o for o in terms)]


def title_keywords(titles, labels, n_clusters, top_n=4):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    extra_stop = {
        "women", "woman", "men", "man", "unisex", "pack", "set", "size",
        "color", "new", "fashion", "adult", "style", "piece", "pair",
    }
    stop_words = sorted(set(ENGLISH_STOP_WORDS) | extra_stop)
    result = {c: [] for c in range(n_clusters)}
    scores_result = {c: [] for c in range(n_clusters)}
    documents = [str(t) for t in titles]
    if not any(documents):
        return result, scores_result
    try:
        vectorizer = TfidfVectorizer(
            stop_words=stop_words, ngram_range=(1, 2), min_df=2, max_features=12000,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        )
        matrix = vectorizer.fit_transform(documents)
    except ValueError:
        return result, scores_result
    terms = np.asarray(vectorizer.get_feature_names_out())
    for cluster in range(n_clusters):
        ids = np.flatnonzero(labels == cluster)
        if not len(ids):
            continue
        scores = np.asarray(matrix[ids].mean(axis=0)).ravel()
        top = np.argsort(-scores)[:top_n]
        keep = [i for i in top if scores[i] > 0]
        result[cluster] = [terms[i] for i in keep]
        scores_result[cluster] = [float(scores[i]) for i in keep]
    return result, scores_result


def representative_items(indices, X, degree, internal_mass, asins, meta, centroid, n=3):
    from scipy.stats import rankdata

    if not len(indices):
        return "-", "-"
    distances = np.linalg.norm(X[indices] - centroid, axis=1)
    scores = (
        rankdata(np.log1p(internal_mass[indices])) + rankdata(np.log1p(degree[indices])) + rankdata(-distances)
    )
    top = np.asarray(indices)[np.argsort(-scores)[:n]]
    asin_list, title_list = [], []
    for item in top:
        asin = asins[int(item)]
        asin_list.append(asin)
        text = title_for(int(item), asin, meta)
        title_list.append(text if len(text) <= 40 else text[:37] + "...")
    return "; ".join(asin_list), "; ".join(title_list)


def cluster_profiles(X, labels, sim, degree, ratings, item_ids, asins, meta, n_clusters):
    rows = []
    sim = sp.csr_matrix(sim)
    indicator = sp.csr_matrix(
        (np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), n_clusters)
    )
    pair_mass = (indicator.T @ sim @ indicator).toarray()
    internal_mass = np.zeros(len(labels), dtype=np.float64)
    for cluster in range(n_clusters):
        ids = np.flatnonzero(labels == cluster)
        if len(ids):
            internal_mass[ids] = np.asarray(sim[ids][:, ids].sum(axis=1)).ravel()
    fallback = X.mean(axis=0)
    centroids = np.vstack(
        [X[labels == c].mean(axis=0) if np.any(labels == c) else fallback for c in range(n_clusters)]
    )
    local_asins = {j: asins[int(item_ids[j])] for j in range(len(item_ids))}
    titles = [meta.get(local_asins[j], {}).get("title", "") for j in range(len(item_ids))]
    keywords_by_cluster, keyword_scores_by_cluster = title_keywords(titles, labels, n_clusters, top_n=8)

    for cluster in range(n_clusters):
        ids = np.flatnonzero(labels == cluster)
        recs = [meta.get(local_asins[int(i)], {}) for i in ids]

        def dominant(key, default="Unknown"):
            counts = Counter(r.get(key, default) for r in recs)
            return counts.most_common(1)[0][0] if counts else default

        brand_counts = Counter(r.get("brand", "") for r in recs if r.get("brand"))
        dominant_category = dominant("category")
        dominant_subcategory = dominant("subcategory")
        dominant_top_category = dominant("top_category")
        dominant_brand = brand_counts.most_common(1)[0][0] if brand_counts else "-"
        keywords = keywords_by_cluster.get(cluster, [])
        keyword_scores = keyword_scores_by_cluster.get(cluster, [])
        item_type = ", ".join(polish_keywords(keywords)[:3])
        context = dominant_subcategory
        if context == "Unknown" or len(context) > 20:
            context = dominant_category
        if context == "Unknown" or len(context) > 20:
            context = ""
        label = f"{context}: {item_type}" if item_type and context else (item_type or context or "Unlabeled")
        rep_asins, rep_titles = representative_items(
            ids, X, degree, internal_mass, local_asins, meta, centroids[cluster]
        )
        partner = int(np.argmax(np.where(np.arange(n_clusters) == cluster, -np.inf, pair_mass[cluster])))
        outbound = pair_mass[cluster].sum()
        within_share = pair_mass[cluster, cluster] / outbound if outbound > 0 else 0.0
        rows.append(
            {
                "cluster": cluster,
                "top_category": dominant_top_category,
                "dominant_category": dominant_category,
                "dominant_subcategory": dominant_subcategory,
                "dominant_brand": dominant_brand,
                "behavior_label": label,
                "keywords": "; ".join(keywords),
                "keyword_scores": "; ".join(f"{s:.5f}" for s in keyword_scores),
                "top_terms": " | ".join(keywords[:8]),
                "top_term_scores": " | ".join(f"{s:.5f}" for s in keyword_scores[:8]),
                "representative_asins": rep_asins,
                "representative_titles": rep_titles,
                "item_count": int(len(ids)),
                "sample_count": int(len(ids)),
                "median_train_degree": float(np.median(degree[ids])) if len(ids) else 0.0,
                "tail_share": float(np.mean(degree[ids] <= 5)) if len(ids) else 0.0,
                "mean_rating": float(np.mean(ratings[ids])) if len(ids) else 0.0,
                "partner_cluster": partner if outbound > 0 else -1,
                "within_relation_share": float(within_share),
            }
        )
    return rows, pair_mass


CLUSTER_FIELDS = [
    "cluster", "top_category", "dominant_category", "dominant_subcategory", "dominant_brand",
    "behavior_label", "keywords", "keyword_scores", "top_terms", "top_term_scores",
    "representative_asins", "representative_titles", "item_count", "sample_count",
    "median_train_degree", "tail_share", "mean_rating", "partner_cluster", "within_relation_share",
]


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def draw_shared_figure(ctx, space, X, coords, labels, pair_mass, rows, sweep_rows, chosen_k):
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Ellipse
    from sklearn.manifold import MDS

    args = ctx.args
    fig = plt.figure(figsize=(22, 12))
    fig.patch.set_facecolor("none")
    gs = GridSpec(2, 2, width_ratios=[1.2, 1.2], wspace=0.24, hspace=0.3)
    ax_scatter = fig.add_subplot(gs[:, 0])
    ax_words = fig.add_subplot(gs[0, 1])
    ax_table = fig.add_subplot(gs[1, 1])
    for ax in [ax_scatter, ax_words, ax_table]:
        ax.set_facecolor("none")

    cmap = plt.get_cmap("tab20")
    maximums = np.maximum(pair_mass.max(axis=1, keepdims=True), 1e-12)
    distance = 1.0 - pair_mass / maximums
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    centers = MDS(
        n_components=2, metric="precomputed", init="random", random_state=args.seed,
        normalized_stress="auto",
    ).fit_transform(distance)
    centers -= centers.mean(axis=0)
    radius = float(np.max(np.linalg.norm(centers, axis=1))) or 1.0
    centers *= 6.0 / radius

    layout = np.zeros_like(coords)
    sizes = np.array([np.sum(labels == c) for c in range(chosen_k)], dtype=float)
    mean_size = sizes.mean() if len(sizes) else 1.0
    for cluster in range(chosen_k):
        ids = np.flatnonzero(labels == cluster)
        if not len(ids):
            continue
        offsets = coords[ids] - coords[ids].mean(axis=0)
        spread = np.percentile(np.linalg.norm(offsets, axis=1), 85) or 1.0
        cluster_radius = 0.55 + 0.35 * math.sqrt(len(ids) / mean_size)
        layout[ids] = centers[cluster] + offsets / spread * cluster_radius

    ax_scatter.scatter(layout[:, 0], layout[:, 1], c=labels % 20, cmap=cmap, vmin=0, vmax=19, s=18,
                       alpha=0.88, edgecolors="white", linewidths=0.15)
    for cluster in range(chosen_k):
        ids = np.flatnonzero(labels == cluster)
        if not len(ids):
            continue
        points = layout[ids]
        if len(ids) > 2:
            vals, vecs = np.linalg.eigh(np.cov(points.T))
            order = np.argsort(vals)[::-1]
            vals, vecs = vals[order], vecs[:, order]
            angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
            width = 2.0 * math.sqrt(max(vals[0], 1e-6)) * 2.2
            height = 2.0 * math.sqrt(max(vals[1], 1e-6)) * 2.2
        else:
            angle, width, height = 0.0, 1.0, 1.0
        edge = cmap((cluster % 20) / 19.0)
        ax_scatter.add_patch(
            Ellipse(centers[cluster], width=width, height=height, angle=angle, fill=False,
                    edgecolor=edge, linewidth=1.8, alpha=0.95)
        )
        label = str(rows[cluster]["behavior_label"])
        label = label if len(label) <= 38 else label[:35] + "..."
        ax_scatter.text(
            centers[cluster, 0], centers[cluster, 1], f"C{cluster}\n{label}", fontsize=6.8, ha="center",
            va="center", color=TEXT_DARK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=edge, alpha=0.92, linewidth=1.0),
        )
    ax_scatter.set_aspect("equal")
    ax_scatter.set_xlim(layout[:, 0].min() - 1.5, layout[:, 0].max() + 1.5)
    ax_scatter.set_ylim(layout[:, 1].min() - 1.5, layout[:, 1].max() + 1.5)
    title_axis(ax_scatter, f"Cluster-centric item types ({space}) - local geometry preserved within each community", 13)
    ax_scatter.axis("off")

    top_n = 5
    y = np.arange(chosen_k)
    bar_height = 0.8 / top_n
    for rank in range(top_n):
        widths, labels_text = [], []
        for row in rows:
            terms = [t for t in str(row.get("keywords", "")).split("; ") if t]
            scores = [float(s) for s in str(row.get("keyword_scores", "")).split("; ") if s]
            widths.append(scores[rank] if rank < len(terms) and rank < len(scores) else 0.0)
            labels_text.append(terms[rank] if rank < len(terms) else "")
        ypos = y - 0.4 + bar_height / 2 + rank * bar_height
        color = plt.get_cmap("turbo")(0.15 + 0.75 * rank / max(top_n - 1, 1))
        bars = ax_words.barh(ypos, widths, height=bar_height * 0.92, color=color, alpha=0.95,
                             edgecolor="white", linewidth=0.3)
        for rect, text in zip(bars, labels_text):
            if rect.get_width() > 0 and text:
                ax_words.text(rect.get_width() + 0.001, rect.get_y() + rect.get_height() / 2, text,
                              va="center", ha="left", fontsize=6.6, color=TEXT_DARK, fontweight="normal")
    ax_words.set_yticks(y)
    ax_words.set_yticklabels([f"C{row['cluster']}" for row in rows], fontsize=8, color=TEXT_DARK, fontweight="bold")
    ax_words.invert_yaxis()
    ax_words.set_xlabel("Mean TF-IDF score in cluster titles", color=TEXT_DARK, fontweight="bold")
    title_axis(ax_words, "Top title words per cluster")
    style_axis(ax_words, "x")

    cell_text = []
    for row in rows:
        behavior = (
            f"med deg {row['median_train_degree']:.0f} | tail {row['tail_share'] * 100:.0f}% | "
            f"partner {row['partner_cluster']} | within {row['within_relation_share'] * 100:.0f}%"
        )
        top_terms = ", ".join([t for t in str(row.get("keywords", "")).split("; ") if t][:5])
        cell_text.append([str(row["cluster"]), str(row["behavior_label"])[:30], top_terms[:44], behavior])
    table = ax_table.table(
        cellText=cell_text, colLabels=["k", "Item type label", "Top title words", "Behavior"],
        cellLoc="left", colLoc="left", loc="center", colWidths=[0.05, 0.27, 0.34, 0.34],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    table.scale(1.0, 1.25)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID_COLOR)
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor("#DBEAFE")
            cell.set_alpha(0.95)
            cell.set_text_props(weight="bold", color=TEXT_DARK)
        else:
            cell.set_facecolor("#FFFFFF")
            cell.set_alpha(0.72)
            cell.set_text_props(color=TEXT_DARK)
    ax_table.axis("off")
    title_axis(ax_table, f"Cluster profiles (k={chosen_k}, sampled items)")

    learned = ctx.k_learned
    sweep_text = "  ".join(
        f"k={r['k']}{'(learned)' if r['k'] == learned else ''}: sil={r['silhouette']:.3f}, "
        f"purity={r['category_purity']:.3f}{' *' if r['selected'] else ''}"
        for r in sweep_rows
    )
    source_name = "frozen CRAFT temporal collective-EASE prior" if space == "prior" else "train-only PPMI co-consumption"
    fig.suptitle(f"Shared behavioral item sphere from {source_name}\n" + sweep_text,
                 fontsize=14, color=TEXT_DARK, fontweight="bold", y=0.995)
    suffix = args.name_suffix + ("" if space == "prior" else f"_{space}")
    return save_figure(fig, ctx.out_dir / f"{ctx.dataset}_shared_item_sphere{suffix}.png")


def draw_shared(ctx):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    args = ctx.args
    if ctx.R is None:
        note("skip shared: needs the .inter file")
        return None
    idx, _, asins = ctx.sample
    degree, ratings = ctx.degree, ctx.ratings
    space = args.space
    sim = None
    if space == "prior":
        prior_path = Path(args.prior_file) if args.prior_file else discover_prior(ctx.dir, ctx.sidecar)
        if prior_path is None or not prior_path.exists():
            note("  no craft/prior/craft_W_*.npy prior found (pass --prior-file); falling back to the train PPMI")
            space = "ppmi"
        else:
            W = np.load(prior_path, mmap_mode="r")
            if W.shape[0] != ctx.n_items:
                note(f"  {prior_path.name}: shape {W.shape} does not match {ctx.n_items} items; using the train PPMI")
                space = "ppmi"
            else:
                sub = np.asarray(W[np.ix_(idx, idx)], dtype=np.float32)
                sim = (np.maximum(sub, 0) + np.maximum(sub.T, 0)) / 2  # EASE weights W_ij > 0: related items
                np.fill_diagonal(sim, 0)
                sim = sp.csr_matrix(sim)
    if space == "ppmi":
        sim = ctx.ppmi[idx][:, idx].tocsr()
    if sim.nnz == 0 or sim.shape[0] < 20:
        note("skip shared: the sampled similarity block is empty or too small")
        return None
    local_asins = {j: asins[int(item)] for j, item in enumerate(idx)}
    meta = ctx.meta
    svd = TruncatedSVD(n_components=min(args.svd_dim, sim.shape[0] - 1), random_state=args.seed)
    X = normalize(svd.fit_transform(sim))
    categories = [meta.get(local_asins[j], {}).get("category", "Unknown") for j in range(len(idx))]
    sizes = sorted({k for k in list(args.clusters) + ([ctx.k_learned] if ctx.k_learned and ctx.k_learned > 1 else [])
                    if 2 <= k < len(idx)})
    sweep_rows, chosen_k = cluster_sweep(X, categories, sizes, args.seed, args.force_k)
    if chosen_k is None:
        note("skip shared: no usable cluster count")
        return None
    note("cluster sweep:")
    for row in sweep_rows:
        note(f"  k={row['k']:2d} sil={row['silhouette']:.4f} purity={row['category_purity']:.4f} "
             f"tiny={row['tiny_clusters']}" + ("  selected" if row["selected"] else ""))
    labels = KMeans(n_clusters=chosen_k, n_init=10, random_state=args.seed).fit_predict(X)
    rows, pair_mass = cluster_profiles(X, labels, sim, degree[idx], ratings[idx], idx, asins, meta, chosen_k)
    coords, _ = project_sphere(X, args.seed, args.perplexity)
    out = draw_shared_figure(ctx, space, X, coords, labels, pair_mass, rows, sweep_rows, chosen_k)
    suffix = (f"_k{args.force_k}" if args.force_k else "") + ("" if space == "prior" else f"_{space}")
    write_csv(ctx.out_dir / f"{ctx.dataset}_cluster_summary{suffix}.csv", rows, CLUSTER_FIELDS)
    write_csv(ctx.out_dir / f"{ctx.dataset}_cluster_sweep{suffix}.csv", sweep_rows,
              ["k", "silhouette", "category_purity", "tiny_clusters", "selected"])
    return out


# ---------------------------------------------------------------------------
# Figure: 3D globes + alignment metrics (opt-in)
# ---------------------------------------------------------------------------
def sphere_embed(Y, seed):
    from sklearn.decomposition import TruncatedSVD

    P = TruncatedSVD(n_components=3, random_state=seed).fit_transform(Y)
    return P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)


def slerp(a, b, t):
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        P = (1.0 - t)[:, None] * a + t[:, None] * b
    else:
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        P = (np.sin((1.0 - t) * theta) / sin_theta)[:, None] * a + (np.sin(t * theta) / sin_theta)[:, None] * b
    return P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)


def knn_overlap(A, B, k=10):
    sim_a = np.asarray(A @ A.T, dtype=np.float32)
    sim_b = np.asarray(B @ B.T, dtype=np.float32)
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)
    a_top = np.argpartition(-sim_a, k - 1, axis=1)[:, :k]
    b_top = np.argpartition(-sim_b, k - 1, axis=1)[:, :k]
    mask_a = np.zeros(sim_a.shape, dtype=bool)
    mask_b = np.zeros(sim_b.shape, dtype=bool)
    mask_a[np.arange(len(A))[:, None], a_top] = True
    mask_b[np.arange(len(B))[:, None], b_top] = True
    return float(np.mean(np.count_nonzero(mask_a & mask_b, axis=1)) / k)


def mean_intra_cos(Y, labels):
    total, count = 0.0, 0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n = len(idx)
        if n < 2:
            continue
        sub = np.asarray(Y[idx], dtype=np.float64)
        sim = sub @ sub.T
        total += float((sim.sum() - np.trace(sim)) / (n * (n - 1))) * n
        count += n
    return total / count if count else 0.0


def draw_globe(ax, pts, labels, seed, n_arcs=220):
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    U, V = np.meshgrid(u, v)
    ax.plot_wireframe(np.sin(V) * np.cos(U), np.sin(V) * np.sin(U), np.cos(V), color=GRID_COLOR,
                      linewidth=0.2, alpha=0.28)
    colors = np.asarray(labels, dtype=int) % 20
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=colors, cmap="tab20", vmin=0, vmax=19, s=9, alpha=0.8,
               edgecolors="none")
    centers = {}
    for c in np.unique(labels):
        cen = pts[labels == c].mean(axis=0)
        centers[c] = cen / np.maximum(np.linalg.norm(cen), 1e-12)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(pts), size=min(n_arcs, len(pts)), replace=False)
    t = np.linspace(0, 1, 9)
    palette = plt.get_cmap("tab20")
    for i in ids:
        curve = slerp(pts[i], centers[labels[i]], t)
        ax.plot(curve[:, 0], curve[:, 1], curve[:, 2], color=palette((colors[i]) / 19.0), linewidth=0.5, alpha=0.45)
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-1.08, 1.08)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def draw_align3d(ctx):
    from matplotlib.gridspec import GridSpec
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    args = ctx.args
    if ctx.R is None:
        note("skip align3d: needs the .inter file")
        return None
    idx = ctx.sample[0]
    directions, display = {}, {}
    for modality in MODALITIES:
        for state in ("raw", "ocbasa", "bapca"):
            Y = ctx.sphere(modality, state) if (state != "bapca" or ctx.feature_path(modality, "bapca").exists()) else None
            if Y is not None:
                directions[(modality, state)] = Y
                display[(modality, state)] = sphere_embed(Y, args.seed)
    mods = [m for m in MODALITIES if (m, "ocbasa") in directions]
    if not mods:
        note("skip align3d: no OC-BASA feature files")
        return None
    sim = ctx.ppmi[idx][:, idx].tocsr()
    if sim.nnz == 0:
        note("skip align3d: empty PPMI block")
        return None
    X_behavior = normalize(TruncatedSVD(n_components=min(128, sim.shape[0] - 1), random_state=args.seed).fit_transform(sim))
    labels_all, k = ctx.cluster_labels()
    if labels_all is not None and k > 1:
        labels, note_k = labels_all[idx], f"learned K = {k}"
    else:
        n_cl = min(args.align3d_clusters, len(idx) - 1)
        labels = KMeans(n_clusters=n_cl, n_init=10, random_state=args.seed).fit_predict(X_behavior)
        note_k = f"KMeans K = {n_cl} on the behaviour sphere"
    display["behavior"] = sphere_embed(X_behavior, args.seed)

    metrics = {}
    for m in mods:
        for state in ("raw", "ocbasa", "bapca"):
            Y = directions.get((m, state))
            if Y is not None:
                metrics[(m, state)] = {"ov": knn_overlap(Y, X_behavior), "intra": mean_intra_cos(Y, labels)}

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("none")
    gs = GridSpec(2, 3, wspace=0.05, hspace=0.12)
    slots = [(0, 0, "text", "raw"), (0, 1, "text", "ocbasa"), (1, 0, "image", "raw"), (1, 1, "image", "ocbasa")]
    for row, col, m, state in slots:
        if (m, state) not in directions:
            continue
        ax = fig.add_subplot(gs[row, col], projection="3d")
        ax.set_facecolor("none")
        draw_globe(ax, display[(m, state)], labels, args.seed)
        ax.set_title(f"{m.capitalize()} - {'raw directions' if state == 'raw' else 'OC-BASA aligned'}",
                     fontsize=12, color=TEXT_DARK, fontweight="bold", pad=-2)
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    ax.set_facecolor("none")
    draw_globe(ax, display["behavior"], labels, args.seed)
    ax.set_title("Behavior (train-only PPMI) reference", fontsize=12, color=TEXT_DARK, fontweight="bold", pad=-2)

    ax_met = fig.add_subplot(gs[1, 2])
    style_axis(ax_met, "x")
    cats, keys = [], []
    for key, name in (("ov", "kNN overlap"), ("intra", "intra cos")):
        for m in mods:
            cats.append(f"{m.capitalize()}\n{name}")
            keys.append((m, key))
    states = [s for s in ("raw", "ocbasa", "bapca") if any((m, s) in metrics for m in mods)]
    y = np.arange(len(cats))
    h = 0.8 / len(states)
    top = 0.0
    for si, state in enumerate(states):
        vals = [metrics.get((m, state), {}).get(key, float("nan")) for m, key in keys]
        pos = y - 0.4 + h * (si + 0.5)
        ax_met.barh(pos, vals, height=h * 0.92, color=STATE_COLORS[state], label=STATE_LABELS[state])
        for p, v in zip(pos, vals):
            if np.isfinite(v):
                top = max(top, v)
                ax_met.text(v, p, f" {v:.3f}", va="center", fontsize=8, color=TEXT_DARK)
    ax_met.set_yticks(y)
    ax_met.set_yticklabels(cats, fontsize=9, color=TEXT_DARK)
    ax_met.invert_yaxis()
    ax_met.set_xlim(0, max(top, 1e-3) * 1.3)
    title_axis(ax_met, "Alignment to the behavior sphere")
    ax_met.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT_DARK)

    uniq = np.unique(labels)
    shown = uniq[:24]
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=plt.get_cmap("tab20")((int(c) % 20) / 19.0),
                   label=f"C{int(c)}", markersize=7)
        for c in shown
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(shown), 12), frameon=False, fontsize=8,
               labelcolor=TEXT_DARK, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "CRAFT OC-BASA: aligned item directions on the unit sphere "
        f"({note_k})\n3D positions are leading principal directions renormalized to S2; "
        "statistics use high-dimensional cosine",
        fontsize=15, color=TEXT_DARK, fontweight="bold", y=0.96,
    )
    fig.subplots_adjust(bottom=0.085, top=0.88)
    out = save_figure(fig, ctx.out_dir / f"{ctx.dataset}_ocbasa_align_3d{args.name_suffix}.png")
    note(json.dumps({f"{m}/{s}": v for (m, s), v in metrics.items()}, indent=2))
    return out


# ---------------------------------------------------------------------------
DRAWERS = {
    "spherical": draw_spherical,
    "shared": draw_shared,
    "clusters": draw_clusters,
    "beta": draw_beta,
    "alpha": draw_alpha,
    "align3d": draw_align3d,
}


def main(argv=None):
    args = parse_args(argv)
    load_libs()
    ctx = Context(args)
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    outputs, failed = [], False
    for name in args.figures:
        note(f"[{name}]")
        try:
            out = DRAWERS[name](ctx)
        except FileNotFoundError as err:
            note(f"skip {name}: {err}")
            continue
        except Exception as err:  # keep drawing the remaining figures
            note(f"skip {name}: {type(err).__name__}: {err}")
            failed = True
            continue
        if out is not None:
            outputs.append(out)
    for path in outputs:
        note(str(path))
    if not outputs:
        note("no figure was written")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
