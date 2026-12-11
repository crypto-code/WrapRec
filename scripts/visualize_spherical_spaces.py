#!/usr/bin/env python3
# coding: utf-8
"""Visualize existing BASA spherical directions and a shared behavioral item sphere."""

import argparse
import ast
import csv
import html
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.manifold import MDS, TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT = ROOT / "images" / "aligned_feature_exploration"
TEXT_DARK = "#111827"
TEXT_MUTED = "#374151"
GRID_COLOR = "#94A3B8"
BUCKET_COLORS = {0: "#F59E0B", 1: "#2563EB", 2: "#DB2777"}
BUCKET_NAMES = {0: "Tail <=5", 1: "Mid", 2: "Head top 20%"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="clothing")
    parser.add_argument("--metadata", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--sample-size", type=int, default=3500)
    parser.add_argument("--svd-dim", type=int, default=128)
    parser.add_argument("--space", choices=["ppmi", "prior"], default="prior")
    parser.add_argument("--prior-file", default=None)
    parser.add_argument("--perplexity", type=int, default=25)
    parser.add_argument("--clusters", type=int, nargs="+", default=[8, 12, 16, 20])
    parser.add_argument("--force-k", type=int, default=None)
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--figure1-only", action="store_true")
    parser.add_argument("--figure2-only", action="store_true")
    parser.add_argument("--figure3", action="store_true")
    return parser.parse_args()


def load_interactions(data_dir, dataset):
    path = data_dir / f"{dataset}.inter"
    df = pd.read_csv(path, sep="\t")
    n_users = int(df["userID"].max()) + 1
    n_items = int(df["itemID"].max()) + 1
    train = df[df["x_label"] == 0]
    rows = train["userID"].to_numpy(np.int64)
    cols = train["itemID"].to_numpy(np.int64)
    R = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(n_users, n_items),
    )
    degree = np.asarray(R.sum(axis=0)).ravel().astype(np.float64)
    ratings = (
        train.groupby("itemID")["rating"]
        .mean()
        .reindex(np.arange(n_items))
        .fillna(0.0)
        .to_numpy(np.float64)
    )
    return df, R, degree, ratings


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
        used = set(chosen)
        pool = np.array([i for i in range(len(degree)) if i not in used], dtype=int)
        if len(pool) < remaining:
            remaining = len(pool)
        chosen.extend(rng.choice(pool, size=remaining, replace=False).tolist())
    chosen = np.array(sorted(set(chosen)), dtype=int)
    rng.shuffle(chosen)
    return chosen[:size], q80


def degree_buckets(degree, q80):
    out = np.ones(len(degree), dtype=int)
    out[degree <= 5] = 0
    out[degree >= q80] = 2
    return out


def raw_mean(path, chunk=4096):
    arr = np.load(path, mmap_mode="r")
    total = np.zeros(arr.shape[1], dtype=np.float64)
    for start in range(0, len(arr), chunk):
        block = np.asarray(arr[start : start + chunk], dtype=np.float32)
        total += block.sum(axis=0, dtype=np.float64)
    return (total / len(arr)).astype(np.float32)


def aligned_sphere(path, mu, indices, chunk=512):
    arr = np.load(path, mmap_mode="r")
    out = np.empty((len(indices), arr.shape[1]), dtype=np.float32)
    for start in range(0, len(indices), chunk):
        stop = min(start + chunk, len(indices))
        block = np.asarray(arr[indices[start:stop]], dtype=np.float32)
        block -= mu
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        block /= np.maximum(norms, 1e-12)
        out[start:stop] = block
    return out


def load_asin_map(data_dir, dataset, indices):
    path = data_dir / "i_id_mapping.csv"
    df = pd.read_csv(path, sep="\t", dtype={"asin": str, "itemID": np.int64})
    lookup = dict(zip(df["itemID"].to_numpy(), df["asin"].astype(str).to_numpy()))
    return {int(i): lookup.get(int(i), str(i)) for i in indices}


def discover_metadata(data_dir):
    candidates = list(data_dir.glob("meta_*.json"))
    if not candidates:
        return None
    copies = [p for p in candidates if "copy" in p.name.lower()]
    if copies:
        return max(copies, key=lambda p: p.stat().st_size)
    return max(candidates, key=lambda p: p.stat().st_size)


def discover_prior(data_dir):
    candidates = list(data_dir.glob("sapf_W_*.npy"))
    return max(candidates, key=lambda p: p.stat().st_size) if candidates else None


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


def first_category(obj):
    category = obj.get("category")
    if isinstance(category, list) and category and isinstance(category[0], str):
        return category[0]
    categories = obj.get("categories")
    if isinstance(categories, list) and categories:
        first = categories[0]
        if isinstance(first, list) and first and isinstance(first[0], str):
            return first[0]
    return "Unknown"


def amazon_class(obj):
    categories = obj.get("categories")
    if isinstance(categories, list) and categories:
        first = categories[0]
        if isinstance(first, list) and len(first) > 1 and isinstance(first[1], str):
            return first[1]
        if isinstance(first, list) and first and isinstance(first[0], str):
            return first[0]
    category = obj.get("category")
    if isinstance(category, list) and len(category) > 1 and isinstance(category[1], str):
        return category[1]
    if isinstance(category, list) and category and isinstance(category[0], str):
        return category[0]
    return "Unknown"


def amazon_subclass(obj):
    categories = obj.get("categories")
    if isinstance(categories, list) and categories:
        first = categories[0]
        if isinstance(first, list) and len(first) > 2 and isinstance(first[2], str):
            return first[2]
    category = obj.get("category")
    if isinstance(category, list) and len(category) > 2 and isinstance(category[2], str):
        return category[2]
    return "Unknown"


def stream_metadata(path, wanted_asins):
    wanted = set(wanted_asins)
    found = {}
    if path is None:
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
                print(f"  metadata scan: {line_no:,} lines, {len(found):,} matched", flush=True)
    return found


def title_for(item, asin, meta):
    rec = meta.get(asin, {})
    return rec.get("title") or f"Item {item} / ASIN {asin}"


def choose_anchors(indices, asins, meta, degree, n=8):
    candidates = [int(i) for i in indices if asins.get(int(i)) in meta]
    candidates.sort(key=lambda i: degree[i], reverse=True)
    anchors = []
    seen = set()
    for i in candidates:
        category = meta[asins[i]]["category"]
        if category not in seen:
            anchors.append(i)
            seen.add(category)
            if len(anchors) >= n:
                break
    for i in candidates:
        if i not in anchors:
            anchors.append(i)
            if len(anchors) >= n:
                break
    return anchors


def project_sphere(X, seed, perplexity=30):
    pca_dim = min(50, X.shape[0] - 1, X.shape[1])
    z = PCA(n_components=pca_dim, svd_solver="randomized", random_state=seed).fit_transform(X)
    perplexity = min(perplexity, max(5, (len(X) - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(z)
    pca2 = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit_transform(X)
    return pca2, tsne


def annotate_points(ax, coords, anchors, positions, asins, meta, color=TEXT_DARK):
    for item in anchors:
        if item not in positions:
            continue
        j = positions[item]
        text = title_for(item, asins[item], meta)
        text = text if len(text) <= 34 else text[:31] + "..."
        ax.annotate(
            text,
            (coords[j, 0], coords[j, 1]),
            fontsize=7,
            color=color,
            xytext=(4, 4),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID_COLOR, alpha=0.88),
        )


def draw_figure1(args, sample_idx, buckets, degree, asins, meta, betas):
    data_dir = DATA_DIR / args.dataset
    modalities = []
    for modality, filename in [("text", "text_feat.npy"), ("image", "image_feat.npy")]:
        mu = raw_mean(data_dir / filename)
        aligned_path = data_dir / f"{modality}_feat_aligned.npy"
        modalities.append((modality, aligned_sphere(aligned_path, mu, sample_idx)))

    anchors = choose_anchors(sample_idx, asins, meta, degree, 8)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("none")
    for row, (modality, sphere) in enumerate(modalities):
        pca2, tsne2 = project_sphere(sphere, args.seed)
        positions = {int(item): j for j, item in enumerate(sample_idx)}
        for col, (coords, label) in enumerate(
            [(pca2, "PCA"), (tsne2, "t-SNE / cosine")]
        ):
            ax = axes[row, col]
            ax.set_facecolor("none")
            for bucket, color in BUCKET_COLORS.items():
                mask = buckets[sample_idx] == bucket
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=14,
                    c=color,
                    alpha=0.82,
                    edgecolors="white",
                    linewidths=0.15,
                )
            annotate_points(ax, coords, anchors, positions, asins, meta)
            ax.set_title(f"{modality.capitalize()} BASA sphere - {label}", fontsize=12, color=TEXT_DARK, fontweight="bold")
            ax.axis("off")
            for spine in ax.spines.values():
                spine.set_color(GRID_COLOR)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=color, label=BUCKET_NAMES[bucket], markersize=8)
        for bucket, color in BUCKET_COLORS.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=TEXT_DARK)
    fig.suptitle(
        "BASA spherical-direction spaces (per modality)\n"
        f"Clothing beta: text={betas.get('text', float('nan')):g}, image={betas.get('image', float('nan')):g}; "
        "axes are projections of the same unit-norm directions within each modality",
        fontsize=15,
        color=TEXT_DARK,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = Path(args.output_dir) / f"{args.dataset}_basa_spherical_space.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", transparent=True, facecolor="none")
    plt.close(fig)
    return out


def weighted_category_purity(labels, categories):
    if not categories or all(c == "Unknown" for c in categories):
        return 0.0
    correct = 0
    total = 0
    values = np.asarray(labels)
    cats = np.asarray(categories)
    for cluster in np.unique(values):
        subset = cats[values == cluster]
        if not len(subset):
            continue
        counts = Counter(subset.tolist())
        correct += counts.most_common(1)[0][1]
        total += len(subset)
    return correct / total if total else 0.0


def cluster_sweep(X, categories, sizes, seed, force_k=None):
    rows = []
    results = {}
    for k in sizes:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        sil = silhouette_score(X, labels, metric="cosine")
        counts = Counter(labels.tolist())
        tiny = sum(1 for count in counts.values() if count < len(X) / (4 * k))
        purity = weighted_category_purity(labels, categories)
        rows.append(
            {
                "k": k,
                "silhouette": sil,
                "category_purity": purity,
                "tiny_clusters": tiny,
            }
        )
        results[k] = (sil, purity, tiny)
    best_sil = max(r[0] for r in results.values())
    candidates = [k for k, r in results.items() if r[0] >= best_sil - 0.01]
    chosen = (
        force_k
        if force_k in results
        else max(candidates, key=lambda k: (results[k][1], -results[k][2], results[k][0], -k))
    )
    for row in rows:
        row["selected"] = row["k"] == chosen
    return rows, chosen


def polish_keywords(terms):
    kept = []
    for term in terms:
        if any(term != other and term in other for other in terms if other != term):
            continue
        kept.append(term)
    return kept


def title_keywords(titles, labels, n_clusters, top_n=4):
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
            stop_words=stop_words,
            ngram_range=(1, 2),
            min_df=2,
            max_features=12000,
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
    if not len(indices):
        return "-", "-"
    distances = np.linalg.norm(X[indices] - centroid, axis=1)
    scores = (
        rankdata(np.log1p(internal_mass[indices]))
        + rankdata(np.log1p(degree[indices]))
        + rankdata(-distances)
    )
    top = np.asarray(indices)[np.argsort(-scores)[:n]]
    asin_list = []
    title_list = []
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
        (np.ones(len(labels)), (np.arange(len(labels)), labels)),
        shape=(len(labels), n_clusters),
    )
    pair_mass = (indicator.T @ sim @ indicator).toarray()
    internal_mass = np.zeros(len(labels), dtype=np.float64)
    for cluster in range(n_clusters):
        ids = np.flatnonzero(labels == cluster)
        if len(ids):
            internal_mass[ids] = np.asarray(sim[ids][:, ids].sum(axis=1)).ravel()
    fallback = X.mean(axis=0)
    centroids = np.vstack([X[labels == c].mean(axis=0) if np.any(labels == c) else fallback for c in range(n_clusters)])
    local_asins = {j: asins[int(item_ids[j])] for j in range(len(item_ids))}
    titles = [meta.get(local_asins[j], {}).get("title", "") for j in range(len(item_ids))]
    keywords_by_cluster, keyword_scores_by_cluster = title_keywords(
        titles, labels, n_clusters, top_n=8
    )

    for cluster in range(n_clusters):
        ids = np.flatnonzero(labels == cluster)
        recs = [meta.get(local_asins[int(i)], {}) for i in ids]
        cat_counts = Counter(r.get("category", "Unknown") for r in recs)
        subcat_counts = Counter(r.get("subcategory", "Unknown") for r in recs)
        top_cat_counts = Counter(r.get("top_category", "Unknown") for r in recs)
        brand_counts = Counter(r.get("brand", "") for r in recs if r.get("brand"))
        dominant_category = cat_counts.most_common(1)[0][0] if cat_counts else "Unknown"
        dominant_subcategory = subcat_counts.most_common(1)[0][0] if subcat_counts else "Unknown"
        dominant_top_category = top_cat_counts.most_common(1)[0][0] if top_cat_counts else "Unknown"
        dominant_brand = brand_counts.most_common(1)[0][0] if brand_counts else "-"
        keywords = keywords_by_cluster.get(cluster, [])
        keyword_scores = keyword_scores_by_cluster.get(cluster, [])
        item_type = ", ".join(polish_keywords(keywords)[:3])
        context = dominant_subcategory
        if context == "Unknown" or len(context) > 20:
            context = dominant_category
        if context == "Unknown" or len(context) > 20:
            context = ""
        if item_type and context:
            label = f"{context}: {item_type}"
        elif item_type:
            label = item_type
        elif context:
            label = context
        else:
            label = "Unlabeled"
        rep_asins, rep_titles = representative_items(
            ids,
            X,
            degree,
            internal_mass,
            local_asins,
            meta,
            centroids[cluster],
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
                "keyword_scores": "; ".join(f"{score:.5f}" for score in keyword_scores),
                "top_terms": " | ".join(keywords[:8]),
                "top_term_scores": " | ".join(f"{score:.5f}" for score in keyword_scores[:8]),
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


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def draw_figure2(args, X, coords, labels, pair_mass, rows, sweep_rows, chosen_k, asins, meta):
    fig = plt.figure(figsize=(22, 12))
    fig.patch.set_facecolor("none")
    gs = GridSpec(2, 2, width_ratios=[1.2, 1.2], wspace=0.24, hspace=0.3)
    ax_scatter = fig.add_subplot(gs[:, 0])
    ax_words = fig.add_subplot(gs[0, 1])
    ax_table = fig.add_subplot(gs[1, 1])
    for ax in [ax_scatter, ax_words, ax_table]:
        ax.set_facecolor("none")

    sample_labels = labels
    cmap = plt.get_cmap("tab20")
    maximums = np.maximum(pair_mass.max(axis=1, keepdims=True), 1e-12)
    distance = 1.0 - pair_mass / maximums
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    centers = MDS(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=args.seed,
        normalized_stress="auto",
    ).fit_transform(distance)
    centers -= centers.mean(axis=0)
    radius = float(np.max(np.linalg.norm(centers, axis=1))) or 1.0
    centers *= 6.0 / radius

    layout = np.zeros_like(coords)
    sizes = np.array([np.sum(sample_labels == c) for c in range(chosen_k)], dtype=float)
    mean_size = sizes.mean() if len(sizes) else 1.0
    for cluster in range(chosen_k):
        ids = np.flatnonzero(sample_labels == cluster)
        if not len(ids):
            continue
        offsets = coords[ids] - coords[ids].mean(axis=0)
        spread = np.percentile(np.linalg.norm(offsets, axis=1), 85) or 1.0
        cluster_radius = 0.55 + 0.35 * math.sqrt(len(ids) / mean_size)
        offsets = offsets / spread * cluster_radius
        layout[ids] = centers[cluster] + offsets

    ax_scatter.scatter(
        layout[:, 0],
        layout[:, 1],
        c=sample_labels,
        cmap=cmap,
        s=18,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.15,
    )
    for cluster in range(chosen_k):
        ids = np.flatnonzero(sample_labels == cluster)
        if not len(ids):
            continue
        points = layout[ids]
        if len(ids) > 2:
            cov = np.cov(points.T)
            vals, vecs = np.linalg.eigh(cov)
            order = np.argsort(vals)[::-1]
            vals, vecs = vals[order], vecs[:, order]
            angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
            width = 2.0 * math.sqrt(max(vals[0], 1e-6)) * 2.2
            height = 2.0 * math.sqrt(max(vals[1], 1e-6)) * 2.2
        else:
            angle, width, height = 0.0, 1.0, 1.0
        edge = cmap(cluster / max(chosen_k - 1, 1))
        ellipse = Ellipse(
            centers[cluster],
            width=width,
            height=height,
            angle=angle,
            fill=False,
            edgecolor=edge,
            linewidth=1.8,
            alpha=0.95,
        )
        ax_scatter.add_patch(ellipse)
        label = str(rows[cluster]["behavior_label"])
        label = label if len(label) <= 38 else label[:35] + "..."
        ax_scatter.text(
            centers[cluster, 0],
            centers[cluster, 1],
            f"C{cluster}\n{label}",
            fontsize=6.8,
            ha="center",
            va="center",
            color=TEXT_DARK,
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=edge, alpha=0.92, linewidth=1.0),
        )
    ax_scatter.set_aspect("equal")
    ax_scatter.set_xlim(layout[:, 0].min() - 1.5, layout[:, 0].max() + 1.5)
    ax_scatter.set_ylim(layout[:, 1].min() - 1.5, layout[:, 1].max() + 1.5)
    ax_scatter.set_title(
        f"Cluster-centric item types ({args.space}) - local geometry preserved within each community",
        fontsize=13,
        color=TEXT_DARK,
        fontweight="bold",
    )
    ax_scatter.axis("off")

    top_n = 5
    y = np.arange(chosen_k)
    bar_height = 0.8 / top_n
    for rank in range(top_n):
        widths = []
        labels_text = []
        for row in rows:
            terms = [t for t in str(row.get("keywords", "")).split("; ") if t]
            scores = [float(s) for s in str(row.get("keyword_scores", "")).split("; ") if s]
            if rank < len(terms):
                widths.append(scores[rank] if rank < len(scores) else 0.0)
                labels_text.append(terms[rank])
            else:
                widths.append(0.0)
                labels_text.append("")
        ypos = y - 0.4 + bar_height / 2 + rank * bar_height
        color = plt.get_cmap("turbo")(0.15 + 0.75 * rank / max(top_n - 1, 1))
        bars = ax_words.barh(
            ypos, widths, height=bar_height * 0.92, color=color, alpha=0.95, edgecolor="white", linewidth=0.3
        )
        for rect, text in zip(bars, labels_text):
            width = rect.get_width()
            if width <= 0 or not text:
                continue
            ax_words.text(
                width + 0.001,
                rect.get_y() + rect.get_height() / 2,
                text,
                va="center",
                ha="left",
                fontsize=6.6,
                color=TEXT_DARK,
                fontweight="medium",
            )
    ax_words.set_yticks(y)
    ax_words.set_yticklabels([f"C{row['cluster']}" for row in rows], fontsize=8, color=TEXT_DARK, fontweight="bold")
    ax_words.invert_yaxis()
    ax_words.set_xlabel("Mean TF-IDF score in cluster titles", color=TEXT_DARK, fontweight="semibold")
    ax_words.set_title("Top title words per cluster", fontsize=12, color=TEXT_DARK, fontweight="bold")
    ax_words.grid(axis="x", color=GRID_COLOR, alpha=0.35, linewidth=0.8)
    ax_words.spines["top"].set_visible(False)
    ax_words.spines["right"].set_visible(False)
    ax_words.spines["left"].set_color(GRID_COLOR)
    ax_words.spines["bottom"].set_color(GRID_COLOR)
    ax_words.tick_params(colors=TEXT_DARK)

    cell_text = []
    for row in rows:
        behavior = (
            f"med deg {row['median_train_degree']:.0f} | tail {row['tail_share'] * 100:.0f}% | "
            f"partner {row['partner_cluster']} | within {row['within_relation_share'] * 100:.0f}%"
        )
        top_terms = ", ".join([t for t in str(row.get("keywords", "")).split("; ") if t][:5])
        cell_text.append(
            [
                str(row["cluster"]),
                str(row["behavior_label"])[:30],
                top_terms[:44],
                behavior,
            ]
        )
    table = ax_table.table(
        cellText=cell_text,
        colLabels=["k", "Item type label", "Top title words", "Behavior"],
        cellLoc="left",
        colLoc="left",
        loc="center",
        colWidths=[0.05, 0.27, 0.34, 0.34],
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
    ax_table.set_title(f"Cluster profiles (k={chosen_k}, sampled items)", fontsize=12, color=TEXT_DARK, fontweight="bold")

    sweep_text = "  ".join(
        f"k={r['k']}: sil={r['silhouette']:.3f}, purity={r['category_purity']:.3f}{' *' if r['selected'] else ''}"
        for r in sweep_rows
    )
    source_name = (
        "frozen SAPF prior relation" if args.space == "prior" else "train-only PPMI co-consumption"
    )
    fig.suptitle(
        f"Shared behavioral item sphere from {source_name}\n" + sweep_text,
        fontsize=14,
        color=TEXT_DARK,
        fontweight="bold",
        y=0.995,
    )
    suffix = args.name_suffix + ("" if args.space == "prior" else f"_{args.space}")
    out = Path(args.output_dir) / f"{args.dataset}_shared_item_sphere{suffix}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", transparent=True, facecolor="none")
    plt.close(fig)
    return out


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dataset = args.dataset.lower()
    dataset_dir = DATA_DIR / dataset

    _, R, degree, ratings = load_interactions(dataset_dir, dataset)
    sample_idx, q80 = stratified_sample(degree, args.sample_size, rng)
    asins = load_asin_map(dataset_dir, dataset, sample_idx)
    metadata_path = Path(args.metadata) if args.metadata else discover_metadata(dataset_dir)
    meta = stream_metadata(metadata_path, set(asins.values()))
    print(f"metadata matched {len(meta):,} / {len(asins):,} sampled ASINs", flush=True)

    if args.figure3:
        out = draw_figure3_sphere_align(args, sample_idx, n_clusters=12)
        print(out, flush=True)
        return

    outputs = []
    if not args.figure2_only:
        sidecar_path = dataset_dir / "aligned_features.json"
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else {}
        outputs.append(draw_figure1(args, sample_idx, degree_buckets(degree, q80), degree, asins, meta, sidecar.get("beta", {})))

    if not args.figure1_only:
        if args.space == "prior":
            prior_path = Path(args.prior_file) if args.prior_file else discover_prior(dataset_dir)
            if prior_path is None:
                raise SystemExit("No SAPF prior matrix found; pass --prior-file or use --space ppmi")
            W = np.load(prior_path, mmap_mode="r")
            sub = np.asarray(W[np.ix_(sample_idx, sample_idx)], dtype=np.float32)
            sim = (np.maximum(-sub, 0) + np.maximum(-sub.T, 0)) / 2
            np.fill_diagonal(sim, 0)
            sim = sp.csr_matrix(sim)
        else:
            M = build_ppmi(R)
            sim = M[sample_idx][:, sample_idx].tocsr()
        svd = TruncatedSVD(n_components=min(args.svd_dim, sim.shape[0] - 1), random_state=args.seed)
        X = normalize(svd.fit_transform(sim))
        local_asins = {j: asins[int(item)] for j, item in enumerate(sample_idx)}
        categories = [
            meta.get(local_asins[j], {}).get("category", "Unknown") for j in range(len(sample_idx))
        ]
        sweep_rows, chosen_k = cluster_sweep(X, categories, args.clusters, args.seed, args.force_k)
        print("cluster sweep:", flush=True)
        for row in sweep_rows:
            print(
                f"  k={row['k']:2d} sil={row['silhouette']:.4f} "
                f"purity={row['category_purity']:.4f} tiny={row['tiny_clusters']}"
                + ("  selected" if row["selected"] else ""),
                flush=True,
            )
        model = KMeans(n_clusters=chosen_k, n_init=10, random_state=args.seed)
        labels = model.fit_predict(X)
        rows, pair_mass = cluster_profiles(
            X,
            labels,
            sim,
            degree[sample_idx],
            ratings[sample_idx],
            sample_idx,
            asins,
            meta,
            chosen_k,
        )
        coords, _ = project_sphere(X, args.seed, args.perplexity)
        outputs.append(
            draw_figure2(
                args,
                X,
                coords,
                labels,
                pair_mass,
                rows,
                sweep_rows,
                chosen_k,
                local_asins,
                meta,
            )
        )
        suffix = (f"_k{args.force_k}" if args.force_k else "") + (
            "" if args.space == "prior" else f"_{args.space}"
        )
        write_csv(
            output_dir / f"{dataset}_cluster_summary{suffix}.csv",
            rows,
            [
                "cluster",
                "top_category",
                "dominant_category",
                "dominant_subcategory",
                "dominant_brand",
        "behavior_label",
        "keywords",
        "keyword_scores",
        "top_terms",
        "top_term_scores",
        "representative_asins",
        "representative_titles",

                "item_count",
                "sample_count",
                "median_train_degree",
                "tail_share",
                "mean_rating",
                "partner_cluster",
                "within_relation_share",
            ],
        )
        write_csv(
            output_dir / f"{dataset}_cluster_sweep{suffix}.csv",
            sweep_rows,
            ["k", "silhouette", "category_purity", "tiny_clusters", "selected"],
        )

    for path in outputs:
        print(path, flush=True)


def sphere_embed(Y, seed):
    P = TruncatedSVD(n_components=3, random_state=seed).fit_transform(Y)
    return P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)


def slerp(a, b, t):
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        P = (1.0 - t)[:, None] * a + t[:, None] * b
    else:
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        P = (np.sin((1.0 - t) * theta) / sin_theta)[:, None] * a + (
            np.sin(t * theta) / sin_theta
        )[:, None] * b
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
    total = 0.0
    count = 0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        n = len(idx)
        if n < 2:
            continue
        sub = np.asarray(Y[idx], dtype=np.float64)
        sim = sub @ sub.T
        total += float((sim.sum() - n) / (n * (n - 1))) * n
        count += n
    return total / count if count else 0.0


def draw_globe(ax, pts, labels, seed, n_arcs=220):
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 24)
    U, V = np.meshgrid(u, v)
    Xs = np.sin(V) * np.cos(U)
    Ys = np.sin(V) * np.sin(U)
    Zs = np.cos(V)
    ax.plot_wireframe(Xs, Ys, Zs, color=GRID_COLOR, linewidth=0.2, alpha=0.28)
    colors = np.asarray(labels, dtype=int)
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        c=colors,
        cmap="tab20",
        s=9,
        alpha=0.8,
        edgecolors="none",
    )
    centers = {}
    for c in np.unique(labels):
        sub = pts[labels == c]
        cen = sub.mean(axis=0)
        centers[c] = cen / np.maximum(np.linalg.norm(cen), 1e-12)
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(pts), size=min(n_arcs, len(pts)), replace=False)
    t = np.linspace(0, 1, 9)
    palette = plt.get_cmap("tab20")
    for i in ids:
        c = colors[i]
        curve = slerp(pts[i], centers[c], t)
        ax.plot(
            curve[:, 0],
            curve[:, 1],
            curve[:, 2],
            color=palette(c / 19.0),
            linewidth=0.5,
            alpha=0.45,
        )
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_zlim(-1.08, 1.08)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()


def draw_figure3_sphere_align(args, sample_idx, n_clusters=12):
    data_dir = DATA_DIR / args.dataset
    directions = {}
    display = {}
    for modality, filename in [("text", "text_feat.npy"), ("image", "image_feat.npy")]:
        mu = raw_mean(data_dir / filename)
        for state, path in [
            ("raw", filename),
            ("aligned", f"{modality}_feat_aligned.npy"),
        ]:
            Y = aligned_sphere(data_dir / path, mu, sample_idx)
            directions[(modality, state)] = Y
            display[(modality, state)] = sphere_embed(Y, args.seed)

    _, R, _, _ = load_interactions(data_dir, args.dataset)
    M = build_ppmi(R)
    sim = M[sample_idx][:, sample_idx].tocsr()
    svd = TruncatedSVD(
        n_components=min(128, sim.shape[0] - 1), random_state=args.seed
    )
    X_behavior = normalize(svd.fit_transform(sim))
    labels = KMeans(
        n_clusters=n_clusters, n_init=10, random_state=args.seed
    ).fit_predict(X_behavior)
    directions["behavior"] = X_behavior
    display["behavior"] = sphere_embed(X_behavior, args.seed)

    metrics = {}
    for modality in ("text", "image"):
        raw_Y = directions[(modality, "raw")]
        aligned_Y = directions[(modality, "aligned")]
        metrics[modality] = {
            "ov_raw": knn_overlap(raw_Y, X_behavior, k=10),
            "ov_aligned": knn_overlap(aligned_Y, X_behavior, k=10),
            "intra_raw": mean_intra_cos(raw_Y, labels),
            "intra_aligned": mean_intra_cos(aligned_Y, labels),
        }

    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("none")
    gs = GridSpec(2, 3, wspace=0.05, hspace=0.12)
    panels = [
        ((0, 0), ("text", "raw"), "Text - raw directions"),
        ((0, 1), ("text", "aligned"), "Text - BASA aligned"),
        ((0, 2), "behavior", "Behavior (train-only PPMI) reference"),
        ((1, 0), ("image", "raw"), "Image - raw directions"),
        ((1, 1), ("image", "aligned"), "Image - BASA aligned"),
    ]
    for (row, col), key, title in panels:
        ax = fig.add_subplot(gs[row, col], projection="3d")
        ax.set_facecolor("none")
        draw_globe(ax, display[key], labels, args.seed)
        ax.set_title(title, fontsize=12, color=TEXT_DARK, fontweight="bold", pad=-2)

    ax_met = fig.add_subplot(gs[1, 2])
    ax_met.set_facecolor("none")
    cats = [
        "Text\nkNN overlap",
        "Image\nkNN overlap",
        "Text\nintra cos",
        "Image\nintra cos",
    ]
    rvals = [
        metrics["text"]["ov_raw"],
        metrics["image"]["ov_raw"],
        metrics["text"]["intra_raw"],
        metrics["image"]["intra_raw"],
    ]
    avals = [
        metrics["text"]["ov_aligned"],
        metrics["image"]["ov_aligned"],
        metrics["text"]["intra_aligned"],
        metrics["image"]["intra_aligned"],
    ]
    y = np.arange(len(cats))
    h = 0.36
    ax_met.barh(y + h / 2, avals, height=h, color="#2563EB", label="aligned")
    ax_met.barh(y - h / 2, rvals, height=h, color="#F59E0B", label="raw")
    ax_met.set_yticks(y)
    ax_met.set_yticklabels(cats, fontsize=9, color=TEXT_DARK)
    ax_met.invert_yaxis()
    ax_met.set_xlim(0, max(max(rvals), max(avals)) * 1.3)
    ax_met.axvline(0, color=GRID_COLOR, linewidth=0.6)
    for i, (rv, av) in enumerate(zip(rvals, avals)):
        ax_met.text(rv, i - h / 2, f" {rv:.3f}", va="center", fontsize=8, color=TEXT_DARK)
        ax_met.text(av, i + h / 2, f" {av:.3f}", va="center", fontsize=8, color=TEXT_DARK)
    ax_met.set_title(
        "Alignment to the behavior sphere",
        fontsize=12,
        color=TEXT_DARK,
        fontweight="bold",
    )
    ax_met.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=TEXT_DARK)
    ax_met.tick_params(colors=TEXT_DARK)
    for spine in ax_met.spines.values():
        spine.set_color(GRID_COLOR)

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=plt.get_cmap("tab20")(c / 19.0),
            label=f"C{c + 1}",
            markersize=7,
        )
        for c in range(n_clusters)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=n_clusters,
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_DARK,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        "SphereAlign: aligned item directions on the unit sphere\n"
        "3D positions are leading principal directions renormalized to S2; "
        "statistics use high-dimensional cosine",
        fontsize=15,
        color=TEXT_DARK,
        fontweight="bold",
        y=0.96,
    )
    fig.subplots_adjust(bottom=0.085, top=0.88)
    out = Path(args.output_dir) / f"{args.dataset}_sphere_align_3d.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", transparent=True, facecolor="none")
    plt.close(fig)
    print(json.dumps(metrics, indent=2), flush=True)
    return out


if __name__ == "__main__":
    main()
