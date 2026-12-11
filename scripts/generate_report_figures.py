#!/usr/bin/env python3
# coding: utf-8
"""Generate report-derived PNG figures for the SphereAlign-MMRec diagrams."""

import argparse
import html
import math
import re
import statistics
import sys
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["BABY", "CLOTHING", "ELEC", "SPORTS"]
ALL_DATASETS = DATASETS + ["ALL"]
PALETTE = {
    "blue": "#2F7CBF",
    "green": "#00866A",
    "orange": "#CB860E",
    "purple": "#7A5195",
    "red": "#b85450",
    "gray": "#7D7D7D",
    "light_blue": "#9CC5E8",
    "light_green": "#9FD5C4",
    "light_orange": "#E8C68B",
}
SERIES_COLORS = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"]]
MODEL_PALETTE = [
    "#2F7CBF", "#00866A", "#CB860E", "#7A5195", "#b85450",
    "#2A9D8F", "#457B9D", "#F4A261", "#6A4C93", "#5C677D",
    "#1B998B", "#E76F51", "#8E7DBE", "#3D5A80", "#D1495B",
    "#00798C", "#A44A3F",
]
PANEL_COLORS = {
    "BABY": PALETTE["orange"],
    "CLOTHING": PALETTE["red"],
    "ELEC": PALETTE["blue"],
    "SPORTS": PALETTE["green"],
}
TEXT_DARK = "#2B2F36"
TEXT_MUTED = "#6B7280"
GRID_COLOR = "#D8DEE6"


class ReportTableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            attrs = dict(attrs)
            self._cell = {
                "tag": tag,
                "text": [],
                "rowspan": max(1, int(attrs.get("rowspan", 1))),
                "colspan": max(1, int(attrs.get("colspan", 1))),
            }
        elif tag == "br" and self._cell is not None:
            self._cell["text"].append(" ")

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["text"].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell["text"])).strip()
            self._row.append((text, self._cell["tag"], self._cell["rowspan"], self._cell["colspan"]))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None


def read_tables(path):
    parser = ReportTableParser()
    parser.feed(Path(path).read_text(encoding="utf-8"))
    return parser.tables


def body_rows(table):
    rows = []
    for row in table:
        if any(cell_tag == "th" for _, cell_tag, _, _ in row):
            continue
        cells = [html.unescape(text) for text, _, _, _ in row]
        if cells and any(cells):
            rows.append(cells)
    return rows


def dataset_of(text):
    value = str(text).upper()
    if value in ALL_DATASETS:
        return value
    match = re.search(r"\b(ALL|BABY|CLOTHING|ELEC|SPORTS)\b", value)
    return match.group(1) if match else None


def attach_dataset(rows, expected_width):
    out = []
    last_dataset = None
    for cells in rows:
        cells = list(cells)
        found = dataset_of(cells[0]) if cells else None
        if found in DATASETS:
            last_dataset = found
        elif last_dataset is not None and len(cells) == expected_width - 1:
            cells.insert(0, last_dataset)
        if len(cells) < expected_width:
            cells.extend([""] * (expected_width - len(cells)))
        out.append(cells[:expected_width])
    return out


def number(value):
    text = str(value).strip().replace(",", "").replace("-", "-")
    if not text or text == "-":
        return 0.0
    return float(text)


def percent(value):
    text = str(value).strip().replace("-", "-")
    if text.endswith("%"):
        return number(text[:-1])
    return number(text) * 100.0


def p_value(value):
    text = str(value).strip()
    match = re.search(r"<\s*([\d.eE+-]+)", text)
    if match:
        return float(match.group(1))
    return number(text)


def ci_bounds(value):
    text = str(value).replace("-", "-").replace(",", "")
    values = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)]
    if not values:
        return 0.0, 0.0
    return values[0], values[-1]


def ratio(value):
    values = [int(x) for x in re.findall(r"\d+", str(value))]
    if len(values) < 2:
        return 0, 0
    return values[0], values[1]


def parse_baseline(path):
    rows = attach_dataset(body_rows(read_tables(path)[0]), 11)
    return [
        {
            "dataset": r[0], "model": r[1],
            "r10": number(r[4]), "r20": number(r[5]), "r50": number(r[6]),
            "n10": number(r[7]), "n20": number(r[8]), "n50": number(r[9]),
            "status": r[10],
        }
        for r in rows
    ]


def parse_alignment(path):
    rows = attach_dataset(body_rows(read_tables(path)[0]), 13)
    return [
        {
            "dataset": r[0],
            "beta_text": number(r[1]), "beta_image": number(r[2]),
            "hybrid_raw": number(r[3]), "hybrid_aligned": number(r[4]), "hybrid_delta": percent(r[5]),
            "prior_ease": number(r[6]), "prior_raw": number(r[7]), "prior_aligned": number(r[8]),
            "prior_delta": percent(r[9]), "recipe": r[10],
            "prior_r20": number(r[11]), "prior_n20": number(r[12]),
        }
        for r in rows
    ]


def parse_aligned(path):
    tables = read_tables(path)
    runs = attach_dataset(body_rows(tables[0]), 11)
    runs = [
        {
            "dataset": r[0], "model": r[1],
            "r10": number(r[4]), "r20": number(r[5]), "r50": number(r[6]),
            "n10": number(r[7]), "n20": number(r[8]), "n50": number(r[9]),
            "status": r[10],
        }
        for r in runs
    ]
    comparison = attach_dataset(body_rows(tables[1]), 9)
    comparison = [
        {
            "dataset": r[0], "model": r[1],
            "r_raw": number(r[2]), "r_aligned": number(r[3]), "r_delta": percent(r[4]),
            "n_raw": number(r[5]), "n_aligned": number(r[6]), "n_delta": percent(r[7]),
            "alpha": number(r[8]),
        }
        for r in comparison
    ]
    return runs, comparison


def parse_significance(path):
    tables = read_tables(path)
    pair_rows = attach_dataset(body_rows(tables[0]), 15)
    pairs = []
    for r in pair_rows:
        low, high = ci_bounds(r[6])
        pairs.append({
            "dataset": dataset_of(r[0]) or r[0],
            "model": r[1],
            "r_delta": percent(r[5]),
            "ci_low": low,
            "ci_high": high,
            "p_holm": p_value(r[8]),
            "significant": "SIGNIFICANT" in r[14].upper(),
        })

    summary = []
    for r in body_rows(tables[1]):
        sig_r, total = ratio(r[2])
        summary.append({
            "dataset": dataset_of(r[0]) or r[0],
            "pairs": total,
            "sig_r": sig_r,
            "median_r10": percent(r[5]),
            "median_r20": percent(r[6]),
            "median_r50": percent(r[7]),
            "min_delta": percent(r[8]),
        })

    pooled = [
        {
            "model": r[0],
            "mean_gain": percent(r[3]),
            "p_holm": p_value(r[5]),
            "significant": "SIGNIFICANT" in r[6].upper(),
        }
        for r in body_rows(tables[2])
    ]

    popularity_rows = attach_dataset(body_rows(tables[3]), 11)
    popularity = [
        {
            "dataset": dataset_of(r[0]) or r[0],
            "model": r[1],
            "tail_delta": percent(r[4]),
            "mid_delta": percent(r[7]),
            "head_delta": percent(r[10]),
        }
        for r in popularity_rows
    ]
    return {"pairs": pairs, "summary": summary, "pooled": pooled, "popularity": popularity}


def parse_dataset_stats(path):
    pattern = re.compile(
        r"^\|\s*(BABY|CLOTHING|ELEC|SPORTS)\s*\|\s*([\d,]+)\s*\|\s*([\d,]+)\s*\|"
        r"\s*([\d,]+)\s*\|\s*([\d.]+)\s*%\s*\|",
        re.IGNORECASE,
    )
    stats = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        stats.append({
            "dataset": match.group(1).upper(),
            "users": int(match.group(2).replace(",", "")),
            "items": int(match.group(3).replace(",", "")),
            "interactions": int(match.group(4).replace(",", "")),
            "sparsity": float(match.group(5)),
        })
    order = {dataset: index for index, dataset in enumerate(DATASETS)}
    return sorted(stats, key=lambda row: order.get(row["dataset"], len(order)))


def parse_interaction_profile(path):
    values = np.loadtxt(path, delimiter="\t", skiprows=1, usecols=(0, 1, 2, 3), dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    user_ids = values[:, 0].astype(np.int64)
    item_ids = values[:, 1].astype(np.int64)
    ratings = values[:, 2]
    timestamps = values[:, 3]
    _, user_degrees = np.unique(user_ids, return_counts=True)
    _, item_degrees = np.unique(item_ids, return_counts=True)
    rating_values, rating_counts = np.unique(ratings, return_counts=True)
    return {
        "dataset": path.parent.name.upper(),
        "interactions": int(len(values)),
        "users": int(len(user_degrees)),
        "items": int(len(item_degrees)),
        "user_degrees": user_degrees,
        "item_degrees": item_degrees,
        "median_user_degree": float(np.median(user_degrees)),
        "median_item_degree": float(np.median(item_degrees)),
        "tail_item_share": float(100.0 * np.mean(item_degrees <= 5)),
        "head_item_share": float(100.0 * np.mean(item_degrees >= np.quantile(item_degrees, 0.8))),
        "mean_rating": float(np.average(ratings, weights=np.ones_like(ratings))),
        "rating_values": rating_values.astype(int),
        "rating_counts": rating_counts,
        "time_span_days": float((timestamps.max() - timestamps.min()) / 86400.0),
    }


def collect_interaction_profiles(data_dir):
    profiles = []
    for dataset in DATASETS:
        name = dataset.lower()
        path = Path(data_dir) / name / f"{name}.inter"
        if path.exists():
            profiles.append(parse_interaction_profile(path))
    return profiles


def format_count(value):
    value = float(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{int(value)}"


def configure_fonts():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in names else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": family,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": TEXT_DARK,
        "axes.facecolor": "none",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "text.color": TEXT_DARK,
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "legend.facecolor": "none",
    })


def style_axes(ax, axis="y"):
    ax.grid(axis=axis, color="#E8E8E8", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def finish(fig, path, dpi, tight=True):
    if tight:
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.05,
                transparent=True, facecolor="none")
    plt.close(fig)
    return path


def chart_dataset_scale(stats, out_dir, dpi):
    labels = [row["dataset"].title() for row in stats]
    dataset_codes = [row["dataset"] for row in stats]
    colors = [PANEL_COLORS.get(code, PALETTE["blue"]) for code in dataset_codes]
    x = np.arange(len(stats))

    fig = plt.figure(figsize=(14.5, 8.6))
    fig.suptitle("SphereAlign-MMRec - Dataset Scale and Sparsity",
                 y=0.985, fontsize=17, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.948,
             "Amazon 5-core benchmark · 8:1:1 train/validation/test split · sparsity = 1 - interactions / (users x items)",
             ha="center", fontsize=9.5, color=TEXT_MUTED)
    outer = GridSpec(2, 2, left=0.065, right=0.985, top=0.91, bottom=0.10,
                     wspace=0.22, hspace=0.32)

    scale_ax = fig.add_subplot(outer[0, 0])
    series = [
        ("users", "Users", PALETTE["blue"]),
        ("items", "Items", PALETTE["green"]),
        ("interactions", "Interactions", PALETTE["orange"]),
    ]
    for offset, (key, name, color) in zip((-0.27, 0, 0.27), series):
        values = [row[key] for row in stats]
        bars = scale_ax.bar(x + offset, values, 0.25, color=color, alpha=0.9, label=name)
        for bar, value in zip(bars, values):
            scale_ax.text(bar.get_x() + bar.get_width() / 2, value,
                          format_count(value), ha="center", va="bottom",
                          fontsize=7.2, rotation=90)
    scale_ax.set_yscale("log")
    scale_ax.set_ylim(5_000, max(row["interactions"] for row in stats) * 6)
    scale_ax.set_xticks(x, labels)
    scale_ax.set_ylabel("Count (log scale)")
    scale_ax.set_title("Catalog and interaction scale")
    scale_ax.legend(frameon=False, loc="upper left", ncol=3)
    style_axes(scale_ax)

    sparsity_ax = fig.add_subplot(outer[0, 1])
    sparsity = [row["sparsity"] for row in stats]
    bars = sparsity_ax.barh(labels, sparsity, color=colors, alpha=0.9)
    for bar, value in zip(bars, sparsity):
        sparsity_ax.text(min(value + 0.001, 100.0), bar.get_y() + bar.get_height() / 2,
                         f"{value:.4f}%", ha="left", va="center", fontsize=8.2)
    sparsity_ax.set_xlim(min(sparsity) - 0.06, 100.02)
    sparsity_ax.set_xlabel("% empty user-item cells")
    sparsity_ax.set_title("Interaction-matrix sparsity")
    style_axes(sparsity_ax, axis="x")

    density_ax = fig.add_subplot(outer[1, 0])
    density = [100.0 - row["sparsity"] for row in stats]
    bars = density_ax.bar(x, density, 0.56, color=colors, alpha=0.9)
    for bar, value in zip(bars, density):
        density_ax.text(bar.get_x() + bar.get_width() / 2, value,
                        f"{value:.4f}%", ha="center", va="bottom", fontsize=8)
    density_ax.set_yscale("log")
    density_ax.set_ylim(min(density) * 0.55, max(density) * 2.4)
    density_ax.set_xticks(x, labels)
    density_ax.set_ylabel("% non-empty cells (log scale)")
    density_ax.set_title("How much of the user-item matrix is observed")
    style_axes(density_ax)

    degree_ax = fig.add_subplot(outer[1, 1])
    degree_series = [
        ("interactions / users", [row["interactions"] / row["users"] for row in stats], PALETTE["blue"]),
        ("interactions / items", [row["interactions"] / row["items"] for row in stats], PALETTE["orange"]),
    ]
    for offset, (name, values, color) in zip((-0.18, 0.18), degree_series):
        bars = degree_ax.bar(x + offset, values, 0.34, color=color, alpha=0.9, label=name)
        for bar, value in zip(bars, values):
            degree_ax.text(bar.get_x() + bar.get_width() / 2, value,
                           f"{value:.1f}", ha="center", va="bottom", fontsize=7.8)
    degree_ax.set_yscale("log")
    degree_ax.set_ylim(1, max(v for _, values, _ in degree_series for v in values) * 3)
    degree_ax.set_xticks(x, labels)
    degree_ax.set_ylabel("Interactions per entity (log scale)")
    degree_ax.set_title("Average interactions per user and item")
    degree_ax.legend(frameon=False, loc="upper left")
    style_axes(degree_ax)

    return finish(fig, out_dir / "09_dataset_scale.png", dpi)


def chart_interaction_profiles(profiles, out_dir, dpi):
    labels = [row["dataset"].title() for row in profiles]
    positions = np.arange(1, len(profiles) + 1)
    colors = [PANEL_COLORS.get(row["dataset"], PALETTE["blue"]) for row in profiles]

    fig = plt.figure(figsize=(14.5, 8.8))
    fig.suptitle("SphereAlign-MMRec - Interaction Profiles",
                 y=0.985, fontsize=17, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.948,
             "Computed directly from the raw .inter files · degrees are interaction counts; tail items have degree <= 5",
             ha="center", fontsize=9.5, color=TEXT_MUTED)
    outer = GridSpec(2, 2, left=0.065, right=0.985, top=0.91, bottom=0.11,
                     width_ratios=[1, 1.15], wspace=0.24, hspace=0.34)

    user_ax = fig.add_subplot(outer[0, 0])
    user_patches = user_ax.boxplot(
        [np.log10(row["user_degrees"]) for row in profiles],
        positions=positions, widths=0.58, showfliers=False, patch_artist=True,
        medianprops={"color": "#333333", "linewidth": 1.1},
    )
    for patch, color in zip(user_patches["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.32)
    for i, row in enumerate(profiles, start=1):
        user_ax.text(i, np.log10(row["median_user_degree"]) + 0.025,
                     f"{row['median_user_degree']:.0f}", ha="center", va="bottom", fontsize=7.8)
    user_ax.set_xticks(positions, labels)
    user_ax.set_ylabel("log10(interactions per user)")
    user_ax.set_title("User activity distribution")
    style_axes(user_ax)

    item_ax = fig.add_subplot(outer[0, 1])
    item_patches = item_ax.boxplot(
        [np.log10(row["item_degrees"]) for row in profiles],
        positions=positions, widths=0.58, showfliers=False, patch_artist=True,
        medianprops={"color": "#333333", "linewidth": 1.1},
    )
    for patch, color in zip(item_patches["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.32)
    for i, row in enumerate(profiles, start=1):
        item_ax.text(i, np.log10(row["median_item_degree"]) + 0.025,
                     f"{row['median_item_degree']:.0f}", ha="center", va="bottom", fontsize=7.8)
    item_ax.set_xticks(positions, labels)
    item_ax.set_ylabel("log10(interactions per item)")
    item_ax.set_title("Item popularity distribution")
    style_axes(item_ax)

    rating_ax = fig.add_subplot(outer[1, 0])
    rating_values = profiles[0]["rating_values"]
    rating_colors = [PALETTE["red"], PALETTE["orange"], PALETTE["green"],
                     PALETTE["blue"], PALETTE["purple"]]
    for i, row in enumerate(profiles):
        counts = dict(zip(row["rating_values"], row["rating_counts"]))
        shares = [100.0 * counts.get(int(rating), 0) / row["interactions"] for rating in rating_values]
        bottom = 0.0
        for share, color, rating in zip(shares, rating_colors, rating_values):
            rating_ax.bar(i, share, bottom=bottom, width=0.62, color=color, alpha=0.88,
                          label=f"Rating {rating}" if i == 0 else None)
            if share > 5:
                rating_ax.text(i, bottom + share / 2, f"{share:.0f}", ha="center",
                               va="center", fontsize=7.2, color="white")
            bottom += share
    rating_ax.set_xticks(range(len(profiles)), labels)
    rating_ax.set_ylabel("% of interactions")
    rating_ax.set_ylim(0, 100)
    rating_ax.set_title("Rating mix")
    rating_ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5)
    style_axes(rating_ax)

    summary_ax = fig.add_subplot(outer[1, 1])
    summary_ax.axis("off")
    summary_lines = [
        f"{'Dataset':<9} {'Med user':>9} {'Med item':>9} {'Tail<=5':>9} {'Time span':>11}",
    ]
    for row in profiles:
        summary_lines.append(
            f"{row['dataset'].title():<9} {row['median_user_degree']:>9.0f} "
            f"{row['median_item_degree']:>9.0f} {row['tail_item_share']:>8.1f}% "
            f"{row['time_span_days']:>10.0f}d"
        )
    summary_ax.text(0.01, 0.96, "\n".join(summary_lines), va="top",
                    ha="left", family="monospace", fontsize=9.2, color=TEXT_DARK)
    summary_ax.text(0.01, 0.25,
                    "Tail<=5 = share of items with at most five training interactions before splitting.\n"
                    "Large tail shares explain why content alignment and item-item priors matter.",
                    va="top", ha="left", fontsize=9.2, color=TEXT_MUTED,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="none",
                              edgecolor=GRID_COLOR, linewidth=0.9))
    summary_ax.set_title("Sparsity context")
    return finish(fig, out_dir / "10_interaction_profiles.png", dpi)


def chart_gain_heatmap(comparison, significance, out_dir, dpi):
    models = sorted({r["model"] for r in comparison})
    matrix = np.full((len(models), len(DATASETS)), np.nan)
    for row in comparison:
        matrix[models.index(row["model"]), DATASETS.index(row["dataset"])] = row["r_delta"]

    sig_map = {(r["dataset"], r["model"]): r["significant"] for r in significance["pairs"]}
    sig_count = sum(r["significant"] for r in significance["pairs"])
    positive_count = sum(r["r_delta"] > 0 for r in comparison)

    cmap = LinearSegmentedColormap.from_list(
        "gain", ["#F8DFDF", "#FFF4DC", "#F4FFF6", "#BFE8D8", "#7FCDBB"], N=256
    )
    fig, ax = plt.subplots(figsize=(9.4, 11.8))
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=np.nanmax(matrix))
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_yticks(range(len(models)), models, fontsize=9)
    for i, model in enumerate(models):
        for j, dataset in enumerate(DATASETS):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            marker = "*" if sig_map.get((dataset, model), False) else ""
            ax.text(j, i, f"{value:+.1f}{marker}", ha="center", va="center", fontsize=7.5,
                    color="#333333" if value < np.nanmax(matrix) * 0.65 else "white")
    ax.set_title(f"Relative R@20 gain by model and dataset\n"
                 f"{positive_count}/{comparison.__len__()} positive · {sig_count}/{len(significance['pairs'])} Holm-significant (*)",
                 pad=14)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Model")
    fig.colorbar(image, ax=ax, shrink=0.72, label="ΔR@20 (%)")
    return finish(fig, out_dir / "01_gain_heatmap.png", dpi)


def chart_dumbbells(baseline, aligned, out_dir, dpi):
    common = {r["model"] for r in aligned} & {r["model"] for r in baseline}
    raw = defaultdict(list)
    fit = defaultdict(list)
    for row in baseline:
        if row["model"] in common:
            raw[row["dataset"]].append(row)
    for row in aligned:
        if row["model"] in common:
            fit[row["dataset"]].append(row)
    datasets = [d for d in DATASETS if raw[d] and fit[d]]
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, metric, title in zip(axes, ["r20", "n20"], ["Recall@20", "NDCG@20"]):
        raw_values = [statistics.mean(r[metric] for r in raw[d]) for d in datasets]
        fit_values = [statistics.mean(r[metric] for r in fit[d]) for d in datasets]
        for i, (before, after) in enumerate(zip(raw_values, fit_values)):
            ax.plot([i, i], [before, after], color="#D9D9D9", linewidth=4, zorder=1)
            ax.scatter(i, before, s=95, color=PALETTE["red"], edgecolor="white", linewidth=0.8,
                       zorder=2, label="Raw baseline" if i == 0 else None)
            ax.scatter(i, after, s=95, color=PALETTE["green"], edgecolor="white", linewidth=0.8,
                       zorder=2, label="Aligned + fusion" if i == 0 else None)
            ax.text(i - 0.12, before, f"{before:.3f}", ha="right", va="center", fontsize=8,
                    color=PALETTE["red"])
            ax.text(i + 0.12, after, f"{after:.3f}", ha="left", va="center", fontsize=8,
                    color=PALETTE["green"])
        deltas = [(after - before) / before * 100.0 for before, after in zip(raw_values, fit_values)]
        ax.set_xticks(x, datasets)
        ax.set_title(title)
        ax.set_xlim(-0.55, len(datasets) - 0.45)
        ax.set_ylim(min(raw_values + fit_values) * 0.72, max(raw_values + fit_values) * 1.20)
        ax.text(0.99, 0.04, f"median Δ {statistics.median(deltas):+.1f}%",
                transform=ax.transAxes, ha="right", fontsize=9, color=PALETTE["gray"])
        style_axes(ax)
    axes[0].set_ylabel("Mean over common models")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Raw baseline -> aligned fusion (same {len(common)} models)", y=0.99)
    return finish(fig, out_dir / "02_raw_to_aligned_dumbbells.png", dpi)


def chart_alignment_probe_bars(alignment, out_dir, dpi):
    x = np.arange(len(DATASETS))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    hybrid = axes[0]
    width = 0.34
    raw = [r["hybrid_raw"] for r in alignment]
    aligned = [r["hybrid_aligned"] for r in alignment]
    hybrid.bar(x - width / 2, raw, width, color=PALETTE["red"], alpha=0.88, label="Raw")
    hybrid.bar(x + width / 2, aligned, width, color=PALETTE["green"], alpha=0.88, label="Aligned")
    for i, r in enumerate(alignment):
        hybrid.text(i - width / 2, raw[i], f"{raw[i]:.3f}", ha="center", va="bottom", fontsize=8)
        hybrid.text(i + width / 2, aligned[i], f"{aligned[i]:.3f}", ha="center", va="bottom", fontsize=8)
        hybrid.text(i, max(raw[i], aligned[i]) * 1.09, f"{r['hybrid_delta']:+.1f}%",
                    ha="center", fontsize=8, color=PALETTE["green"])
    hybrid.set_title("Hybrid probe")
    hybrid.set_ylabel("Recall@20")
    hybrid.set_ylim(0, max(raw + aligned) * 1.30)
    hybrid.legend(frameon=False, loc="upper left")

    prior = axes[1]
    width = 0.25
    series = [
        ("EASE", [r["prior_ease"] for r in alignment], PALETTE["blue"]),
        ("Raw side", [r["prior_raw"] for r in alignment], PALETTE["red"]),
        ("Aligned side", [r["prior_aligned"] for r in alignment], PALETTE["green"]),
    ]
    for offset, (name, values, color) in zip((-width, 0, width), series):
        prior.bar(x + offset, values, width, color=color, alpha=0.88, label=name)
        for i, value in enumerate(values):
            prior.text(i + offset, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7.5)
    for i, r in enumerate(alignment):
        prior.text(i, max(r["prior_ease"], r["prior_raw"], r["prior_aligned"]) * 1.10,
                   f"{r['prior_delta']:+.1f}%", ha="center", fontsize=8, color=PALETTE["green"])
    prior.set_title("Prior probe")
    prior.set_ylim(0, max(v for _, values, _ in series for v in values) * 1.32)
    prior.legend(frameon=False, loc="upper left", ncol=3)

    for ax in axes:
        ax.set_xticks(x, DATASETS)
        style_axes(ax)
    fig.suptitle("Alignment probes (train/validation only)", y=0.99)
    return finish(fig, out_dir / "03_alignment_probe_bars.png", dpi)


def chart_beta_alpha(alignment, comparison, out_dir, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1, 1.25]})
    beta_ax = axes[0]
    x = np.arange(len(DATASETS))
    width = 0.34
    beta_text = [r["beta_text"] for r in alignment]
    beta_image = [r["beta_image"] for r in alignment]
    beta_ax.bar(x - width / 2, beta_text, width, color=PALETTE["blue"], alpha=0.88, label="β text")
    beta_ax.bar(x + width / 2, beta_image, width, color=PALETTE["orange"], alpha=0.88, label="β image")
    for i, (text_value, image_value) in enumerate(zip(beta_text, beta_image)):
        beta_ax.text(i - width / 2, text_value, f"{text_value:.2f}", ha="center", va="bottom", fontsize=8)
        beta_ax.text(i + width / 2, image_value, f"{image_value:.2f}", ha="center", va="bottom", fontsize=8)
    beta_ax.set_xticks(x, DATASETS)
    beta_ax.set_ylim(0, max(beta_text + beta_image) * 1.25)
    beta_ax.set_ylabel("Chosen weight")
    beta_ax.set_title("Alignment weight")
    beta_ax.legend(frameon=False, loc="upper left")
    style_axes(beta_ax)

    alpha_ax = axes[1]
    alpha_values = [[r["alpha"] for r in comparison if r["dataset"] == d] for d in DATASETS]
    boxes = alpha_ax.boxplot(alpha_values, patch_artist=True, widths=0.58,
                             medianprops={"color": "#333333", "linewidth": 1.2},
                             flierprops={"marker": "o", "markersize": 3, "alpha": 0.5})
    for patch, color in zip(boxes["boxes"], SERIES_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    alpha_ax.axhline(0.5, color=PALETTE["gray"], linestyle="--", linewidth=0.9)
    alpha_ax.set_xticks(range(1, len(DATASETS) + 1), DATASETS)
    alpha_ax.set_ylabel("Learned α")
    alpha_ax.set_title("Fusion weight")
    alpha_ax.set_ylim(0, 1)
    style_axes(alpha_ax)

    recipe_lines = [f"{r['dataset']}: {r['recipe']}" for r in alignment]
    fig.text(0.5, 0.01, "Recipe  " + "   |   ".join(recipe_lines),
             ha="center", fontsize=7.2, color=PALETTE["gray"])
    fig.suptitle("Alignment recipe and learned fusion weight", y=0.99)
    return finish(fig, out_dir / "04_beta_and_alpha.png", dpi)


def chart_significance_forest(significance, out_dir, dpi):
    order = DATASETS + ["ALL"]
    summary = {r["dataset"]: r for r in significance["summary"]}
    pairs = significance["pairs"]
    pooled = significance["pooled"]

    y = np.arange(len(order))
    medians = []
    lows = []
    highs = []
    labels = []
    for dataset in order:
        relevant = [r for r in pairs if dataset == "ALL" or r["dataset"] == dataset]
        low = statistics.median(r["ci_low"] for r in relevant)
        high = statistics.median(r["ci_high"] for r in relevant)
        median = summary[dataset]["median_r20"]
        medians.append(median)
        lows.append(low)
        highs.append(high)
        labels.append(f"{median:+.1f}%  ({summary[dataset]['sig_r']}/{summary[dataset]['pairs']})")

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.axvline(0, color=PALETTE["gray"], linewidth=1.0, linestyle="--")
    ax.errorbar(medians, y, xerr=[np.maximum(0, np.array(medians) - lows),
                                  np.maximum(0, np.array(highs) - medians)],
                fmt="o", color=PALETTE["blue"], ecolor=PALETTE["light_blue"],
                elinewidth=2.2, capsize=4, markersize=7)
    for i, label in enumerate(labels):
        ax.text(max(highs[i], medians[i]) + 1.2, i, label, va="center", fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlabel("Median relative R@20 gain (%) with median 95% CI")
    ax.set_xlim(min(lows) - 5, max(max(highs), max(medians)) + 18)
    ax.set_title("Significance of R@20 gains (Holm-adjusted)")
    pooled_sig = sum(r["significant"] for r in pooled)
    ax.text(0.99, -0.16,
            f"{pooled_sig}/{len(pooled)} pooled models significant · labels show significant/total pairs",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=PALETTE["gray"])
    style_axes(ax, axis="x")
    return finish(fig, out_dir / "05_significance_forest.png", dpi)


def chart_popularity_gains(popularity, out_dir, dpi):
    buckets = [("tail_delta", "Tail", PALETTE["blue"]),
               ("mid_delta", "Mid", PALETTE["green"]),
               ("head_delta", "Head", PALETTE["orange"])]
    medians = {}
    for key, _, _ in buckets:
        medians[key] = [
            statistics.median(r[key] for r in popularity if r["dataset"] == dataset)
            for dataset in DATASETS
        ]
    all_values = [value for values in medians.values() for value in values]
    cap = max(100.0, math.ceil(np.percentile(all_values, 97.5) / 50.0) * 50.0)

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    x = np.arange(len(DATASETS))
    width = 0.25
    for offset, (key, name, color) in zip((-width, 0, width), buckets):
        values = medians[key]
        bars = ax.bar(x + offset, np.clip(values, None, cap), width, color=color, alpha=0.88, label=name)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + cap * 0.02,
                    f"{value:+.0f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x, DATASETS)
    ax.set_ylabel("Median relative R@20 gain (%)")
    ax.set_ylim(0, cap * 1.18)
    ax.set_title(f"Gain by test-item popularity bucket\nbar display capped at {cap:.0f}%; labels show true median gains")
    ax.legend(frameon=False, loc="upper right", ncol=3)
    style_axes(ax)
    return finish(fig, out_dir / "06_popularity_gains.png", dpi)


def chart_gain_cube_3d(comparison, significance, out_dir, dpi):
    models = sorted({r["model"] for r in comparison})
    by_pair = {(r["dataset"], r["model"]): r for r in comparison}
    sig_map = {(r["dataset"], r["model"]): r["significant"] for r in significance["pairs"]}

    cmap = LinearSegmentedColormap.from_list(
        "ndcg_gain", ["#F8DFDF", "#FFF4DC", "#F4FFF6", "#BFE8D8", "#7FCDBB"], N=256
    )
    ndcg_values = [r["n_delta"] for r in comparison]
    norm = plt.Normalize(vmin=min(0, min(ndcg_values)), vmax=max(ndcg_values))
    scalar_map = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)

    fig = plt.figure(figsize=(13.5, 9.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    width = 0.68
    for x, dataset in enumerate(DATASETS):
        for y, model in enumerate(models):
            row = by_pair[(dataset, model)]
            color = cmap(norm(row["n_delta"]))
            ax.bar3d(x - width / 2, y - width / 2, 0, width, width, row["r_delta"],
                     color=color, edgecolor="none", shade=True, alpha=0.94)

    sig_points = [
        (DATASETS.index(r["dataset"]), models.index(r["model"]), r["r_delta"])
        for r in significance["pairs"] if r["significant"]
    ]
    ax.scatter([p[0] for p in sig_points], [p[1] for p in sig_points],
               [p[2] + 1.5 for p in sig_points], color="#2B2B2B", s=7,
               depthshade=False, label="Holm-significant")

    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_yticks(range(len(models)), models, fontsize=6.8)
    ax.set_xlabel("Dataset", labelpad=10)
    ax.set_ylabel("Model", labelpad=10)
    ax.set_zlabel("ΔR@20 (%)", labelpad=10)
    ax.set_zlim(0, max(r["r_delta"] for r in comparison) * 1.12)
    ax.set_box_aspect((4.5, 12, 4.5))
    ax.view_init(elev=25, azim=-58)
    ax.grid(True, color="#E2E2E2", linewidth=0.6)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.line.set_color("#888888")

    colorbar = fig.colorbar(scalar_map, ax=ax, shrink=0.56, pad=0.09)
    colorbar.set_label("ΔNDCG@20 (%)")
    fig.suptitle("Gain cube: height = ΔR@20, color = ΔNDCG@20", y=0.99)
    fig.text(0.5, 0.015,
             "Dark caps mark Holm-significant gains; orthographic view keeps relative heights comparable.",
             ha="center", fontsize=8.2, color=PALETTE["gray"])
    return finish(fig, out_dir / "07_gain_cube_3d.png", dpi)


def chart_model_comparison_dashboard(aligned, comparison, out_dir, dpi, top_k=5):
    all_models = sorted({r["model"] for r in aligned} | {r["model"] for r in comparison})
    model_colors = {model: MODEL_PALETTE[i % len(MODEL_PALETTE)] for i, model in enumerate(all_models)}
    delta_map = {(r["dataset"], r["model"]): r["r_delta"] for r in comparison}
    radar_metrics = [
        ("r10", "R@10"), ("r20", "R@20"), ("r50", "R@50"),
        ("n10", "N@10"), ("n20", "N@20"), ("n50", "N@50"),
    ]
    bar_series = [
        ("r20", "R@20", PALETTE["blue"], lambda v: f"{v:.3f}"),
        ("n20", "N@20", PALETTE["green"], lambda v: f"{v:.3f}"),
        ("delta", "ΔR@20", PALETTE["orange"], lambda v: f"{v:+.0f}"),
    ]

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("SphereAlign-MMRec - Model Comparison Dashboard",
                 y=0.982, fontsize=18, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.945,
             "Aligned + prior fusion · top 5 models per dataset by R@20 · radar axes normalized per panel",
             ha="center", fontsize=10.5, color=TEXT_MUTED)

    outer = GridSpec(2, 2, left=0.045, right=0.985, top=0.91, bottom=0.14,
                     wspace=0.16, hspace=0.27)

    for panel_index, dataset in enumerate(DATASETS):
        color = PANEL_COLORS[dataset]
        outer_spec = outer[panel_index]
        position = outer_spec.get_position(fig)
        x0, y0 = position.x0, position.y0
        width, height = position.width, position.height
        y1 = y0 + height

        border = FancyBboxPatch(
            (x0, y0), width, height,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            transform=fig.transFigure, facecolor="none", edgecolor=color,
            linewidth=1.8, zorder=5,
        )
        fig.add_artist(border)

        icon_x = x0 + 0.026
        icon_y = y1 - 0.047
        fig.add_artist(Circle((icon_x, icon_y), 0.012, transform=fig.transFigure,
                              facecolor=color, edgecolor=TEXT_DARK,
                              linewidth=0.7, zorder=20))
        fig.text(icon_x, icon_y, "SA", ha="center", va="center", fontsize=6.5,
                 color="white", fontweight="bold", zorder=21)
        fig.text(x0 + 0.052, y1 - 0.019, dataset.title(), ha="left", va="center",
                 fontsize=11, fontweight="bold", color="white", zorder=21,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="none"))

        rows = sorted([r for r in aligned if r["dataset"] == dataset],
                      key=lambda r: r["r20"], reverse=True)[:top_k]
        inner = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer_spec,
                                        height_ratios=[4.6, 0.9],
                                        hspace=0.06, wspace=0.10)

        radar_ax = fig.add_subplot(inner[0, 0], projection="polar")
        angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
        radar_ax.set_theta_offset(np.pi / 2)
        radar_ax.set_theta_direction(-1)
        radar_ax.set_xticks(angles, [label for _, label in radar_metrics], fontsize=8)
        radar_ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        radar_ax.set_yticklabels([])
        radar_ax.set_ylim(0, 1.08)
        radar_ax.grid(color=GRID_COLOR, linewidth=0.7)
        radar_ax.spines["polar"].set_color("#B8C1CC")
        radar_ax.set_title("Metrics", fontsize=9.5, color=TEXT_DARK, pad=8)
        maxima = [max(row[key] for row in rows) or 1.0 for key, _ in radar_metrics]
        for row in rows:
            values = [row[key] / maxima[i] for i, (key, _) in enumerate(radar_metrics)]
            closed = values + values[:1]
            radar_ax.plot(angles + angles[:1], closed,
                          color=model_colors[row["model"]], linewidth=1.8,
                          label=row["model"])
            radar_ax.fill(angles + angles[:1], closed,
                          color=model_colors[row["model"]], alpha=0.05)

        bar_ax = fig.add_subplot(inner[0, 1])
        positions = np.arange(len(rows))
        bar_width = 0.24
        bar_values = {
            key: [delta_map[(dataset, row["model"])] if key == "delta" else row[key] for row in rows]
            for key, _, _, _ in bar_series
        }
        for offset, (key, _, bar_color, formatter) in zip(
                (-bar_width, 0, bar_width), bar_series):
            bars = bar_ax.bar(positions + offset, bar_values[key], bar_width,
                              color=bar_color, alpha=0.88, label=key)
            for bar, value in zip(bars, bar_values[key]):
                bar_ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                            formatter(value), ha="center", va="bottom",
                            fontsize=5.8, rotation=90, color=TEXT_DARK)
        bar_ax.set_xticks(positions, [row["model"] for row in rows],
                          rotation=38, ha="right", fontsize=7.2)
        bar_ax.set_title("Model scores", fontsize=9.5, color=TEXT_DARK)
        bar_ax.set_ylabel("Score / Δ%", fontsize=8)
        bar_ax.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
        bar_ax.set_axisbelow(True)
        bar_ax.set_ylim(0, max(max(values) for values in bar_values.values()) * 1.22)
        for side in ("top", "right"):
            bar_ax.spines[side].set_visible(False)

        info_ax = fig.add_subplot(inner[1, :])
        info_ax.axis("off")
        top_r = max(rows, key=lambda r: r["r20"])
        top_n = max(rows, key=lambda r: r["n20"])
        converged = sum("CONVERGED" in r["status"].upper() for r in rows)
        box_style = dict(boxstyle="round,pad=0.3", facecolor="none",
                         edgecolor="#D3D9E0", linewidth=0.8)
        info_ax.text(0.01, 0.58, f"Top R@20  {top_r['model']}  {top_r['r20']:.4f}",
                     ha="left", va="center", fontsize=7.8, color=TEXT_DARK,
                     bbox=box_style, transform=info_ax.transAxes)
        info_ax.text(0.51, 0.58, f"Top N@20  {top_n['model']}  {top_n['n20']:.4f}",
                     ha="left", va="center", fontsize=7.8, color=TEXT_DARK,
                     bbox=box_style, transform=info_ax.transAxes)
        info_ax.plot([0.445, 0.462, 0.497], [0.055, 0.035, 0.09],
                     color=PALETTE["green"], linewidth=2.2,
                     transform=info_ax.transAxes, clip_on=False)
        info_ax.text(0.515, 0.06, f"{converged}/{len(rows)} converged",
                     ha="left", va="bottom", fontsize=8.5,
                     fontweight="bold", color=PALETTE["green"],
                     transform=info_ax.transAxes)

    legend_handles = [
        Line2D([0], [0], color=model_colors[model], linewidth=3, label=model)
        for model in all_models
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=6,
               frameon=False, fontsize=8, labelcolor=TEXT_DARK)
    return finish(fig, out_dir / "08_model_comparison_dashboard.png", dpi, tight=False)


def optional_number(value):
    text = str(value).strip().replace(",", "")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def optional_percent(value):
    text = str(value).strip()
    if not text or text == "-":
        return None
    if text.endswith("%"):
        text = text[:-1]
    if text.lower().endswith("pp"):
        text = text[:-2]
    return optional_number(text)


def parse_ablation(path):
    tables = read_tables(path)
    if not tables:
        return []
    rows = attach_dataset(body_rows(tables[0]), 10)
    out = []
    for r in rows:
        if not r[1]:
            continue
        out.append({
            "dataset": dataset_of(r[0]) or r[0].upper(),
            "model": r[1],
            "raw": optional_number(r[2]),
            "basa_only": optional_number(r[3]),
            "raw_sapf": optional_number(r[4]),
            "full": optional_number(r[5]),
            "gain_basa": optional_percent(r[6]),
            "gain_prior": optional_percent(r[7]),
            "gain_full": optional_percent(r[8]),
            "synergy": optional_percent(r[9]),
        })
    return out


def collect_ablation(paths):
    rows = []
    for path in paths:
        path = Path(path)
        if path.exists():
            rows.extend(parse_ablation(path))
    dedup = {}
    for row in rows:
        dedup[(row["dataset"], row["model"])] = row
    order = {dataset: index for index, dataset in enumerate(DATASETS)}
    return sorted(
        dedup.values(),
        key=lambda row: (order.get(row["dataset"], len(order)), row["model"]),
    )


def chart_ablation_factorial(ablation, out_dir, dpi):
    eligible = [
        row for row in ablation
        if row["raw"] is not None and row["basa_only"] is not None
        and row["raw_sapf"] is not None and row["full"] is not None
    ]
    if not eligible:
        return None
    datasets = [d for d in DATASETS if any(row["dataset"] == d for row in eligible)]
    datasets += sorted({row["dataset"] for row in eligible} - set(datasets))
    columns = 2 if len(datasets) > 1 else 1
    rows_count = max(1, math.ceil(len(datasets) / columns))
    series = [
        ("raw", "Raw", PALETTE["gray"]),
        ("basa_only", "BASA-only", PALETTE["blue"]),
        ("raw_sapf", "Raw+SAPF", PALETTE["orange"]),
        ("full", "Full", PALETTE["green"]),
    ]

    fig = plt.figure(figsize=(15.2 if columns == 2 else 9.6, 4.9 * rows_count + 1.0))
    fig.suptitle("SphereAlign-MMRec - Factorial Ablation",
                 y=0.985, fontsize=17, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.945,
             "Test Recall@20 per cell | Raw and Full from matched history; "
             "BASA-only and Raw+SAPF from the factorial run",
             ha="center", fontsize=9.5, color=TEXT_MUTED)

    for panel, dataset in enumerate(datasets):
        ax = fig.add_subplot(rows_count, columns, panel + 1)
        rows = [row for row in eligible if row["dataset"] == dataset]
        rows.sort(key=lambda row: (-row["raw"], row["model"]))
        models = [row["model"] for row in rows]
        x = np.arange(len(rows))
        width = 0.19
        for offset, (key, name, color) in zip((-1.5, -0.5, 0.5, 1.5), series):
            values = [row[key] for row in rows]
            bars = ax.bar(x + offset * width, values, width, color=color, alpha=0.9, label=name)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.0015,
                        f"{value:.3f}", ha="center", va="bottom",
                        fontsize=6.0, rotation=90, color=TEXT_DARK)

        gains = {}
        for key, name, _ in series[1:]:
            values = [100.0 * (row[key] / row["raw"] - 1.0) for row in rows]
            gains[name] = statistics.median(values)
        subtitle = "median gain vs raw: " + " | ".join(
            f"{name} {gains[name]:+.1f}%" for name in ("BASA-only", "Raw+SAPF", "Full")
        )
        ax.set_title(f"{dataset.title()}\n{subtitle}", fontsize=10, pad=8)
        ax.set_xticks(x, models, rotation=24, ha="right", fontsize=7.6)
        ax.set_ylabel("Test Recall@20")
        upper = max(row[key] for row in rows for key, _, _ in series)
        ax.set_ylim(0, upper * 1.28)
        style_axes(ax)
        if panel == 0:
            ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.2)

    for panel in range(len(datasets), rows_count * columns):
        ax = fig.add_subplot(rows_count, columns, panel + 1)
        ax.axis("off")
    return finish(fig, out_dir / "11_ablation_factorial.png", dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "reports/baseline_report.md")
    parser.add_argument("--alignment", type=Path, default=ROOT / "reports/alignment_report.md")
    parser.add_argument("--aligned", type=Path, default=ROOT / "reports/aligned_report.md")
    parser.add_argument("--significance", type=Path, default=ROOT / "reports/improvement_significance.md")
    parser.add_argument("--ablation", type=Path, nargs="+", default=None,
                        help="Ablation report paths; default auto-discovers reports/ablation*.md")
    parser.add_argument("--dataset-stats", type=Path, default=ROOT / "README.md")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "images/report_figures")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--dashboard-top-k", type=int, default=5)
    parser.add_argument("--check", action="store_true", help="print parsed row counts and exit")
    args = parser.parse_args()

    baseline = parse_baseline(args.baseline)
    alignment = parse_alignment(args.alignment)
    aligned, comparison = parse_aligned(args.aligned)
    significance = parse_significance(args.significance)
    dataset_stats = parse_dataset_stats(args.dataset_stats)
    interaction_profiles = collect_interaction_profiles(args.data_dir)
    ablation_paths = args.ablation
    if ablation_paths is None:
        multi = ROOT / "reports/ablation.md"
        if multi.exists():
            ablation_paths = [multi]
        else:
            ablation_paths = [
                path for path in sorted((ROOT / "reports").glob("ablation_*.md"))
                if "_smoke" not in path.name
            ]
    ablation = collect_ablation(ablation_paths)
    counts = {
        "baseline": len(baseline),
        "alignment": len(alignment),
        "aligned": len(aligned),
        "comparison": len(comparison),
        "sig_pairs": len(significance["pairs"]),
        "sig_summary": len(significance["summary"]),
        "sig_pooled": len(significance["pooled"]),
        "sig_popularity": len(significance["popularity"]),
        "dataset_stats": len(dataset_stats),
        "interaction_profiles": len(interaction_profiles),
        "ablation": len(ablation),
    }
    if args.check:
        print(counts)
        return 0
    expected = {
        "baseline": 84, "alignment": 4, "aligned": 68, "comparison": 68,
        "sig_pairs": 68, "sig_summary": 5, "sig_pooled": 17, "sig_popularity": 68,
        "dataset_stats": 4, "interaction_profiles": 4,
    }
    mismatch = {k: (counts.get(k), v) for k, v in expected.items() if counts.get(k) != v}
    if mismatch:
        print(f"unexpected parsed counts: {counts}; expected {expected}", file=sys.stderr)
        return 1

    configure_fonts()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stale in sorted(args.out_dir.glob("*.png")):
        stale.unlink()

    outputs = [
        chart_gain_heatmap(comparison, significance, args.out_dir, args.dpi),
        chart_dumbbells(baseline, aligned, args.out_dir, args.dpi),
        chart_alignment_probe_bars(alignment, args.out_dir, args.dpi),
        chart_beta_alpha(alignment, comparison, args.out_dir, args.dpi),
        chart_significance_forest(significance, args.out_dir, args.dpi),
        chart_popularity_gains(significance["popularity"], args.out_dir, args.dpi),
        chart_gain_cube_3d(comparison, significance, args.out_dir, args.dpi),
        chart_model_comparison_dashboard(aligned, comparison, args.out_dir, args.dpi,
                                         args.dashboard_top_k),
        chart_dataset_scale(dataset_stats, args.out_dir, args.dpi),
        chart_interaction_profiles(interaction_profiles, args.out_dir, args.dpi),
    ]
    if ablation:
        ablation_figure = chart_ablation_factorial(ablation, args.out_dir, args.dpi)
        if ablation_figure is not None:
            outputs.append(ablation_figure)
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
