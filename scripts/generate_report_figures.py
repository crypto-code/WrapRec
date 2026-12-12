#!/usr/bin/env python3
# coding: utf-8
"""Generate report-derived PNG figures for CRAFT-MMRec.

Sources (every one is optional; a figure whose inputs are missing is skipped with a printed message):
  reports/benchmark_history.json  raw / craft run records (preferred), else baseline_report.md / craft_report.md
  reports/alignment_report.md     OC-BASA probes, K and beta_k profile (data/<ds>/craft/craft_features.json is preferred)
  reports/improvement_significance.md (else reports/significance_history.json, key craft_vs_raw_test)
  reports/ablation_<dataset>.json (else reports/ablation*.md)
  data/<ds>/<ds>.inter, README.md dataset statistics
"""

import argparse
import html
import json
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
    "teal": "#2A9D8F",
    "brown": "#8C5E3C",
}
ARM_ORDER = ["raw", "ocbasa_only", "bapca_only", "raw_fixed", "raw_sapf", "raw_freqsapf", "craft"]
ARM_LABEL = {
    "raw": "Raw", "ocbasa_only": "OC-BASA-only", "bapca_only": "BaPCA-only", "raw_fixed": "Raw+Fixed",
    "raw_sapf": "Raw+SAPF", "raw_freqsapf": "Raw+Freq-SAPF", "craft": "CRAFT",
}
ARM_COLOR = {
    "raw": PALETTE["gray"], "ocbasa_only": PALETTE["blue"], "bapca_only": PALETTE["light_blue"],
    "raw_fixed": PALETTE["light_orange"], "raw_sapf": PALETTE["orange"], "raw_freqsapf": PALETTE["purple"],
    "craft": PALETTE["green"],
}
FREQ_REF = 30.0  # alpha_i = softplus(b + omega * clip(log 30 - log f, -log 30, log 30))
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


def attach_dataset(rows, expected_width=None):
    """Re-attach the rowspan'd dataset cell to the rows that omit it. expected_width=None infers the full
    width from the widest row; shorter rows are padded with ''."""
    if expected_width is None:
        expected_width = max((len(r) for r in rows), default=0)
    out = []
    last_dataset = None
    for cells in rows:
        cells = list(cells)
        found = dataset_of(cells[0]) if cells else None
        if found in ALL_DATASETS and found != "ALL":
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
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else 0.0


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


def safe_read_tables(path):
    """Tables of an HTML-in-Markdown report; [] if the file is missing or unreadable."""
    try:
        if path is None or not Path(path).exists():
            return []
        return read_tables(path)
    except Exception as exc:  # noqa: BLE001 - a broken report must not stop the other figures
        print(f"warning: could not read {path}: {exc}", file=sys.stderr)
        return []


def _run_row(r):
    return {
        "dataset": (dataset_of(r[0]) or r[0]).upper(), "model": r[1],
        "r10": number(r[4]), "r20": number(r[5]), "r50": number(r[6]),
        "n10": number(r[7]), "n20": number(r[8]), "n50": number(r[9]),
        "status": r[10],
    }


def parse_runs_md(path):
    """Run table (dataset, model, epochs, time, R@10/20/50, N@10/20/50, status) of baseline_report.md or
    craft_report.md."""
    tables = safe_read_tables(path)
    if not tables:
        return []
    rows = attach_dataset(body_rows(tables[0]), 11)
    return [_run_row(r) for r in rows if r[1]]


def parse_baseline(path):
    return parse_runs_md(path)


def parse_craft_md(path):
    """(runs, comparison) of craft_report.md. The comparison table (CRAFT vs Raw) is: dataset, model,
    R@20 raw / CRAFT / delta, N@20 raw / CRAFT / delta, then the Freq-SAPF gate alpha, omega, alpha tail,
    alpha head (the gate columns are optional)."""
    tables = safe_read_tables(path)
    if not tables:
        return [], []
    runs = [_run_row(r) for r in attach_dataset(body_rows(tables[0]), 11) if r[1]]
    comparison = []
    if len(tables) > 1:
        for r in attach_dataset(body_rows(tables[1])):
            if len(r) < 8 or not r[1]:
                continue
            comparison.append({
                "dataset": (dataset_of(r[0]) or r[0]).upper(), "model": r[1],
                "r_raw": number(r[2]), "r_craft": number(r[3]), "r_delta": percent(r[4]),
                "n_raw": number(r[5]), "n_craft": number(r[6]), "n_delta": percent(r[7]),
                "alpha": optional_number(r[8]) if len(r) > 8 else None,
                "omega": optional_number(r[9]) if len(r) > 9 else None,
                "alpha_tail": optional_number(r[10]) if len(r) > 10 else None,
                "alpha_head": optional_number(r[11]) if len(r) > 11 else None,
            })
    return runs, comparison


def load_history(path):
    """Records of reports/benchmark_history.json ([] if missing or unreadable)."""
    try:
        if path is None or not Path(path).exists():
            return []
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)
        return [r for r in records if isinstance(r, dict) and "dataset" in r and "model" in r]
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not read {path}: {exc}", file=sys.stderr)
        return []


def _converged(record):
    return float(record.get("recall@20") or 0.0) > 0.0


def runs_from_history(records, mode):
    """Run rows (same layout as parse_runs_md) of one feature mode, plus the raw records by (dataset, model)."""
    out, raw = [], {}
    for r in records:
        if str(r.get("feature_mode", "raw")).lower() != mode or not _converged(r):
            continue
        key = (str(r["dataset"]).upper(), str(r["model"]))
        out.append({
            "dataset": key[0], "model": key[1],
            "r10": float(r.get("recall@10") or 0.0), "r20": float(r.get("recall@20") or 0.0),
            "r50": float(r.get("recall@50") or 0.0), "n10": float(r.get("ndcg@10") or 0.0),
            "n20": float(r.get("ndcg@20") or 0.0), "n50": float(r.get("ndcg@50") or 0.0),
            "status": str(r.get("status", "")),
        })
        raw[key] = r
    order = {d: i for i, d in enumerate(DATASETS)}
    out.sort(key=lambda r: (order.get(r["dataset"], len(order)), r["model"].lower()))
    return out, raw


def comparison_from_history(records):
    """CRAFT-vs-raw comparison of every (dataset, model) that has both records, with the stored Freq-SAPF gate."""
    _, raw = runs_from_history(records, "raw")
    _, craft = runs_from_history(records, "craft")
    out = []
    for key, c in craft.items():
        b = raw.get(key)
        if b is None:
            continue
        rr, rc = float(b["recall@20"]), float(c["recall@20"])
        nr, nc = float(b.get("ndcg@20") or 0.0), float(c.get("ndcg@20") or 0.0)
        out.append({
            "dataset": key[0], "model": key[1],
            "r_raw": rr, "r_craft": rc, "r_delta": (rc / rr - 1.0) * 100.0 if rr > 0 else 0.0,
            "n_raw": nr, "n_craft": nc, "n_delta": (nc / nr - 1.0) * 100.0 if nr > 0 else 0.0,
            "alpha": c.get("alpha"), "omega": c.get("omega"),
            "alpha_tail": c.get("alpha_tail"), "alpha_head": c.get("alpha_head"),
        })
    order = {d: i for i, d in enumerate(DATASETS)}
    return sorted(out, key=lambda r: (order.get(r["dataset"], len(order)), r["model"].lower()))


def merge_gate(comparison, records):
    """Fill missing alpha/omega columns of a comparison parsed from Markdown from the history records."""
    _, craft = runs_from_history(records, "craft")
    for row in comparison:
        rec = craft.get((row["dataset"], row["model"]))
        if rec is None:
            continue
        for key in ("alpha", "omega", "alpha_tail", "alpha_head"):
            if row.get(key) is None and rec.get(key) is not None:
                row[key] = float(rec[key])
    return comparison


# --------------------------------------------------------------------------------------------------
# Alignment: data/<ds>/craft/craft_features.json (preferred) or reports/alignment_report.md
def _alignment_row(dataset):
    return {
        "dataset": dataset, "beta_text": None, "beta_image": None, "k": None, "k_eig": None,
        "k_r1": None, "k_rk": None, "hybrid_raw": None, "hybrid_craft": None, "hybrid_delta": None,
        "prior_ease": None, "prior_raw": None, "prior_craft": None, "prior_delta": None, "recipe": "",
        "prior_r20": None, "prior_n20": None, "beta_profile": {},
    }


def _delta(new, old):
    return (new / old - 1.0) * 100.0 if new is not None and old else None


def parse_sidecar(path, dataset):
    """Alignment row of one data/<ds>/craft/craft_features.json (see scripts/eval_fusion.py)."""
    with open(path, "r", encoding="utf-8") as f:
        side = json.load(f)
    row = _alignment_row(dataset.upper())
    beta = side.get("beta") or {}
    row["beta_text"], row["beta_image"] = beta.get("text"), beta.get("image")
    cl = side.get("clusters") or {}
    row["k"], row["k_eig"] = cl.get("k"), cl.get("k_eig")
    grid = cl.get("grid") or {}
    if "1" in grid:
        row["k_r1"] = grid["1"][0]
    if cl.get("k") is not None and str(cl["k"]) in grid:
        row["k_rk"] = grid[str(cl["k"])][0]
    probe = side.get("probe") or {}
    row["hybrid_raw"] = probe.get("raw")
    chosen = (probe.get("grid") or {}).get(probe.get("chosen"))
    row["hybrid_craft"] = chosen[0] if chosen else None
    row["hybrid_delta"] = _delta(row["hybrid_craft"], row["hybrid_raw"])
    prior = side.get("prior") or {}
    arms = (prior.get("probe") or {}).get("arms") or {}
    row["prior_ease"] = arms["ease"][0] if "ease" in arms else None
    row["prior_raw"] = arms["raw_side"][0] if "raw_side" in arms else None
    row["prior_craft"] = arms["aligned"][0] if "aligned" in arms else None
    row["prior_delta"] = _delta(row["prior_craft"], row["prior_raw"])
    rec = prior.get("recipe") or {}
    if rec:
        row["recipe"] = (f"tau{rec.get('tau', 0):g} eta{rec.get('eta', 0):g} w{rec.get('w_text', 0):g} "
                         f"bi{rec.get('beta_image', 0):g} K{int(rec.get('cluster_k', 1))} "
                         f"m{rec.get('m', 0):g} c{rec.get('c', 0):g}")
    valid = prior.get("valid") or {}
    row["prior_r20"], row["prior_n20"] = valid.get("recall@20"), valid.get("ndcg@20")
    for modality, prof in (side.get("beta_profile") or {}).items():
        if isinstance(prof, dict) and prof.get("index") is not None:
            row["beta_profile"][modality] = {
                "rank": prof.get("rank"),
                "index": [int(i) + 1 for i in prof["index"]],  # 1-based direction number
                "value": [float(v) for v in prof.get("value", [])],
            }
    return row


def parse_alignment_md(path):
    """Alignment rows of reports/alignment_report.md: table 0 is dataset, beta text / image, K, K_eig,
    'R@20 (K=1 -> K)', hybrid raw / OC-BASA / delta, prior EASE / raw side / OC-BASA side / delta, recipe,
    prior-alone R@20 / N@20; table 1 holds the beta_k profile points ('k: weight, ...')."""
    tables = safe_read_tables(path)
    if not tables:
        return []
    rows = {}
    for r in attach_dataset(body_rows(tables[0])):
        dataset = dataset_of(r[0])
        if dataset not in DATASETS or len(r) < 13:
            continue
        row = _alignment_row(dataset)
        row["beta_text"], row["beta_image"] = optional_number(r[1]), optional_number(r[2])
        row["k"], row["k_eig"] = optional_number(r[3]), optional_number(r[4])
        k_cells = re.findall(r"\d*\.\d+", r[5])
        if len(k_cells) >= 2:
            row["k_r1"], row["k_rk"] = float(k_cells[0]), float(k_cells[-1])
        row["hybrid_raw"], row["hybrid_craft"] = optional_number(r[6]), optional_number(r[7])
        row["hybrid_delta"] = optional_percent(r[8])
        row["prior_ease"], row["prior_raw"], row["prior_craft"] = (
            optional_number(r[9]), optional_number(r[10]), optional_number(r[11]))
        row["prior_delta"] = optional_percent(r[12])
        row["recipe"] = r[13] if len(r) > 13 else ""
        row["prior_r20"] = optional_number(r[14]) if len(r) > 14 else None
        row["prior_n20"] = optional_number(r[15]) if len(r) > 15 else None
        rows[dataset] = row
    if len(tables) > 1:
        for r in attach_dataset(body_rows(tables[1])):
            dataset = dataset_of(r[0])
            if dataset not in rows or len(r) < 5:
                continue
            points = [(int(a), float(b)) for a, b in re.findall(r"(\d+)\s*:\s*([-+]?\d*\.?\d+)", r[4])]
            if points:
                rows[dataset]["beta_profile"][r[1].strip().lower()] = {
                    "rank": optional_number(r[3]),
                    "index": [p[0] for p in points], "value": [p[1] for p in points],
                }
    return list(rows.values())


def collect_alignment(report_path, data_dir):
    """Alignment rows ordered like DATASETS; the sidecar of a dataset overrides its Markdown row."""
    rows = {r["dataset"]: r for r in parse_alignment_md(report_path)}
    for dataset in DATASETS:
        path = Path(data_dir) / dataset.lower() / "craft" / "craft_features.json"
        if not path.exists():
            continue
        try:
            rows[dataset] = parse_sidecar(path, dataset)
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not read {path}: {exc}", file=sys.stderr)
    return [rows[d] for d in DATASETS if d in rows]


# --------------------------------------------------------------------------------------------------
# Significance
def holm_adjust(pvals):
    order = np.argsort(pvals)
    out = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def parse_significance(path):
    """reports/improvement_significance.md. Tables: per (model, dataset) pair (15 columns: dataset, model,
    users, base, treat, delta, 95% CI, p Wilcoxon, p Holm, lost/won, p McNemar, NDCG delta / CI / p Holm,
    verdict), summary per dataset (13 columns: dataset, pairs, sig R@20, sig N@20, wins R@20, wins N@20,
    CI>0, median gain R@10 / R@20 / N@20 / R@50, min delta, max p), pooled per model, and popularity buckets
    (dataset, model, then base / treat / delta [/ CI] per tail, mid, head). Missing tables give empty lists."""
    tables = safe_read_tables(path)
    out = {"pairs": [], "summary": [], "pooled": [], "popularity": []}
    for table in tables:
        head = " ".join(text for row in table[:2] for text, tag, _, _ in row if tag == "th").lower()
        rows = body_rows(table)
        if "p wilcoxon" in head and "verdict" in head and "p holm" in head and "lost" in head:
            for r in attach_dataset(rows):
                if len(r) < 15 or not r[1]:
                    continue
                low, high = ci_bounds(r[6])
                out["pairs"].append({
                    "dataset": (dataset_of(r[0]) or r[0]).upper(), "model": r[1],
                    "r_delta": percent(r[5]), "ci_low": low, "ci_high": high,
                    "p_holm": p_value(r[8]), "significant": "SIGNIFICANT" in r[14].upper(),
                })
        elif "median relative gain" in head:
            for r in rows:
                if len(r) < 13:
                    continue
                sig_r, total = ratio(r[2])
                out["summary"].append({
                    "dataset": (dataset_of(r[0]) or r[0]).upper(), "pairs": total, "sig_r": sig_r,
                    "median_r10": percent(r[7]), "median_r20": percent(r[8]),
                    "median_r50": percent(r[10]), "min_delta": percent(r[11]),
                })
        elif "p permutation" in head:
            for r in rows:
                if len(r) < 7:
                    continue
                out["pooled"].append({
                    "model": r[0], "mean_gain": percent(r[3]), "p_holm": p_value(r[5]),
                    "significant": "SIGNIFICANT" in r[6].upper(),
                })
        elif "tail" in head and "head" in head:
            for r in attach_dataset(rows):
                if len(r) < 11 or not r[1]:
                    continue
                step = 4 if len(r) >= 14 else 3  # base / treat / delta / CI per bucket, or without the CI
                out["popularity"].append({
                    "dataset": (dataset_of(r[0]) or r[0]).upper(), "model": r[1],
                    "tail_delta": percent(r[4]), "mid_delta": percent(r[4 + step]),
                    "head_delta": percent(r[4 + 2 * step]),
                })
    return out


def parse_significance_history(path, key="craft_vs_raw_test"):
    """Fallback when the Markdown is missing: pairs / pooled / summary from reports/significance_history.json
    (Holm adjustment recomputed over all stored pairs). Popularity buckets are rebuilt as well."""
    out = {"pairs": [], "summary": [], "pooled": [], "popularity": []}
    if path is None or not Path(path).exists():
        return out
    try:
        with open(path, "r", encoding="utf-8") as f:
            store = json.load(f).get(key) or {}
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not read {path}: {exc}", file=sys.stderr)
        return out
    cells = list((store.get("cells") or {}).values())
    rows = [c["row"] for c in cells if "row" in c and "recall@20" in c["row"]]
    if not rows:
        return out
    holm = holm_adjust([r["recall@20"]["p_wilcoxon"] for r in rows])
    for r, q in zip(rows, holm):
        a = r["recall@20"]
        out["pairs"].append({
            "dataset": str(r["dataset"]).upper(), "model": r["model"], "r_delta": a["rel"] * 100.0,
            "ci_low": a["rel_ci"][0] * 100.0, "ci_high": a["rel_ci"][1] * 100.0,
            "p_holm": float(q), "significant": bool(q < 0.05 and a["rel"] > 0),
        })
    for dataset in DATASETS + ["ALL"]:
        sub = [(r, p) for r, p in zip(rows, out["pairs"]) if dataset == "ALL" or p["dataset"] == dataset]
        if not sub:
            continue
        med = lambda k: float(np.median([r[k]["rel"] for r, _ in sub if k in r])) * 100.0  # noqa: E731
        out["summary"].append({
            "dataset": dataset, "pairs": len(sub), "sig_r": sum(p["significant"] for _, p in sub),
            "median_r10": med("recall@10") if all("recall@10" in r for r, _ in sub) else 0.0,
            "median_r20": med("recall@20"),
            "median_r50": med("recall@50") if all("recall@50" in r for r, _ in sub) else 0.0,
            "min_delta": min(p["r_delta"] for _, p in sub),
        })
    pooled = list((store.get("pooled") or {}).values())
    if pooled:
        holm = holm_adjust([p["p_perm"] for p in pooled])
        for p, q in zip(pooled, holm):
            out["pooled"].append({
                "model": p["model"], "mean_gain": p["mean_rel_gain"] * 100.0, "p_holm": float(q),
                "significant": bool(q < 0.05 and p["mean_rel_gain"] > 0),
            })
    buckets = {}
    for c in cells:
        for b in c.get("buckets", []):
            buckets.setdefault((str(b["dataset"]).upper(), b["model"]), {})[b["bucket"]] = b["rel"] * 100.0
    for (dataset, model), v in buckets.items():
        pick = lambda prefix: next((x for k, x in v.items() if k.startswith(prefix)), 0.0)  # noqa: E731
        out["popularity"].append({"dataset": dataset, "model": model, "tail_delta": pick("tail"),
                                  "mid_delta": pick("mid"), "head_delta": pick("head")})
    return out


def parse_dataset_stats(path):
    if not Path(path).exists():
        return []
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
    fig.suptitle("CRAFT-MMRec - Dataset Scale and Sparsity",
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
    fig.suptitle("CRAFT-MMRec - Interaction Profiles",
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
                    "Large tail shares explain why content alignment, the collective prior and the frequency gate matter.",
                    va="top", ha="left", fontsize=9.2, color=TEXT_MUTED,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="none",
                              edgecolor=GRID_COLOR, linewidth=0.9))
    summary_ax.set_title("Sparsity context")
    return finish(fig, out_dir / "10_interaction_profiles.png", dpi)


def datasets_in(rows):
    present = {r["dataset"] for r in rows}
    return [d for d in DATASETS if d in present] + sorted(present - set(DATASETS))


def sig_lookup(significance):
    pairs = (significance or {}).get("pairs") or []
    return {(r["dataset"], r["model"]): r["significant"] for r in pairs}, pairs


def chart_gain_heatmap(comparison, significance, out_dir, dpi):
    datasets = datasets_in(comparison)
    models = sorted({r["model"] for r in comparison})
    matrix = np.full((len(models), len(datasets)), np.nan)
    for row in comparison:
        matrix[models.index(row["model"]), datasets.index(row["dataset"])] = row["r_delta"]

    sig_map, sig_pairs = sig_lookup(significance)
    positive_count = sum(r["r_delta"] > 0 for r in comparison)
    top = max(float(np.nanmax(matrix)), 1.0)
    bottom = min(float(np.nanmin(matrix)), 0.0)

    cmap = LinearSegmentedColormap.from_list(
        "gain", ["#F8DFDF", "#FFF4DC", "#F4FFF6", "#BFE8D8", "#7FCDBB"], N=256
    )
    fig, ax = plt.subplots(figsize=(max(5.5, 1.9 * len(datasets) + 2.4), max(4.0, 0.58 * len(models) + 2.2)))
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=bottom, vmax=top)
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_yticks(range(len(models)), models, fontsize=9)
    for i, model in enumerate(models):
        for j, dataset in enumerate(datasets):
            value = matrix[i, j]
            if np.isnan(value):
                continue
            marker = "*" if sig_map.get((dataset, model), False) else ""
            ax.text(j, i, f"{value:+.1f}{marker}", ha="center", va="center", fontsize=7.5,
                    color="#333333" if value < top * 0.65 else "white")
    subtitle = f"{positive_count}/{len(comparison)} positive"
    if sig_pairs:
        subtitle += f" · {sum(r['significant'] for r in sig_pairs)}/{len(sig_pairs)} Holm-significant (*)"
    ax.set_title(f"CRAFT vs raw: relative R@20 gain by model and dataset\n{subtitle}", pad=14)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Model")
    fig.colorbar(image, ax=ax, shrink=0.72, label="ΔR@20 (%)")
    return finish(fig, out_dir / "01_gain_heatmap.png", dpi)


def chart_dumbbells(baseline, craft, out_dir, dpi):
    common = {r["model"] for r in craft} & {r["model"] for r in baseline}
    raw = defaultdict(list)
    fit = defaultdict(list)
    for row in baseline:
        if row["model"] in common:
            raw[row["dataset"]].append(row)
    for row in craft:
        if row["model"] in common:
            fit[row["dataset"]].append(row)
    datasets = [d for d in DATASETS if raw[d] and fit[d]]
    if not datasets:
        return None
    x = np.arange(len(datasets))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, metric, title in zip(axes, ["r20", "n20"], ["Recall@20", "NDCG@20"]):
        def paired_mean(dataset, key):
            models = {r["model"] for r in raw[dataset]} & {r["model"] for r in fit[dataset]}
            return statistics.mean(r[metric] for r in key[dataset] if r["model"] in models)

        raw_values = [paired_mean(d, raw) for d in datasets]
        fit_values = [paired_mean(d, fit) for d in datasets]
        for i, (before, after) in enumerate(zip(raw_values, fit_values)):
            ax.plot([i, i], [before, after], color="#D9D9D9", linewidth=4, zorder=1)
            ax.scatter(i, before, s=95, color=PALETTE["red"], edgecolor="white", linewidth=0.8,
                       zorder=2, label="Raw baseline" if i == 0 else None)
            ax.scatter(i, after, s=95, color=PALETTE["green"], edgecolor="white", linewidth=0.8,
                       zorder=2, label="CRAFT" if i == 0 else None)
            ax.text(i - 0.12, before, f"{before:.3f}", ha="right", va="center", fontsize=8,
                    color=PALETTE["red"])
            ax.text(i + 0.12, after, f"{after:.3f}", ha="left", va="center", fontsize=8,
                    color=PALETTE["green"])
        deltas = [(after - before) / before * 100.0 for before, after in zip(raw_values, fit_values) if before > 0]
        ax.set_xticks(x, datasets)
        ax.set_title(title)
        ax.set_xlim(-0.55, len(datasets) - 0.45)
        ax.set_ylim(min(raw_values + fit_values) * 0.72, max(raw_values + fit_values) * 1.20)
        if deltas:
            ax.text(0.99, 0.04, f"median Δ {statistics.median(deltas):+.1f}%",
                    transform=ax.transAxes, ha="right", fontsize=9, color=PALETTE["gray"])
        style_axes(ax)
    axes[0].set_ylabel("Mean over common models")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Raw baseline -> CRAFT (same {len(common)} models)", y=0.99)
    return finish(fig, out_dir / "02_raw_to_craft_dumbbells.png", dpi)


def chart_alignment_probe_bars(alignment, out_dir, dpi):
    rows = [r for r in alignment if r.get("hybrid_raw") is not None and r.get("hybrid_craft") is not None]
    if not rows:
        return None
    labels = [r["dataset"] for r in rows]
    x = np.arange(len(rows))
    gain = lambda value: f"{value:+.1f}%" if value is not None else ""  # noqa: E731

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    hybrid = axes[0]
    width = 0.34
    raw = [r["hybrid_raw"] for r in rows]
    craft = [r["hybrid_craft"] for r in rows]
    hybrid.bar(x - width / 2, raw, width, color=PALETTE["red"], alpha=0.88, label="Raw")
    hybrid.bar(x + width / 2, craft, width, color=PALETTE["green"], alpha=0.88, label="OC-BASA")
    for i, r in enumerate(rows):
        hybrid.text(i - width / 2, raw[i], f"{raw[i]:.3f}", ha="center", va="bottom", fontsize=8)
        hybrid.text(i + width / 2, craft[i], f"{craft[i]:.3f}", ha="center", va="bottom", fontsize=8)
        hybrid.text(i, max(raw[i], craft[i]) * 1.09, gain(r["hybrid_delta"]),
                    ha="center", fontsize=8, color=PALETTE["green"])
    hybrid.set_title("Hybrid probe")
    hybrid.set_ylabel("Recall@20")
    hybrid.set_ylim(0, max(raw + craft) * 1.30)
    hybrid.legend(frameon=False, loc="upper left")

    prior = axes[1]
    width = 0.25
    series = [
        ("EASE", [r["prior_ease"] for r in rows], PALETTE["blue"]),
        ("Raw side", [r["prior_raw"] for r in rows], PALETTE["red"]),
        ("OC-BASA side", [r["prior_craft"] for r in rows], PALETTE["green"]),
    ]
    values_all = [v for _, values, _ in series for v in values if v is not None]
    for offset, (name, values, color) in zip((-width, 0, width), series):
        prior.bar(x + offset, [v or 0.0 for v in values], width, color=color, alpha=0.88, label=name)
        for i, value in enumerate(values):
            if value is not None:
                prior.text(i + offset, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7.5)
    for i, r in enumerate(rows):
        top = max([v for v in (r["prior_ease"], r["prior_raw"], r["prior_craft"]) if v is not None] or [0.0])
        prior.text(i, top * 1.10, gain(r["prior_delta"]), ha="center", fontsize=8, color=PALETTE["green"])
    prior.set_title("Prior probe")
    prior.set_ylim(0, (max(values_all) if values_all else 1.0) * 1.32)
    prior.legend(frameon=False, loc="upper left", ncol=3)

    for ax in axes:
        ax.set_xticks(x, labels)
        style_axes(ax)
    fig.suptitle("Alignment probes (train/validation only)", y=0.99)
    return finish(fig, out_dir / "03_alignment_probe_bars.png", dpi)


def softplus(value):
    return np.log1p(np.exp(value))


def alpha_curve(alpha, omega, freq):
    """Freq-SAPF gate alpha(f) = softplus(b + omega * clip(log 30 - log f, -log 30, log 30)), b = softplus^-1(alpha)
    (alpha is the stored gate value at f = 30)."""
    b = np.log(np.expm1(max(float(alpha), 1e-6)))
    phi = np.clip(np.log(FREQ_REF) - np.log(np.maximum(freq, 1.0)), -np.log(FREQ_REF), np.log(FREQ_REF))
    return softplus(b + float(omega or 0.0) * phi)


def gate_rows(comparison):
    return [r for r in comparison if r.get("alpha") is not None]


def chart_beta_alpha(alignment, comparison, out_dir, dpi):
    """Per-dataset OC-BASA recipe (beta, K, beta_k profile) and the learned Freq-SAPF gate alpha(f)."""
    gates = gate_rows(comparison)
    have_align = any(r.get("beta_text") is not None for r in alignment)
    if not have_align and not gates:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1, 1.1, 1.2]})

    beta_ax, prof_ax, alpha_ax = axes
    if have_align:
        rows = [r for r in alignment if r.get("beta_text") is not None]
        labels = [r["dataset"] for r in rows]
        x = np.arange(len(rows))
        width = 0.34
        beta_text = [r["beta_text"] or 0.0 for r in rows]
        beta_image = [r["beta_image"] or 0.0 for r in rows]
        beta_ax.bar(x - width / 2, beta_text, width, color=PALETTE["blue"], alpha=0.88, label="β text")
        beta_ax.bar(x + width / 2, beta_image, width, color=PALETTE["orange"], alpha=0.88, label="β image")
        top = max(beta_text + beta_image + [0.1])
        for i, r in enumerate(rows):
            beta_ax.text(i - width / 2, beta_text[i], f"{beta_text[i]:.2f}", ha="center", va="bottom", fontsize=8)
            beta_ax.text(i + width / 2, beta_image[i], f"{beta_image[i]:.2f}", ha="center", va="bottom", fontsize=8)
            if r.get("k") is not None:
                k_txt = f"K = {int(r['k'])}"
                if r.get("k_eig") is not None:
                    k_txt += f"  (K_eig {int(r['k_eig'])})"
                beta_ax.text(i, top * 1.17, k_txt, ha="center", va="bottom", fontsize=8.5,
                             fontweight="bold", color=PANEL_COLORS.get(r["dataset"], TEXT_DARK))
        beta_ax.set_xticks(x, labels)
        beta_ax.set_ylim(0, top * 1.38)
        beta_ax.set_ylabel("Chosen weight β")
        beta_ax.set_title("OC-BASA weight β and behaviour clusters K")
        beta_ax.legend(frameon=False, loc="upper left", fontsize=8.5)
        style_axes(beta_ax)

        drawn = False
        for r in rows:
            for modality, style in (("text", "-"), ("image", "--")):
                prof = r["beta_profile"].get(modality)
                if not prof or len(prof["index"]) < 2:
                    continue
                color = PANEL_COLORS.get(r["dataset"], PALETTE["blue"])
                prof_ax.plot(prof["index"], prof["value"], style, marker="o", markersize=3.5,
                             linewidth=1.8, color=color, alpha=0.9,
                             label=f"{r['dataset'].title()} {modality}")
                drawn = True
        if drawn:
            prof_ax.set_xscale("log", base=2)
            prof_ax.set_xlabel("Content direction k (1 = leading, kept exactly)")
            prof_ax.set_ylabel("β_k = β (1 - S_k2 / S_12)")
            prof_ax.set_title("Per-direction blend profile β_k")
            prof_ax.legend(frameon=False, fontsize=7.4, ncol=2, loc="upper left")
            style_axes(prof_ax, axis="both")
        else:
            prof_ax.axis("off")
            prof_ax.text(0.5, 0.5, "no β_k profile found\n(data/<ds>/craft/craft_features.json or\nthe alignment report profile table)",
                         ha="center", va="center", color=TEXT_MUTED, fontsize=9.5)
    else:
        for ax in (beta_ax, prof_ax):
            ax.axis("off")
            ax.text(0.5, 0.5, "no alignment results found", ha="center", va="center", color=TEXT_MUTED)

    if gates:
        freq = np.logspace(0, 3, 160)
        for dataset in datasets_in(gates):
            sub = [r for r in gates if r["dataset"] == dataset]
            curves = np.array([alpha_curve(r["alpha"], r.get("omega"), freq) for r in sub])
            color = PANEL_COLORS.get(dataset, PALETTE["blue"])
            alpha_ax.fill_between(freq, curves.min(0), curves.max(0), color=color, alpha=0.14, linewidth=0)
            alpha_ax.plot(freq, np.median(curves, axis=0), color=color, linewidth=2.2,
                          label=f"{dataset.title()} (median of {len(sub)})")
        alpha_ax.axvline(FREQ_REF, color=PALETTE["gray"], linestyle=":", linewidth=1.0)
        alpha_ax.text(FREQ_REF * 1.06, alpha_ax.get_ylim()[0], "f = 30", fontsize=8, color=PALETTE["gray"], va="bottom")
        alpha_ax.set_xscale("log")
        alpha_ax.set_xlabel("Item train frequency f (log scale)")
        alpha_ax.set_ylabel("Prior weight α(f)")
        alpha_ax.set_title("Freq-SAPF gate α(f) = softplus(b + ω φ(f)); band = min-max over models")
        alpha_ax.title.set_fontsize(10.5)
        alpha_ax.legend(frameon=False, fontsize=8.5, loc="best")
        style_axes(alpha_ax, axis="both")
    else:
        alpha_ax.axis("off")
        alpha_ax.text(0.5, 0.5, "no Freq-SAPF gate values found\n(CRAFT records with alpha / omega)",
                      ha="center", va="center", color=TEXT_MUTED, fontsize=9.5)

    recipe_lines = [f"{r['dataset']}: {r['recipe']}" for r in alignment if r.get("recipe")]
    if recipe_lines:
        fig.text(0.5, 0.01, "Prior recipe  " + "   |   ".join(recipe_lines),
                 ha="center", fontsize=7.2, color=PALETTE["gray"])
    fig.suptitle("CRAFT recipe: OC-BASA β / K / β_k profile and Freq-SAPF gate", y=0.99)
    return finish(fig, out_dir / "04_beta_K_and_gate.png", dpi)


def chart_gate_curves(comparison, profiles, out_dir, dpi):
    """alpha(f) of every CRAFT model on every dataset (stored b and omega), over the item-frequency range."""
    gates = gate_rows(comparison)
    if not gates:
        return None
    datasets = datasets_in(gates)
    columns = 2 if len(datasets) > 1 else 1
    rows_count = math.ceil(len(datasets) / columns)
    freq = np.logspace(0, 3, 200)
    degrees = {p["dataset"]: p["item_degrees"] for p in profiles or []}

    fig, axes = plt.subplots(rows_count, columns, figsize=(7.4 * columns, 4.6 * rows_count + 0.8),
                             squeeze=False)
    fig.suptitle("CRAFT - Freq-SAPF gate curves α(f)", y=0.985, fontsize=17, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.945,
             "α(f) = softplus(b + ω · clip(log 30 - log f, ±log 30)) from each trained checkpoint · "
             "blue: ω > 0 (prior weighs more on tail items) · red: ω < 0 · gray bars: item-degree histogram",
             ha="center", fontsize=9.0, color=TEXT_MUTED)
    flat = axes.ravel()
    for ax, dataset in zip(flat, datasets):
        sub = [r for r in gates if r["dataset"] == dataset]
        if dataset in degrees:
            deg = degrees[dataset]
            edges = np.logspace(0, 3, 31)
            hist, _ = np.histogram(np.clip(deg, 1, 999), bins=edges)
            shade = ax.twinx()
            shade.bar(np.sqrt(edges[:-1] * edges[1:]), hist / max(hist.max(), 1), width=np.diff(edges),
                      color="#CFCFCF", alpha=0.45, zorder=0)
            shade.set_ylim(0, 4.0)
            shade.set_yticks([])
            for side in shade.spines.values():
                side.set_visible(False)
            ax.set_zorder(shade.get_zorder() + 1)
            ax.patch.set_visible(False)
        curves = []
        for r in sub:
            curve = alpha_curve(r["alpha"], r.get("omega"), freq)
            curves.append(curve)
            color = PALETTE["blue"] if (r.get("omega") or 0.0) >= 0 else PALETTE["red"]
            ax.plot(freq, curve, color=color, linewidth=1.0, alpha=0.5)
        median = np.median(np.array(curves), axis=0)
        ax.plot(freq, median, color=PANEL_COLORS.get(dataset, TEXT_DARK), linewidth=2.8, label="median")
        ax.axvline(FREQ_REF, color=PALETTE["gray"], linestyle=":", linewidth=1.0)
        omegas = [r.get("omega") or 0.0 for r in sub]
        tails = [r["alpha_tail"] for r in sub if r.get("alpha_tail") is not None]
        heads = [r["alpha_head"] for r in sub if r.get("alpha_head") is not None]
        info = f"{len(sub)} models · median ω {statistics.median(omegas):+.2f}"
        if tails and heads:
            info += f" · α tail {statistics.median(tails):.2f} / head {statistics.median(heads):.2f}"
        ax.set_title(f"{dataset.title()}\n{info}", fontsize=10.5)
        ax.set_xscale("log")
        ax.set_xlabel("Item train frequency f (log scale)")
        ax.set_ylabel("α(f)")
        ax.set_ylim(bottom=0)
        style_axes(ax, axis="both")
    for ax in flat[len(datasets):]:
        ax.axis("off")
    return finish(fig, out_dir / "12_gate_curves.png", dpi)


def chart_significance_forest(significance, out_dir, dpi):
    summary = {r["dataset"]: r for r in significance["summary"]}
    pairs = significance["pairs"]
    pooled = significance["pooled"]
    order = [d for d in DATASETS + ["ALL"] if d in summary and (d == "ALL" or any(p["dataset"] == d for p in pairs))]
    if not order:
        return None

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
    span = max(max(highs), max(medians)) - min(min(lows), 0.0)
    for i, label in enumerate(labels):
        ax.text(max(highs[i], medians[i]) + 0.03 * span, i, label, va="center", fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlabel("Median relative R@20 gain (%) with median 95% CI")
    ax.set_xlim(min(min(lows), 0.0) - 0.08 * span, max(max(highs), max(medians)) + 0.3 * span)
    ax.set_title("Significance of CRAFT R@20 gains over raw (Holm-adjusted)")
    if pooled:
        pooled_sig = sum(r["significant"] for r in pooled)
        ax.text(0.99, -0.16,
                f"{pooled_sig}/{len(pooled)} pooled models significant · labels show significant/total pairs",
                transform=ax.transAxes, ha="right", fontsize=8.5, color=PALETTE["gray"])
    style_axes(ax, axis="x")
    return finish(fig, out_dir / "05_significance_forest.png", dpi)


def chart_popularity_gains(popularity, out_dir, dpi):
    datasets = datasets_in(popularity)
    if not datasets:
        return None
    buckets = [("tail_delta", "Tail", PALETTE["blue"]),
               ("mid_delta", "Mid", PALETTE["green"]),
               ("head_delta", "Head", PALETTE["orange"])]
    medians = {}
    for key, _, _ in buckets:
        medians[key] = [
            statistics.median(r[key] for r in popularity if r["dataset"] == dataset)
            for dataset in datasets
        ]
    all_values = [value for values in medians.values() for value in values]
    cap = max(100.0, math.ceil(np.percentile(all_values, 97.5) / 50.0) * 50.0)
    floor = min(0.0, min(all_values))

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    x = np.arange(len(datasets))
    width = 0.25
    for offset, (key, name, color) in zip((-width, 0, width), buckets):
        values = medians[key]
        bars = ax.bar(x + offset, np.clip(values, floor, cap), width, color=color, alpha=0.88, label=name)
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + (cap * 0.02 if height >= 0 else -cap * 0.02),
                    f"{value:+.0f}", ha="center", va="bottom" if height >= 0 else "top", fontsize=7.8)

    ax.set_xticks(x, datasets)
    ax.set_ylabel("Median relative R@20 gain (%)")
    ax.set_ylim(floor * 1.2 if floor < 0 else 0, cap * 1.18)
    ax.set_title(f"Gain by test-item popularity bucket\nbar display capped at {cap:.0f}%; labels show true median gains")
    ax.legend(frameon=False, loc="upper right", ncol=3)
    style_axes(ax)
    return finish(fig, out_dir / "06_popularity_gains.png", dpi)


def chart_gain_cube_3d(comparison, significance, out_dir, dpi):
    datasets = datasets_in(comparison)
    models = sorted({r["model"] for r in comparison})
    by_pair = {(r["dataset"], r["model"]): r for r in comparison}
    sig_map, _ = sig_lookup(significance)

    cmap = LinearSegmentedColormap.from_list(
        "ndcg_gain", ["#F8DFDF", "#FFF4DC", "#F4FFF6", "#BFE8D8", "#7FCDBB"], N=256
    )
    ndcg_values = [r["n_delta"] for r in comparison]
    norm = plt.Normalize(vmin=min(0, min(ndcg_values)), vmax=max(max(ndcg_values), 1e-6))
    scalar_map = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)

    fig = plt.figure(figsize=(13.5, 9.2))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    width = 0.68
    for x, dataset in enumerate(datasets):
        for y, model in enumerate(models):
            row = by_pair.get((dataset, model))
            if row is None:
                continue
            color = cmap(norm(row["n_delta"]))
            ax.bar3d(x - width / 2, y - width / 2, 0, width, width, row["r_delta"],
                     color=color, edgecolor="none", shade=True, alpha=0.94)

    sig_points = [
        (datasets.index(d), models.index(m), by_pair[(d, m)]["r_delta"])
        for (d, m), significant in sig_map.items()
        if significant and (d, m) in by_pair
    ]
    if sig_points:
        ax.scatter([p[0] for p in sig_points], [p[1] for p in sig_points],
                   [p[2] + 1.5 for p in sig_points], color="#2B2B2B", s=7,
                   depthshade=False, label="Holm-significant")
        ax.legend(loc="upper left", frameon=False, fontsize=9)

    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_yticks(range(len(models)), models, fontsize=6.8)
    ax.set_xlabel("Dataset", labelpad=10)
    ax.set_ylabel("Model", labelpad=10)
    ax.set_zlabel("ΔR@20 (%)", labelpad=10)
    zmax = max(r["r_delta"] for r in comparison)
    zmin = min(0.0, min(r["r_delta"] for r in comparison))
    ax.set_zlim(zmin * 1.12, max(zmax, 1.0) * 1.12)
    ax.set_box_aspect((4.5, 12, 4.5))
    ax.view_init(elev=25, azim=-58)
    ax.grid(True, color="#E2E2E2", linewidth=0.6)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.line.set_color("#888888")

    colorbar = fig.colorbar(scalar_map, ax=ax, shrink=0.56, pad=0.09)
    colorbar.set_label("ΔNDCG@20 (%)")
    fig.suptitle("CRAFT gain cube: height = ΔR@20, color = ΔNDCG@20", y=0.99)
    note = "Dark caps mark Holm-significant gains; " if sig_points else ""
    fig.text(0.5, 0.015, note + "orthographic view keeps relative heights comparable.",
             ha="center", fontsize=8.2, color=PALETTE["gray"])
    return finish(fig, out_dir / "07_gain_cube_3d.png", dpi)


def chart_model_comparison_dashboard(craft, comparison, out_dir, dpi, top_k=5, label="craft"):
    craft = [r for r in craft if r["dataset"] in DATASETS]
    if not craft:
        return None
    all_models = sorted({r["model"] for r in craft})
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
    if label != "craft":  # no raw-vs-CRAFT delta for a baseline-only dashboard
        bar_series = bar_series[:2]

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("CRAFT-MMRec - Model Comparison Dashboard",
                 y=0.982, fontsize=18, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.945,
             f"{'OC-BASA features + Freq-SAPF prior fusion' if label == 'craft' else 'Raw features (baseline only)'} · top {top_k} models per dataset by R@20 · radar axes normalized per panel",
             ha="center", fontsize=10.5, color=TEXT_MUTED)

    outer = GridSpec(2, 2, left=0.045, right=0.985, top=0.91, bottom=0.14,
                     wspace=0.16, hspace=0.27)

    for panel_index, dataset in enumerate(DATASETS):
        rows = sorted([r for r in craft if r["dataset"] == dataset],
                      key=lambda r: r["r20"], reverse=True)[:top_k]
        if not rows:
            continue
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
        fig.text(icon_x, icon_y, "CR", ha="center", va="center", fontsize=6.5,
                 color="white", fontweight="bold", zorder=21)
        fig.text(x0 + 0.052, y1 - 0.019, dataset.title(), ha="left", va="center",
                 fontsize=11, fontweight="bold", color="white", zorder=21,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor=color, edgecolor="none"))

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
            key: [delta_map.get((dataset, row["model"]), 0.0) if key == "delta" else row[key] for row in rows]
            for key, _, _, _ in bar_series
        }
        offsets = [(i - (len(bar_series) - 1) / 2) * bar_width for i in range(len(bar_series))]
        for offset, (key, _, bar_color, formatter) in zip(offsets, bar_series):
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
        bar_ax.set_ylim(min(0.0, min(min(values) for values in bar_values.values()) * 1.22),
                        max(max(max(values) for values in bar_values.values()), 1e-6) * 1.22)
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
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace("-", "-")
    if not text or text == "-":
        return None
    try:
        return float(text)
    except ValueError:
        match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        return float(match.group(0)) if match else None


def optional_percent(value):
    text = str(value).strip()
    if not text or text == "-":
        return None
    if text.endswith("%"):
        text = text[:-1]
    if text.lower().endswith("pp"):
        text = text[:-2]
    return optional_number(text)


# --------------------------------------------------------------------------------------------------
# Ablation (scripts/ablation.py): reports/ablation_<dataset>.json = {"dataset", "design", "meta",
# "results": {MODEL: {arm: Recall@20 or null}}}; reports/ablation*.md has one row per (dataset, model) with
# columns dataset, model, then Recall@20 of raw, ocbasa_only, bapca_only, raw_fixed, raw_sapf, raw_freqsapf, craft.
def parse_ablation_json(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    dataset = str(payload.get("dataset") or Path(path).stem.replace("ablation_", "")).upper()
    rows = []
    for model, cell in (payload.get("results") or {}).items():
        if not isinstance(cell, dict):
            continue
        arms = {arm: optional_number(cell.get(arm)) for arm in ARM_ORDER}
        rows.append({"dataset": dataset, "model": str(model), "arms": arms})
    return rows


def parse_ablation_md(path):
    tables = safe_read_tables(path)
    if not tables:
        return []
    rows = []
    for r in attach_dataset(body_rows(tables[0])):
        if len(r) < 2 + len(ARM_ORDER) or not r[1]:
            continue
        dataset = dataset_of(r[0])
        if dataset is None:
            continue
        rows.append({
            "dataset": dataset, "model": r[1],
            "arms": {arm: optional_number(r[2 + i]) for i, arm in enumerate(ARM_ORDER)},
        })
    return rows


def parse_ablation(path):
    path = Path(path)
    return parse_ablation_json(path) if path.suffix.lower() == ".json" else parse_ablation_md(path)


def discover_ablation(reports_dir):
    """Per-dataset JSON results (the resume state, preferred); else the Markdown reports. Smoke runs are ignored."""
    reports_dir = Path(reports_dir)
    jsons = [p for p in sorted(reports_dir.glob("ablation_*.json")) if "_smoke" not in p.name]
    if jsons:
        return jsons
    return [p for p in sorted(reports_dir.glob("ablation*.md")) if "_smoke" not in p.name]


def collect_ablation(paths, records=None):
    """Ablation rows ordered by dataset and model; raw / craft cells that are empty are filled from the
    history records (the ablation matches its raw and craft arms to benchmark_history.json)."""
    rows = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        try:
            rows.extend(parse_ablation(path))
        except Exception as exc:  # noqa: BLE001
            print(f"warning: could not read {path}: {exc}", file=sys.stderr)
    dedup = {}
    for row in rows:
        dedup[(row["dataset"], row["model"].upper())] = row
    history = {
        mode: {(r["dataset"], r["model"].upper()): r["r20"] for r in runs_from_history(records or [], mode)[0]}
        for mode in ("raw", "craft")
    }
    for (dataset, model), row in dedup.items():
        for mode in ("raw", "craft"):
            if row["arms"].get(mode) is None and (dataset, model) in history[mode]:
                row["arms"][mode] = history[mode][(dataset, model)]
    order = {dataset: index for index, dataset in enumerate(DATASETS)}
    return sorted(dedup.values(), key=lambda r: (order.get(r["dataset"], len(order)), r["model"].upper()))


def chart_ablation_arms(ablation, out_dir, dpi):
    """Test Recall@20 of every ablation arm per (dataset, model)."""
    rows = [r for r in ablation if sum(v is not None for v in r["arms"].values()) >= 2]
    if not rows:
        return None
    arms = [a for a in ARM_ORDER if any(r["arms"].get(a) is not None for r in rows)]
    datasets = datasets_in(rows)
    columns = 2 if len(datasets) > 1 else 1
    rows_count = max(1, math.ceil(len(datasets) / columns))

    fig = plt.figure(figsize=(15.2 if columns == 2 else 9.6, 4.9 * rows_count + 1.4))
    fig.suptitle("CRAFT-MMRec - Ablation Arms", y=0.985, fontsize=17, fontweight="bold", color=TEXT_DARK)
    fig.text(0.5, 0.947,
             "Test Recall@20 per cell · Raw and CRAFT from matched history · other arms from scripts/ablation.py · "
             "missing bars are cells not run yet",
             ha="center", fontsize=9.3, color=TEXT_MUTED)

    gains = {a: [] for a in arms if a != "raw"}
    for panel, dataset in enumerate(datasets):
        ax = fig.add_subplot(rows_count, columns, panel + 1)
        sub = sorted([r for r in rows if r["dataset"] == dataset],
                     key=lambda r: (-(r["arms"].get("raw") or 0.0), r["model"]))
        x = np.arange(len(sub))
        width = 0.84 / len(arms)
        top = max((v for r in sub for v in r["arms"].values() if v is not None), default=0.0)
        for i, arm in enumerate(arms):
            offset = (i - (len(arms) - 1) / 2) * width
            values = [r["arms"].get(arm) for r in sub]
            heights = [v if v is not None else 0.0 for v in values]
            bars = ax.bar(x + offset, heights, width * 0.94, color=ARM_COLOR[arm], alpha=0.92,
                          label=ARM_LABEL[arm])
            for bar, value in zip(bars, values):
                if value is None:
                    continue
                ax.text(bar.get_x() + bar.get_width() / 2, value + top * 0.01, f"{value:.3f}",
                        ha="center", va="bottom", fontsize=5.6, rotation=90, color=TEXT_DARK)
        local = {}
        for arm in gains:
            vals = [100.0 * (r["arms"][arm] / r["arms"]["raw"] - 1.0) for r in sub
                    if r["arms"].get(arm) is not None and r["arms"].get("raw")]
            gains[arm].extend(vals)
            if vals:
                local[arm] = statistics.median(vals)
        subtitle = " | ".join(f"{ARM_LABEL[a]} {local[a]:+.1f}%" for a in ("ocbasa_only", "raw_freqsapf", "craft")
                              if a in local)
        ax.set_title(f"{dataset.title()}" + (f"\nmedian gain vs raw: {subtitle}" if subtitle else ""),
                     fontsize=10, pad=8)
        ax.set_xticks(x, [r["model"] for r in sub], rotation=24, ha="right", fontsize=8)
        ax.set_ylabel("Test Recall@20")
        ax.set_ylim(0, top * 1.28 if top else 1.0)
        style_axes(ax)
    for panel in range(len(datasets), rows_count * columns):
        fig.add_subplot(rows_count, columns, panel + 1).axis("off")

    handles = [Line2D([0], [0], color=ARM_COLOR[a], linewidth=6, label=ARM_LABEL[a]) for a in arms]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(arms),
               frameon=False, fontsize=8.5)
    overall = " · ".join(f"{ARM_LABEL[a]} {statistics.median(v):+.1f}%" for a, v in gains.items() if v)
    if overall:
        fig.text(0.5, 0.032, "Median gain vs raw over all cells: " + overall,
                 ha="center", fontsize=8.6, color=TEXT_MUTED)
    return finish(fig, out_dir / "11_ablation_arms.png", dpi, tight=False)


def skip(name, reason):
    print(f"[skip] {name}: {reason}")
    return None


def run_chart(name, fn, *args, **kwargs):
    """Run one chart; a failure is reported and skipped so the other figures still render."""
    try:
        path = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        plt.close("all")
        return skip(name, f"failed ({type(exc).__name__}: {exc})")
    if path is None:
        return skip(name, "nothing to plot")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports",
                        help="directory holding the reports; the per-file flags below default to files inside it")
    parser.add_argument("--history", type=Path, default=None,
                        help="benchmark_history.json (default <reports-dir>/benchmark_history.json)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="baseline_report.md, used only if the history has no raw records")
    parser.add_argument("--alignment", type=Path, default=None,
                        help="alignment_report.md (default <reports-dir>/alignment_report.md)")
    parser.add_argument("--craft", type=Path, default=None,
                        help="craft_report.md, used only if the history has no craft records "
                             "(default <reports-dir>/craft_report.md)")
    parser.add_argument("--significance", type=Path, default=None,
                        help="improvement_significance.md (default <reports-dir>/improvement_significance.md)")
    parser.add_argument("--significance-history", type=Path, default=None,
                        help="significance_history.json fallback (default <reports-dir>/significance_history.json)")
    parser.add_argument("--ablation", type=Path, nargs="+", default=None,
                        help="Ablation results (.json or .md); default auto-discovers reports/ablation_<ds>.json, "
                             "else reports/ablation*.md")
    parser.add_argument("--dataset-stats", type=Path, default=ROOT / "README.md")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=ROOT / "images/report_figures")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--dashboard-top-k", type=int, default=5)
    parser.add_argument("--keep-existing", action="store_true",
                        help="do not delete existing *.png in the output directory first")
    parser.add_argument("--check", action="store_true", help="print parsed row counts and exit")
    args = parser.parse_args()

    reports = args.reports_dir
    history_path = args.history or reports / "benchmark_history.json"
    baseline_path = args.baseline or reports / "baseline_report.md"
    alignment_path = args.alignment or reports / "alignment_report.md"
    craft_path = args.craft or reports / "craft_report.md"
    significance_path = args.significance or reports / "improvement_significance.md"
    sig_history_path = args.significance_history or reports / "significance_history.json"

    records = load_history(history_path)
    baseline = runs_from_history(records, "raw")[0] or parse_baseline(baseline_path)
    craft = runs_from_history(records, "craft")[0]
    comparison = comparison_from_history(records)
    if not craft:
        craft, comparison_md = parse_craft_md(craft_path)
        comparison = merge_gate(comparison_md, records)
    elif not comparison and craft_path.exists():
        comparison = merge_gate(parse_craft_md(craft_path)[1], records)
    alignment = collect_alignment(alignment_path, args.data_dir)
    significance = parse_significance(significance_path)
    if not significance["pairs"]:
        significance = parse_significance_history(sig_history_path)
    try:
        dataset_stats = parse_dataset_stats(args.dataset_stats)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not read {args.dataset_stats}: {exc}", file=sys.stderr)
        dataset_stats = []
    try:
        interaction_profiles = collect_interaction_profiles(args.data_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not read interaction files: {exc}", file=sys.stderr)
        interaction_profiles = []
    ablation_paths = args.ablation if args.ablation is not None else discover_ablation(reports)
    ablation = collect_ablation(ablation_paths, records)

    counts = {
        "baseline": len(baseline), "craft": len(craft), "comparison": len(comparison),
        "alignment": len(alignment),
        "sig_pairs": len(significance["pairs"]), "sig_summary": len(significance["summary"]),
        "sig_pooled": len(significance["pooled"]), "sig_popularity": len(significance["popularity"]),
        "dataset_stats": len(dataset_stats), "interaction_profiles": len(interaction_profiles),
        "ablation": len(ablation),
        "gate_rows": len(gate_rows(comparison)),
    }
    print("parsed:", counts)
    if args.check:
        return 0

    configure_fonts()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.keep_existing:
        for stale in sorted(args.out_dir.glob("*.png")):
            stale.unlink()

    out, dpi = args.out_dir, args.dpi
    jobs = []

    def add(name, needs, ok, fn, *a, **kw):
        jobs.append((name, needs, ok, fn, a, kw))

    add("01_gain_heatmap", "raw + craft runs in the history (or craft_report.md)", bool(comparison),
        chart_gain_heatmap, comparison, significance, out, dpi)
    add("02_raw_to_craft_dumbbells", "raw and craft runs", bool(baseline and craft),
        chart_dumbbells, baseline, craft, out, dpi)
    add("03_alignment_probe_bars", "alignment report / craft_features.json", bool(alignment),
        chart_alignment_probe_bars, alignment, out, dpi)
    add("04_beta_K_and_gate", "alignment results or CRAFT gate values", bool(alignment or gate_rows(comparison)),
        chart_beta_alpha, alignment, comparison, out, dpi)
    add("05_significance_forest", "improvement_significance.md or significance_history.json",
        bool(significance["pairs"] and significance["summary"]),
        chart_significance_forest, significance, out, dpi)
    add("06_popularity_gains", "popularity table of the significance report", bool(significance["popularity"]),
        chart_popularity_gains, significance["popularity"], out, dpi)
    add("07_gain_cube_3d", "raw + craft runs", bool(comparison),
        chart_gain_cube_3d, comparison, significance, out, dpi)
    add("08_model_comparison_dashboard", "craft or raw runs", bool(craft or baseline),
        chart_model_comparison_dashboard, craft or baseline, comparison, out, dpi, args.dashboard_top_k,
        "craft" if craft else "raw")
    add("09_dataset_scale", "dataset statistics in README.md", bool(dataset_stats),
        chart_dataset_scale, dataset_stats, out, dpi)
    add("10_interaction_profiles", "data/<ds>/<ds>.inter files", bool(interaction_profiles),
        chart_interaction_profiles, interaction_profiles, out, dpi)
    add("11_ablation_arms", "reports/ablation_<ds>.json", bool(ablation),
        chart_ablation_arms, ablation, out, dpi)
    add("12_gate_curves", "CRAFT records with alpha / omega", bool(gate_rows(comparison)),
        chart_gate_curves, comparison, interaction_profiles, out, dpi)

    outputs = []
    for name, needs, ok, fn, a, kw in jobs:
        if not ok:
            skip(name, f"missing input ({needs})")
            continue
        path = run_chart(name, fn, *a, **kw)
        if path is not None:
            outputs.append(path)
    for path in outputs:
        print(path)
    print(f"{len(outputs)}/{len(jobs)} figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
