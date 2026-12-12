#!/usr/bin/env python3
"""Build the CRAFT-MMRec dashboard payload and inline it into index.html.

index.html is a single static file with no fetch(), so it also works from file://. All CRAFT numbers it
shows come from one JSON payload that this script writes between two marker comments:

    const CRAFT_PAYLOAD = /*CRAFT_DATA_BEGIN*/ {...} /*CRAFT_DATA_END*/;

Inputs (every one of them may be missing; a missing input becomes null / "pending" in the payload):
    reports/benchmark_history.json      raw and craft run records (feature_mode 'raw' / 'craft')
    reports/significance_history.json   key 'craft_vs_raw_test' (paired tests, craft vs raw)
    reports/ablation_<ds>.json          ablation arms per dataset (ablation_<ds>_smoke.json is ignored)
    data/<ds>/craft/craft_features.json OC-BASA / cluster / prior sidecar per dataset

Only index.html is written, and only between the markers; running the script twice gives the same file
(the payload has no timestamp, it carries a content digest instead).

Usage:
    python3 scripts/build_dashboard.py
    python3 scripts/build_dashboard.py --dry-run          # print the payload summary, write nothing
    python3 scripts/build_dashboard.py --print-payload    # print the payload JSON, write nothing
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEGIN, END = "/*CRAFT_DATA_BEGIN*/", "/*CRAFT_DATA_END*/"
DATASETS = ["baby", "clothing", "elec", "sports"]
MULTIMODAL = [
    "ItemKNNCBF", "VBPR", "GRCN", "MGCN", "MSCA", "MVGAE", "SLMRec", "SMORE", "MMGCN", "FREEDOM",
    "PGL", "DualGNN", "BM3", "LGMRec", "DRAGON", "MMGCF", "LATTICE",
]
ID_ONLY = ["BPR", "LightGCN", "LayerGCN", "SELFCFED_LGN"]
ARMS = ["raw", "ocbasa_only", "bapca_only", "raw_fixed", "raw_sapf", "raw_freqsapf", "craft"]
ARM_LABEL = {
    "raw": "Raw",
    "ocbasa_only": "OC-BASA-only",
    "bapca_only": "BaPCA-only",
    "raw_fixed": "Raw+Fixed",
    "raw_sapf": "Raw+SAPF",
    "raw_freqsapf": "Raw+Freq-SAPF",
    "craft": "CRAFT",
}
# alpha_i = softplus(b + omega phi_i): defaults of src/common/prior_fusion.py (FUSION_DEFAULTS)
GATE_DEFAULTS = {"b0": -0.4328, "omega0": 0.0, "freq_ref": 30, "c_phi": 3.4012, "alpha0": 0.5}
HOLM_ALPHA = 0.05
METRICS = ["recall@10", "recall@20", "recall@50", "ndcg@10", "ndcg@20", "ndcg@50"]


def path(*parts):
    return os.path.join(ROOT, *parts)


def load_json(p):
    """Parsed JSON, or None when the file is missing or unreadable."""
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def compact_run(r):
    """One benchmark record -> the fields the dashboard reads."""
    out = {
        "dataset": str(r.get("dataset", "")).lower(),
        "model": r.get("model"),
        "epochs": r.get("epochs"),
        "time_taken": r.get("time_taken"),
        "time_sec": num(r.get("time_sec")),
        "valid_r20": num(r.get("best_valid_r20")),
        "status": r.get("status"),
    }
    for m in METRICS:
        out[m] = num(r.get(m))
    for k in ("alpha", "omega", "alpha_tail", "alpha_head"):
        if num(r.get(k)) is not None:
            out[k] = num(r.get(k))
    return out


def build_runs(history):
    runs = {"raw": [], "craft": []}
    seen = {}
    for r in history if isinstance(history, list) else []:
        if not isinstance(r, dict) or not r.get("model") or not r.get("dataset"):
            continue
        mode = str(r.get("feature_mode", "raw")).lower()
        # failed runs are stored with recall@20 = 0.0: they are not completed cells
        if mode not in runs or not (num(r.get("recall@20")) or 0) > 0:
            continue
        seen[(mode, str(r["dataset"]).lower(), r["model"])] = compact_run(r)  # the last record wins
    for (mode, _, _), rec in sorted(seen.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2].lower())):
        runs[mode].append(rec)
    return runs


def holm(pvals, alpha=HOLM_ALPHA):
    """{key: holm-adjusted p} (step-down, monotone, capped at 1)."""
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    n, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (n - i) * p))
        out[k] = run
    return out


def build_significance(sig_history):
    block = sig_history.get("craft_vs_raw_test") if isinstance(sig_history, dict) else None
    if not isinstance(block, dict) or not block.get("cells"):
        return None
    cells = {}
    for key, cell in block["cells"].items():
        if not isinstance(cell, dict) or not isinstance(cell.get("row"), dict):
            continue
        model, _, ds = key.partition("|")
        cells[f"{model}|{ds.lower()}"] = {"row": cell["row"], "buckets": cell.get("buckets") or []}
    if not cells:
        return None
    pooled = {m: p for m, p in (block.get("pooled") or {}).items() if isinstance(p, dict)}
    p_holm = {}
    for metric in ("recall@20", "ndcg@20"):
        p_holm[metric] = holm({k: (c["row"].get(metric) or {}).get("p_wilcoxon") for k, c in cells.items()})
    sig_cells = sorted(
        k for k, c in cells.items()
        if p_holm["recall@20"].get(k, 1.0) < HOLM_ALPHA and ((c["row"].get("recall@20") or {}).get("rel") or 0) > 0
    )
    pooled_holm = holm({m: p.get("p_perm") for m, p in pooled.items()})
    return {
        "cells": cells,
        "pooled": pooled,
        "holm": {
            "alpha": HOLM_ALPHA,
            "n_cells": len(cells),
            "p_holm": p_holm,
            "sig_cells": sig_cells,
            "pooled_p_holm": pooled_holm,
            "pooled_sig": sorted(
                m for m, p in pooled.items()
                if pooled_holm.get(m, 1.0) < HOLM_ALPHA and (p.get("mean_rel_gain") or 0) > 0
            ),
        },
    }


def build_ablation():
    out = {}
    for p in sorted(glob.glob(path("reports", "ablation_*.json"))):
        if p.endswith("_smoke.json"):
            continue
        d = load_json(p)
        if not isinstance(d, dict) or not isinstance(d.get("results"), dict):
            continue
        ds = str(d.get("dataset") or os.path.basename(p)[len("ablation_"):-len(".json")]).lower()
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        results = {}
        for model, row in d["results"].items():
            if isinstance(row, dict):
                results[model] = {arm: num(row.get(arm)) for arm in ARMS}
        out[ds] = {
            "complete": bool(meta.get("complete")),
            "models": meta.get("models") or sorted(results),
            "design": d.get("design") or {},
            "results": results,
        }
    return out or None


FEATURE_KEYS = ("beta", "probe", "clusters", "beta_profile", "aligner", "hash", "created", "bapca")


def build_features():
    out = {}
    for ds in DATASETS:
        d = load_json(path("data", ds, "craft", "craft_features.json"))
        if not isinstance(d, dict):
            continue
        item = {k: d[k] for k in FEATURE_KEYS if k in d}
        prior = d.get("prior")
        if isinstance(prior, dict):
            probe = prior.get("probe") if isinstance(prior.get("probe"), dict) else {}
            item["prior"] = {
                "recipe": prior.get("recipe"),
                "name": prior.get("name"),
                "arms": probe.get("arms"),
                "valid": prior.get("valid"),
            }
        out[ds] = item
    return out or None


def build_payload():
    history = load_json(path("reports", "benchmark_history.json"))
    runs = build_runs(history)
    craft_cells = sum(1 for r in runs["craft"] if r["model"] in MULTIMODAL)
    expected = len(MULTIMODAL) * len(DATASETS)
    status = "pending" if craft_cells == 0 else ("complete" if craft_cells >= expected else "partial")
    observed = [
        {k: r.get(k) for k in ("model", "dataset", "alpha", "omega", "alpha_tail", "alpha_head")}
        for r in runs["craft"]
        if r.get("omega") is not None or r.get("alpha") is not None
    ]
    payload = {
        "schema": 1,
        "project": "CRAFT-MMRec",
        "datasets": DATASETS,
        "multimodal_models": MULTIMODAL,
        "id_only_models": ID_ONLY,
        "arms": ARMS,
        "arm_label": ARM_LABEL,
        "runs": runs,
        "craft_status": status,
        "craft_cells": craft_cells,
        "craft_expected": expected,
        "significance": build_significance(load_json(path("reports", "significance_history.json"))),
        "ablation": build_ablation(),
        "features": build_features(),
        "gate": {**GATE_DEFAULTS, "observed": observed},
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["digest"] = hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]
    return payload


def to_js(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return text.replace("</", "<\\/")  # safe inside <script>


def summary(payload):
    sig = payload["significance"]
    abl = payload["ablation"]
    return (
        f"raw runs={len(payload['runs']['raw'])} craft runs={len(payload['runs']['craft'])} "
        f"status={payload['craft_status']} "
        f"significance={'null' if sig is None else str(len(sig['cells'])) + ' cells'} "
        f"ablation={'null' if abl is None else ','.join(sorted(abl))} "
        f"features={'null' if payload['features'] is None else ','.join(sorted(payload['features']))} "
        f"digest={payload['digest']}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Inline the CRAFT dashboard payload (benchmark / significance / ablation / sidecar "
        "reports) into index.html between the CRAFT_DATA markers. Missing inputs become null (pending)."
    )
    ap.add_argument("--html", default=path("index.html"), help="dashboard file to update (default: index.html)")
    ap.add_argument("--dry-run", action="store_true", help="print a one-line summary of the payload and write nothing")
    ap.add_argument("--print-payload", action="store_true", help="print the payload JSON and write nothing")
    args = ap.parse_args(argv)

    payload = build_payload()
    if args.print_payload:
        print(to_js(payload))
        return 0
    if args.dry_run:
        print(summary(payload))
        return 0

    try:
        with open(args.html, "r", encoding="utf-8") as fh:
            html = fh.read()
    except OSError as exc:
        print(f"cannot read {args.html}: {exc}", file=sys.stderr)
        return 1
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if len(pattern.findall(html)) != 1:
        print(f"{args.html}: expected exactly one {BEGIN} ... {END} block", file=sys.stderr)
        return 1
    new_html = pattern.sub(lambda _m: f"{BEGIN} {to_js(payload)} {END}", html, count=1)
    if new_html != html:
        with open(args.html, "w", encoding="utf-8") as fh:
            fh.write(new_html)
    print(summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
