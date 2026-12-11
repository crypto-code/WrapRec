#!/usr/bin/env python3
"""Factorial ablation for SphereAlign-MMRec.

The four-cell factorial separates content alignment from the fused prior:

    raw        matched baseline arm (read from benchmark_history.json)
    basa_only  aligned features, no prior wrapper  (isolates BASA)
    raw_sapf   raw features + frozen prior wrapper  (isolates prior + SAPF)
    full       matched aligned arm (read from benchmark_history.json)

Every dataset writes its own resume state to reports/ablation_<dataset>.json.
The Markdown report uses the same inline-HTML table helpers as the baseline,
aligned, and significance reports. This script never writes
reports/benchmark_history.json; checkpoints go to a separate directory.

Usage
-----
    python scripts/ablation_baby.py -d baby --resume
    python scripts/ablation_baby.py -d all -m all --resume
    python scripts/ablation_baby.py -d baby --smoke
    python scripts/ablation_baby.py -d all --render-only
    python main.py --ablation -d all -m all --resume
"""

import argparse
import json
import os
import sys
import time
import traceback

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUR_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (os.path.join(CUR_DIR, "src"), CUR_DIR, SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("NUMEXPR_MAX_THREADS", "8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

from utils.quick_start import quick_start  # noqa: E402
from utils.ui_monitor import (  # noqa: E402
    COLORS,
    GROUP_BG,
    C,
    H,
    TrainingStudioMonitor,
    delta_cell,
    detect_device,
    html_table,
    report_header,
)

ALL_DATASETS = ["baby", "sports", "clothing", "elec"]
FACTORIAL_MODELS = ["MMGCN", "VBPR", "FREEDOM", "SMORE"]
ALL_ARMS = ["basa_only", "raw_sapf"]
REPORTS_DIR = os.path.join(CUR_DIR, "reports")

ARM_CONFIG = {
    "basa_only": {
        "text_feature_file": "text_feat_aligned.npy",
        "vision_feature_file": "image_feat_aligned.npy",
        "prior_fusion": False,
        "feature_tag": "basa_only",
    },
    "raw_sapf": {
        "text_feature_file": "text_feat.npy",
        "vision_feature_file": "image_feat.npy",
        "prior_fusion": True,
        "feature_tag": "raw_sapf",
    },
}

MODEL_DEFAULTS = {
    "FREEDOM": {
        "dropout": [0.8],
        "reg_weight": [0.001],
        "knn_k": 10,
        "mm_image_weight": 0.1,
    },
}


def flatten(values):
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out = []
    for value in values:
        out.extend(str(value).split(","))
    return [value.strip() for value in out if value.strip()]


def resolve_datasets(values):
    items = flatten(values)
    if not items:
        return ["baby"]
    if any(item.lower() == "all" for item in items):
        return list(ALL_DATASETS)
    out = []
    for item in items:
        dataset = item.lower()
        if dataset not in ALL_DATASETS:
            raise SystemExit(f"unknown dataset {item!r}; choose from {', '.join(ALL_DATASETS)} or all")
        if dataset not in out:
            out.append(dataset)
    return out


def resolve_models(values):
    items = flatten(values)
    if not items or any(item.lower() == "all" for item in items):
        return list(FACTORIAL_MODELS)
    out = []
    for item in items:
        model = item.upper()
        if model not in out:
            out.append(model)
    return out


def resolve_arms(values):
    items = flatten(values)
    if not items:
        return list(ALL_ARMS)
    out = []
    for item in items:
        arm = item.lower()
        if arm not in ALL_ARMS:
            raise SystemExit(f"unknown arm {item!r}; choose from {', '.join(ALL_ARMS)}")
        if arm not in out:
            out.append(arm)
    return out


def result_paths(dataset, smoke):
    suffix = "_smoke" if smoke else ""
    return (
        os.path.join(REPORTS_DIR, f"ablation_{dataset}{suffix}.json"),
        "saved_ablation_" + dataset + suffix,
    )


def checkpoint_path(dataset, base, smoke, multi):
    if not base:
        return result_paths(dataset, smoke)[1]
    return os.path.join(base, dataset) if multi else base


def empty_cell():
    return {"raw": None, "basa_only": None, "raw_sapf": None, "full": None}


def load_state(json_path):
    if not os.path.exists(json_path):
        return {}, {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("results", {}), data.get("meta", {})
    except Exception:
        return {}, {}


def history_arm(dataset, tag):
    """Recall@20 of completed runs of `dataset` and feature mode `tag`."""
    path = os.path.join(REPORTS_DIR, "benchmark_history.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            rows = json.load(f)
    except Exception:
        return {}
    out = {}
    for row in rows:
        if str(row.get("dataset", "")).lower() != dataset:
            continue
        if str(row.get("feature_mode", "raw")).lower() != tag:
            continue
        if not str(row.get("status", "")).startswith("✓"):
            continue
        value = float(row.get("recall@20", 0.0) or 0.0)
        if value > 0:
            out[str(row["model"]).upper()] = round(value, 4)
    return out


def alignment_ready(dataset):
    try:
        import eval_fusion as EF
        return EF.current_alignment(dataset) is not None
    except Exception:
        return False


def run_cell(dataset, model, arm, gpu, smoke, ckpt_dir, monitor=None,
             epochs=1000, stopping_step=15, batch_size=2048, lr=0.001):
    cfg = {
        "gpu_id": gpu,
        "seed": [999],
        "epochs": 2 if smoke else epochs,
        "stopping_step": 1 if smoke else stopping_step,
        "train_batch_size": batch_size,
        "learning_rate": lr,
        "checkpoint_dir": ckpt_dir,
        "resume": False,
        "force_retrain": True,
        **MODEL_DEFAULTS.get(model.upper(), {}),
        **ARM_CONFIG[arm],
    }
    started = time.time()
    valid_score, valid_result, test_result = quick_start(
        model=model,
        dataset=dataset,
        config_dict=cfg,
        save_model=True,
        monitor=monitor,
    )
    elapsed = time.time() - started
    return {
        "recall@20": round(float(test_result.get("recall@20", 0.0) or 0.0), 4),
        "valid_recall@20": round(float(valid_result.get("recall@20", 0.0) or 0.0), 4),
        "ndcg@20": round(float(test_result.get("ndcg@20", 0.0) or 0.0), 4),
        "time_sec": round(elapsed, 1),
        "time": time.strftime("%H:%M:%S", time.gmtime(elapsed)),
    }


def dataset_complete(dataset, results, models, arms):
    return all(results[dataset].get(model, {}).get(arm) is not None for model in models for arm in arms)


def write_dataset_json(dataset, results, meta):
    json_path, _ = result_paths(dataset, meta.get("smoke", False))
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    payload = {
        "dataset": dataset,
        "design": {
            "raw": "benchmark_history.json raw arm",
            "basa_only": "aligned features, prior_fusion=False",
            "raw_sapf": "raw features, prior_fusion=True",
            "full": "benchmark_history.json aligned arm",
        },
        "meta": meta,
        "results": results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path):
    for dataset in datasets:
        meta_by_dataset[dataset]["complete"] = dataset_complete(
            dataset, results_by_dataset, models, arms
        )
        write_dataset_json(dataset, results_by_dataset[dataset], meta_by_dataset[dataset])

    def gain(value, base):
        if value is None or base is None or not base:
            return None
        return (value / base - 1.0) * 100.0

    def residual(full, basa_only, raw_sapf, raw):
        if None in (full, basa_only, raw_sapf, raw):
            return None
        return (full - basa_only - raw_sapf + raw) * 100.0

    def metric(value, bold=False):
        if value is None:
            return C("-", COLORS["muted"])
        return C(f"{value:.4f}", COLORS["r20"], bold=bold)

    title = "SphereAlign-MMRec Factorial Ablation"
    if len(datasets) == 1:
        title = f"SphereAlign-MMRec {datasets[0].title()} Factorial Ablation"
    lines = report_header(
        title,
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", detect_device()),
            ("Mode", "Factorial ablation (Recall@20)"),
        ],
        f"Datasets: {', '.join(dataset.upper() for dataset in datasets)} | "
        f"Models: {', '.join(models)} | New arms: BASA-only, Raw+SAPF",
    )
    lines.append(
        "`raw` and `full` are the matched baseline/aligned arms from "
        "`benchmark_history.json`; `basa_only` and `raw_sapf` are the two new "
        "cells run by the factorial ablation. Gain columns are relative to "
        "`raw`; the residual is `full - basa_only - raw_sapf + raw` in recall "
        "points.\n"
    )
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Recall@20", colspan=4, bg=GROUP_BG["recall"]),
            H("Gain vs Raw", colspan=3, bg=GROUP_BG["stats"]),
            H("Synergy", 2, bg=GROUP_BG["stats"]),
        ],
        [
            H("Raw"),
            H("BASA-only"),
            H("Raw+SAPF"),
            H("Full"),
            H("BASA"),
            H("Prior"),
            H("Full"),
        ],
    ]
    groups = []
    for dataset in datasets:
        rows = []
        for model in models:
            cell = results_by_dataset[dataset].get(model, empty_cell())
            raw = cell.get("raw")
            basa_only = cell.get("basa_only")
            raw_sapf = cell.get("raw_sapf")
            full = cell.get("full")
            rows.append(
                [
                    C(model, weight=600),
                    metric(raw, bold=True),
                    metric(basa_only),
                    metric(raw_sapf),
                    metric(full, bold=True),
                    delta_cell(gain(basa_only, raw)),
                    delta_cell(gain(raw_sapf, raw)),
                    delta_cell(gain(full, raw)),
                    delta_cell(residual(full, basa_only, raw_sapf, raw), digits=2, suffix=" pp"),
                ]
            )
        groups.append((dataset.upper(), rows))
    lines.append(html_table(header, groups))
    lines.append("\n## Reading the factorial\n")
    lines.append("- `basa_only - raw`: isolated effect of content alignment.")
    lines.append("- `raw_sapf - raw`: isolated effect of the fused prior.")
    lines.append("- `full - raw`: bundled effect.")
    lines.append(
        "- `full - basa_only - raw_sapf + raw`: residual synergy (positive) "
        "or overlap (negative) in recall points."
    )
    if all(meta_by_dataset[dataset].get("complete") for dataset in datasets):
        lines.append("\nAll requested factorial cells are complete.\n")
    else:
        lines.append("\nPending cells are shown as `-`; rerun with `--resume` after the GPU job.\n")
    lines.append(f"\n*Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}*\n")

    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def default_report_path(datasets, smoke):
    suffix = "_smoke" if smoke else ""
    if len(datasets) == 1:
        return os.path.join(REPORTS_DIR, f"ablation_{datasets[0]}{suffix}.md")
    return os.path.join(REPORTS_DIR, f"ablation{suffix}.md")


def run_ablation(
    datasets=None,
    models=None,
    arms=None,
    gpu=0,
    epochs=1000,
    stopping_step=15,
    batch_size=2048,
    lr=0.001,
    checkpoint_dir=None,
    report_file=None,
    resume=False,
    smoke=False,
    render_only=False,
):
    datasets = resolve_datasets(datasets)
    models = resolve_models(models)
    arms = resolve_arms(arms)
    multi = len(datasets) > 1

    md_path = report_file or default_report_path(datasets, smoke)
    if not os.path.isabs(md_path):
        md_path = os.path.join(CUR_DIR, md_path)

    results_by_dataset = {}
    meta_by_dataset = {}
    for dataset in datasets:
        json_path, _ = result_paths(dataset, smoke)
        previous, previous_meta = ({}, {}) if (smoke or not (resume or render_only)) else load_state(json_path)
        results = {}
        for model, cell in previous.items():
            results[model] = empty_cell()
            for arm, value in cell.items():
                if arm in results[model] and value is not None:
                    results[model][arm] = value
        for model in models:
            results.setdefault(model, empty_cell())
        for model, value in history_arm(dataset, "raw").items():
            if model in results:
                results[model]["raw"] = value
        for model, value in history_arm(dataset, "aligned").items():
            if model in results:
                results[model]["full"] = value
        results_by_dataset[dataset] = results
        meta_by_dataset[dataset] = {
            "complete": False,
            "smoke": smoke,
            "models": models,
            "arms": arms,
            "cells": previous_meta.get("cells", {}),
        }

    if render_only:
        write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path)
        print(f"Wrote {md_path}")
        return 0

    missing_history = []
    missing_alignment = []
    for dataset in datasets:
        raw = history_arm(dataset, "raw")
        full = history_arm(dataset, "aligned")
        for model in models:
            if model not in raw or model not in full:
                missing_history.append(f"{dataset}/{model}")
        if not alignment_ready(dataset):
            missing_alignment.append(dataset)
    if missing_history:
        print(
            "missing matched raw/aligned history for: "
            + ", ".join(missing_history)
            + "; run the baseline and aligned pipelines first",
            file=sys.stderr,
        )
        return 1
    if missing_alignment:
        print(
            "no current aligned features/prior for: "
            + ", ".join(missing_alignment)
            + "; run `python main.py --align -d ...` first",
            file=sys.stderr,
        )
        return 1

    pending = []
    for dataset in datasets:
        for model in models:
            for arm in arms:
                if resume and not smoke and results_by_dataset[dataset][model].get(arm) is not None:
                    print(
                        f"[skip] {dataset}/{model}/{arm} already complete: "
                        f"{results_by_dataset[dataset][model][arm]:.4f}"
                    )
                else:
                    pending.append((dataset, model, arm))

    monitor = None
    if pending:
        monitor = TrainingStudioMonitor(
            queue_jobs=[(dataset, model) for dataset, model, _ in pending],
            feature_mode="ablation",
            title="Multi-Dataset Factorial Ablation" if multi else f"{datasets[0].title()} Factorial Ablation",
            info=f"Target Metric: Recall@20 | Datasets: {len(datasets)} | Arms: BASA-only vs Raw+SAPF",
        )

    write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path)
    total_epochs = 2 if smoke else epochs
    for dataset, model, arm in pending:
        assert monitor is not None
        ckpt_dir = checkpoint_path(dataset, checkpoint_dir, smoke, multi)
        os.makedirs(os.path.join(CUR_DIR, ckpt_dir), exist_ok=True)
        monitor.start_job(dataset, model, total_epochs, feature_mode=arm)
        ledger_before = len(monitor.results_ledger)
        try:
            cell = run_cell(
                dataset, model, arm, gpu, smoke, ckpt_dir, monitor,
                epochs=epochs, stopping_step=stopping_step,
                batch_size=batch_size, lr=lr,
            )
        except Exception as exc:
            traceback.print_exc()
            if len(monitor.results_ledger) == ledger_before:
                monitor.finish_job(0.0, {}, 0, status=f"FAILED ({type(exc).__name__})")
            print(f"[FAILED] {dataset}/{model}/{arm}: {type(exc).__name__}: {exc}", flush=True)
            results_by_dataset[dataset][model][arm] = None
            write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path)
            continue
        results_by_dataset[dataset][model][arm] = cell["recall@20"]
        meta_by_dataset[dataset]["cells"][f"{model}/{arm}"] = cell
        write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path)

    write_outputs(datasets, results_by_dataset, meta_by_dataset, models, arms, md_path)
    if monitor is not None:
        monitor.render_final_summary()
        monitor.console.print(f"[bold green]Wrote {md_path}[/bold green]")
    else:
        print(f"Wrote {md_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", "-m", nargs="+", default=None,
                        help="Model names, or all (default: the four factorial models)")
    parser.add_argument("--datasets", "-d", nargs="+", default=None,
                        help="Dataset names, or all (default: baby)")
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Ablation arms: basa_only, raw_sapf")
    parser.add_argument("--gpu_id", "--gpu", dest="gpu", type=int, default=0)
    parser.add_argument("--epochs", "-e", type=int, default=1000)
    parser.add_argument("--stopping_step", "-s", type=int, default=15)
    parser.add_argument("--batch_size", "-b", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--report_file", default=None)
    parser.add_argument("--resume", action="store_true", help="skip completed cells")
    parser.add_argument("--smoke", action="store_true", help="2-epoch wiring check")
    parser.add_argument("--render-only", action="store_true", help="rebuild the report only")
    args = parser.parse_args(argv)

    return run_ablation(
        datasets=args.datasets,
        models=args.models,
        arms=args.arms,
        gpu=args.gpu,
        epochs=args.epochs,
        stopping_step=args.stopping_step,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        report_file=args.report_file,
        resume=args.resume,
        smoke=args.smoke,
        render_only=args.render_only,
    )


if __name__ == "__main__":
    raise SystemExit(main())
