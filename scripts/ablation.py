#!/usr/bin/env python3
"""Ablation for CRAFT-MMRec.

Every arm changes one ingredient of the full CRAFT pipeline (OC-BASA features + Freq-SAPF fusion gate
around the temporal collective-EASE prior), measured against the matched baseline run:

    raw           matched baseline arm (read from benchmark_history.json)
    ocbasa_only   OC-BASA features, no prior wrapper             (isolates the alignment)
    bapca_only    BaPCA features (behaviour-PCA, no content blend), no prior wrapper
                  (isolates the content anchoring of OC-BASA)
    raw_fixed     raw features + prior wrapper, alpha = 0.5 frozen (the prior without any learned gate)
    raw_sapf      raw features + prior wrapper, one learned alpha   (fusion_gate=sapf)
    raw_freqsapf  raw features + prior wrapper, frequency-conditioned alpha_i (fusion_gate=freq)
    craft         matched CRAFT arm (OC-BASA features + Freq-SAPF; read from benchmark_history.json)

Gate comparison: raw_fixed -> raw_sapf -> raw_freqsapf isolates learning alpha and then conditioning it on
item frequency. Phase-3 gate: ocbasa_only must not fall below raw for MMGCN and VBPR on any dataset
(the report flags every negative cell).

Every dataset writes its own resume state to reports/ablation_<dataset>.json. The Markdown report uses the
same inline-HTML table helpers as the baseline, CRAFT and significance reports. This script never writes
reports/benchmark_history.json; checkpoints go to a separate directory.

Usage
-----
    python scripts/ablation.py -d baby --resume
    python scripts/ablation.py -d all -m all --resume
    python scripts/ablation.py -d baby --smoke
    python scripts/ablation.py -d all --render-only
    python main.py --ablation -d all -m all --resume
"""

import argparse
import functools
import json
import os
import shlex
import subprocess
import sys
import time
import traceback

import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUR_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (os.path.join(CUR_DIR, "src"), CUR_DIR, SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("NUMEXPR_MAX_THREADS", "8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import eval_fusion as EF  # noqa: E402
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
ABLATION_MODELS = ["MMGCN", "VBPR", "FREEDOM", "SMORE"]
# canonical spelling of every registered model (YAML and checkpoint names are case-sensitive)
CANON = {m.lower(): m for m in (
    "BPR LightGCN LayerGCN SELFCFED_LGN ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE MMGCN FREEDOM PGL "
    "DualGNN BM3 LGMRec DRAGON MMGCF LATTICE").split()}
GATE_MODELS = ["MMGCN", "VBPR"]  # the Phase-3 gate cells: ocbasa_only must not fall below raw
ALL_ARMS = ["ocbasa_only", "bapca_only", "raw_fixed", "raw_sapf", "raw_freqsapf"]
REPORTS_DIR = os.path.join(CUR_DIR, "reports")

_RAW = {"text_feature_file": "text_feat.npy", "vision_feature_file": "image_feat.npy"}
ARM_CONFIG = {
    "ocbasa_only": {
        "text_feature_file": EF.OCBASA_FILES["text"],
        "vision_feature_file": EF.OCBASA_FILES["image"],
        "prior_fusion": False,
        "feature_tag": "ocbasa_only",
    },
    "bapca_only": {
        "text_feature_file": EF.BAPCA_FILES["text"],
        "vision_feature_file": EF.BAPCA_FILES["image"],
        "prior_fusion": False,
        "feature_tag": "bapca_only",
    },
    "raw_fixed": {**_RAW, "prior_fusion": True, "fusion_gate": "fixed", "fusion_alpha": 0.5,
                  "feature_tag": "raw_fixed"},
    "raw_sapf": {**_RAW, "prior_fusion": True, "fusion_gate": "sapf", "feature_tag": "raw_sapf"},
    "raw_freqsapf": {**_RAW, "prior_fusion": True, "fusion_gate": "freq", "feature_tag": "raw_freqsapf"},
}
ARM_LABEL = {
    "raw": "Raw",
    "ocbasa_only": "OC-BASA-only",
    "bapca_only": "BaPCA-only",
    "raw_fixed": "Raw+Fixed",
    "raw_sapf": "Raw+SAPF",
    "raw_freqsapf": "Raw+Freq-SAPF",
    "craft": "CRAFT",
}
ARM_DESIGN = {
    "raw": "benchmark_history.json raw arm",
    "ocbasa_only": "OC-BASA features, prior_fusion=False",
    "bapca_only": "BaPCA features, prior_fusion=False",
    "raw_fixed": "raw features, prior_fusion=True, fusion_gate=fixed (alpha=0.5)",
    "raw_sapf": "raw features, prior_fusion=True, fusion_gate=sapf (single learned alpha)",
    "raw_freqsapf": "raw features, prior_fusion=True, fusion_gate=freq (alpha_i = softplus(b + omega phi_i))",
    "craft": "benchmark_history.json craft arm",
}

MODEL_DEFAULTS = {  # main.py's own defaults of FREEDOM and BM3 (used when the registry does not override)
    "FREEDOM": {
        "dropout": [0.8],
        "reg_weight": [0.001],
        "knn_k": 10,
        "mm_image_weight": 0.1,
    },
    "BM3": {
        "dropout": [0.5],
        "reg_weight": [0.01],
        "n_layers": [1],
    },
}


def _registry_parser():
    """The subset of main.py's flags the hyperparameter registry of run_baseline.sh can emit."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--lr", type=float)
    p.add_argument("--stopping_step", type=int)
    p.add_argument("--reg_weight", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--knn_k", type=int)
    p.add_argument("--n_layers", type=int)
    p.add_argument("--mm_image_weight", type=float)
    p.add_argument("--cfg", nargs="*", default=[], action="extend")
    return p


@functools.lru_cache(maxsize=None)
def registry_config(model, dataset):
    """Hyperparameters of `model` on `dataset` exactly as run_baseline.sh trains the raw and CRAFT cells.

    The registry lives in run_baseline.sh (`--print-args`); its flags are converted to config entries the
    way main.py converts them, so an ablation arm differs from the raw / CRAFT cell it is compared with
    only in the ablated ingredient. Raises if the registry cannot be read (it needs bash >= 4)."""
    script = os.path.join(CUR_DIR, "run_baseline.sh")
    proc = subprocess.run(["bash", script, "--print-args", model, dataset],
                          capture_output=True, text=True, cwd=CUR_DIR)
    if proc.returncode != 0:
        raise RuntimeError(f"cannot read the hyperparameter registry of run_baseline.sh "
                           f"(bash >= 4 needed): {proc.stderr.strip()}")
    ns, unknown = _registry_parser().parse_known_args(shlex.split(proc.stdout))
    if unknown:
        raise RuntimeError(f"registry flags not handled by the ablation: {unknown}")
    cfg = {}
    if ns.lr is not None:
        cfg["learning_rate"] = ns.lr
    if ns.stopping_step is not None:
        cfg["stopping_step"] = ns.stopping_step
    for key in ("reg_weight", "dropout", "n_layers"):
        if getattr(ns, key) is not None:
            cfg[key] = [getattr(ns, key)]
    for key in ("knn_k", "mm_image_weight"):
        if getattr(ns, key) is not None:
            cfg[key] = getattr(ns, key)
    for kv in ns.cfg:
        k, v = kv.split("=", 1)
        v = yaml.safe_load(v)
        if isinstance(v, str):
            try:
                v = float(v)  # YAML 1.1 reads '3e-7' as a string
            except ValueError:
                pass
        cfg[k] = v
    return cfg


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
        return list(ABLATION_MODELS)
    out = []
    for item in items:
        model = CANON.get(item.lower(), item)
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
    return {arm: None for arm in ARM_LABEL}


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
            name = str(row["model"])
            out[CANON.get(name.lower(), name)] = round(value, 4)
    return out


def alignment_ready(dataset, arms):
    """True if the OC-BASA features and prior (and the BaPCA features when an arm needs them) are current."""
    try:
        info = EF.current_alignment(dataset)
        return info is not None and ("bapca_only" not in arms or EF.bapca_ready(dataset, info))
    except Exception:
        return False


def run_cell(dataset, model, arm, gpu, smoke, ckpt_dir, monitor=None,
             epochs=1000, stopping_step=15, batch_size=2048, lr=0.001,
             save_latest=True, resume_cell=False):
    cfg = {
        "gpu_id": gpu,
        "seed": [999],
        "epochs": 2 if smoke else epochs,
        "stopping_step": 1 if smoke else stopping_step,
        "train_batch_size": batch_size,
        "learning_rate": lr,
        "checkpoint_dir": ckpt_dir,
        # <M>-<ds>-<arm>-latest.pth is written every epoch (--no_save_latest turns it off) and
        # deleted when the cell finishes; with --resume an interrupted cell continues from it (a
        # fresh run, without --resume, always retrains).
        "save_latest": bool(save_latest) and not smoke,
        "resume": bool(save_latest and resume_cell) and not smoke,
        "force_retrain": not (save_latest and resume_cell) or smoke,
        **MODEL_DEFAULTS.get(model.upper(), {}),
        **registry_config(model, dataset),
        **ARM_CONFIG[arm],
    }
    if smoke:  # wiring check: 2 epochs whatever the registry says
        cfg.update(epochs=2, stopping_step=1)
    if cfg["resume"]:  # never resume weights trained on features/prior that were re-exported since
        info = EF.current_alignment(dataset)
        if info is not None:
            cfg["alignment_hash"] = info["hash"]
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
        "design": ARM_DESIGN,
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

    def residual(cell):
        """craft - ocbasa_only - raw_freqsapf + raw in recall points (None until all four exist)."""
        vals = [cell.get(a) for a in ("craft", "ocbasa_only", "raw_freqsapf", "raw")]
        if None in vals:
            return None
        return (vals[0] - vals[1] - vals[2] + vals[3]) * 100.0

    def metric(value, bold=False):
        if value is None:
            return C("-", COLORS["muted"])
        return C(f"{value:.4f}", COLORS["r20"], bold=bold)

    title = "CRAFT-MMRec Ablation"
    if len(datasets) == 1:
        title = f"CRAFT-MMRec {datasets[0].title()} Ablation"
    lines = report_header(
        title,
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", detect_device()),
            ("Mode", "Ablation (Recall@20)"),
        ],
        f"Datasets: {', '.join(dataset.upper() for dataset in datasets)} | "
        f"Models: {', '.join(models)} | Arms: {', '.join(ARM_LABEL[a] for a in arms)}",
    )
    lines.append(
        "`raw` and `craft` are the matched baseline/CRAFT arms from `benchmark_history.json`; the other "
        "columns are the cells run by the ablation (see `scripts/ablation.py`). Gain columns are "
        "relative to `raw`; the synergy is `craft - ocbasa_only - raw_freqsapf + raw` in recall points.\n"
    )
    cols = ["raw", *ALL_ARMS, "craft"]
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Recall@20", colspan=len(cols), bg=GROUP_BG["recall"]),
            H("Gain vs Raw", colspan=len(cols) - 1, bg=GROUP_BG["stats"]),
            H("Synergy", 2, bg=GROUP_BG["stats"]),
        ],
        [H(ARM_LABEL[a]) for a in cols] + [H(ARM_LABEL[a]) for a in cols[1:]],
    ]
    groups = []
    for dataset in datasets:
        rows = []
        for model in models:
            cell = results_by_dataset[dataset].get(model, empty_cell())
            rows.append(
                [C(model, weight=600)]
                + [metric(cell.get(a), bold=a in ("raw", "craft")) for a in cols]
                + [delta_cell(gain(cell.get(a), cell.get("raw"))) for a in cols[1:]]
                + [delta_cell(residual(cell), digits=2, suffix=" pp")]
            )
        groups.append((dataset.upper(), rows))
    lines.append(html_table(header, groups))

    # Phase-3 gate: OC-BASA alone must not hurt MMGCN / VBPR anywhere
    gate_groups, negatives, seen = [], [], 0
    for dataset in datasets:
        rows = []
        for model in models:
            if model not in GATE_MODELS:
                continue
            cell = results_by_dataset[dataset].get(model, empty_cell())
            raw, oc = cell.get("raw"), cell.get("ocbasa_only")
            d = gain(oc, raw)
            seen += d is not None
            if d is not None and d < 0:
                negatives.append(f"{dataset}/{model}")
            flag = C("-", COLORS["muted"]) if d is None else C("✗ negative" if d < 0 else "✓ pass", bold=True)
            rows.append([C(model, weight=600), metric(raw), metric(oc), delta_cell(d), flag])
        if rows:
            gate_groups.append((dataset.upper(), rows))
    if gate_groups:
        lines.append("\n## Phase-3 gate: OC-BASA-only versus raw\n")
        lines.append(html_table([[H("Dataset"), H("Model"), H("Raw"), H("OC-BASA-only"), H("Δ"), H("Gate")]],
                                gate_groups))
        lines.append("")
        if negatives:
            lines.append(f"**Gate failed** in {len(negatives)} cell(s): {', '.join(negatives)}; revisit β / K "
                         "before running the full CRAFT arm.")
        elif seen:
            lines.append("Gate passed in every completed cell.")
        else:
            lines.append("Gate cells pending.")
    lines.append("\n## Reading the ablation\n")
    lines.append("- `ocbasa_only - raw`: isolated effect of the OC-BASA alignment (features only).")
    lines.append("- `ocbasa_only - bapca_only`: what the content anchoring (β_k blend, exact leading direction) adds over behaviour-PCA.")
    lines.append("- `raw_sapf - raw_fixed`: effect of learning a single fusion weight α.")
    lines.append("- `raw_freqsapf - raw_sapf`: effect of conditioning α on item frequency (the learned slope ω).")
    lines.append("- `craft - raw`: bundled effect; `craft - ocbasa_only - raw_freqsapf + raw`: residual synergy (positive) or overlap (negative).")
    if all(meta_by_dataset[dataset].get("complete") for dataset in datasets):
        lines.append("\nAll requested ablation cells are complete.\n")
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
    save_latest=True,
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
        for model, value in history_arm(dataset, "craft").items():
            if model in results:
                results[model]["craft"] = value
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
        craft = history_arm(dataset, "craft")
        for model in models:
            if model not in raw or model not in craft:
                missing_history.append(f"{dataset}/{model}")
        if not alignment_ready(dataset, arms):
            missing_alignment.append(dataset)
    if missing_history:
        print(
            "missing matched raw/craft history for: "
            + ", ".join(missing_history)
            + "; run the baseline and CRAFT pipelines first",
            file=sys.stderr,
        )
        return 1
    if missing_alignment:
        print(
            "no current OC-BASA features/prior (and BaPCA features for bapca_only) for: "
            + ", ".join(missing_alignment)
            + "; run `python main.py --align --bapca -d ...` first",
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
            title="Multi-Dataset CRAFT Ablation" if multi else f"{datasets[0].title()} CRAFT Ablation",
            info=f"Target Metric: Recall@20 | Datasets: {len(datasets)} | Arms: {', '.join(arms)}",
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
                save_latest=save_latest, resume_cell=resume,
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
                        help="Model names, or all (default: the four ablation models)")
    parser.add_argument("--datasets", "-d", nargs="+", default=None,
                        help="Dataset names, or all (default: baby)")
    parser.add_argument("--arms", nargs="+", default=None,
                        help=f"Ablation arms: {', '.join(ALL_ARMS)}")
    parser.add_argument("--gpu_id", "--gpu", dest="gpu", type=int, default=0)
    parser.add_argument("--epochs", "-e", type=int, default=1000)
    parser.add_argument("--stopping_step", "-s", type=int, default=15)
    parser.add_argument("--batch_size", "-b", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--report_file", default=None)
    parser.add_argument("--resume", action="store_true", help="skip completed cells")
    parser.add_argument("--save_latest", action="store_true", default=True,
                        help="(default) store -latest.pth each epoch so an interrupted cell resumes mid-run "
                             "with --resume; deleted when the cell finishes")
    parser.add_argument("--no_save_latest", dest="save_latest", action="store_false",
                        help="do not write -latest.pth")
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
        save_latest=args.save_latest,
    )


if __name__ == "__main__":
    raise SystemExit(main())
