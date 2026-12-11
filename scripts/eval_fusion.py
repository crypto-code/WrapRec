#!/usr/bin/env python3
# coding: utf-8
"""
Alignment driver, called by `main.py --align` (run_alignment.sh); no CLI of its own.

For every dataset, from the train split only (validation and test are never read for a choice):

  1. BASA alignment of each modality (src/common/spectral_aligner.py): the Gram-blended features
     Z_beta in the content subspace, with (beta_text, beta_image) chosen by the train-internal
     complementarity probe (3 folds of 10% held-out train items; z(EASE) + lambda-weighted item-kNN of
     each modality; Recall@20; one-standard-error rule toward the content). The probe also scores the
     raw features, so the report shows whether the alignment beats raw.
  2. Export `data/<ds>/{text,image}_feat_aligned.npy` (moment-matched to the raw features: raw width,
     raw mean row, raw centred norm; refitted on the full train split with the chosen beta).
  3. The frozen prior of the fusion wrapper (common/prior_fusion.py): temporal collective EASE on the
     train interactions, the time kernel of each user's purchases and the aligned features. Its recipe
     (tau, eta, text/image weight, image beta, side weight m, ridge c) is chosen by a second train-internal
     probe (`probe_prior`) that also scores the ablations (EASE, no temporal term, no side information,
     raw content as side information). Then W, diag(P), the per-user statistics with the label-flipped
     train scores, and the prior alone scored on validation as a sanity check.

`data/<ds>/aligned_features.json` records the betas, both probes, the prior recipe, the input
fingerprint and the alignment hash (features + recipe) that aligned checkpoints record. A dataset whose
export and prior are current is skipped unless `--force`. Writes reports/alignment_report.md.
"""

import os
import sys
import glob
import json
import time
import hashlib

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUR_DIR = os.path.dirname(SCRIPT_DIR)
for p in (os.path.join(CUR_DIR, "src"), CUR_DIR, SCRIPT_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.spectral_aligner import (
    BASA,
    BETA_GRID,
    ENERGY,
    CONTENT_FLOOR,
    PROBE,
    energy_rank,  # noqa: E402
    file_fingerprint,
    release_device,
)
from common.prior_fusion import (
    SIDECAR,
    GIB,
    PRIOR_PROBE,
    build_prior,
    recipe_name,  # noqa: E402
    prior_cache_path,
    companion,
    probe_prior,
    PriorScorer,
    user_stats,
    evaluate_prior,
)
from utils.ui_monitor import (
    StageStudioMonitor,
    html_table,
    report_header,
    delta_cell,
    detect_device,  # noqa: E402
    H,
    C,
    COLORS,
    GROUP_BG,
)

ALL_DATASETS = ["baby", "sports", "clothing", "elec"]
DATA_DIR = os.path.join(CUR_DIR, "data")
REPORTS = os.path.join(CUR_DIR, "reports")
ALIGN_REPORT_MD = os.path.join(REPORTS, "alignment_report.md")
MODALITIES = ("text", "image")
RAW_FILES = {"text": "text_feat.npy", "image": "image_feat.npy"}
ALIGNED_FILES = {"text": "text_feat_aligned.npy", "image": "image_feat_aligned.npy"}
ALIGNER = {
    "beta_grid": list(BETA_GRID),
    "energy": ENERGY,
    "content_floor": CONTENT_FLOOR,
    "probe": PROBE,
}


def write_json(path, data, indent=1):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------
def sidecar_path(ds, data_dir=DATA_DIR):
    return os.path.join(data_dir, ds, SIDECAR)


def source_key(ds, data_dir=DATA_DIR):
    """Inputs of the alignment: the .inter and raw feature files (size/mtime) and the aligner settings."""
    root = os.path.join(data_dir, ds)
    files = [os.path.join(root, f"{ds}.inter")] + [
        os.path.join(root, RAW_FILES[m]) for m in MODALITIES
    ]
    return file_fingerprint(*files) + "|" + json.dumps(ALIGNER, sort_keys=True)


def read_sidecar(ds, data_dir=DATA_DIR):
    path = sidecar_path(ds, data_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def current_export(ds, data_dir=DATA_DIR):
    """Sidecar of `ds` if its exported aligned features are current (same inputs and aligner), else None."""
    info = read_sidecar(ds, data_dir)
    if (
        info is None
        or info.get("source") != source_key(ds, data_dir)
        or info.get("aligner") != json.loads(json.dumps(ALIGNER))
    ):  # same aligner and settings
        return None
    root = os.path.join(data_dir, ds)
    for m in MODALITIES:
        p = os.path.join(root, ALIGNED_FILES[m])
        if not os.path.exists(p) or os.path.getsize(p) != info["files"][m]["bytes"]:
            return None
    return info


def prior_ready(ds, recipe, data_dir=DATA_DIR):
    """Info of the cached prior of `recipe` if it is complete (W, diag(P), user statistics, validation)."""
    path = prior_cache_path(data_dir, ds, recipe)
    if not all(
        os.path.exists(p)
        for p in (
            path,
            path + ".json",
            companion(path, "diag"),
            companion(path, "users"),
        )
    ):
        return None
    with open(path + ".json", encoding="utf-8") as f:
        info = json.load(f)
    return info if "valid" in info else None


def current_alignment(ds, data_dir=DATA_DIR):
    """Sidecar of `ds` if the aligned features and the prior of its recipe are both current, else None."""
    info = current_export(ds, data_dir)
    if (
        info is None
        or "prior" not in info
        or prior_ready(ds, info["prior"]["recipe"], data_dir) is None
    ):
        return None
    return info


def array_hash(*arrays):
    h = hashlib.md5()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:10]


def alignment_hash(features_hash, recipe):
    """Identity of the aligned pipeline's inputs: the exported features and the prior recipe."""
    return hashlib.md5(
        (features_hash + json.dumps(recipe, sort_keys=True)).encode()
    ).hexdigest()[:10]


def prune_priors(ds, keep, data_dir=DATA_DIR):
    """Delete prior caches of `ds` other than `keep` (stale recipes or inputs); returns bytes freed."""
    freed = 0
    for p in glob.glob(os.path.join(data_dir, ds, "sapf_W_*.npy")):
        if p == keep or p.endswith("_diagP.npy"):
            continue
        for q in (p, p + ".json", companion(p, "diag"), companion(p, "users")):
            if os.path.exists(q):
                freed += os.path.getsize(q)
                os.remove(q)
    return freed


# ---------------------------------------------------------------------------
# Studio
# ---------------------------------------------------------------------------
ALIGN_COLUMNS = [
    ("β text", "yellow"),
    ("β image", "yellow"),
    ("Probe Hybrid", "white"),
    ("Prior Recipe", "cyan"),
    ("Prior Probe", "white"),
    ("Prior Val R@20", "bold green"),
    ("Prior Val N@20", "bold yellow"),
]


def _gain_cell(raw, new):
    return (
        f"{raw:.4f}->{new:.4f} ({(new / raw - 1) * 100:+.1f}%)"
        if raw > 0
        else f"{new:.4f}"
    )


def _recipe_cell(r):
    return f"τ{r['tau']:g} η{r['eta']:g} w{r['w_text']:g} βi{r['beta_image']:g} m{r['m']:g} c{r['c']:g}"


def _align_row(side):
    b, p, pr = side["beta"], side["probe"], side["prior"]
    v, arms = pr.get("valid") or {}, pr["probe"]["arms"]
    return [
        f"{b['text']:g}",
        f"{b['image']:g}",
        _gain_cell(p["raw"], p["grid"][p["chosen"]][0]),
        _recipe_cell(pr["recipe"]),
        _gain_cell(arms["ease"][0], arms["aligned"][0]),
        f"{v['recall@20']:.4f}" if v else "-",
        f"{v['ndcg@20']:.4f}" if v else "-",
    ]


def export_features(mon, ds, basa):
    """Step 1-2: complementarity probe, then the aligned features; returns the sidecar (without prior)."""
    probe = basa.probe(MODALITIES, step=mon.step, advance=mon.advance)
    beta = probe["beta"]
    mon.step(
        "Export aligned features", ", ".join(f"{m} β={beta[m]:g}" for m in MODALITIES)
    )
    root = os.path.join(DATA_DIR, ds)
    Z = {m: basa.aligned(m, beta[m]).numpy().astype(np.float32) for m in MODALITIES}
    files = {}
    for m in MODALITIES:
        path = os.path.join(root, ALIGNED_FILES[m])
        np.save(path + ".tmp.npy", Z[m])
        os.replace(path + ".tmp.npy", path)
        files[m] = {
            "name": ALIGNED_FILES[m],
            "shape": list(Z[m].shape),
            "bytes": os.path.getsize(path),
            "imputed_rows": int(basa.invalid[m].sum()),
            "rank": energy_rank(basa.svd(m)[1]),
            "content_rank": int(len(basa.svd(m)[1])),
        }
    side = {
        "dataset": ds,
        "beta": beta,
        "probe": probe,
        "files": files,
        "aligner": ALIGNER,
        "source": source_key(ds),
        "features_hash": array_hash(Z["text"], Z["image"]),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(
        sidecar_path(ds), side
    )  # no 'prior' yet: not current until the prior is built
    return side


def align_dataset(mon, ds, force=False):
    """Aligned features and prior of one dataset; returns the sidecar."""
    side = None if force else current_export(ds)
    mon.start_job(ds, "BASA + prior")
    mon.step("Load split + PPMI", "train only")
    basa = BASA(DATA_DIR, ds)
    if side is None:
        side = export_features(mon, ds, basa)
    old = side.get("prior") or {}
    probe = (
        old.get("probe")
        if not force and old.get("probe", {}).get("beta_text") == side["beta"]["text"]
        else None
    )
    if probe is None:
        probe = probe_prior(
            basa, side["beta"]["text"], step=mon.step, advance=mon.advance
        )
        probe["beta_text"] = side["beta"]["text"]
    recipe = probe["recipe"]
    prior = build_prior(
        DATA_DIR, ds, recipe, basa=basa, rebuild=force, on_step=mon.step
    )
    for cache in (basa._xhat, basa._svd):  # free the accelerator before placing W
        cache.clear()
    release_device(basa.device)
    mon.step("Place W", f"{prior.W.nbytes / GIB:.1f} GiB")
    scorer = PriorScorer(prior.W, prior.R)
    n_users = prior.R.shape[0]
    mon.step(
        "Per-user prior statistics",
        f"{n_users:,} users, label flip of {prior.R.nnz:,} train pairs, "
        f"W on {scorer.device} ({str(scorer.W.dtype)[6:]})",
        total=-(-n_users // 2048),
    )
    user_stats(prior, scorer, on_batch=mon.advance)
    info = dict(prior.info)
    if "valid" not in info:
        n_valid = int(basa.df.loc[basa.df["x_label"] == 1, "userID"].nunique())
        mon.step(
            "Score prior on validation", f"{n_valid:,} users", total=-(-n_valid // 4096)
        )
        valid = evaluate_prior(scorer, basa.df, 1, on_batch=mon.advance)
        info.update(
            n_users=int(n_users),
            n_train=int(prior.R.nnz),
            valid={k: round(v, 6) for k, v in valid.items()},
        )
        write_json(prior.path + ".json", info)
    freed = prune_priors(ds, prior.path)
    if freed:
        mon.step("Remove stale prior caches", f"{freed / GIB:.1f} GiB")
    side["prior"] = {
        "recipe": recipe,
        "name": recipe_name(recipe),
        "cache": os.path.basename(prior.path),
        "probe": probe,
        "valid": info["valid"],
    }
    side["hash"] = alignment_hash(side["features_hash"], recipe)
    write_json(sidecar_path(ds), side)
    dev = scorer.device
    del scorer, prior, basa
    release_device(dev)
    return side


def main_align(args):
    mon = StageStudioMonitor(
        [(d, "BASA + prior") for d in args.datasets],
        feature_mode="train",
        show_model=False,
        title="Alignment Studio (Blended BASA + Temporal Collective-EASE Prior)",
        columns=ALIGN_COLUMNS,
        info=f'β grid: {", ".join(f"{b:g}" for b in BETA_GRID)} | Probes: held-out train items '
        f'({PROBE["folds"]} folds aligner, {PRIOR_PROBE["folds"]} prior) | '
        f"Prior: temporal collective EASE on the aligned features | Check: validation",
    )
    for ds in args.datasets:
        side = None if args.force else current_alignment(ds)
        if side is not None:
            mon.skip_job(
                ds,
                "BASA + prior",
                _align_row(side),
                reason=f"aligned features and prior current (hash {side['hash']}); --force to redo",
            )
            continue
        try:
            side = align_dataset(mon, ds, force=args.force)
        except (MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            mon.fail_job(e)
            continue
        mon.finish_job(_align_row(side), status="✓ ALIGNED")
    mon.render_final_summary("🎉 Aligned Features and Priors Ready 🎉")
    if write_alignment_report(mon.device_name):
        mon.report_written(os.path.relpath(ALIGN_REPORT_MD, CUR_DIR))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_alignment_report(device_name=None, path=ALIGN_REPORT_MD):
    """One table in the style of baseline_report.md: chosen β, hybrid probe and prior probe (raw vs aligned),
    the chosen prior recipe and the prior alone on validation."""
    sides = {d: current_alignment(d) for d in sorted(ALL_DATASETS)}
    sides = {
        d: s for d, s in sides.items() if s is not None
    }  # stale or missing ones are skipped
    if not sides:
        return False
    n = len(sides)
    n_win = sum(
        s["probe"]["grid"][s["probe"]["chosen"]][0] > s["probe"]["raw"]
        for s in sides.values()
    )
    n_side = sum(s["prior"]["probe"]["arms"]["raw_side"][1] > 0 for s in sides.values())
    L = report_header(
        "SphereAlign-MMRec Alignment Report (BASA spherical-direction features + prior)",
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", device_name or detect_device()),
            ("Mode", "Aligned"),
        ],
        f"Datasets: {n} | Probes: Recall@20 on held-out train items | "
        f"Aligned beats raw: hybrid probe {n_win}/{n}, prior side {n_side}/{n}",
    )
    header = [
        [
            H("Dataset", 2),
            H("Chosen β", colspan=2),
            H("Hybrid Probe R@20", colspan=3, bg=GROUP_BG["recall"]),
            H("Prior Probe R@20", colspan=4, bg=GROUP_BG["recall"]),
            H("Prior Recipe", 2),
            H("Prior Alone (val)", colspan=2, bg=GROUP_BG["ndcg"]),
        ],
        [
            H("Text"),
            H("Image"),
            H("Raw"),
            H("Aligned"),
            H("Δ vs Raw"),
            H("EASE"),
            H("Raw Side"),
            H("Aligned Side"),
            H("Δ vs Raw"),
            H("R@20"),
            H("N@20"),
        ],
    ]
    groups = []
    for d, s in sides.items():
        b, p, pr = s["beta"], s["probe"], s["prior"]
        hy, arms, v = (
            p["grid"][p["chosen"]][0],
            pr["probe"]["arms"],
            pr.get("valid") or {},
        )
        rs, al = arms["raw_side"][0], arms["aligned"][0]
        groups.append(
            (
                d.upper(),
                [
                    [
                        f"{b['text']:g}",
                        f"{b['image']:g}",
                        f"{p['raw']:.4f}",
                        C(f"{hy:.4f}", COLORS["r20"], True),
                        delta_cell((hy / p["raw"] - 1) * 100) if p["raw"] > 0 else "-",
                        f"{arms['ease'][0]:.4f}",
                        f"{rs:.4f}",
                        C(f"{al:.4f}", COLORS["r20"], True),
                        delta_cell((al / rs - 1) * 100) if rs > 0 else "-",
                        _recipe_cell(pr["recipe"]),
                        C(f"{v['recall@20']:.4f}", COLORS["r20"], True) if v else "-",
                        C(f"{v['ndcg@20']:.4f}", COLORS["n20"], True) if v else "-",
                    ]
                ],
            )
        )
    L.append(html_table(header, groups))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return True
