#!/usr/bin/env python3
# coding: utf-8
"""
Alignment driver, called by `main.py --align` (run_alignment.sh); no CLI of its own.

For every dataset, from the train split only (validation and test are never read for a choice):

  1. OC-BASA alignment of each modality (src/common/ocbasa_aligner.py): content-anchored features in the
     content subspace with per-direction blend weights beta_k = beta (1 - S_k^2 / S_1^2) (the leading
     content direction is kept exactly), with (beta_text, beta_image) chosen by the train-internal
     complementarity probe (3 folds of 10% held-out train items; z(EASE) + lambda-weighted item-kNN of
     each modality; Recall@20; one-standard-error rule toward the content). The probe also scores the
     raw features, so the report shows whether the alignment beats raw.
  2. Behaviour clusters: the eigengap of the train PPMI proposes K_eig; a second probe scores
     K in {1, K_eig/2, K_eig, 2 K_eig} at the chosen betas (clusters re-estimated on every fold) and the
     smallest K within one standard error of the best is learned (K = 1: global OC-BASA). The behaviour
     target of the alignment is then the within-cluster block of the PPMI.
  3. Export `data/<ds>/craft/features/{text,image}_feat_ocbasa.npy` (moment-matched to the raw features: raw width,
     raw mean row, raw centred norm; refitted on the full train split with the chosen beta and K), and with
     `--bapca` the BaPCA features `*_feat_bapca.npy` (ablation arm bapca_only).
  4. The frozen prior of the fusion wrapper (common/prior_fusion.py): temporal collective EASE on the
     train interactions, the time kernel of each user's purchases and the OC-BASA features. Its recipe
     (tau, eta, text/image weight, image beta, K, side weight m, ridge c) is chosen by a third
     train-internal probe (`probe_prior`) that also scores the ablations (EASE, no temporal term, no side
     information, raw content as side information). Then W, diag(P), the per-user statistics with the
     label-flipped train scores, and the prior alone scored on validation as a sanity check.

`data/<ds>/craft/craft_features.json` records the betas, K, the probes, the prior recipe, the input
fingerprint and the alignment hash (features + recipe) that CRAFT checkpoints record. A dataset whose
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

from common.ocbasa_aligner import (
    OCBASA,
    BETA_GRID,
    ENERGY,
    CONTENT_FLOOR,
    CLUSTER,
    FEATURE_DIR,
    PRIOR_DIR,
    SIDECAR,
    ensure_parent,
    PROBE,
    beta_profile,
    energy_rank,  # noqa: E402
    file_fingerprint,
    release_device,
)
from common.prior_fusion import (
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
# relative to data/<ds>/ (generated features live in data/<ds>/craft/features/, never next to the raw files)
OCBASA_FILES = {m: os.path.join(FEATURE_DIR, f"{m}_feat_ocbasa.npy") for m in MODALITIES}
BAPCA_FILES = {m: os.path.join(FEATURE_DIR, f"{m}_feat_bapca.npy") for m in MODALITIES}
ALIGNER = {
    "method": "ocbasa",
    "beta_grid": list(BETA_GRID),
    "energy": ENERGY,
    "content_floor": CONTENT_FLOOR,
    "cluster": CLUSTER,
    "probe": PROBE,
}


def write_json(path, data, indent=1):
    ensure_parent(path)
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
    """Sidecar of `ds` if its exported OC-BASA features are current (same inputs and aligner), else None."""
    info = read_sidecar(ds, data_dir)
    if (
        info is None
        or info.get("source") != source_key(ds, data_dir)
        or info.get("aligner") != json.loads(json.dumps(ALIGNER))
    ):  # same aligner and settings
        return None
    root = os.path.join(data_dir, ds)
    for m in MODALITIES:
        p = os.path.join(root, OCBASA_FILES[m])
        if not os.path.exists(p) or os.path.getsize(p) != info["files"][m]["bytes"]:
            return None
    return info


def bapca_ready(ds, info, data_dir=DATA_DIR):
    """True if the BaPCA features recorded in the sidecar `info` exist on disk with their recorded size."""
    files = (info.get("bapca") or {}).get("files") or {}
    return all(
        m in files
        and os.path.exists(os.path.join(data_dir, ds, BAPCA_FILES[m]))
        and os.path.getsize(os.path.join(data_dir, ds, BAPCA_FILES[m])) == files[m]["bytes"]
        for m in MODALITIES
    )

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
    """Sidecar of `ds` if the OC-BASA features and the prior of its recipe are both current, else None."""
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
    """Identity of the CRAFT pipeline's inputs: the exported features and the prior recipe."""
    return hashlib.md5(
        (features_hash + json.dumps(recipe, sort_keys=True)).encode()
    ).hexdigest()[:10]


def prune_priors(ds, keep, data_dir=DATA_DIR):
    """Delete prior caches of `ds` other than `keep` (stale recipes or inputs); returns bytes freed."""
    freed = 0
    for p in glob.glob(os.path.join(data_dir, ds, PRIOR_DIR, "craft_W_*.npy")):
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
    ("K", "magenta"),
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
    return (
        f"τ{r['tau']:g} η{r['eta']:g} w{r['w_text']:g} βi{r['beta_image']:g} K{int(r.get('cluster_k', 1))} "
        f"m{r['m']:g} c{r['c']:g}"
    )


def _align_row(side):
    b, p, pr = side["beta"], side["probe"], side["prior"]
    v, arms = pr.get("valid") or {}, pr["probe"]["arms"]
    return [
        f"{b['text']:g}",
        f"{b['image']:g}",
        f"{side['clusters']['k']}",
        _gain_cell(p["raw"], p["grid"][p["chosen"]][0]),
        _recipe_cell(pr["recipe"]),
        _gain_cell(arms["ease"][0], arms["aligned"][0]),
        f"{v['recall@20']:.4f}" if v else "-",
        f"{v['ndcg@20']:.4f}" if v else "-",
    ]


def _save_features(root, names, Z):
    """Write one feature file per modality atomically; returns the sidecar file records."""
    files = {}
    for m in MODALITIES:
        path = ensure_parent(os.path.join(root, names[m]))
        np.save(path + ".tmp.npy", Z[m])
        os.replace(path + ".tmp.npy", path)
        files[m] = {
            "name": names[m],
            "shape": list(Z[m].shape),
            "bytes": os.path.getsize(path),
        }
    return files


def beta_profiles(basa, beta):
    """Per-direction OC-BASA weights beta_k of every modality over its retained directions, sampled at
    indices 0, 1, 2, 4, 8, ... and the last one: {m: {'rank', 'index', 'value'}}."""
    out = {}
    for m in MODALITIES:
        S = basa.svd(m)[1]
        r = energy_rank(S)
        prof = beta_profile(S[:r], beta[m]).cpu().numpy()
        idx = sorted({0, 1, 2, r - 1} | {2**i for i in range(2, 20) if 2**i < r})
        idx = [i for i in idx if i < r]
        out[m] = {
            "rank": int(r),
            "index": idx,
            "value": [round(float(prof[i]), 4) for i in idx],
        }
    return out


def export_features(mon, ds, basa):
    """Steps 1-3: complementarity probe, cluster-count probe, then the OC-BASA features; returns the
    sidecar (without prior)."""
    probe = basa.probe(MODALITIES, step=mon.step, advance=mon.advance)
    beta = probe["beta"]
    clusters = basa.probe_clusters(beta, MODALITIES, step=mon.step, advance=mon.advance)
    mon.step(
        "Export OC-BASA features",
        ", ".join(f"{m} β={beta[m]:g}" for m in MODALITIES) + f", K={clusters['k']}",
    )
    basa.set_clusters(clusters["k"])
    root = os.path.join(DATA_DIR, ds)
    Z = {m: basa.aligned(m, beta[m]).numpy().astype(np.float32) for m in MODALITIES}
    files = _save_features(root, OCBASA_FILES, Z)
    for m in MODALITIES:
        files[m].update(
            imputed_rows=int(basa.invalid[m].sum()),
            rank=energy_rank(basa.svd(m)[1]),
            content_rank=int(len(basa.svd(m)[1])),
        )
    side = {
        "dataset": ds,
        "beta": beta,
        "probe": probe,
        "clusters": clusters,
        "beta_profile": beta_profiles(basa, beta),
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


def export_bapca(mon, ds, basa, side):
    """BaPCA features (ablation arm bapca_only): top eigendirections of the global behavioural target in the
    content subspace, no content blend; recorded in the sidecar under 'bapca'."""
    mon.step("Export BaPCA features", "ablation arm bapca_only")
    Z = {
        m: basa.aligned(m, 0.0, basa.M, method="bapca").numpy().astype(np.float32)
        for m in MODALITIES
    }
    side["bapca"] = {"files": _save_features(os.path.join(DATA_DIR, ds), BAPCA_FILES, Z)}
    write_json(sidecar_path(ds), side)


def align_dataset(mon, ds, force=False, bapca=False):
    """OC-BASA features and prior of one dataset; returns the sidecar."""
    side = None if force else current_export(ds)
    mon.start_job(ds, "OC-BASA + prior")
    mon.step("Load split + PPMI", "train only")
    basa = OCBASA(DATA_DIR, ds)
    if side is None:
        side = export_features(mon, ds, basa)
    else:
        basa.set_clusters(side["clusters"]["k"])
    if bapca and not bapca_ready(ds, side):
        export_bapca(mon, ds, basa, side)
    old = side.get("prior") or {}
    probe = (
        old.get("probe")
        if not force
        and old.get("probe", {}).get("beta_text") == side["beta"]["text"]
        and old.get("probe", {}).get("recipe", {}).get("cluster_k") == basa.k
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
        "cache": os.path.relpath(prior.path, os.path.join(DATA_DIR, ds)),  # craft/prior/<file>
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
    bapca = bool(getattr(args, "bapca", False))
    mon = StageStudioMonitor(
        [(d, "OC-BASA + prior") for d in args.datasets],
        feature_mode="train",
        show_model=False,
        title="Alignment Studio (Cluster-Aware OC-BASA + Temporal Collective-EASE Prior)",
        columns=ALIGN_COLUMNS,
        info=f'β grid: {", ".join(f"{b:g}" for b in BETA_GRID)} | K: eigengap, validated by probe | '
        f'Probes: held-out train items ({PROBE["folds"]} folds aligner, {PRIOR_PROBE["folds"]} prior) | '
        f"Prior: temporal collective EASE on the OC-BASA features | Check: validation",
    )
    for ds in args.datasets:
        side = None if args.force else current_alignment(ds)
        if side is not None and not (bapca and not bapca_ready(ds, side)):
            mon.skip_job(
                ds,
                "OC-BASA + prior",
                _align_row(side),
                reason=f"OC-BASA features and prior current (hash {side['hash']}); --force to redo",
            )
            continue
        try:
            side = align_dataset(mon, ds, force=args.force, bapca=bapca)
        except (MemoryError, RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            mon.fail_job(e)
            continue
        mon.finish_job(_align_row(side), status="✓ ALIGNED")
        try:  # keep reports/alignment_report.md current after every dataset
            if write_alignment_report(mon.device_name):
                mon.report_written(os.path.relpath(ALIGN_REPORT_MD, CUR_DIR))
        except Exception as e:  # a report problem must not stop the remaining datasets
            mon.console.print(f"[yellow]alignment report not updated: {e}[/yellow]")
    mon.render_final_summary("🎉 OC-BASA Features and Priors Ready 🎉")
    if write_alignment_report(mon.device_name):
        mon.report_written(os.path.relpath(ALIGN_REPORT_MD, CUR_DIR))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_alignment_report(device_name=None, path=ALIGN_REPORT_MD):
    """Tables in the style of baseline_report.md: chosen β and K, hybrid probe and prior probe (raw vs
    OC-BASA), the chosen prior recipe and the prior alone on validation; then the per-direction β_k
    profile of every modality."""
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
        "CRAFT-MMRec Alignment Report (cluster-aware OC-BASA features + prior)",
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", device_name or detect_device()),
            ("Mode", "CRAFT"),
        ],
        f"Datasets: {n} | Probes: Recall@20 on held-out train items | "
        f"OC-BASA beats raw: hybrid probe {n_win}/{n}, prior side {n_side}/{n} | "
        f"Clusters used (K > 1): {sum(s['clusters']['k'] > 1 for s in sides.values())}/{n}",
    )
    header = [
        [
            H("Dataset", 2),
            H("Chosen β", colspan=2),
            H("Clusters", colspan=3),
            H("Hybrid Probe R@20", colspan=3, bg=GROUP_BG["recall"]),
            H("Prior Probe R@20", colspan=4, bg=GROUP_BG["recall"]),
            H("Prior Recipe", 2),
            H("Prior Alone (val)", colspan=2, bg=GROUP_BG["ndcg"]),
        ],
        [
            H("Text"),
            H("Image"),
            H("K"),
            H("K_eig"),
            H("R@20 (K=1 -> K)"),
            H("Raw"),
            H("OC-BASA"),
            H("Δ vs Raw"),
            H("EASE"),
            H("Raw Side"),
            H("OC-BASA Side"),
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
                        f"{s['clusters']['k']}",
                        f"{s['clusters']['k_eig']}",
                        f"{s['clusters']['grid']['1'][0]:.4f} -> "
                        f"{s['clusters']['grid'][str(s['clusters']['k'])][0]:.4f}",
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
    L.append("")
    L.append("**OC-BASA per-direction blend weights β_k = β (1 - S_k2 / S_12)** over the retained content "
             "directions (k = 1 is the leading direction, kept exactly):")
    L.append("")
    prof_header = [[H("Dataset", 1), H("Modality"), H("β"), H("Rank r"), H("β_k at k = (index: weight)", 1)]]
    prof_groups = []
    for d, s in sides.items():
        rows = []
        for m in MODALITIES:
            bp = s.get("beta_profile", {}).get(m)
            if bp is None:
                continue
            pts = ", ".join(f"{i + 1}: {v:.2f}" for i, v in zip(bp["index"], bp["value"]))
            rows.append([m, f"{s['beta'][m]:g}", f"{bp['rank']}", pts])
        if rows:
            prof_groups.append((d.upper(), rows))
    if prof_groups:
        L.append(html_table(prof_header, prof_groups))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return True
