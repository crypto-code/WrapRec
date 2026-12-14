#!/usr/bin/env python3
# coding: utf-8
"""
WrapRec: paired significance of a wrapper against the baseline.

For every (model, dataset) cell with both checkpoints `saved/baseline/<M>-<ds>-raw-best.pth` and
`saved/<wrapper>/<M>-<ds>-<wrapper>-best.pth`, each is reloaded with the exact config stored in it and scored once
(per-user Recall/NDCG@{10,20,50} cached in saved/per_user/, refreshed when the checkpoint is newer).
Per cell and for Recall@20 and NDCG@20: paired Wilcoxon signed-rank (two-sided), paired t (CLT z), paired
bootstrap 95% CI of the mean / relative difference and exact McNemar on Hit@20; Holm correction across all
cells (per metric). Results are cached in reports/<wrapper>_significance.json and rendered with the HTML
tables of baseline.md to reports/<wrapper>_significance.md.

Usage:
  python scripts/eval_significance.py --wrapper adapter                  # every finished cell
  python scripts/eval_significance.py --wrapper adapter -m MGCN VBPR -d baby --force
  python scripts/eval_significance.py --wrapper muse --vs weave          # MUSE against WEAVE (paired, same users)

`evaluate_cells` is also what the live dashboard (scripts/dashboard.py) calls after each finished cell.
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUR_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (os.path.join(CUR_DIR, "src"), CUR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.ui_monitor import html_table, report_header, delta_cell, H, C, COLORS, GROUP_BG  # noqa: E402
from utils.results_store import ckpt_file, ckpt_subdir, find_ckpt  # noqa: E402

ALL_DATASETS = ["baby", "clothing", "sports", "elec"]
TOPKS = (10, 20, 50)
PER_USER_DIR = os.path.join(CUR_DIR, "saved", "per_user")  # evaluation dumps live with the checkpoints
METRICS = ("recall@20", "ndcg@20")
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Per-user metric dumps
# ---------------------------------------------------------------------------
def ckpt_path(ckpt_dir, model, dataset, tag):
    """saved/baseline/<M>-<ds>-raw-best.pth or saved/<wrapper>/<M>-<ds>-<wrapper>-best.pth (the old flat layout
    is still found); the subfolder path when neither exists."""
    return find_ckpt(ckpt_dir, model, dataset, tag) or ckpt_file(ckpt_dir, model, dataset, tag)


def per_user_metrics(topk_index, pos_items, pos_len):
    """Replicates utils.metrics.recall_/ndcg_ per user (before averaging)."""
    hits = np.zeros(topk_index.shape, dtype=bool)
    for r, (m, n) in enumerate(zip(pos_items, topk_index)):
        hits[r] = np.isin(n, m)
    out = {}
    cum = np.cumsum(hits, axis=1)
    ranks = np.arange(1, hits.shape[1] + 1)
    disc = 1.0 / np.log2(ranks + 1)
    dcg = np.cumsum(np.where(hits, disc, 0.0), axis=1)
    idisc = np.cumsum(disc)
    for k in TOPKS:
        out[f"recall@{k}"] = cum[:, k - 1] / pos_len
        idcg = idisc[np.minimum(pos_len, k) - 1]
        out[f"ndcg@{k}"] = dcg[:, k - 1] / idcg
        out[f"hit@{k}"] = (cum[:, k - 1] > 0).astype(np.float64)
    return out


# Models whose full_sort_predict scores from a representation cached by forward() during training
# (MMGCN/GRCN `result`, DualGNN/DRAGON/MVGAE `result_embed`, SLMRec `all_users`). It is not in the
# state_dict, so after loading a checkpoint it holds the random init (or None) until one forward pass.
CACHED_REPR_ATTRS = ("result", "result_embed", "all_users")
# Non-persistent aliases that forward() registers as parameters (DRAGON/DualGNN store the GCN's
# user-preference Parameter on the model too). They duplicate `<m>_gcn.preference` and are only
# read by the regulariser, so a freshly built model legitimately lacks them.
ALIAS_STATE_KEYS = frozenset({"v_preference", "t_preference"})


def refresh_cached_representation(model, train_data, seed=None):
    """One seeded forward pass (after pre_epoch_processing, e.g. DRAGON/DualGNN epoch_user_graph).
    A wrapper falls back to its backbone's attributes, so its calculate_loss runs the backbone forward too.
    """
    if not any(hasattr(model, a) for a in CACHED_REPR_ATTRS):
        return False
    from utils.utils import init_seed

    if seed is not None:
        init_seed(seed)
    model.eval()
    with torch.no_grad():
        model.pre_epoch_processing()
        model.calculate_loss(
            next(iter(train_data))
        )  # forward() with the loaded parameters
    model.eval()
    return True


def load_state_strict(model, state_dict):
    """load_state_dict that tolerates only the known alias keys; anything else raises."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    alias = lambda k: k.rsplit(".", 1)[-1] in ALIAS_STATE_KEYS  # noqa: E731
    bad = list(missing) + [k for k in unexpected if not alias(k)]
    if bad:
        raise RuntimeError(
            f"{type(model).__name__}: state_dict mismatch: missing={list(missing)} "
            f"unexpected={[k for k in unexpected if not alias(k)]}"
        )
    return [k for k in unexpected if alias(k)]


class Loaded:
    """A reloaded checkpoint with its data pipeline (see load_checkpoint_model)."""

    pass


def load_checkpoint_model(model_name, dataset_name, tag, ckpt_dir, device):
    """Rebuild a best checkpoint with the exact config stored in it, ready for full-sort scoring."""
    from utils.configurator import Config
    from utils.utils import build_model, init_seed
    from utils.dataset import RecDataset
    from utils.dataloader import TrainDataLoader, EvalDataLoader

    path = ckpt_path(ckpt_dir, model_name, dataset_name, tag)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    for k in ("device", "monitor", "model", "dataset"):
        cfg.pop(k, None)
    cfg["gpu_id"] = 0
    cfg["use_gpu"] = str(device) != "cpu"
    config = Config(model_name, dataset_name, cfg)
    for k in config["hyper_parameters"] or []:
        if isinstance(config[k], list):
            config[k] = config[k][0]
    init_seed(config["seed"])

    dataset = RecDataset(config)
    train_ds, valid_ds, test_ds = dataset.split()
    bs = int(config["train_batch_size"] or 2048)
    ebs = int(config["eval_batch_size"] or 4096)
    train_data = TrainDataLoader(config, train_ds, batch_size=bs, shuffle=True)
    valid_data = EvalDataLoader(
        config, valid_ds, additional_dataset=train_ds, batch_size=ebs
    )
    test_data = EvalDataLoader(
        config, test_ds, additional_dataset=train_ds, batch_size=ebs
    )
    train_data.pretrain_setup()

    model = build_model(config, train_data)
    L = Loaded()
    L.aliases_ignored = load_state_strict(model, ckpt["state_dict"])
    model.eval()
    L.refreshed = refresh_cached_representation(model, train_data, seed=config["seed"])
    L.model, L.config, L.ckpt, L.path = model, config, ckpt, path
    L.dataset, L.train_ds = dataset, train_ds
    L.train_data, L.valid_data, L.test_data = train_data, valid_data, test_data
    L.item_train_degree = np.bincount(
        train_ds.df[train_ds.iid_field].values, minlength=dataset.item_num
    ).astype(np.int64)
    L.reported = {
        "valid": ckpt.get("best_valid_result", {}),
        "test": ckpt.get("best_test_upon_valid", {}),
    }
    return L


def split_payload(split, metrics, topk, data):
    """npz entries for one split (per-user metrics, top-50 lists, positives)."""
    pos = data.get_eval_items()
    plen = np.asarray(data.get_eval_len_list())
    out = {f"{split}/{k}": np.asarray(v).astype(np.float32) for k, v in metrics.items()}
    out[f"{split}/users"] = np.asarray(data.get_eval_users()).astype(np.int64)
    out[f"{split}/top50"] = np.asarray(topk).astype(np.int32)
    out[f"{split}/pos_offsets"] = np.concatenate([[0], np.cumsum(plen)]).astype(
        np.int64
    )
    out[f"{split}/pos_flat"] = np.concatenate([np.asarray(p) for p in pos]).astype(
        np.int64
    )
    return out


def per_user_path(ckpt_dir, model, dataset, tag):
    stem = os.path.basename(ckpt_path(ckpt_dir, model, dataset, tag))[
        : -len("-best.pth")
    ]
    return os.path.join(PER_USER_DIR, f"{stem}.npz")


def free_device_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        torch.mps.empty_cache()


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def dump_per_user(model_name, dataset_name, tag, ckpt_dir, device, force=False):
    """Reload a best checkpoint and store per-user metrics for valid and test (scoring only)."""
    os.makedirs(PER_USER_DIR, exist_ok=True)
    out_path = per_user_path(ckpt_dir, model_name, dataset_name, tag)
    src = ckpt_path(ckpt_dir, model_name, dataset_name, tag)
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    if (
        not force
        and os.path.exists(out_path)
        and os.path.getmtime(out_path) >= os.path.getmtime(src)
    ):
        return out_path

    L = load_checkpoint_model(model_name, dataset_name, tag, ckpt_dir, device)
    model = L.model
    payload = {"item_train_degree": L.item_train_degree}
    check = {}
    with torch.no_grad():
        for split, data in (("valid", L.valid_data), ("test", L.test_data)):
            mats = []
            for batch in data:
                scores = model.full_sort_predict(batch)
                masked = batch[1]
                scores[masked[0], masked[1]] = -1e10
                mats.append(torch.topk(scores, max(TOPKS), dim=-1)[1].cpu())
            topk = torch.cat(mats).numpy()
            m = per_user_metrics(
                topk, data.get_eval_items(), np.asarray(data.get_eval_len_list())
            )
            payload.update(split_payload(split, m, topk, data))
            for key in ("recall@20", "ndcg@20"):
                rep = L.reported[split].get(key)
                check[f"{split}/{key}"] = (float(m[key].mean()), rep)
    payload["meta"] = np.array(
        json.dumps(
            {
                "model": model_name,
                "dataset": dataset_name,
                "tag": tag,
                "source": "eval_significance",
                "ckpt": L.path,
                "best_epoch": L.ckpt.get("best_epoch"),
                "check": check,
            }
        )
    )
    np.savez_compressed(out_path, **payload)

    stem = os.path.basename(out_path)[:-4]
    bad = {
        k: v
        for k, v in check.items()
        if v[1] is not None and abs(v[0] - float(v[1])) > 1.5e-4
    }
    if bad:
        print(
            f"  [WARN] {stem}: re-evaluated metrics differ from the logged ones: {bad}"
        )
    del model, L
    free_device_memory()
    return out_path


def read_arm(path, split):
    """Per-user metrics of one arm (paired across arms by user id), plus top-50 lists and positives."""
    z = np.load(path, allow_pickle=False)
    metrics = {
        k.split("/", 1)[1]: z[k].astype(np.float64)
        for k in z.files
        if k.startswith(f"{split}/") and "@" in k
    }
    extra = {
        k: z[k]
        for k in (
            "item_train_degree",
            f"{split}/top50",
            f"{split}/pos_offsets",
            f"{split}/pos_flat",
        )
    }
    return z[f"{split}/users"], metrics, extra


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired_bootstrap(a, b, n_boot=10000, seed=0, chunk=250):
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs, rels = [], []
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        ma, mb = a[idx].mean(1), b[idx].mean(1)
        diffs.append(mb - ma)
        rels.append((mb - ma) / np.maximum(ma, 1e-12))
    diffs, rels = np.concatenate(diffs), np.concatenate(rels)
    return (np.percentile(diffs, [2.5, 97.5]), np.percentile(rels, [2.5, 97.5]))


def pair_tests(a, b, ha=None, hb=None, n_boot=10000):
    from scipy import stats

    d = b - a
    res = {
        "n": int(len(a)),
        "base": float(a.mean()),
        "treat": float(b.mean()),
        "delta": float(d.mean()),
        "rel": float(d.mean() / max(a.mean(), 1e-12)),
    }
    sd = d.std(ddof=1)
    res["z"] = float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else 0.0
    res["p_t"] = float(2 * stats.norm.sf(abs(res["z"])))
    if np.any(d != 0):
        res["p_wilcoxon"] = float(
            stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue
        )
    else:
        res["p_wilcoxon"] = 1.0
    ci, rci = paired_bootstrap(a, b, n_boot=n_boot)
    res["ci"] = [float(ci[0]), float(ci[1])]
    res["rel_ci"] = [float(rci[0]), float(rci[1])]
    if ha is not None:
        n01 = int(((ha > 0) & (hb == 0)).sum())  # base hit, treat miss
        n10 = int(((ha == 0) & (hb > 0)).sum())  # base miss, treat hit
        res["mcnemar"] = [n01, n10]
        res["p_mcnemar"] = (
            float(stats.binomtest(n10, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
        )
    return res



# ---------------------------------------------------------------------------
# Cells, cache and report
# ---------------------------------------------------------------------------
def store_path(wrapper, suffix, base="raw"):
    """reports/<wrapper>_significance.* against the baseline, reports/<wrapper>_vs_<base>_significance.* otherwise."""
    name = wrapper if base == "raw" else f"{wrapper}_vs_{base}"
    return os.path.join(CUR_DIR, "reports", f"{name.replace('+', '_')}_significance.{suffix}")


def load_store(wrapper, base="raw"):
    try:
        with open(store_path(wrapper, "json", base), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_store(wrapper, store, base="raw"):
    os.makedirs(os.path.dirname(store_path(wrapper, "json", base)), exist_ok=True)
    with open(store_path(wrapper, "json", base), "w", encoding="utf-8") as f:
        json.dump(store, f, indent=1)


def _stamp(ckpt_dir, model, ds, tags):
    return [os.path.getmtime(ckpt_path(ckpt_dir, model, ds, t)) for t in tags]


def test_cell(model, ds, wrapper, ckpt_dir, device, split="test", base="raw", n_boot=10000, force=False):
    """Per-user paired tests of one cell (baseline checkpoint vs wrapper checkpoint)."""
    paths = [dump_per_user(model, ds, t, ckpt_dir, device, force=force) for t in (base, wrapper)]
    ua, ma, _ = read_arm(paths[0], split)
    ub, mb, _ = read_arm(paths[1], split)
    if not np.array_equal(ua, ub):
        raise RuntimeError(f"{model}/{ds}: the two arms evaluate different users")
    out = {"model": model, "dataset": ds, "split": split, "stamp": _stamp(ckpt_dir, model, ds, (base, wrapper))}
    for m in METRICS:
        out[m] = pair_tests(ma[m], mb[m], ma["hit@20"], mb["hit@20"], n_boot=n_boot)
    return out


def finalize(store):
    """Holm over all cells, per metric (recomputed whenever a cell is added)."""
    cells = list(store.values())
    for m in METRICS:
        adj = holm([c[m]["p_wilcoxon"] for c in cells]) if cells else []
        for c, a in zip(cells, adj):
            c[m]["p_holm"] = float(a)
    return cells


def evaluate_cells(wrapper, cells, ckpt_dir, device=None, split="test", force=False, on_cell=None, base="raw"):
    """Test every (model, dataset) in `cells` that has both checkpoints; cells whose checkpoints did not change
    since the last run come from reports/<wrapper>_significance.json. Returns all stored cells (Holm refreshed)."""
    device = device or default_device()
    import fcntl  # one writer at a time: detached per-cell runs from the dashboard may overlap

    os.makedirs(os.path.dirname(store_path(wrapper, "json", base)), exist_ok=True)
    lock = open(store_path(wrapper, "lock", base), "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    store = load_store(wrapper, base)
    for model, ds in cells:
        key = f"{model}/{ds}"
        if not all(os.path.exists(ckpt_path(ckpt_dir, model, ds, t)) for t in (base, wrapper)):
            continue
        old = store.get(key)
        if not force and old and old.get("split") == split and old["stamp"] == _stamp(ckpt_dir, model, ds, (base, wrapper)):
            continue
        try:
            store[key] = test_cell(model, ds, wrapper, ckpt_dir, device, split=split, base=base, force=force)
        except Exception as e:  # one broken cell must not stop the rest
            print(f"  [significance] {key} failed: {type(e).__name__}: {e}")
            continue
        finalize(store)
        save_store(wrapper, store, base)
        if on_cell:
            on_cell(store[key], list(store.values()))
    finalize(store)
    save_store(wrapper, store, base)
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    return list(store.values())


def fmt_p(p):
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def verdict(p_adj, rel):
    if p_adj < ALPHA:
        return ("\u2713 SIGNIFICANT", COLORS["ok"]) if rel > 0 else ("\u2717 WORSE", COLORS["loss"])
    return ("\u00b7 N.S.", COLORS["muted"])


def write_report(wrapper, cells, device_name="-", base="raw"):
    """reports/<wrapper>_significance.md (HTML tables, same style as baseline.md)."""
    lines = report_header(
        f"MMRec Significance: {wrapper} vs {'Baseline' if base == 'raw' else base}",
        [("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")), ("Device", device_name)],
        "Per-user paired tests on the test split (same users, same checkpoints as the reports). "
        "p = paired Wilcoxon (two-sided); Holm-adjusted over all cells per metric; "
        f"CI = paired bootstrap 95% CI of the relative gain; significant when Holm p < {ALPHA}.",
    )
    for m in METRICS:
        rows_by_ds = {}
        for c in cells:
            rows_by_ds.setdefault(c["dataset"], []).append(c)
        sig = sum(c[m]["p_holm"] < ALPHA and c[m]["rel"] > 0 for c in cells)
        worse = sum(c[m]["p_holm"] < ALPHA and c[m]["rel"] < 0 for c in cells)
        wins = sum(c[m]["rel"] > 0 for c in cells)
        lines.append(f"\n## {m.upper()}\n\nHigher in **{wins}/{len(cells)}** cells; significantly better: **{sig}**, "
                     f"significantly worse: **{worse}**.\n")
        header = [[H("Dataset", 2), H("Model", 2), H("Baseline" if base == "raw" else base, 2), H(wrapper, 2), H("\u0394", 2),
                   H("95% CI (rel.)", 2), H("p (Wilcoxon)", 2), H("p (Holm)", 2), H("Verdict", 2)]]
        groups = []
        for ds in sorted(rows_by_ds, key=str.lower):
            rows = []
            for c in sorted(rows_by_ds[ds], key=lambda x: x["model"].lower()):
                r = c[m]
                lo, hi = r["rel_ci"][0] * 100, r["rel_ci"][1] * 100
                v, col = verdict(r["p_holm"], r["rel"])
                rows.append([
                    C(c["model"], weight=600), f"{r['base']:.4f}", C(f"{r['treat']:.4f}", bold=True),
                    delta_cell(r["rel"] * 100),
                    C(f"[{lo:+.1f}%, {hi:+.1f}%]", COLORS["gain"] if lo > 0 else COLORS["loss"] if hi < 0 else COLORS["muted"]),
                    fmt_p(r["p_wilcoxon"]), C(fmt_p(r["p_holm"]), bold=r["p_holm"] < ALPHA), C(v, col, True),
                ])
            groups.append((ds.upper(), rows))
        lines.append(html_table(header, groups))
    os.makedirs(os.path.dirname(store_path(wrapper, "md", base)), exist_ok=True)
    with open(store_path(wrapper, "md", base), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return store_path(wrapper, "md", base)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired significance of a wrapper vs the baseline")
    ap.add_argument("--wrapper", "-w", required=True, help="wrapper spec, e.g. adapter or adapter+distill")
    ap.add_argument("-m", "--models", nargs="+", default=["all"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["all"])
    ap.add_argument("--checkpoint_dir", default=os.path.join(CUR_DIR, "saved"))
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--force", action="store_true", help="re-score the checkpoints and redo every test")
    ap.add_argument("--vs", default="raw", metavar="TAG",
                    help="compare against another wrapper's checkpoints instead of the baseline, e.g. "
                         "`-w muse --vs weave` tests MUSE against WEAVE (default: raw = the baseline)")
    args = ap.parse_args(argv)

    wrapper = args.wrapper.lower()
    models = [m for s in args.models for m in s.split(",")]
    dss = [d for s in args.datasets for d in s.split(",")]
    if [m.lower() for m in models] == ["all"]:  # every model that has a wrapper checkpoint
        folder = os.path.join(args.checkpoint_dir, ckpt_subdir(wrapper))
        names = [p for d in (folder, args.checkpoint_dir) if os.path.isdir(d) for p in os.listdir(d)]
        models = sorted({p.split("-")[0] for p in names if p.endswith(f"-{wrapper}-best.pth")})
    if [d.lower() for d in dss] == ["all"]:
        dss = ALL_DATASETS
    cells = [(m, d) for d in dss for m in models]

    def show(c, _):
        r = c["recall@20"]
        print(f"  {c['model']:>12s}/{c['dataset']:<9s} R@20 {r['base']:.4f} -> {r['treat']:.4f} ({r['rel']*100:+.2f}%)  p={fmt_p(r['p_wilcoxon'])}")

    base = args.vs.lower()
    result = evaluate_cells(wrapper, cells, args.checkpoint_dir, split=args.split, force=args.force, on_cell=show,
                            base=base)
    if not result:
        print(f"No cell has both a '{base}' and a '{wrapper}' checkpoint in {args.checkpoint_dir}.")
        return 1
    print("report:", write_report(wrapper, result, base=base))
    return 0


if __name__ == "__main__":
    sys.exit(main())
