#!/usr/bin/env python3
# coding: utf-8
"""
CRAFT-MMRec: paired significance testing between two run tags.

For every (model, dataset) the per-user Recall/NDCG@{10,20,50} of a baseline
tag (default `raw`) and a treatment tag (default `craft`) are compared
with paired tests. Each arm is the saved best checkpoint `<model>-<dataset>-<tag>-best.pth`,
reloaded with the *exact* config stored in it (a CRAFT checkpoint is rebuilt as the same
PriorFusionNetwork around the same model) and scored once; the per-user metrics are cached in
`saved/per_user/` and refreshed whenever the checkpoint is newer.

  * paired Wilcoxon signed-rank (two-sided) and paired t (CLT z)
  * paired bootstrap 95% CI of the mean and relative difference (10k resamples)
  * exact McNemar on Hit@20
  * per-model pooled gain across datasets: stratified sign-flip permutation
    test (users are only exchanged with themselves, within their dataset)
  * Holm correction over every (model, dataset) pair and over models
  * gains per item-popularity stratum (tail / mid / head of the train degree) with user counts and
    paired bootstrap 95% CIs of the relative gain

Runs as the last step of `python main.py --craft` (run_craft.sh) on the cells just trained, or
standalone. Results accumulate in reports/significance_history.json: a run adds or refreshes its
(model, dataset) pairs (a pair is re-tested only when its per-user dumps changed, or with --force),
re-pools every model it touched, and rewrites the report from all stored pairs (Holm over all of
them). The terminal shows the training-studio view (one job per pair, one pooled job per model).
The report uses the HTML tables of baseline_report.md: reports/improvement_significance.md for the
default comparison (craft vs raw, test split), otherwise
reports/significance_<treat>_vs_<base>_<split>.md.

Usage:
  python eval_significance.py -m all -d all --base raw --treat craft
  python eval_significance.py -m FREEDOM BM3 -d baby sports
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
for _p in (os.path.join(CUR_DIR, "src"), CUR_DIR, SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.ui_monitor import (
    StageStudioMonitor,
    html_table,
    report_header,
    delta_cell,
    H,
    C,  # noqa: E402
    COLORS,
    GROUP_BG,
)

ALL_DATASETS = ["baby", "clothing", "sports", "elec"]
ALL_MODELS = (
    "BPR LightGCN LayerGCN SELFCFED_LGN ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE "
    "MMGCN FREEDOM PGL DualGNN BM3 LGMRec DRAGON MMGCF LATTICE"
).split()
TOPKS = (10, 20, 50)
PER_USER_DIR = os.path.join(
    CUR_DIR, "saved", "per_user"
)  # evaluation dumps live with the checkpoints
DEFAULT_MD = os.path.join(CUR_DIR, "reports", "improvement_significance.md")
SIG_HISTORY = os.path.join(CUR_DIR, "reports", "significance_history.json")
ARM_LABEL = {"raw": "Raw", "craft": "CRAFT"}
TEST_METRICS = ("recall@20", "ndcg@20", "recall@10", "recall@50")
ALPHA = 0.05


# ---------------------------------------------------------------------------
# Per-user metric dumps
# ---------------------------------------------------------------------------
def ckpt_path(ckpt_dir, model, dataset, tag):
    return os.path.join(ckpt_dir, f"{model}-{dataset}-{tag}-best.pth")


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
    For a PriorFusionNetwork only the wrapped model runs (its own loss computes the forward pass).
    """
    model = model.base if type(model).__name__ == "PriorFusionNetwork" else model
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
    alias = (
        lambda k: (k[len("base.") :] if k.startswith("base.") else k)
        in ALIAS_STATE_KEYS
    )  # noqa: E731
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


def pooled_permutation(pairs, n_perm=10000, seed=0, device="cpu", on_pair=None):
    """Sign-flip permutation of the mean relative gain across datasets (float64; on the CPU for MPS)."""
    device = "cpu" if torch.device(device).type == "mps" else device
    g = torch.Generator(device=device).manual_seed(seed)
    obs = 0.0
    null = torch.zeros(n_perm, dtype=torch.float64, device=device)
    for a, b in pairs:
        d = torch.as_tensor(b - a, dtype=torch.float64, device=device)
        scale = 1.0 / (len(pairs) * len(a) * max(a.mean(), 1e-12))
        obs += float(d.sum()) * scale
        for s in range(0, n_perm, 200):
            m = min(200, n_perm - s)
            signs = torch.randint(
                0, 2, (m, len(d)), generator=g, device=device, dtype=torch.int8
            )
            null[s : s + m] += (signs.to(torch.float64) * 2 - 1) @ d * scale
        if on_pair:
            on_pair()
    p = float(((null.abs() >= abs(obs)).sum().item() + 1) / (n_perm + 1))
    return obs, p


def popularity_buckets(extra):
    """Recall@k restricted to tail / mid / head test items (train-degree buckets)."""
    deg = extra["item_train_degree"]
    nz = deg[deg > 0]
    head_thr = np.quantile(nz, 0.8) if len(nz) else 0
    buckets = {
        "tail(<=5)": lambda x: x <= 5,
        "mid": lambda x: (x > 5) & (x < head_thr),
        "head(top20%)": lambda x: x >= head_thr,
    }
    return deg, head_thr, buckets


def subset_recall(top, offsets, flat, deg, sel, k=20):
    vals, keep = [], []
    for r in range(len(offsets) - 1):
        pos = flat[offsets[r] : offsets[r + 1]]
        pos = pos[sel(deg[pos])]
        if len(pos) == 0:
            continue
        keep.append(r)
        vals.append(np.isin(top[r, :k], pos).sum() / len(pos))
    return np.asarray(keep, dtype=np.int64), np.asarray(vals, dtype=np.float64)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def fmt_p(p):
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def arm_label(tag):
    return ARM_LABEL.get(tag, tag)


def verdict(p, rel):
    if p < ALPHA:
        return "✓ SIGNIFICANT" if rel > 0 else "✗ WORSE"
    return "· N.S."


def _p_cell(p):
    return C(fmt_p(p), COLORS["gain"] if p < ALPHA else COLORS["muted"], bold=p < ALPHA)


def _ci_cell(ci):
    lo, hi = ci[0] * 100, ci[1] * 100
    return C(
        f"[{lo:+.1f}%, {hi:+.1f}%]",
        COLORS["gain"] if lo > 0 else COLORS["loss"] if hi < 0 else COLORS["muted"],
    )


def _verdict_cell(p, rel):
    v = verdict(p, rel)
    return C(
        v,
        (
            COLORS["ok"]
            if v[0] == "✓"
            else COLORS["loss"] if v[0] == "✗" else COLORS["muted"]
        ),
        True,
    )


def _frac(k, n):
    return C(f"{k}/{n}", COLORS["ok"] if k == n else COLORS["loss"], True)


def write_report(path, args, rows, pooled, buckets, skipped, device_name):
    """HTML-styled significance report (layout of baseline_report.md / craft_report.md)."""
    b, t = arm_label(args.base), arm_label(args.treat)
    dss = sorted({r["dataset"] for r in rows}, key=str.lower)
    models = sorted({r["model"] for r in rows}, key=str.lower)
    cell = {(r["model"], r["dataset"]): r for r in rows}
    sig = (
        lambda r, k="recall@20": r[k]["p_holm"] < ALPHA and r[k]["rel"] > 0
    )  # noqa: E731
    n_pool = sum(p["p_holm"] < ALPHA and p["mean_rel_gain"] > 0 for p in pooled)
    L = report_header(
        f"CRAFT-MMRec Improvement Significance ({t} vs {b}, {args.split} split)",
        [
            ("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")),
            ("Device", device_name),
            ("Base", f"`{args.base}`"),
            ("Treatment", f"`{args.treat}`"),
            ("Split", args.split),
        ],
        f"Datasets: {len(dss)} | Models: {len(models)} | Pairs: {len(rows)} | "
        f"Significant R@20 gain (Holm): {sum(sig(r) for r in rows)}/{len(rows)} | "
        f'Significant NDCG@20 gain (Holm): {sum(sig(r, "ndcg@20") for r in rows)}/{len(rows)} | '
        f"Pooled models significant: {n_pool}/{len(pooled)}",
    )
    L += [
        f"Paired per-user comparison of the **{b}** and **{t}** arms of every saved best checkpoint (seed 999) on "
        f"the **{args.split}** split ([`baseline_report.md`](baseline_report.md), "
        f"[`craft_report.md`](craft_report.md)); each checkpoint is reloaded with the config stored in it and "
        f"scored once. Tests: two-sided paired Wilcoxon signed-rank; paired bootstrap 95% CI of "
        f"the relative gain ({args.n_boot:,} resamples); exact McNemar on Hit@20 (users lost / won by the "
        f"treatment); Holm over all {len(rows)} (model, dataset) pairs per metric. Pooled per model: stratified "
        f"sign-flip permutation of the mean relative R@20 gain across datasets ({args.n_perm:,} permutations, users "
        f"are only exchanged with themselves), Holm over models. Verdict: ✓ SIGNIFICANT when the Holm-adjusted "
        f"p < {ALPHA:g} and the gain is positive, ✗ WORSE when significant and negative, · N.S. otherwise. "
        f"Produced by `python main.py --craft` (`run_craft.sh`) after training, or by "
        f"`python eval_significance.py -m all -d all --base {args.base} --treat {args.treat}`; every run adds its "
        f"pairs to `reports/significance_history.json` and this report is rebuilt from all stored pairs.\n",
        "## Per (Model, Dataset)\n",
    ]
    header = [
        [
            H("Dataset", 2),
            H("Model", 2),
            H("Users", 2),
            H(f"Recall@20 ({args.split})", colspan=4, bg=GROUP_BG["recall"]),
            H("Significance (R@20)", colspan=4, bg=GROUP_BG["stats"]),
            H(f"NDCG@20 ({args.split})", colspan=3, bg=GROUP_BG["ndcg"]),
            H("Verdict", 2),
        ],
        [
            H(b),
            H(t),
            H("Δ"),
            H("95% CI"),
            H("p Wilcoxon"),
            H("p Holm"),
            H("Lost / Won"),
            H("p McNemar"),
            H("Δ"),
            H("95% CI"),
            H("p Holm"),
        ],
    ]
    groups = []
    for d in dss:
        out = []
        for m in models:
            r = cell.get((m, d))
            if r is None:
                continue
            a, n = r["recall@20"], r["ndcg@20"]
            out.append(
                [
                    C(m, weight=600),
                    f"{a['n']:,}",
                    f"{a['base']:.4f}",
                    C(f"{a['treat']:.4f}", COLORS["r20"], True),
                    delta_cell(a["rel"] * 100),
                    _ci_cell(a["rel_ci"]),
                    _p_cell(a["p_wilcoxon"]),
                    _p_cell(a["p_holm"]),
                    f"{a['mcnemar'][0]:,} / {a['mcnemar'][1]:,}",
                    _p_cell(a["p_mcnemar"]),
                    delta_cell(n["rel"] * 100),
                    _ci_cell(n["rel_ci"]),
                    _p_cell(n["p_holm"]),
                    _verdict_cell(a["p_holm"], a["rel"]),
                ]
            )
        groups.append((d.upper(), out))
    L.append(html_table(header, groups))

    L.append("## Summary per Dataset\n")
    header = [
        [
            H("Dataset", 2),
            H("Pairs", 2),
            H("Significant Gain (Holm)", colspan=2, bg=GROUP_BG["stats"]),
            H("Wins", colspan=2, bg=GROUP_BG["stats"]),
            H("R@20 CI > 0", 2),
            H("Median Relative Gain", colspan=4, bg=GROUP_BG["recall"]),
            H("Min ΔR@20", 2),
            H("Max p Holm (R@20)", 2),
        ],
        [H("R@20"), H("NDCG@20"), H("R@20"), H("NDCG@20"), H("R@10"), H("R@20"), H("NDCG@20"), H("R@50")],
    ]
    groups = []
    for d in dss + ["all"]:
        rs = [r for r in rows if d in (r["dataset"], "all")]
        med = lambda k: delta_cell(
            float(np.median([r[k]["rel"] for r in rs])) * 100
        )  # noqa: E731
        groups.append(
            (
                "ALL" if d == "all" else d.upper(),
                [
                    [
                        str(len(rs)),
                        _frac(sum(sig(r) for r in rs), len(rs)),
                        _frac(sum(sig(r, "ndcg@20") for r in rs), len(rs)),
                        _frac(sum(r["recall@20"]["rel"] > 0 for r in rs), len(rs)),
                        _frac(sum(r["ndcg@20"]["rel"] > 0 for r in rs), len(rs)),
                        _frac(
                            sum(r["recall@20"]["rel_ci"][0] > 0 for r in rs), len(rs)
                        ),
                        med("recall@10"),
                        med("recall@20"),
                        med("ndcg@20"),
                        med("recall@50"),
                        delta_cell(min(r["recall@20"]["rel"] for r in rs) * 100),
                        _p_cell(max(r["recall@20"]["p_holm"] for r in rs)),
                    ]
                ],
            )
        )
    L.append(html_table(header, groups))

    if pooled:
        L.append("## Pooled per Model (All Datasets)\n")
        header = [
            [
                H("Model"),
                H("Datasets"),
                H("Users"),
                H("Mean Relative R@20 Gain", bg=GROUP_BG["recall"]),
                H("p Permutation", bg=GROUP_BG["stats"]),
                H("p Holm", bg=GROUP_BG["stats"]),
                H("Verdict"),
            ]
        ]
        groups = [
            (
                None,
                [
                    [
                        C(p["model"], weight=600),
                        str(p["n_datasets"]),
                        f"{p['n_users']:,}",
                        delta_cell(p["mean_rel_gain"] * 100),
                        _p_cell(p["p_perm"]),
                        _p_cell(p["p_holm"]),
                        _verdict_cell(p["p_holm"], p["mean_rel_gain"]),
                    ]
                ],
            )
            for p in sorted(pooled, key=lambda p: p["model"].lower())
        ]
        L.append(html_table(header, groups))

    if buckets:
        L += [
            "## Recall@20 by Test-Item Popularity\n",
            "Recall@20 restricted to the test items of one stratum of the train-split item degree: tail = degree <= 5, "
            "head = top 20% of the degrees of items seen in train, mid = the rest. Users without a test item in the "
            "stratum are dropped; the user count of each stratum (tail / mid / head) is under the dataset name. The CI "
            f"is the paired bootstrap 95% interval of the relative gain ({args.n_boot:,} resamples).\n",
        ]
        names = (
            ("tail(<=5)", "Tail (degree <= 5)", GROUP_BG["recall"]),
            ("mid", "Mid", GROUP_BG["test"]),
            ("head(top20%)", "Head (top 20%)", GROUP_BG["ndcg"]),
        )
        header = [
            [H("Dataset", 2), H("Model", 2)]
            + [H(label, colspan=4, bg=bg) for _, label, bg in names],
            [H(b), H(t), H("Δ"), H("95% CI")] * len(names),
        ]
        bk = {(x["model"], x["dataset"], x["bucket"]): x for x in buckets}
        groups = []
        for d in dss:
            out, users = [], {}
            for m in models:
                if (m, d) not in cell:
                    continue
                row = [C(m, weight=600)]
                for key, _, _ in names:
                    x = bk.get((m, d, key))
                    if x is None:
                        row += ["-", "-", C("-", COLORS["muted"]), "-"]
                        continue
                    users[key] = x["n_users"]
                    row += [
                        f"{x['base']:.4f}",
                        C(f"{x['treat']:.4f}", COLORS["r20"], True),
                        delta_cell(x["rel"] * 100),
                        _ci_cell(x["rel_ci"]) if "rel_ci" in x else "-",
                    ]
                out.append(row)
            n = " / ".join(f"{users[k]:,}" if k in users else "-" for k, _, _ in names)
            groups.append((f"{d.upper()}<br><sub>{n}</sub>", out))
        L.append(html_table(header, groups))

    if skipped:
        L += ["## Skipped or Stale Pairs\n"] + [f"- {s}" for s in skipped] + [""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def _cell_row(row):
    a, n = row["recall@20"], row["ndcg@20"]
    return [
        f"{a['n']:,}",
        f"{a['base']:.4f}",
        f"{a['treat']:.4f}",
        f"{a['rel'] * 100:+.1f}%",
        f"[{a['rel_ci'][0] * 100:+.1f}%, {a['rel_ci'][1] * 100:+.1f}%]",
        fmt_p(a["p_wilcoxon"]),
        f"{a['mcnemar'][0]:,} / {a['mcnemar'][1]:,}",
        f"{n['rel'] * 100:+.1f}%",
    ]


def _pooled_row(p):
    return [
        f"{p['n_users']:,}",
        "-",
        "-",
        f"{p['mean_rel_gain'] * 100:+.1f}%",
        "-",
        fmt_p(p["p_perm"]),
        f"{p['lost_won'][0]:,} / {p['lost_won'][1]:,}",
        "-",
    ]


def dump_stamp(ckpt_dir, model, ds, tags):
    """mtimes of the per-user dumps of both arms, or None if one is missing or older than its checkpoint."""
    stamp = []
    for t in tags:
        src, dump = ckpt_path(ckpt_dir, model, ds, t), per_user_path(
            ckpt_dir, model, ds, t
        )
        if not (os.path.exists(src) and os.path.exists(dump)) or os.path.getmtime(
            dump
        ) < os.path.getmtime(src):
            return None
        stamp.append(os.path.getmtime(dump))
    return stamp


def load_history(key):
    data = {}
    if os.path.exists(SIG_HISTORY):
        with open(SIG_HISTORY) as f:
            data = json.load(f)
    return data.get(key, {"cells": {}, "pooled": {}})


def save_history(key, store):
    data = {}
    if os.path.exists(SIG_HISTORY):
        with open(SIG_HISTORY) as f:
            data = json.load(f)
    data[key] = store
    tmp = SIG_HISTORY + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, SIG_HISTORY)


def test_cell(mon, model, ds, args, device):
    """Paired tests and popularity buckets of one (model, dataset); the error text if an arm is unavailable."""
    mon.start_job(ds, model, n_steps=3)
    try:
        mon.step("Load per-user arms", f"{args.base} + {args.treat}")
        treat = dump_per_user(model, ds, args.treat, args.checkpoint_dir, device)
        base = dump_per_user(model, ds, args.base, args.checkpoint_dir, device)
    except (
        Exception
    ) as e:  # missing dump / checkpoint, or a checkpoint that does not reload
        mon.fail_job(
            e, status="⏭ NO DUMP" if isinstance(e, FileNotFoundError) else None
        )
        return f"{type(e).__name__}: {e}"
    (ua, A, extra), (ub, B, extra_b) = read_arm(base, args.split), read_arm(
        treat, args.split
    )
    if not np.array_equal(ua, ub):
        err = RuntimeError(f"user order differs between arms for {model}/{ds}")
        mon.fail_job(err, status="⏭ USER MISMATCH")
        return f"{type(err).__name__}: {err}"
    row = {"model": model, "dataset": ds}
    mon.step("Paired tests", f"{len(ua):,} users", total=len(TEST_METRICS))
    for i, metric in enumerate(TEST_METRICS):
        h = "hit@20" if metric.endswith("@20") else None
        row[metric] = pair_tests(
            A[metric],
            B[metric],
            A[h] if h else None,
            B[h] if h else None,
            n_boot=args.n_boot,
        )
        mon.advance(i + 1, detail=metric)

    deg, _, bks = popularity_buckets(extra)
    top_a, top_b = extra[f"{args.split}/top50"], extra_b[f"{args.split}/top50"]
    offs, flat = extra[f"{args.split}/pos_offsets"], extra[f"{args.split}/pos_flat"]
    buckets = []
    mon.step("Popularity buckets", "tail / mid / head", total=len(bks))
    for i, (name, sel) in enumerate(bks.items()):
        _, va = subset_recall(top_a, offs, flat, deg, sel)
        _, vb = subset_recall(top_b, offs, flat, deg, sel)
        mon.advance(i + 1, detail=name)
        if len(va):
            _, rel_ci = paired_bootstrap(va, vb, n_boot=args.n_boot)
            buckets.append(
                {
                    "model": model,
                    "dataset": ds,
                    "bucket": name,
                    "n_users": int(len(va)),
                    "base": float(va.mean()),
                    "treat": float(vb.mean()),
                    "rel": float((vb.mean() - va.mean()) / max(va.mean(), 1e-12)),
                    "rel_ci": [float(rel_ci[0]), float(rel_ci[1])],
                }
            )
    a = row["recall@20"]
    mon.finish_job(_cell_row(row), status=verdict(a["p_wilcoxon"], a["rel"]))
    return {
        "row": row,
        "buckets": buckets,
        "n_boot": args.n_boot,
        "stamp": dump_stamp(args.checkpoint_dir, model, ds, (args.base, args.treat)),
    }


def current_cells(cells, model, args):
    """{dataset: stamp} of the stored pairs of `model` whose per-user dumps are unchanged since testing."""
    out = {}
    for c in cells.values():
        d = c["row"]["dataset"]
        if (
            c["row"]["model"] == model
            and c["stamp"] is not None
            and dump_stamp(args.checkpoint_dir, model, d, (args.base, args.treat))
            == c["stamp"]
        ):
            out[d] = c["stamp"]
    return out


def pool_model(mon, model, dss, cells, args, device):
    """Pooled sign-flip permutation of `model` over the stored datasets `dss`."""
    tags = (args.base, args.treat)
    mon.start_job("all", model, n_steps=2)
    mon.step("Load R@20 of every dataset", ", ".join(dss), total=len(dss))
    pairs = []
    for i, d in enumerate(dss):
        pairs.append(
            tuple(
                read_arm(per_user_path(args.checkpoint_dir, model, d, t), args.split)[
                    1
                ]["recall@20"]
                for t in tags
            )
        )
        mon.advance(i + 1)
    done = [0]

    def on_pair():
        done[0] += 1
        mon.advance(done[0])

    mon.step("Pooled sign-flip permutation", f"{args.n_perm:,} perms", total=len(pairs))
    stat, p = pooled_permutation(
        pairs, n_perm=args.n_perm, device=device, on_pair=on_pair
    )
    cs = [cells[f"{model}|{d}"]["row"]["recall@20"] for d in dss]
    out = {
        "model": model,
        "n_datasets": len(dss),
        "datasets": dss,
        "n_users": sum(c["n"] for c in cs),
        "mean_rel_gain": stat,
        "p_perm": p,
        "lost_won": [sum(c["mcnemar"][j] for c in cs) for j in (0, 1)],
        "stamps": {d: cells[f"{model}|{d}"]["stamp"] for d in dss},
        "n_perm": args.n_perm,
    }
    mon.finish_job(_pooled_row(out), status=verdict(p, stat))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Paired significance tests between two run tags"
    )
    ap.add_argument("-m", "--models", nargs="+", default=["all"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["all"])
    ap.add_argument("--base", default="raw")
    ap.add_argument("--treat", default="craft")
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--checkpoint_dir", default=os.path.join(CUR_DIR, "saved"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument(
        "--force",
        action="store_true",
        help="Redo tests already stored for the current per-user dumps",
    )
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    models = ALL_MODELS if [m.lower() for m in args.models] == ["all"] else args.models
    datasets = (
        ALL_DATASETS if [d.lower() for d in args.datasets] == ["all"] else args.datasets
    )
    device = default_device()
    b, t = arm_label(args.base), arm_label(args.treat)
    key = f"{args.treat}_vs_{args.base}_{args.split}"
    store = load_history(key)
    cells, pooled = store["cells"], store["pooled"]
    mon = StageStudioMonitor(
        [(ds, m) for m in models for ds in [*datasets, "all"]],
        feature_mode=args.split,
        title=f"Significance Studio ({t} vs {b}, {args.split} split)",
        columns=[
            ("Users", "white"),
            (f"{b} R@20", "white"),
            (f"{t} R@20", "bold green"),
            ("ΔR@20", "bold green"),
            ("95% CI", "cyan"),
            ("p", "magenta"),
            ("Lost / Won", "white"),
            ("ΔN@20", "bold yellow"),
        ],
        info=f"Paired: Wilcoxon · bootstrap {args.n_boot:,} · McNemar · Holm | Pooled: permutation {args.n_perm:,}",
    )

    skipped = []
    for model in models:
        for ds in datasets:
            ck, old = f"{model}|{ds}", cells.get(f"{model}|{ds}")
            stamp = dump_stamp(args.checkpoint_dir, model, ds, (args.base, args.treat))
            if (
                old
                and not args.force
                and stamp is not None
                and old["stamp"] == stamp
                and old["n_boot"] == args.n_boot
            ):
                a = old["row"]["recall@20"]
                mon.skip_job(
                    ds,
                    model,
                    _cell_row(old["row"]),
                    reason="already tested on these per-user dumps",
                    status=verdict(a["p_wilcoxon"], a["rel"]),
                    feature_mode=args.split,
                )
                continue
            res = test_cell(mon, model, ds, args, device)
            if isinstance(res, str):
                skipped.append(f"{model}/{ds}: {res}")
                continue
            cells[ck] = res
            save_history(key, store)

        current = current_cells(cells, model, args)
        old = pooled.get(model)
        if not current:
            mon.skip_job(
                "all",
                model,
                ["-"] * len(mon.columns),
                reason="no tested pairs",
                status="⏭ NO PAIRS",
            )
        elif (
            old
            and not args.force
            and old["stamps"] == current
            and old["n_perm"] == args.n_perm
        ):
            mon.skip_job(
                "all",
                model,
                _pooled_row(old),
                reason=f"pooled over {', '.join(old['datasets'])}",
                status=verdict(old["p_perm"], old["mean_rel_gain"]),
            )
        else:
            pooled[model] = pool_model(mon, model, sorted(current), cells, args, device)
            save_history(key, store)

    mon.render_final_summary()
    for c in cells.values():
        m, d = c["row"]["model"], c["row"]["dataset"]
        if (
            c["stamp"] is None
            or dump_stamp(args.checkpoint_dir, m, d, (args.base, args.treat))
            != c["stamp"]
        ):
            skipped.append(
                f"{m}/{d}: the stored result predates the current per-user dumps "
                f"(rerun `python eval_significance.py -m {m} -d {d}`)"
            )
    rows = [c["row"] for c in cells.values()]
    if not rows:
        mon.console.print("No comparable checkpoint pairs found.", *skipped, sep="\n  ")
        return
    for metric in TEST_METRICS:
        for r, q in zip(rows, holm([r[metric]["p_wilcoxon"] for r in rows])):
            r[metric]["p_holm"] = float(q)
    pooled_rows = list(pooled.values())
    for r, q in zip(pooled_rows, holm([r["p_perm"] for r in pooled_rows])):
        r["p_holm"] = float(q)

    default_pair = (args.base, args.treat, args.split) == ("raw", "craft", "test")
    out_md = os.path.abspath(
        args.output
        or (
            DEFAULT_MD
            if default_pair
            else os.path.join(
                CUR_DIR,
                "reports",
                f"significance_{args.treat}_vs_{args.base}_{args.split}.md",
            )
        )
    )
    write_report(
        out_md,
        args,
        rows,
        pooled_rows,
        [x for c in cells.values() for x in c["buckets"]],
        skipped,
        mon.device_name,
    )
    mon.report_written(
        os.path.relpath(out_md, CUR_DIR)
        if out_md.startswith(CUR_DIR + os.sep)
        else out_md
    )


if __name__ == "__main__":
    main()
