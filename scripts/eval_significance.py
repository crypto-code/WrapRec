#!/usr/bin/env python3
# coding: utf-8
"""
WrapRec: paired significance of a wrapper against the baseline.

For each leave-one-out cell, reload raw and wrapped checkpoints from `saved/next_item/<group>/`
and score the matching history snapshots. Per-user Recall/NDCG@{10,20,50} are cached under that group.
Per cell and for Recall@20 and NDCG@20: paired Wilcoxon signed-rank (two-sided), paired t (CLT z), paired
bootstrap 95% CI of the mean / relative difference and exact McNemar on Hit@20; Holm correction across all
cells (per metric). Results are cached in reports/<wrapper>_significance.json and rendered with the HTML
tables of baseline.md to reports/<wrapper>_significance.md.

Usage:
  python scripts/eval_significance.py --wrapper companion_filter --run-group paper-v1 -m FREEDOM -d baby
  python scripts/eval_significance.py --wrapper adapter -m MGCN VBPR -d baby --force
  python scripts/eval_significance.py --wrapper muse --vs chase

The launchers call this script for live comparisons, after training drains when running in parallel.
"""

import os
import sys
import json
import argparse
import gc
from html import escape
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CUR_DIR = os.path.dirname(SCRIPT_DIR)
for _p in (os.path.join(CUR_DIR, "src"), CUR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.ui_monitor import html_table, report_header, delta_cell, H, C, COLORS, GROUP_BG  # noqa: E402
from utils.results_store import (OK_STATUS, artifact_scope, checkpoint_locks, ckpt_file, ckpt_subdir,
                                 find_ckpt, load_results, load_state_strict)
from utils.device import device_label, resolve_device
from utils.file_io import atomic_open, file_lock
from utils.significance import METRICS, has_paired_scores, metric_differences, report_mismatch, reported_epoch
from utils.topk_evaluator import ranked_items

ALL_DATASETS = ["baby", "clothing", "sports", "elec"]
TOPKS = (10, 20, 50)
REPORTS = os.path.join(CUR_DIR, 'reports')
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


class Loaded:
    """A reloaded checkpoint with its data pipeline (see load_checkpoint_model)."""

    pass


def _resolve_data_dir(data_dir):
    root = os.path.join(CUR_DIR, 'data') if data_dir is None else os.path.expanduser(data_dir)
    return os.path.realpath(root)


class EvaluationMismatch(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _check_best_checkpoint(tag, best_epoch, test_metrics, record, *, epoch=None):
    if best_epoch is not None and epoch is not None and int(epoch) + 1 != int(best_epoch):
        raise EvaluationMismatch('checkpoint_mismatch', f'{tag}: weights are from epoch {int(epoch) + 1}, '
                                 f'but the checkpoint metadata selects epoch {best_epoch}.')
    if not record:
        return
    expected_epoch = reported_epoch(record)
    if expected_epoch is not None and best_epoch is not None and expected_epoch != int(best_epoch):
        raise EvaluationMismatch('checkpoint_mismatch', f'{tag}: report selects epoch {expected_epoch}, '
                                 f'but the best checkpoint is epoch {best_epoch}.')
    differences = metric_differences(record, test_metrics)
    if differences:
        raise EvaluationMismatch('checkpoint_mismatch', f'{tag}: checkpoint test metrics do not match the report: '
                                 f'{", ".join(differences)}.')


def load_checkpoint_model(model_name, dataset_name, tag, ckpt_dir, device, *, split='test', data_dir=None,
                          expected_result=None):
    """Load selected weights on either the validation or the test history snapshot."""
    from utils.configurator import Config
    from utils.utils import build_model, init_seed
    from utils.data_pipeline import context_train_loader, make_loaders

    path = ckpt_path(ckpt_dir, model_name, dataset_name, tag)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    _check_best_checkpoint(tag, ckpt.get('best_epoch'), ckpt.get('best_test_upon_valid', {}),
                           expected_result, epoch=ckpt.get('epoch'))
    cfg = dict(ckpt.get("config", {}))
    if not cfg.get('next_item_signature') or not ckpt.get('best_test_upon_valid'):
        raise EvaluationMismatch('checkpoint_mismatch', 'Expected a completed leave-one-out checkpoint')
    if split not in ('valid', 'test'):
        raise ValueError('split must be valid or test')
    for k in ("device", "monitor", "model", "dataset"):
        cfg.pop(k, None)
    cfg["device"] = str(resolve_device(device))
    # Checkpoints may come from another machine. Load data from the evaluation
    # environment, keeping the saved dataset schema and feature filenames.
    cfg["data_path"] = os.path.join(_resolve_data_dir(data_dir), "")
    config = Config(model_name, dataset_name, cfg)
    for k in config["hyper_parameters"] or []:
        if isinstance(config[k], list):
            config[k] = config[k][0]
    init_seed(config["seed"])

    train_data, valid_data, test_data = make_loaders(config)
    dataset = train_data.dataset
    if split == 'valid':
        train_data.pretrain_setup()
        model_data = train_data
    else:
        model_data = context_train_loader(config, test_data)
    model = build_model(config, model_data, announce=False)
    L = Loaded()
    L.aliases_ignored = load_state_strict(model, ckpt["state_dict"])
    model.eval()
    L.model, L.config, L.ckpt, L.path = model, config, ckpt, path
    L.dataset = L.train_ds = dataset
    L.train_data, L.valid_data, L.test_data = train_data, valid_data, test_data
    L.item_train_degree = np.bincount(dataset.df[dataset.iid_field].values, minlength=dataset.item_num).astype(np.int64)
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
    return os.path.join(ckpt_dir, 'per_user', f"{stem}.npz")


def free_device_memory(device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()


def default_device():
    return str(resolve_device())


def dump_per_user(model_name, dataset_name, tag, ckpt_dir, device, force=False, *, data_dir=None, expected_result=None):
    """Reload a best checkpoint and store per-user metrics for valid and test (scoring only)."""
    out_path = per_user_path(ckpt_dir, model_name, dataset_name, tag)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    src = ckpt_path(ckpt_dir, model_name, dataset_name, tag)
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    device = resolve_device(device)
    data_dir = _resolve_data_dir(data_dir)
    stamp = [os.path.abspath(src), os.stat(src).st_mtime_ns, str(device)]
    if not force and os.path.exists(out_path):
        try:
            with np.load(out_path, allow_pickle=False) as saved:
                meta = json.loads(saved['meta'].item())
                if meta.get('stamp') == stamp and meta.get('data_dir') == data_dir:
                    return out_path
        except (ValueError, KeyError, OSError):
            pass

    payload = {}
    check = {}
    with torch.no_grad():
        for split in ('valid', 'test'):
            loaded = load_checkpoint_model(model_name, dataset_name, tag, ckpt_dir, device, split=split,
                                           data_dir=data_dir, expected_result=expected_result)
            data = loaded.valid_data if split == 'valid' else loaded.test_data
            payload['item_train_degree'] = loaded.item_train_degree
            mats = []
            for batch in data:
                mats.append(ranked_items(loaded.model, data, batch, max(TOPKS)).cpu())
            topk = torch.cat(mats).numpy()
            m = per_user_metrics(
                topk, data.get_eval_items(), np.asarray(data.get_eval_len_list())
            )
            payload.update(split_payload(split, m, topk, data))
            for key in ("recall@20", "ndcg@20"):
                rep = loaded.reported[split].get(key)
                check[f"{split}/{key}"] = (float(m[key].mean()), rep)
            differences = metric_differences(loaded.reported[split], {key: check[f'{split}/{key}'][0] for key in METRICS})
            if differences:
                print(f"  [WARN] {tag} {split} rescore differs from the checkpoint: {', '.join(differences)}")
            path = loaded.path
            signature = loaded.config['next_item_signature']
            best_epoch, epoch = loaded.ckpt.get('best_epoch'), loaded.ckpt.get('epoch')
            del loaded, data, batch
            gc.collect()
            free_device_memory(device)
    payload["meta"] = np.array(
        json.dumps(
            {
                "model": model_name,
                "dataset": dataset_name,
                "tag": tag,
                "source": "eval_significance",
                "ckpt": path,
                "stamp": stamp,
                "data_dir": data_dir,
                "next_item_signature": signature,
                "best_epoch": best_epoch,
                "epoch": epoch,
                "check": check,
            }
        )
    )
    with atomic_open(out_path, 'wb') as stream:
        np.savez_compressed(stream, **payload)

    return out_path


def read_arm(path, split):
    """Per-user metrics of one arm (paired across arms by user id), plus top-50 lists and positives."""
    with np.load(path, allow_pickle=False) as z:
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
        extra['meta'] = json.loads(z['meta'].item())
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
def store_path(wrapper, suffix, base="raw", reports_dir=REPORTS):
    """reports/<wrapper>_significance.* against the baseline, reports/<wrapper>_vs_<base>_significance.* otherwise."""
    name = wrapper if base == "raw" else f"{wrapper}_vs_{base}"
    return os.path.join(reports_dir, f"{name.replace('+', '_')}_significance.{suffix}")


def load_store(wrapper, base="raw", reports_dir=REPORTS):
    try:
        with open(store_path(wrapper, "json", base, reports_dir), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_store(wrapper, store, base="raw", reports_dir=REPORTS):
    path = store_path(wrapper, 'json', base, reports_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with atomic_open(path) as f:
        json.dump(store, f, indent=1)


def _stamp(ckpt_dir, model, ds, tags):
    paths = [ckpt_path(ckpt_dir, model, ds, t) for t in tags]
    return [[os.path.abspath(path), os.stat(path).st_mtime_ns] for path in paths]


def test_cell(model, ds, wrapper, ckpt_dir, device, split="test", base="raw", n_boot=10000,
              force=False, *, data_dir=None, expected_results=None):
    """Per-user paired tests of one cell (baseline checkpoint vs wrapper checkpoint)."""
    data_dir = _resolve_data_dir(data_dir)
    expected_results = expected_results or {}

    def score_arm(tag):
        expected = expected_results.get(tag)
        # Different comparisons and devices can share this basename. Keep the
        # cached arm pinned until its scores have been read into memory.
        with file_lock(per_user_path(ckpt_dir, model, ds, tag) + '.lock'):
            path = dump_per_user(model, ds, tag, ckpt_dir, device, force=force, data_dir=data_dir,
                                 expected_result=expected)
        users, metrics, extra = read_arm(path, split)
        meta = extra['meta']
        checks = meta['check']

        def logged(part):
            return {m: checks.get(f"{part}/{m}", (None, None))[1] for m in METRICS}

        _check_best_checkpoint(tag, meta.get('best_epoch'), logged('test'), expected, epoch=meta.get('epoch'))
        scores = {m: float(metrics[m].mean()) for m in METRICS}
        differences = metric_differences(logged(split), scores)
        if not differences and split == 'test' and expected:
            differences = metric_differences(expected, scores)
        if differences:
            raise EvaluationMismatch('rescore_mismatch', f'{tag}: {device} {split} scores do not reproduce the '
                                     f'best result: {", ".join(differences)}.')
        return users, metrics, extra

    ub, mb, wrapped = score_arm(wrapper)
    ua, ma, baseline = score_arm(base)
    if not wrapped['meta'].get('next_item_signature') or (
            wrapped['meta']['next_item_signature'] != baseline['meta'].get('next_item_signature')):
        raise EvaluationMismatch('rescore_mismatch', 'The two arms use different leave-one-out events.')
    if not np.array_equal(ua, ub) or any(not np.array_equal(baseline[f'{split}/{field}'], wrapped[f'{split}/{field}'])
                                         for field in ('pos_offsets', 'pos_flat')):
        raise EvaluationMismatch('rescore_mismatch', 'The two arms evaluate different users or held-out items.')
    out = {"model": model, "dataset": ds, "split": split, "device": str(device), "data_dir": data_dir,
           "status": "scored", "best_epochs": {"base": baseline['meta'].get('best_epoch'),
                                                 "treat": wrapped['meta'].get('best_epoch')},
           "stamp": _stamp(ckpt_dir, model, ds, (base, wrapper))}
    for m in METRICS:
        out[m] = pair_tests(ma[m], mb[m], ma["hit@20"], mb["hit@20"], n_boot=n_boot)
    return out


def finalize(store):
    """Holm over comparable cells, separately for each metric and split."""
    cells = [row for row in store.values() if has_paired_scores(row)]
    for split in {row.get('split', 'test') for row in cells}:
        group = [row for row in cells if row.get('split', 'test') == split]
        for m in METRICS:
            adj = holm([c[m]["p_wilcoxon"] for c in group])
            for c, a in zip(group, adj):
                c[m]["p_holm"] = float(a)
    return cells


def evaluate_cells(wrapper, cells, ckpt_dir, device=None, split="test", force=False, on_cell=None,
                   base="raw", *, data_dir=None, reports_dir=REPORTS):
    """Score checkpoint pairs and return the requested cells that scored or had a valid cache hit."""
    device = resolve_device(device)
    data_dir = _resolve_data_dir(data_dir)
    completed = []
    with file_lock(store_path(wrapper, "lock", base, reports_dir)):
        store = load_store(wrapper, base, reports_dir)
        reports = {tag: load_results(reports_dir, tag) for tag in (base, wrapper)}

        def expected_results(model, ds):
            key = ds.lower(), model.lower()
            return {tag: row for tag, records in reports.items()
                    if (row := records.get(key)) and row.get('status') in OK_STATUS}

        def summarize():
            valid, issues = {}, []
            for key, row in store.items():
                expected = expected_results(row['model'], row['dataset'])
                reason = report_mismatch(row, expected.get(base), expected.get(wrapper)) if has_paired_scores(row) else None
                if reason or not has_paired_scores(row):
                    issues.append(dict(row, reason=reason or row.get('reason', 'No verified comparison.')))
                else:
                    valid[key] = row
            return finalize(valid), issues

        for model, ds in cells:
            key = f"{model}/{ds}"
            with checkpoint_locks(ckpt_dir, model, ds, (base, wrapper)):
                paths = [ckpt_path(ckpt_dir, model, ds, t) for t in (base, wrapper)]
                missing = [path for path in paths if not os.path.isfile(path)]
                if missing:
                    print(f"  [significance] {key} skipped: missing checkpoint(s): {', '.join(missing)}")
                    continue
                expected = expected_results(model, ds)
                stamp = _stamp(ckpt_dir, model, ds, (base, wrapper))
                old = store.get(key)
                verified = (old and old.get('status') == 'scored' and has_paired_scores(old)
                            and old.get('split') == split and old.get('data_dir') == data_dir
                            and old.get('stamp') == stamp
                            and not report_mismatch(old, expected.get(base), expected.get(wrapper)))
                if not force and verified and old.get("device") == str(device):
                    completed.append(key)
                    continue
                try:
                    store[key] = test_cell(model, ds, wrapper, ckpt_dir, device, split=split, base=base,
                                           force=force, data_dir=data_dir, expected_results=expected)
                except EvaluationMismatch as exc:
                    print(f"  [significance] {key} not scored: {exc}")
                    if not force and verified and exc.status == 'rescore_mismatch' and old.get('device') != str(device):
                        print(f"  [significance] {key}: keeping the verified {old['device']} comparison.")
                        completed.append(key)
                    else:
                        store[key] = dict(model=model, dataset=ds, split=split, device=str(device), data_dir=data_dir,
                                          stamp=stamp, status=exc.status, reason=str(exc))
                        save_store(wrapper, store, base, reports_dir)
                    continue
                except Exception as e:  # one broken cell must not stop the rest
                    print(f"  [significance] {key} failed: {type(e).__name__}: {e}")
                    continue
            completed.append(key)
            results, _ = summarize()
            save_store(wrapper, store, base, reports_dir)
            if on_cell:
                on_cell(store[key], results)
        results, issues = summarize()
        save_store(wrapper, store, base, reports_dir)
        if results or issues:
            write_report(wrapper, results, device_name=device_label(device), base=base, issues=issues,
                         reports_dir=reports_dir)
    return [store[key] for key in completed]


def fmt_p(p):
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def verdict(p_adj, rel):
    if p_adj < ALPHA:
        return ("\u2713 SIGNIFICANT", COLORS["ok"]) if rel > 0 else ("\u2717 WORSE", COLORS["loss"])
    return ("\u00b7 N.S.", COLORS["muted"])


def write_report(wrapper, cells, device_name="-", base="raw", issues=(), reports_dir=REPORTS):
    """reports/<wrapper>_significance.md (HTML tables, same style as baseline.md)."""
    lines = report_header(
        f"MMRec Significance: {wrapper} vs {'Baseline' if base == 'raw' else base}",
        [("Generated on", time.strftime("%Y-%m-%d %H:%M:%S")), ("Device", device_name)],
        "Per-user paired tests of the validation-selected checkpoints. "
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
    if issues:
        lines.append("\n## Comparisons without a verified verdict\n")
        for row in issues:
            label = escape(f"{row['model']}/{row['dataset']}")
            reason = escape(' '.join(row['reason'].split()))
            lines.append(f"- **{label}**: {reason}")
    path = store_path(wrapper, 'md', base, reports_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with atomic_open(path) as f:
        f.write("\n".join(lines))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired significance of a wrapper vs the baseline")
    ap.add_argument("--wrapper", "-w", required=True, help="wrapper spec, e.g. adapter or adapter+distill")
    ap.add_argument("-m", "--models", nargs="+", default=["all"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["all"])
    ap.add_argument("--checkpoint_dir", default=os.path.join(CUR_DIR, "saved"))
    ap.add_argument('--run-group', default='default')
    ap.add_argument("--data-dir", help="Directory containing dataset folders (default: data/ in this checkout)")
    ap.add_argument("--device", default="auto", help="auto (CUDA > MPS > CPU), cuda[:N], mps, or cpu")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--force", action="store_true", help="re-score the checkpoints and redo every test")
    ap.add_argument("--vs", default="raw", metavar="TAG",
                    help="compare against another wrapper's checkpoints instead of the baseline, e.g. "
                         "`-w muse --vs chase` tests MUSE against CHASE (default: raw = the baseline)")
    args = ap.parse_args(argv)
    try:
        device = resolve_device(args.device)
        scope = artifact_scope(args.run_group)
    except ValueError as exc:
        ap.error(str(exc))
    args.checkpoint_dir = os.path.join(args.checkpoint_dir, scope)
    reports_dir = os.path.join(REPORTS, scope)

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
    if not cells:
        print(f"No '{wrapper}' checkpoint cells selected in {args.checkpoint_dir}.", file=sys.stderr)
        return 1

    def show(c, _):
        r = c["recall@20"]
        print(f"  {c['model']:>12s}/{c['dataset']:<9s} R@20 {r['base']:.4f} -> {r['treat']:.4f} ({r['rel']*100:+.2f}%)  p={fmt_p(r['p_wilcoxon'])}")

    base = args.vs.lower()
    result = evaluate_cells(wrapper, cells, args.checkpoint_dir, device=device, split=args.split, force=args.force, on_cell=show,
                            base=base, data_dir=args.data_dir, reports_dir=reports_dir)
    if not result:
        print("No significance results for the requested cells. See the messages above.", file=sys.stderr)
        return 1
    print("report:", store_path(wrapper, "md", base, reports_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
