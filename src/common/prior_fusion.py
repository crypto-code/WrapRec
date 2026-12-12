# coding: utf-8
"""
Freq-SAPF: CRAFT's frequency-conditioned prior fusion, a trainable wrapper around any recommender.

`PriorFusionNetwork(base, prior)` turns any `GeneralRecommender` (unmodified) into one network
that scores

    S(u, i) = z_u(s_base(u, i)) + alpha_i * z_u(p(u, i)),      p(u, .) = R_u W,
    alpha_i = softplus(b + omega * phi_i),                      phi_i = clip(log 30 - log max(f_i, 1), -c, c)

* z_u standardises a user's scores over all items, so the fusion does not depend on the base
  model's score scale. f_i is the train degree of item i: phi_i > 0 for tail items (f_i < 30), < 0 for
  head items, so omega > 0 lets the prior count for more where the content-poor collaborative signal is
  thin. b and omega are the only fusion parameters; omega starts at 0 (a single learned alpha, the
  'sapf' gate) and b at softplus^-1(0.5) = ln(e^0.5 - 1) = -0.4328.
  `fusion_gate` selects the gate: 'freq' (b and omega trained, default), 'sapf' (omega frozen at 0: a
  single learned alpha) or 'fixed' (alpha = fusion_alpha, nothing trained).
* W is a frozen *temporal collective EASE* item-item map fitted once on the train split
  (`build_prior`):

      A = R^T R + eta K_tau + lambda_F F F^T + gamma I,   P = A^-1,   W_ij = -P_ij / P_jj,   W_jj = 0

  - K_tau = sum_u X_u^T K_u X_u, (K_u)_jk = exp(-|t_j - t_k| / tau): items a user bought close in time
    (common/ocbasa_aligner.temporal_gram). It is PSD with diag(K_tau) = diag(R^T R) and K_inf = R^T R,
    so A is the EASE Gram of the train rows stacked with sqrt(eta) K_u^(1/2) X_u "soft basket" rows.
  - F = [sqrt(w) c(text_aligned) || sqrt(1 - w) c(image_aligned)], c = centre then unit rows: the
    spherical aligned-content kernel built from the OC-BASA features (ocbasa_aligner.OCBASA.aligned),
    the only content input of the CRAFT pipeline.
    A model reads its features through learned maps, which are invariant to any invertible transform of
    the features; the side kernel F F^T enters A un-learned, which is where the alignment's geometry acts.
  - lambda_F = m * dbar * (1 + eta), gamma = c * dbar * (1 + eta) with dbar the mean item degree, so
    tau -> inf gives back collective EASE exactly.
  The recipe (tau, eta, w, beta_text, beta_image, cluster_k, m, c) is chosen per dataset by `probe_prior`
  on held-out train items (validation and test are never read).
* Training: the loss is the base model's own loss plus a fused BPR loss on S, in the same step:
  -log sigmoid(S(u, i+) - S(u, i-)) on the batch triples (sampled negatives when the loader has none,
  e.g. BM3). The base learns only from its own loss on the aligned features; the base scores enter the
  fused loss detached, so it trains only b and omega (back-propagating it into the base would let the
  base memorise the train split).
  A train positive (u, i) was part of W's fit, so its prior score is replaced by the score W would
  give if y_ui had been 0 (the "label flip", `flip_scores`): removing (u, i) changes A by the rank-2
  term -(e_i a^T + a e_i^T) + (1 + eta) e_i e_i^T with a = x_u + eta k_ui, and Woodbury gives p'_ui
  exactly from P restricted to the user's train items. Training positives therefore see the prior as
  unseen (test) items do.
* Evaluation calls `full_sort_predict` under the trainer's eval()/no_grad: nothing is fitted on
  validation or test.

Device handling is backend-agnostic (CUDA, MPS or CPU): the solve runs on the accelerator when it fits
(checked against the free memory the backend reports, then by trying), else in place with LAPACK on the
CPU; W is placed on the model's device in float32, then float16, then stays on the CPU, each step tried
only when the previous allocation fails.

Only interactions with x_label == 0 (train) are used.
"""

import os
import json
import math
import time
import hashlib
from collections import namedtuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from common.abstract_recommender import AbstractRecommender
from common.ocbasa_aligner import (
    OCBASA,
    PROBE,
    ENERGY,
    CONTENT_FLOOR,
    HybridProbe,
    rownorm,
    file_fingerprint,
    fits_device,
    is_oom,
    load_split,
    train_events,
    temporal_gram,
    split_probe,
    build_ppmi,
    default_device,
    linalg_device,
    release_device,
)

GIB = 1024**3
SIDECAR = "craft_features.json"  # written by eval_fusion (main.py --align); holds the chosen recipe
DEFAULT_RECIPE = {
    "tau": 30.0,
    "eta": 1.0,
    "w_text": 0.8,
    "beta_text": 1.0,
    "beta_image": 0.0,
    "cluster_k": 1,
    "m": 1.0,
    "c": 200.0,
}
PRIOR_GRID = {
    "tau_eta": ((30.0, 1.0), (90.0, 2.0)),
    "w_text": (0.8, 1.0, 0.5),
    "beta_image": (0.0, 0.5),
    "m": (1.0, 0.5, 2.0),
    "c": (200.0, 400.0),
}
PRIOR_PROBE = {
    "folds": 2,
    "passes": 2,
    "large_items": 40000,
}  # large catalogs: 1 fold, 1 pass
FUSION_DEFAULTS = {
    "fusion_alpha": 0.5,  # alpha at phi = 0 (and the constant alpha of the 'fixed' gate)
    "fusion_omega": 0.0,  # initial omega of the 'freq' gate (the other gates keep omega = 0)
    "fusion_lr": 0.01,
    "fusion_gate": "freq",
    "fusion_cphi": math.log(30.0),  # phi clip; phi = 0 at an item degree of FREQ_REF
}
FREQ_REF = 30.0
GATES = ("freq", "sapf", "fixed")

Prior = namedtuple("Prior", "W dP R days info path")


def recipe_name(recipe):
    r = {**DEFAULT_RECIPE, **(recipe or {})}
    return f"tease_tau{r['tau']:g}_eta{r['eta']:g}_m{r['m']:g}_c{r['c']:g}_k{int(r['cluster_k'])}"


def chosen_recipe(data_dir, dataset):
    """The recipe `main.py --align` chose for `dataset` (None if it has not run)."""
    path = os.path.join(data_dir, dataset, SIDECAR)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return (json.load(f).get("prior") or {}).get("recipe")


# ---------------------------------------------------------------------------
# Side information: the aligned features
# ---------------------------------------------------------------------------
def centre_unit(X):
    """Columns centred, then unit rows (float32 CPU)."""
    X = (
        X.detach().float().cpu()
        if torch.is_tensor(X)
        else torch.as_tensor(np.asarray(X), dtype=torch.float32)
    )
    return rownorm(X - X.mean(0, keepdim=True))


def combine_side(text, image, w):
    """F = [sqrt(w) text || sqrt(1 - w) image] of centred unit-row parts (numpy float32; unit rows)."""
    parts = ([math.sqrt(w) * text] if w > 0 else []) + (
        [math.sqrt(1.0 - w) * image] if w < 1 else []
    )
    return torch.cat(parts, dim=1).numpy()


def side_features(basa, recipe, M=None, M_full=None):
    """Side information of the prior: the OC-BASA features of the recipe, fitted on the behaviour target
    M (default: the train target with the recipe's `cluster_k` clusters), or None when m = 0."""
    r = {**DEFAULT_RECIPE, **recipe}
    if r["m"] <= 0:
        return None
    if M is None:
        basa.set_clusters(r["cluster_k"])
    text = (
        centre_unit(basa.aligned("text", r["beta_text"], M, M_full=M_full))
        if r["w_text"] > 0
        else None
    )
    image = (
        centre_unit(basa.aligned("image", r["beta_image"], M, M_full=M_full))
        if r["w_text"] < 1
        else None
    )
    return combine_side(text, image, r["w_text"])


# ---------------------------------------------------------------------------
# Temporal collective EASE
# ---------------------------------------------------------------------------
def _binary(R):
    R = sp.csr_matrix(R, dtype=np.float64, copy=True)
    R.data[:] = 1.0
    R.sort_indices()
    return R


def _symmetrize_from_upper(A, block=4096):
    """Copy the upper triangle of square A into its lower triangle, in place."""
    n = A.shape[0]
    for s in range(0, n, block):
        e = min(n, s + block)
        if s > 0:
            A[s:e, :s] = A[:s, s:e].T
        D = A[s:e, s:e]
        iu = np.triu_indices(e - s, 1)
        D[iu[1], iu[0]] = D[iu]


def _ease_torch(Gs, K, eta, F, lam_f, gamma, dev, dtype):
    """Dense solve on an accelerator: (W, diag(P)) as tensors on `dev`."""
    n = Gs.shape[0]
    tdt = torch.float64 if dtype == np.float64 else torch.float32
    A = torch.zeros(n, n, dtype=tdt, device=dev)
    for M, wgt in ((Gs, 1.0), (K, eta)):
        if M is not None and wgt:
            C = M.tocoo()
            idx = (
                torch.as_tensor(C.row.astype(np.int64), device=dev),
                torch.as_tensor(C.col.astype(np.int64), device=dev),
            )
            A.index_put_(
                idx,
                torch.as_tensor(wgt * C.data, dtype=tdt, device=dev),
                accumulate=True,
            )
            del C, idx
    if F is not None and lam_f > 0:
        Ft = torch.as_tensor(np.asarray(F), dtype=tdt, device=dev)
        A.addmm_(Ft, Ft.T, alpha=lam_f)
        del Ft
    A.diagonal().add_(gamma)
    L = torch.linalg.cholesky(A)
    del A
    P = torch.cholesky_inverse(L)
    del L
    if not P.is_contiguous() and P.T.is_contiguous():
        P = P.T  # P is symmetric: its row-major view
    dP = P.diagonal().clone()
    P.div_(-dP[None, :])
    P.fill_diagonal_(0.0)
    return P.float(), dP.double()


def _ease_lapack(Gs, K, eta, F, lam_f, gamma, dtype):
    """Dense solve on the CPU, in place (one n x n array): (W float32 numpy, diag(P) float64 numpy)."""
    from scipy.linalg import lapack, blas

    n = Gs.shape[0]
    A = np.zeros((n, n), dtype=dtype, order="F")
    for M, wgt in ((Gs, 1.0), (K, eta)):
        if M is not None and wgt:
            C = M.tocoo()
            A[C.row, C.col] += (wgt * C.data).astype(dtype)
            del C
    (syrk,) = blas.get_blas_funcs(("syrk",), (A,))
    potrf, potri = lapack.get_lapack_funcs(("potrf", "potri"), (A,))
    if F is not None and lam_f > 0:
        A = syrk(
            lam_f,
            np.asfortranarray(np.asarray(F, dtype=dtype)),
            beta=1.0,
            c=A,
            trans=0,
            lower=0,
            overwrite_c=1,
        )
    idx = np.arange(n)
    A[idx, idx] += gamma
    U, info = potrf(A, lower=0, overwrite_a=1, clean=0)
    if info != 0:
        raise np.linalg.LinAlgError(
            f"collective EASE Gram matrix is not positive definite (info={info})"
        )
    P, info = potri(U, lower=0, overwrite_c=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"potri failed (info={info})")
    del U, A
    _symmetrize_from_upper(P)
    dP = np.diag(P).astype(np.float64)
    P = P.T  # P is symmetric: its C-ordered view, so W is row-major
    P /= -dP[None, :].astype(dtype)
    P[idx, idx] = 0.0
    return np.asarray(P, dtype=np.float32), dP


def collective_ease(
    R_train,
    F=None,
    m=1.0,
    c=30.0,
    K=None,
    eta=0.0,
    device=None,
    dtype=np.float32,
    as_tensor=False,
):
    """Closed-form temporal collective EASE (see the module docstring). Returns (W, diag(P), info).

    R_train: scipy sparse (users x items), train split only (binarised here).
    F:       optional side information (n_items x p), rows unit norm.
    K:       optional temporal Gram (scipy sparse n x n, `temporal_gram`) weighted by `eta`.
    The solve runs on `device` (default: the first accelerator) and falls back to LAPACK on the CPU
    when it does not fit. W is float32 numpy, or a tensor (on the solve device) with `as_tensor`.
    """
    t0 = time.time()
    R = _binary(R_train)
    n = R.shape[1]
    Gs = (R.T @ R).tocsr()
    dbar = float(R.nnz / n)  # mean item degree = mean diag(R^T R)
    s = 1.0 + float(eta)
    lam_f, gamma = float(m) * dbar * s, float(c) * dbar * s
    if F is not None and np.asarray(F).shape[0] != n:
        raise ValueError(
            f"side information has {np.asarray(F).shape[0]} rows, expected {n}"
        )
    if K is not None and K.shape != (n, n):
        raise ValueError(f"temporal Gram is {K.shape}, expected {(n, n)}")
    dev = linalg_device(device)
    out = None
    if dev.type != "cpu" and not fits_device(dev, 2 * n * n * np.dtype(dtype).itemsize):
        dev = torch.device(
            "cpu"
        )  # A and its factor (then the factor and P) are alive at once
    if dev.type != "cpu":
        try:
            out = _ease_torch(Gs, K, float(eta), F, lam_f, gamma, dev, dtype)
        except (RuntimeError, MemoryError) as e:
            if not is_oom(e):
                raise
        if out is None:  # does not fit on the accelerator: CPU, in place
            release_device(dev)
            dev = torch.device("cpu")
    if out is None:
        W, dP = _ease_lapack(Gs, K, float(eta), F, lam_f, gamma, dtype)
        W = torch.from_numpy(W) if as_tensor else W
    else:
        W, dP = out
        dP = dP.cpu().numpy()
        if not as_tensor:
            W = W.cpu().numpy()
    info = {
        "n_items": int(n),
        "dbar": dbar,
        "lambda_f": lam_f,
        "gamma": gamma,
        "m": float(m),
        "c": float(c),
        "eta": float(eta),
        "side_dim": 0 if F is None else int(np.asarray(F).shape[1]),
        "solve_device": dev.type,
        "seconds": round(time.time() - t0, 1),
    }
    return W, dP, info


def flip_scores(W, dP, R, days, tau, eta, block=1 << 22):
    """Label-flipped prior p'_ui of every train positive, in the CSR order of R (float32).

    Removing (u, i) changes A by U C U^T with U = [e_i, a], a = x_u + eta k_ui, (k_ui)_j = exp(-|t_i - t_j|
    / tau) for j in I_u, C = [[1 + eta, -1], [-1, 0]]. With P' from Woodbury, p'_ui = -x'_u P' e_i / P'_ii
    (x'_u = x_u - e_i) needs five numbers from P restricted to I_u: x'Pe_i, x'Pa, P_ii, e_i^T Pa, a^T Pa.
    P is recovered from W: P_kl = -W_kl P_ll (k != l). `days` holds the event time of each nonzero of R.
    """
    R = _binary(R)
    counts = np.diff(R.indptr)
    out = np.zeros(R.nnz, dtype=np.float32)
    dP = np.asarray(dP, dtype=np.float64)
    days = np.asarray(days, dtype=np.float64)
    for c in np.unique(counts[counts > 1]):  # a single train item: x'_u = 0, p' = 0
        users = np.flatnonzero(counts == c)
        step = max(1, block // int(c * c))
        idx = np.arange(c)
        for s in range(0, len(users), step):
            pos = (
                R.indptr[users[s : s + step]][:, None] + idx[None, :]
            )  # (B, c) nonzero positions
            S = R.indices[pos]
            d = dP[S]
            Pm = (
                -np.asarray(W[S[:, :, None], S[:, None, :]], dtype=np.float64)
                * d[:, None, :]
            )
            Pm[:, idx, idx] = d
            Pm = 0.5 * (Pm + Pm.transpose(0, 2, 1))
            t = days[pos]
            Ku = (
                np.exp(-np.abs(t[:, :, None] - t[:, None, :]) / tau)
                if np.isfinite(tau)
                else np.ones_like(Pm)
            )
            r = Pm.sum(2)  # P_S 1
            Pa = r[:, :, None] + eta * (Pm @ Ku)  # column j: P_S a for i = S_j
            b = Pa[:, idx, idx]
            tot = Pa.sum(1)
            e = tot + eta * (Ku * Pa).sum(1) - (1.0 + eta)  # a^T P a - (1 + eta)
            s1, s2 = r - d, tot - b  # x'P e_i, x'P a
            det = d * e - (b - 1.0) ** 2
            xpe = s1 - (s1 * (e * d - b * (b - 1.0)) + s2 * d) / det
            pii = d - d * (d * e - b * b + 2.0 * b) / det
            out[pos.ravel()] = (-xpe / pii).ravel()
    return out


# ---------------------------------------------------------------------------
# Train-internal probe of the recipe
# ---------------------------------------------------------------------------
def _keys(rows, cols, n):
    return np.asarray(rows, dtype=np.int64) * n + np.asarray(cols, dtype=np.int64)


def probe_prior(basa, beta_text, step=None, advance=None, device=None):
    """Chooses the prior recipe on held-out train items (validation and test are never read).

    For PRIOR_PROBE['folds'] splits of 10% held-out train items per user (users with >= 3 train items, at
    most PROBE['users']), W is refitted on the fit part (R, K_tau and the aligned side features all from
    the fit part) and items are ranked by R_u W; per-user Recall@20 is averaged over the folds. A
    coordinate search over PRIOR_GRID (one coordinate at a time, at most PRIOR_PROBE['passes'] passes)
    keeps the best recipe; catalogs above PRIOR_PROBE['large_items'] items use one fold and one pass (a
    solve there needs 2n2 floats on the device, else it runs on the CPU). Ablations of the chosen recipe
    are scored on the same users: EASE (no K, no F, c = PROBE['ease_c']), no temporal term, no side
    information, and the preprocessed raw content
    as side information (same weights). The behaviour clusters (`basa.k`, chosen beforehand by
    `OCBASA.probe_clusters`) are part of the recipe and are re-estimated on each fold's fit part.
    Returns {'users', 'folds', 'recipe', 'trace', 'arms': {arm: [recall, gap of the chosen recipe over
    it, SE]}} (arm 'aligned' is the chosen recipe).
    """
    step = step or (lambda *_a, **_k: None)
    advance = advance or (lambda *_a, **_k: None)
    n = basa.n_items
    R_train = sp.csr_matrix(basa.R_train)
    users = np.flatnonzero(np.diff(R_train.indptr) >= 3)
    if len(users) > PROBE["users"]:
        users = np.sort(
            np.random.default_rng(PROBE["seed"]).choice(
                users, PROBE["users"], replace=False
            )
        )
    eu, ei, ed = train_events(basa.df, n)
    ekey = _keys(eu, ei, n)
    large = n > PRIOR_PROBE["large_items"]
    n_folds, passes = (1, 1) if large else (PRIOR_PROBE["folds"], PRIOR_PROBE["passes"])
    folds = []
    for f in range(n_folds):
        R_fit, R_probe = split_probe(R_train, seed=PROBE["seed"] + f)
        fc = R_fit.tocoo()
        keep = np.isin(ekey, _keys(fc.row, fc.col, n), assume_unique=True)
        folds.append(
            {
                "R_fit": R_fit,
                "R_probe": R_probe,
                "ev": (eu[keep], ei[keep], ed[keep]),
                "M": build_ppmi(R_fit),
                "K": {},
                "parts": {},
            }
        )

    for fd in folds:
        fd["Mt"] = basa.target(fd["M"])  # behaviour target of the fold (clusters of its own fit part)

    def part(fd, modality, beta):
        key = (modality, beta)  # beta None: the preprocessed raw content x_hat
        if key not in fd["parts"]:
            fd["parts"][key] = centre_unit(
                basa.xhat(modality)
                if beta is None
                else basa.aligned(modality, beta, fd["Mt"], M_full=fd["M"])
            )
        return fd["parts"][key]

    def side(fd, r, raw=False):
        if r["m"] <= 0:
            return None
        return combine_side(
            (
                part(fd, "text", None if raw else r["beta_text"])
                if r["w_text"] > 0
                else None
            ),
            (
                part(fd, "image", None if raw else r["beta_image"])
                if r["w_text"] < 1
                else None
            ),
            r["w_text"],
        )

    def norm_key(r, raw=False):
        k = dict(r)
        if k["eta"] <= 0:
            k["tau"] = None
        if k["m"] <= 0:
            k.update(w_text=None, beta_image=None, beta_text=None)
        elif k["w_text"] >= 1:
            k["beta_image"] = None
        return json.dumps(k, sort_keys=True) + ("|raw" if raw else "")

    cache, trace = {}, []

    def score(r, raw=False):
        key = norm_key(r, raw)
        if key not in cache:
            step(
                "Prior probe",
                f"tau {r['tau']:g} eta {r['eta']:g} w {r['w_text']:g} beta_i {r['beta_image']:g} "
                f"m {r['m']:g} c {r['c']:g}{' raw side' if raw else ''}",
                total=len(folds),
            )
            acc = np.zeros(len(users), dtype=np.float64)
            for f, fd in enumerate(folds):
                K = None
                if r["eta"] > 0:
                    if r["tau"] not in fd["K"]:
                        fd["K"][r["tau"]] = temporal_gram(*fd["ev"], n, r["tau"])
                    K = fd["K"][r["tau"]]
                W, _, _ = collective_ease(
                    fd["R_fit"],
                    side(fd, r, raw),
                    r["m"],
                    r["c"],
                    K,
                    r["eta"],
                    device=device,
                    as_tensor=True,
                )
                hp = HybridProbe(W, fd["R_fit"], fd["R_probe"], users, device=device)
                acc += hp.run({}, {"p": {"cf": 1.0}})["p"] / len(folds)
                del W, hp
                advance(f + 1, f"fold {f + 1}/{len(folds)}")
            cache[key] = acc
            if not raw:
                trace.append([dict(r), float(acc.mean())])
        return cache[key]

    r = {**DEFAULT_RECIPE, "beta_text": float(beta_text), "cluster_k": int(basa.k)}
    best = float(score(r).mean())
    for _ in range(passes):
        changed = False
        for coord, values in PRIOR_GRID.items():
            for v in values:
                cand = dict(
                    r,
                    **(
                        dict(zip(("tau", "eta"), v))
                        if coord == "tau_eta"
                        else {coord: v}
                    ),
                )
                if cand["m"] > 0 and cand["w_text"] >= 1 and coord == "beta_image":
                    continue  # the image part is not used
                s = float(score(cand).mean())
                if s > best + 1e-9:
                    r, best, changed = cand, s, True
        if not changed:
            break
    chosen = score(r)
    arms = {
        "ease": score(dict(r, eta=0.0, m=0.0, c=PROBE["ease_c"])),
        "no_temporal": score(dict(r, eta=0.0)),
        "no_side": score(dict(r, m=0.0)),
        "raw_side": score(r, raw=True),
        "aligned": chosen,
    }
    for fd in folds:
        fd["parts"].clear()
    out = {}
    for k, v in arms.items():
        d = chosen - v
        out[k] = [
            float(v.mean()),
            float(d.mean()),
            float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0,
        ]
    return {
        "users": int(len(users)),
        "folds": len(folds),
        "recipe": r,
        "trace": trace,
        "arms": out,
    }


# ---------------------------------------------------------------------------
# Prior cache: data/<dataset>/craft_W_<recipe>_<hash>.npy (+ .json, _diagP.npy, _users.npz)
# ---------------------------------------------------------------------------
# Bump when the prior/aligner maths changes: it is part of the cache key, so stale W files are never reused.
PRIOR_CODE_VERSION = 1


def prior_cache_path(data_dir, dataset, recipe=None):
    """Cache file of a prior; the key covers the recipe, the aligner settings and the size/mtime of the
    .inter and raw feature files (the aligned side features are a function of them)."""
    r = {**DEFAULT_RECIPE, **(recipe or {})}
    root = os.path.join(data_dir, dataset)
    files = [
        os.path.join(root, f"{dataset}.inter"),
        os.path.join(root, "text_feat.npy"),
        os.path.join(root, "image_feat.npy"),
    ]
    key = json.dumps(
        {"recipe": {k: r[k] for k in sorted(r)}, "aligner": ["ocbasa", ENERGY, CONTENT_FLOOR, PRIOR_CODE_VERSION]},
        sort_keys=True,
    )
    h = hashlib.md5((key + file_fingerprint(*files)).encode()).hexdigest()[:10]
    return os.path.join(root, f"craft_W_{recipe_name(r)}_{h}.npy")


def companion(path, kind):
    """Derived files of a W cache: 'diag' -> diag(P), 'users' -> per-user prior statistics."""
    return path[: -len(".npy")] + {"diag": "_diagP.npy", "users": "_users.npz"}[kind]


def build_prior(
    data_dir,
    dataset,
    recipe=None,
    basa=None,
    cache=True,
    rebuild=False,
    on_step=None,
    device=None,
):
    """Temporal collective-EASE prior of one dataset, cached in `<data_dir>/<dataset>/` (prior_cache_path).

    Returns Prior(W float32 numpy (memory-mapped when cached), diag(P) float64, R_train csr (binary, sorted
    indices), days (event time of each nonzero of R), info, path). `rebuild` ignores an existing cache;
    `on_step(name, detail)` is called as each stage starts."""
    r = {**DEFAULT_RECIPE, **(recipe or {})}
    step = on_step or (lambda *_a, **_k: None)
    path = prior_cache_path(data_dir, dataset, r)
    df, nu, ni = (
        (basa.df, basa.n_users, basa.n_items)
        if basa is not None
        else load_split(data_dir, dataset)
    )
    eu, ei, ed = train_events(df, ni)
    R = sp.csr_matrix((np.ones(len(eu), dtype=np.float32), (eu, ei)), shape=(nu, ni))
    R.sort_indices()
    days = ed[
        np.argsort(_keys(eu, ei, ni), kind="stable")
    ]  # events in the CSR order of R
    if (
        cache
        and not rebuild
        and all(
            os.path.exists(p) for p in (path, path + ".json", companion(path, "diag"))
        )
    ):
        step("Load cached W", f"{os.path.getsize(path) / GIB:.1f} GiB")
        with open(path + ".json") as f:
            info = json.load(f)
        return Prior(
            np.load(path, mmap_mode="r"),
            np.load(companion(path, "diag")),
            R,
            days,
            info,
            path,
        )
    F = None
    if r["m"] > 0:
        step(
            "OC-BASA side features",
            f"text β={r['beta_text']:g}, image β={r['beta_image']:g}, K={int(r['cluster_k'])}, w={r['w_text']:g}",
        )
        basa = basa or OCBASA(data_dir, dataset, cluster_k=r["cluster_k"])
        F = side_features(basa, r)
    K = None
    if r["eta"] > 0:
        step("Temporal Gram", f"tau = {r['tau']:g} days")
        K = temporal_gram(eu, ei, ed, ni, r["tau"])
    step("Collective EASE solve", f"{ni:,} items")
    W, dP, info = collective_ease(R, F, r["m"], r["c"], K, r["eta"], device=device)
    info.update(
        {
            "recipe": r,
            "name": recipe_name(r),
            "dataset": dataset,
            "tau": r["tau"],
            "path": path if cache else None,
        }
    )
    if cache:
        step("Write W cache", f"{W.nbytes / GIB:.1f} GiB")
        if os.path.exists(companion(path, "users")):
            os.remove(companion(path, "users"))  # statistics of a previous W
        np.save(path, W)
        np.save(companion(path, "diag"), dP)
        with open(path + ".json", "w") as f:
            json.dump(info, f, indent=1)
    return Prior(W, dP, R, days, info, path)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def place_matrix(W, device):
    """W (numpy, possibly memory-mapped) as a torch tensor: on `device` in float32, else float16 on
    `device`, else float32 on the CPU; a step is skipped when the device reports too little free memory
    and falls through when the allocation fails."""
    dev = torch.device(device)
    n = W.shape[0]
    if dev.type != "cpu":
        for dtype in (torch.float32, torch.float16):
            if not fits_device(dev, n * n * (4 if dtype == torch.float32 else 2)):
                continue
            T = None
            try:
                T = torch.empty(W.shape, dtype=dtype, device=dev)
                step = max(
                    1, (1 << 26) // n
                )  # ~256 MB float32 host chunks (a copy: memmaps are read-only)
                for s in range(0, n, step):
                    T[s : s + step] = torch.from_numpy(
                        np.array(W[s : s + step], dtype=np.float32)
                    ).to(dev, dtype)
                return T
            except RuntimeError as e:
                if not is_oom(e):
                    raise
                del T
                release_device(dev)
    if isinstance(W, np.memmap):  # cached prior: load it into memory once
        return torch.from_numpy(np.array(W, dtype=np.float32))
    return torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32))


class PriorScorer:
    """p(u, .) = R_u W for a frozen item-item map W (sum of the W rows of the user's train items).
    W is numpy (placed with `place_matrix`) or a tensor, used where it is."""

    def __init__(self, W, R_train, device=None):
        self.R = sp.csr_matrix(R_train, dtype=np.float32)
        self.R.data[:] = 1.0
        self.R.sort_indices()
        self.n_items = self.R.shape[1]
        if tuple(W.shape) != (self.n_items, self.n_items):
            raise ValueError(
                f"W is {tuple(W.shape)}, expected {(self.n_items, self.n_items)}"
            )
        self.W = (
            W
            if torch.is_tensor(W)
            else place_matrix(W, device if device is not None else default_device())
        )
        self.device = self.W.device
        self.chunk = max(1, (1 << 25) // self.n_items)  # rows of W gathered at once

    def _history(self, users):
        u = torch.as_tensor(users).long().cpu().numpy()
        sub = self.R[u]
        seg = np.repeat(np.arange(len(u)), np.diff(sub.indptr))
        return torch.as_tensor(seg, device=self.device), torch.as_tensor(
            sub.indices.astype(np.int64), device=self.device
        )

    def rows(self, users, device=None):
        """(B, n_items) float32 prior rows on `device` (default: where W lives)."""
        seg, flat = self._history(users)
        out = torch.zeros(
            len(users), self.n_items, dtype=torch.float32, device=self.device
        )
        for s in range(0, len(flat), self.chunk):
            out.index_add_(
                0, seg[s : s + self.chunk], self.W[flat[s : s + self.chunk]].float()
            )
        return out if device is None else out.to(device)

    def entries(self, users, items, device=None):
        """p(u_k, i_k) for paired 1-d tensors users / items, float32 on `device`."""
        seg, flat = self._history(users)
        cols = torch.as_tensor(items, device=self.device).long()[seg]
        out = torch.zeros(len(users), dtype=torch.float32, device=self.device)
        if len(flat):
            out.index_add_(0, seg, self.W[flat, cols].float())
        return out if device is None else out.to(device)

    def row_moments(self, batch=2048, on_batch=None):
        """Mean and std of every user's prior row over all items (as z_u uses them), float32 numpy."""
        nu = self.R.shape[0]
        mean, std = np.zeros(nu, dtype=np.float64), np.zeros(nu, dtype=np.float64)
        for b, s in enumerate(range(0, nu, batch)):
            P = self.rows(torch.arange(s, min(nu, s + batch))).cpu().double()
            mean[s : s + len(P)] = P.mean(1).cpu().numpy()
            std[s : s + len(P)] = P.std(1).cpu().numpy()
            if on_batch is not None:
                on_batch(b + 1)
        return mean.astype(np.float32), np.maximum(std, 1e-9).astype(np.float32)


def user_stats(prior, scorer, on_batch=None):
    """Per-user prior statistics, cached next to W (`companion(path, 'users')`): the row mean and std
    and the label-flipped prior of every train positive (CSR order of R)."""
    upath = companion(prior.path, "users")
    if os.path.exists(upath):
        z = np.load(upath)
        if len(z["mean"]) == prior.R.shape[0] and len(z["flip"]) == prior.R.nnz:
            return {k: z[k] for k in ("mean", "std", "flip")}
    mean, std = scorer.row_moments(on_batch=on_batch)
    r = {**DEFAULT_RECIPE, **prior.info["recipe"]}
    flip = flip_scores(prior.W, prior.dP, prior.R, prior.days, r["tau"], r["eta"])
    stats = {"mean": mean, "std": std, "flip": flip}
    if prior.info.get("path"):
        np.savez(upath, **stats)
    return stats


def zscore(S, eps=1e-9):
    """Per-row standardisation (float32, or float64 if given). Non-finite scores are set to the
    row's finite minimum."""
    S = S if S.dtype == torch.float64 else S.float()
    bad = ~torch.isfinite(S)
    if bad.any():
        lo = torch.where(bad, torch.full_like(S, float("inf")), S).amin(1, keepdim=True)
        lo = torch.where(torch.isfinite(lo), lo, torch.zeros_like(lo))
        S = torch.where(bad, lo.expand_as(S), S)
    mu = S.mean(1, keepdim=True)
    sd = S.std(1, keepdim=True).clamp_min(eps)
    return (S - mu) / sd


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------
_MODULE_INTERNALS = frozenset(nn.Module().__dict__)
_MISSING = object()


def _snapshot(module):
    """References to the plain attributes of every submodule (caches, flags), not parameters."""
    return [
        (m, {k: v for k, v in m.__dict__.items() if k not in _MODULE_INTERNALS})
        for m in module.modules()
    ]


def _restore(snap):
    """Undo attribute (re)assignments made since `_snapshot` so the base model's own state evolves
    exactly as in its plain training (e.g. caches a full_sort_predict call would overwrite).
    """
    for m, saved in snap:
        cur = m.__dict__
        for k in [k for k in cur if k not in _MODULE_INTERNALS and k not in saved]:
            del cur[k]
        for k, v in saved.items():
            if cur.get(k, _MISSING) is not v:
                cur[k] = v


def _inv_softplus(y):
    return float(y + math.log(-math.expm1(-y)))


def item_phi(degrees, c_phi=None):
    """phi_i = clip(log FREQ_REF - log max(f_i, 1), -c, c) for train item degrees f (numpy float64)."""
    c = FUSION_DEFAULTS["fusion_cphi"] if c_phi is None else float(c_phi)
    return np.clip(math.log(FREQ_REF) - np.log(np.maximum(np.asarray(degrees, dtype=np.float64), 1.0)), -c, c)


def item_degrees(data_dir, dataset):
    """Train degree f_i of every item (numpy int64)."""
    df, _, n_items = load_split(data_dir, dataset)
    return np.bincount(train_events(df, n_items)[1], minlength=n_items)


def gate_alpha_groups(b, omega, degrees, c_phi=None):
    """{'alpha_tail', 'alpha_head'}: mean alpha_i = softplus(b + omega phi_i) over tail (f < FREQ_REF) and
    head (f >= FREQ_REF) items; None for an empty group."""
    phi = item_phi(degrees, c_phi)
    a = np.log1p(np.exp(float(b) + float(omega) * phi))
    tail = np.asarray(degrees) < FREQ_REF
    return {"alpha_tail": float(a[tail].mean()) if tail.any() else None,
            "alpha_head": float(a[~tail].mean()) if (~tail).any() else None}


class PriorFusionNetwork(AbstractRecommender):
    """Trainable Freq-SAPF fusion of an unmodified recommender `base` with a frozen prior (see module
    docstring).

    The state_dict holds `base.*` plus the gate parameters `fusion_alpha` (b) and `fusion_omega` (omega); the
    prior is rebuilt from its cache, never stored in checkpoints."""

    def __init__(self, base, scorer, stats, config):
        super().__init__()
        self.base = base
        self.prior = scorer
        alpha = (
            config["fusion_alpha"]
            if config["fusion_alpha"] is not None
            else FUSION_DEFAULTS["fusion_alpha"]
        )
        self.fusion_users = (
            int(config["fusion_users"]) if config["fusion_users"] else None
        )
        self.n_users, self.n_items = base.n_users, base.n_items
        gate = config["fusion_gate"] or FUSION_DEFAULTS["fusion_gate"]
        if gate not in GATES:
            raise ValueError(f"fusion_gate must be one of {GATES}, got {gate!r}")
        self.gate_mode = gate
        c_phi = float(
            config["fusion_cphi"]
            if config["fusion_cphi"] is not None
            else FUSION_DEFAULTS["fusion_cphi"]
        )
        # alpha_i = softplus(b + omega * phi_i); b = fusion_alpha, omega = fusion_omega (starts at 0)
        self.fusion_alpha = nn.Parameter(
            torch.tensor(_inv_softplus(float(alpha))), requires_grad=gate != "fixed"
        )
        omega0 = config["fusion_omega"]
        omega0 = float(FUSION_DEFAULTS["fusion_omega"] if omega0 is None else omega0)
        self.fusion_omega = nn.Parameter(
            torch.full((), omega0 if gate == "freq" else 0.0), requires_grad=gate == "freq"
        )
        dev = base.device if hasattr(base, "device") else torch.device("cpu")
        R = scorer.R
        phi = item_phi(np.bincount(R.indices, minlength=self.n_items), c_phi)
        self.register_buffer(
            "item_phi",
            torch.as_tensor(phi, dtype=torch.float32, device=dev),
            persistent=False,
        )
        if len(stats["flip"]) != R.nnz:
            raise ValueError(
                f"{len(stats['flip'])} flipped scores for {R.nnz} train interactions"
            )
        for name, arr in (
            ("prior_mean", stats["mean"]),
            ("prior_std", stats["std"]),
            ("prior_flip", stats["flip"]),
        ):
            self.register_buffer(
                name,
                torch.as_tensor(np.asarray(arr), dtype=torch.float32, device=dev),
                persistent=False,
            )
        keys = _keys(
            np.repeat(np.arange(R.shape[0]), np.diff(R.indptr)), R.indices, self.n_items
        )
        assert np.all(
            np.diff(keys) > 0
        ), "train matrix indices must be sorted"  # CSR order == key order
        self.register_buffer(
            "train_keys", torch.as_tensor(keys, device=dev), persistent=False
        )

    # -- delegation -------------------------------------------------------------------------------
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self.__dict__.get("_modules", {}).get("base")
            if base is None:
                raise
            return getattr(base, name)

    def forward(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def pre_epoch_processing(self):
        return self.base.pre_epoch_processing()

    def post_epoch_processing(self):
        return self.base.post_epoch_processing()

    @property
    def learns_gate(self):
        return self.gate_mode != "fixed"

    @property
    def alpha(self):
        """alpha at phi = 0 (an item with FREQ_REF train interactions); the single alpha when omega = 0."""
        return Fnn.softplus(self.fusion_alpha)

    def alpha_items(self, device=None):
        """alpha_i of every item (n_items,): softplus(b + omega * phi_i)."""
        a = Fnn.softplus(self.fusion_alpha + self.fusion_omega * self.item_phi)
        return a if device is None else a.to(device)

    # -- prior pieces -------------------------------------------------------------------------------
    def _train_index(self, users, items):
        q = users.long() * self.n_items + items.long()
        idx = torch.searchsorted(self.train_keys, q).clamp_max(len(self.train_keys) - 1)
        return idx, self.train_keys[idx] == q

    def _prior_z(self, users, items, flip=False):
        """z_u(p(u, i)) for paired users / items; flip=True gives train positives their label-flipped score."""
        dev = self.prior_mean.device
        users, items = users.to(dev), items.to(dev)
        if flip:
            idx, hit = self._train_index(users, items)
            if not bool(hit.all()):
                raise ValueError("flip=True needs train positives")
            p = self.prior_flip[idx]
        else:
            p = self.prior.entries(users, items, device=dev)
        return (p - self.prior_mean[users]) / self.prior_std[users]

    def _prior_rows_z(self, users):
        dev = self.prior_mean.device
        p = self.prior.rows(users, device=dev)
        u = users.to(dev)
        return (p - self.prior_mean[u, None]) / self.prior_std[u, None]

    def _is_train(self, users, items):
        return self._train_index(users, items)[1]

    def _base_rows(self, users):
        """Base full-sort scores of `users`, detached; the base model's attributes (caches, flags) are
        restored afterwards so its own training is unaffected."""
        snap = _snapshot(self.base)
        modes = [(m, m.training) for m in self.base.modules()]
        self.base.eval()  # no dropout noise, no BatchNorm statistics updates: the scores the fusion is used on
        try:
            with torch.no_grad():
                return self.base.full_sort_predict([users])
        finally:
            for m, was_training in modes:
                m.training = was_training
            _restore(snap)

    # -- training ---------------------------------------------------------------------------------
    def calculate_loss(self, interaction):
        out = self.base.calculate_loss(interaction)
        if not self.learns_gate:  # 'fixed' gate: nothing to fit
            return out
        parts = tuple(out) if isinstance(out, (tuple, list)) else (out,)
        return (*parts, self.fusion_loss(interaction))

    def fusion_loss(self, interaction):
        users, pos = interaction[0], interaction[1]
        neg = (
            interaction[2]
            if (
                torch.is_tensor(interaction)
                and interaction.dim() == 2
                and interaction.shape[0] >= 3
            )
            else None
        )
        if self.fusion_users is not None:
            uniq = torch.unique(users)
            if len(uniq) > self.fusion_users:
                keep = uniq[
                    torch.randperm(len(uniq), device=uniq.device)[: self.fusion_users]
                ]
                sel = torch.isin(users, keep)
                users, pos = users[sel], pos[sel]
                neg = neg[sel] if neg is not None else None
        uu, inv = torch.unique(users, return_inverse=True)
        zb = zscore(self._base_rows(uu))
        dev = zb.device
        users, pos, inv = users.to(dev), pos.to(dev), inv.to(dev)
        a = self.alpha_items(dev)
        s_pos = zb[inv, pos] + a[pos] * self._prior_z(users, pos, flip=True).to(dev)
        if neg is None:  # loaders without negatives (e.g. BM3): sample them
            neg = torch.randint(0, self.n_items, users.shape, device=dev)
            ok = ~self._is_train(users, neg)
            users, pos, neg, inv, s_pos = (
                users[ok],
                pos[ok],
                neg[ok],
                inv[ok],
                s_pos[ok],
            )
        neg = neg.to(dev)
        s_neg = zb[inv, neg] + a[neg] * self._prior_z(users, neg).to(dev)
        return Fnn.softplus(s_neg - s_pos).mean()

    # -- inference --------------------------------------------------------------------------------
    def full_sort_predict(self, interaction):
        users = interaction[0]
        s = self.base.full_sort_predict(interaction)
        zp = self._prior_rows_z(users).to(s.device)
        return zscore(s) + self.alpha_items(s.device)[None, :] * zp


def wrap_with_prior(model, config, train_data, on_step=None):
    """PriorFusionNetwork around `model` with the cached prior of `config['dataset']` (the recipe
    `main.py --align` chose, unless `config['prior_recipe']` overrides it).

    The prior's train matrix must equal the loader's train split. The recipe is written back to
    `config['prior_recipe']`, so a checkpoint (which stores its config) is reloaded with its own prior.
    Unless `fusion_gate` is 'fixed', sets `req_training` so models without trainable parameters of their
    own (ItemKNNCBF) still learn the gate."""
    data_dir, ds = config["data_path"].rstrip(os.sep), config["dataset"]
    recipe = {
        **DEFAULT_RECIPE,
        **(config["prior_recipe"] or chosen_recipe(data_dir, ds) or {}),
    }
    config["prior_recipe"] = recipe
    prior = build_prior(data_dir, ds, recipe, on_step=on_step)
    R_loader = sp.csr_matrix(train_data.inter_matrix(form="csr"), dtype=np.float32)
    R_loader.data[:] = 1.0
    if R_loader.shape != prior.R.shape or (R_loader != prior.R).nnz:
        raise RuntimeError(
            f"{ds}: the prior was fitted on a different train split than the loader provides"
        )
    scorer = PriorScorer(prior.W, prior.R, config["prior_device"] or config["device"])
    stats = user_stats(prior, scorer)
    if (config["fusion_gate"] or FUSION_DEFAULTS["fusion_gate"]) != "fixed":
        config["req_training"] = True
    net = PriorFusionNetwork(model, scorer, stats, config)
    net.prior_info = {
        "name": prior.info.get("name", recipe_name(recipe)),
        "w_device": str(scorer.device),
        "w_dtype": str(scorer.W.dtype).replace("torch.", ""),
        "gate": net.gate_mode,
    }
    return net


# ---------------------------------------------------------------------------
# Prior-alone evaluation and per-user metrics on the device (mirrors utils.metrics)
# ---------------------------------------------------------------------------
TOPKS = (10, 20, 50)


def metrics_from_hits(hits, pos_len):
    """hits: (B, K) bool, ranked; pos_len: (B,). Returns {metric: (B,) float64 tensor}."""
    hits = hits.cpu().double()      # MPS has no float64: the (B, K) metric arithmetic runs on the CPU
    K = hits.shape[1]
    cum = hits.cumsum(1)
    disc = 1.0 / torch.log2(
        torch.arange(2, K + 2, device=hits.device, dtype=torch.float64)
    )
    dcg = (hits * disc).cumsum(1)
    idisc = disc.cumsum(0)
    pl = pos_len.to(hits.device).long()
    out = {}
    for k in TOPKS:
        out[f"recall@{k}"] = cum[:, k - 1] / pl
        out[f"ndcg@{k}"] = dcg[:, k - 1] / idisc[torch.clamp(pl, max=k) - 1]
        out[f"hit@{k}"] = (cum[:, k - 1] > 0).double()
    prec = cum / torch.arange(1, K + 1, device=hits.device, dtype=torch.float64)
    out["precision@20"] = prec[:, 19]
    out["map@20"] = (prec * hits).cumsum(1)[:, 19] / torch.clamp(pl, max=20)
    return out


def masked_topk(S, mask_rows, mask_cols, k=max(TOPKS), inplace=False):
    """Top-k after masking train items with -1e10 (as trainer.evaluate does)."""
    if not inplace:
        S = S.clone()
    S[mask_rows, mask_cols] = -1e10
    return torch.topk(S, k, dim=-1)[1]


def evaluate_prior(scorer, df, label=1, batch=4096, on_batch=None):
    """Mean full-sort metrics of the prior alone on one split of `df` (label 1 = validation; the
    alignment step never reads test), train items masked as trainer.evaluate does."""
    from common.ocbasa_aligner import interaction_matrix

    R = scorer.R
    E = interaction_matrix(df, R.shape[0], R.shape[1], label)
    users = np.flatnonzero(np.diff(E.indptr))
    dev = scorer.device
    sums = {}
    for b, s in enumerate(range(0, len(users), batch)):
        u = users[s : s + batch]
        tr, ev = R[u], E[u]
        rows = lambda M: torch.as_tensor(
            np.repeat(np.arange(len(u)), np.diff(M.indptr)), device=dev
        )  # noqa: E731
        cols = lambda M: torch.as_tensor(
            M.indices.astype(np.int64), device=dev
        )  # noqa: E731
        top = masked_topk(
            scorer.rows(torch.as_tensor(u)), rows(tr), cols(tr), inplace=True
        )
        P = torch.zeros(len(u), R.shape[1], dtype=torch.bool, device=dev)
        P[rows(ev), cols(ev)] = True
        for k, v in metrics_from_hits(
            P.gather(1, top), torch.as_tensor(np.diff(ev.indptr))
        ).items():
            sums[k] = sums.get(k, 0.0) + float(v.sum())
        del top, P
        if on_batch is not None:
            on_batch(b + 1)
    return {k: v / len(users) for k, v in sums.items() if not k.startswith("hit@")}
