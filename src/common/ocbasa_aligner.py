# coding: utf-8
"""
OC-BASA: Orthogonal-Complement Behaviour-Anchored Spectral Alignment (closed form, deterministic, train
split only), the feature stage (C + R) of CRAFT. Also holds the shared train-split utilities (PPMI,
temporal Gram, probes) and the behaviour-anchored-PCA alternative (BaPCA) used as an ablation.

Two uses:

1. **Aligned features** (`align_modality` / `OCBASA.aligned`), the only feature input of the CRAFT
   recommenders (main.py --craft). For one modality with preprocessed content X_hat = U S V^T
   (n_items x p) we look for Z = X_hat T inside the content subspace whose Gram matrix matches the
   blended target. Every admissible Z is U A, and

       B_beta = diag(max(1 - beta_k, floor) S_k^2 / s1) + D^(1/2) [U^T M U]_+ D^(1/2) / s2 = Q Lambda Q^T,
       Z = U Q Lambda^(1/2),      beta_k = beta (1 - S_k^2 / S_1^2),   D = diag(beta_k)

   where M is the positive PMI of train-split co-consumption (optionally restricted to behaviour
   clusters), s1, s2 are Frobenius norms and [.]_+ is the nearest PSD matrix.

   * **Per-direction beta (the OC-BASA idea).** The blend weight falls with content energy: the leading
     content direction has beta_1 = 0 (pure content geometry, exactly preserved: e_1 is an eigenvector
     of B_beta), low-energy directions get the full beta. Behaviour is injected where the content is
     weak (the orthogonal complement of what the backbone already reads from content), never over its
     strong directions. The symmetric form D^(1/2) G D^(1/2) keeps B_beta PSD (diag(beta_k) G would not
     be symmetric).
   * beta = 0 gives Z Z^T = X_hat X_hat^T / s1 (the content geometry, unchanged).
   * Content subspace: the top singular directions holding ENERGY (99.9%) of ||X_hat||^2. The discarded
     tail is numerical noise of the encoder; behaviour mass projected onto it would be amplified into
     directions the content does not support.
   * B_beta is positive definite (content weight >= CONTENT_FLOOR, behaviour part PSD), so Z has full
     rank in the subspace with no eigenvalue clamp. Column signs are fixed (largest-magnitude entry
     positive), so the export is reproducible across devices.
   * **Cluster-aware behaviour target** (`behavior_clusters`, `block_ppmi`): with K > 1 behaviour
     clusters (spectral clustering of the train PPMI, K from the eigengap and validated by
     `OCBASA.probe_clusters`), M is replaced by its within-cluster block, so items that are PPMI-close
     only through a shared context (formula and strollers in baby registries) are not pulled
     together. One content basis U is kept, so cosines across clusters stay comparable. K = 1 is the
     global OC-BASA.
   * Imputed (mean-filled) image rows carry no content; they are completed from the PPMI-weighted mean
     of their co-consumption neighbours' Z (else the mean row). No row is ever zero.
   * Moment matching (`moment_match`): the export is F_i = mu + c * H [z_i / ||z_i||, 0] at the raw
     width, with mu the raw mean row, c the raw mean centred row norm and H a reflection that makes the
     variation orthogonal to mu. Model hyperparameters tuned on the raw features therefore see the same
     width, scale and shared mean, while cosine neighbourhoods are exactly those of Z (all rows share
     one norm). Works for any input width.
   * beta is chosen per (dataset, modality) by a train-internal **complementarity probe** (`OCBASA.probe`):
     10% of each user's train items are held out, EASE, PPMI and Z are refitted on the rest, and the
     probe ranks items by z(EASE) + sum_m lambda_m z(item-kNN on modality m) (cosine, k = 10; z = per-user
     standardisation, as in the fusion wrapper). Every (beta_text, beta_image) pair is scored with its
     lambdas tuned on a grid, per-user Recall@20 is averaged over 3 held-out folds, and the chosen pair
     is the one with the smallest beta_text + beta_image whose recall is within one paired standard error
     of the best pair. `OCBASA.probe_clusters` then compares K in {1, K_eig/2, K_eig, 2 K_eig} at the
     chosen betas with the same rule (smallest K within one SE). Validation and test are never read.
   * **BaPCA** (`bapca_align`): the alternative alignment baseline, Z = U Q_+ Lambda_+^(1/2) from the
     eigendecomposition of [U^T M U]_+ alone: a projection onto the behavioural principal directions
     with no content blend and no per-direction weights, exported by the same moment matching.

2. **Temporal co-consumption** (`temporal_gram`) for the prior of the fusion wrapper
   (common/prior_fusion.py): K_tau = sum_u X_u^T K_u X_u with (K_u)_jk = exp(-|t_j - t_k| / tau) over the
   user's train items (t in days). The Laplace kernel is positive definite (Bochner), so K_tau is PSD;
   its diagonal is the item degree and K_inf = R^T R. Items bought close in time are related; the
   benchmark splits are random per user, so the symmetric kernel is the one that matters.

Why PMI: InfoNCE with co-consumption positives has the PMI as its optimal critic (Oord et al. 2018;
Poole et al. 2019) and SGNS item factors factorise a shifted PMI (Levy & Goldberg 2014), so these are
the targets a contrastive aligner converges to, obtained here in closed form with no training noise.

Only interactions with x_label == 0 (train) are ever used.
"""

import os
import hashlib
import numpy as np
import scipy.sparse as sp
import torch

# Everything CRAFT generates lives under data/<dataset>/craft/ (the dataset's root keeps only the raw files):
#   craft/craft_features.json   sidecar: chosen beta, K, probes, prior recipe, hashes
#   craft/features/             OC-BASA / BaPCA feature files and behavior_clusters.npy
#   craft/prior/                frozen temporal collective-EASE prior (W, diag(P), user statistics)
# Paths below are relative to data/<dataset>/ (feature files are also what the models' config names).
CRAFT_DIR = 'craft'
FEATURE_DIR = os.path.join(CRAFT_DIR, 'features')
PRIOR_DIR = os.path.join(CRAFT_DIR, 'prior')
SIDECAR = os.path.join(CRAFT_DIR, 'craft_features.json')
CLUSTER_FILE = os.path.join(FEATURE_DIR, 'behavior_clusters.npy')


def ensure_parent(path):
    """Create the folder of `path` (generated files go into subfolders of the dataset directory)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


BETA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ENERGY = 0.999           # content subspace: the top directions holding this share of ||X_hat||_F^2
CONTENT_FLOOR = 0.05     # minimum weight of the content Gram in the blend (keeps B_beta positive definite)
CLUSTER = {'kmax': 32, 'dims': 64, 'seed': 0, 'min_gap': 1e-3, 'se': 1.0}   # behaviour clusters: K cap, embedding width
PROBE = {'frac': 0.1, 'seed': 0, 'folds': 3, 'k': 10, 'topn': 20, 'users': 20000, 'ease_c': 100.0,
         'lams': (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0), 'se': 1.0}


def default_device():
    """The first available accelerator (CUDA, then Apple MPS), else the CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def linalg_device(device=None):
    """Device for the float64 decompositions: MPS has no float64, so it falls back to the CPU."""
    dev = torch.device(device) if device is not None else default_device()
    return dev if dev.type in ('cuda', 'cpu') else torch.device('cpu')


def is_oom(err):
    """True for an allocation failure on any backend (CUDA / MPS / CPU)."""
    if isinstance(err, MemoryError) or type(err).__name__ == 'OutOfMemoryError':
        return True
    msg = str(err).lower()
    return isinstance(err, RuntimeError) and ('out of memory' in msg or 'failed to allocate' in msg
                                              or "can't allocate" in msg)


def fits_device(device, nbytes):
    """False when the backend reports less free memory on `device` than `nbytes` (memory this process
    holds in its allocator cache counts as free). Backends that cannot tell (and the CPU) return True,
    so the caller simply tries and falls back on an allocation failure. This keeps a solve that cannot
    fit from briefly filling a shared device before failing."""
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info(dev)
        return free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) >= nbytes
    return True


def release_device(device):
    """Return cached allocator blocks of `device` to the system (CUDA / MPS; no-op on the CPU)."""
    dev = torch.device(device)
    if dev.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev.type == 'mps' and hasattr(torch, 'mps'):
        torch.mps.empty_cache()


def rownorm(X, eps=1e-12):
    return X / X.norm(dim=1, keepdim=True).clamp_min(eps)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_split(data_dir, dataset):
    """Return (df, n_users, n_items) from `<data_dir>/<dataset>/<dataset>.inter`."""
    import pandas as pd
    path = os.path.join(data_dir, dataset, f'{dataset}.inter')
    df = pd.read_csv(path, sep='\t')
    n_users = int(df['userID'].max()) + 1
    n_items = int(df['itemID'].max()) + 1
    return df, n_users, n_items


def interaction_matrix(df, n_users, n_items, label=0):
    sub = df[df['x_label'] == label]
    return sp.csr_matrix((np.ones(len(sub), dtype=np.float32),
                          (sub['userID'].values, sub['itemID'].values)), shape=(n_users, n_items))


def train_events(df, n_items, label=0):
    """(users, items, days) of the split `label` (int64, int64, float64), one event per (user, item)
    (the earliest), sorted by user then item: the order of the rows of the binarised CSR matrix."""
    sub = df.loc[df['x_label'] == label, ['userID', 'itemID', 'timestamp']]
    sub = sub.sort_values(['userID', 'itemID', 'timestamp'], kind='stable').drop_duplicates(['userID', 'itemID'])
    return (sub['userID'].to_numpy(np.int64), sub['itemID'].to_numpy(np.int64),
            sub['timestamp'].to_numpy(np.float64) / 86400.0)


def temporal_gram(users, items, days, n_items, tau, max_pairs=1 << 24):
    """Temporal co-consumption Gram K_tau = sum_u X_u^T K_u X_u (scipy csr float64, n_items^2), with
    (K_u)_jk = exp(-|t_j - t_k| / tau) over the events of user u (`train_events`; tau in days,
    tau = inf gives R^T R). Built in user blocks of at most `max_pairs` item pairs."""
    users, items, days = np.asarray(users), np.asarray(items), np.asarray(days, dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    counts = np.diff(np.r_[starts, len(users)])
    K = sp.csr_matrix((n_items, n_items), dtype=np.float64)
    blocks = np.cumsum(counts.astype(np.int64) ** 2) // max_pairs
    for b in np.unique(blocks):
        sel = np.flatnonzero(blocks == b)
        st, ct = starts[sel], counts[sel]
        pos = np.repeat(st, ct) + (np.arange(ct.sum()) - np.repeat(np.cumsum(ct) - ct, ct))   # rows of the block
        rep = np.repeat(ct, ct)                                     # group size of each row
        a = np.repeat(pos, rep)
        first = np.repeat(np.repeat(st, ct), rep)
        b_ = first + (np.arange(len(a)) - np.repeat(np.cumsum(rep) - rep, rep))
        w = np.exp(-np.abs(days[a] - days[b_]) / tau) if np.isfinite(tau) else np.ones(len(a))
        K = K + sp.csr_matrix((w, (items[a], items[b_])), shape=(n_items, n_items))
    K.sum_duplicates()
    return K


def build_ppmi(R_train):
    """Positive PMI of item co-consumption from a (users x items) train matrix."""
    R = R_train.copy().tocsr()
    R.data[:] = 1.0
    C = (R.T @ R).tocsr().astype(np.float64)
    C.setdiag(0)
    C.eliminate_zeros()
    total = C.sum()
    s = np.asarray(C.sum(1)).ravel() + 1e-12
    Co = C.tocoo()
    pmi = np.log(Co.data * total / (s[Co.row] * s[Co.col]))
    keep = pmi > 0
    n = R.shape[1]
    return sp.csr_matrix((pmi[keep], (Co.row[keep], Co.col[keep])), shape=(n, n))


def detect_imputed(X, atol=1e-3):
    """Rows equal to the column mean (mean-imputed missing modality)."""
    X = np.asarray(X, dtype=np.float32)
    mu = X.mean(0, keepdims=True)
    return np.linalg.norm(X - mu, axis=1) < atol


def split_probe(R, frac=PROBE['frac'], seed=PROBE['seed']):
    """(R_fit, R_probe): ~frac of each user's train items held out (users with >= 3 train items)."""
    rng = np.random.default_rng(seed)
    R = sp.csr_matrix(R)
    fit, probe = np.ones(R.nnz, dtype=bool), np.zeros(R.nnz, dtype=bool)
    for u in range(R.shape[0]):
        s, e = R.indptr[u], R.indptr[u + 1]
        if e - s >= 3:
            k = max(1, int(round(frac * (e - s))))
            pick = s + rng.permutation(e - s)[:k]
            fit[pick], probe[pick] = False, True
    rows = np.repeat(np.arange(R.shape[0]), np.diff(R.indptr))
    mk = lambda m: sp.csr_matrix((np.ones(int(m.sum()), np.float32), (rows[m], R.indices[m])),  # noqa: E731
                                 shape=R.shape)
    return mk(fit), mk(probe)


# ---------------------------------------------------------------------------
# Closed form
# ---------------------------------------------------------------------------
def preprocess(X, device=None, invalid=None):
    """X_hat = rownorm(centre(rownorm X)); invalid (imputed) rows are zeroed."""
    dev = torch.device(device) if device is not None else default_device()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=dev)
    X = rownorm(X)
    if invalid is not None and invalid.any():
        valid = torch.as_tensor(~invalid, device=dev)
        mu = X[valid].mean(0, keepdim=True)
    else:
        valid = None
        mu = X.mean(0, keepdim=True)
    X = rownorm(X - mu)
    if valid is not None:
        X[~valid] = 0.0
    return X


def content_svd(X_hat, tol=1e-6):
    """Thin SVD of X_hat in float64: (U n x r, S r), keeping singular values above tol * S_max."""
    dev = linalg_device(X_hat.device)
    try:
        U, S, _ = torch.linalg.svd(X_hat.to(dev).to(torch.float64), full_matrices=False)
    except RuntimeError as e:
        if not is_oom(e) or dev.type == 'cpu':
            raise
        U, S, _ = torch.linalg.svd(X_hat.to('cpu').to(torch.float64), full_matrices=False)
    keep = S > tol * S[0]
    return U[:, keep].contiguous(), S[keep].contiguous()


def _sparse_matmul(M, U):
    """M (scipy csr, n x n) @ U (torch n x r) computed on U's device, in U's dtype."""
    Mc = M.tocoo()
    idx = torch.as_tensor(np.vstack([Mc.row, Mc.col]), dtype=torch.long, device=U.device)
    val = torch.as_tensor(Mc.data, dtype=U.dtype, device=U.device)
    Mt = torch.sparse_coo_tensor(idx, val, Mc.shape, device=U.device).coalesce()
    return torch.sparse.mm(Mt, U)


def energy_rank(S, energy=ENERGY):
    """Smallest r whose top-r singular values hold `energy` of sum(S^2) (all of S when energy >= 1)."""
    if energy >= 1:
        return len(S)
    cum = torch.cumsum(S.double() ** 2, 0)
    cum = cum / cum[-1]
    return min(int((cum < energy).sum().item()) + 1, len(S))


def psd_part(B):
    """Nearest positive semidefinite matrix (Frobenius) of the symmetric part of B."""
    lam, Q = torch.linalg.eigh(0.5 * (B + B.T))
    return (Q * lam.clamp_min(0)) @ Q.T


def fix_signs(Z):
    """Flip every column so its largest-magnitude entry is positive (eigenvectors are defined up to sign)."""
    idx = Z.abs().argmax(0)
    sgn = torch.sign(Z[idx, torch.arange(Z.shape[1], device=Z.device)])
    return Z * torch.where(sgn == 0, torch.ones_like(sgn), sgn)


def beta_profile(S, beta):
    """OC-BASA per-direction blend weights beta_k = beta (1 - S_k^2 / S_1^2): 0 on the leading content
    direction, rising to beta on the weakest. S: retained singular values, descending."""
    S = torch.as_tensor(S)
    return beta * (1.0 - (S ** 2) / (S[0] ** 2 + 1e-12))


def oc_gram(U, S, M, beta, energy=ENERGY, floor=CONTENT_FLOOR):
    """B_beta (r x r, symmetric PSD) of OC-BASA, see the module docstring; returns (B, U_r, S_r)."""
    r = energy_rank(S, energy)
    U, S = U[:, :r], S[:r]
    s1 = torch.sqrt((S ** 4).sum())
    bk = beta_profile(S, beta)
    B = torch.diag((1.0 - bk).clamp_min(floor) * S ** 2 / s1)
    if beta > 0:
        s2 = float(np.sqrt((np.asarray(M.data, dtype=np.float64) ** 2).sum())) or 1.0
        d = bk.clamp_min(0).sqrt()
        B = B + d[:, None] * psd_part(U.T @ _sparse_matmul(M, U)) * d[None, :] / s2
    return B, U, S


def blend_align(U, S, M, beta, energy=ENERGY, floor=CONTENT_FLOOR):
    """OC-BASA alignment Z = U_r Q Lambda^(1/2) (float32, n x r), see the module docstring."""
    B, U, _ = oc_gram(U, S, M, beta, energy, floor)
    lam, Q = torch.linalg.eigh(0.5 * (B + B.T))
    return fix_signs(U @ (Q * lam.clamp_min(0).sqrt())).float()


def bapca_align(U, S, M, energy=ENERGY, tol=1e-8):
    """Behaviour-anchored PCA (ablation baseline): Z = U_r Q_+ Lambda_+^(1/2) from the eigendecomposition
    of [U_r^T M U_r]_+ alone (columns ascending, like blend_align). No content blend, no per-direction
    weights."""
    r = energy_rank(S, energy)
    U = U[:, :r]
    lam, Q = torch.linalg.eigh(psd_part(U.T @ _sparse_matmul(M, U)))
    keep = lam > tol * lam.max().clamp_min(1e-300)
    return fix_signs(U @ (Q[:, keep] * lam[keep].sqrt())).float()


# ---------------------------------------------------------------------------
# Behaviour clusters (cluster-aware OC-BASA)
# ---------------------------------------------------------------------------
def spectral_embedding(M, dims=CLUSTER['dims']):
    """Top eigenpairs of the normalised co-consumption graph D^(-1/2) M D^(-1/2) (M symmetric PPMI):
    (eigenvalues descending, eigenvectors n x d). Items without co-consumption have a zero row."""
    from scipy.sparse.linalg import eigsh
    M = sp.csr_matrix(M, dtype=np.float64)
    n = M.shape[0]
    deg = np.asarray(M.sum(1)).ravel()
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
    A = sp.diags(dinv) @ M @ sp.diags(dinv)
    d = int(min(dims, n - 2))
    v0 = np.random.default_rng(CLUSTER['seed']).standard_normal(n)
    lam, vec = eigsh(A, k=d, which='LA', v0=v0)
    order = np.argsort(-lam)
    return lam[order], vec[:, order]


def eigengap_k(lam, kmin=2, kmax=CLUSTER['kmax']):
    """Number of clusters at the largest eigengap lam_k - lam_(k+1), k in [kmin, kmax]."""
    kmax = int(min(kmax, len(lam) - 1))
    gaps = lam[kmin - 1:kmax] - lam[kmin:kmax + 1]
    return int(kmin + np.argmax(gaps)) if len(gaps) else int(kmin)


def kmeans_labels(emb, k, seed=CLUSTER['seed']):
    """Cluster labels (n,) from row-normalised spectral coordinates (first k eigenvectors)."""
    from sklearn.cluster import KMeans
    X = np.asarray(emb[:, :k], dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return KMeans(n_clusters=int(k), n_init=3, random_state=seed).fit_predict(X).astype(np.int32)


def behavior_clusters(M, k=None, embedding=None):
    """(labels, k, eigenvalues) of the behaviour clusters of the train PPMI M. k = None takes the
    eigengap estimate; k = 1 is a single cluster. `embedding` reuses a `spectral_embedding(M)` result."""
    lam, emb = embedding if embedding is not None else spectral_embedding(M)
    if k is None:
        k = eigengap_k(lam)
    if k <= 1:
        return np.zeros(M.shape[0], dtype=np.int32), 1, lam
    return kmeans_labels(emb, int(k)), int(k), lam


def block_ppmi(M, labels):
    """M restricted to pairs inside one behaviour cluster (scipy csr)."""
    Mc = sp.csr_matrix(M).tocoo()
    keep = labels[Mc.row] == labels[Mc.col]
    return sp.csr_matrix((Mc.data[keep], (Mc.row[keep], Mc.col[keep])), shape=Mc.shape)


def complete_rows(Z, invalid, M):
    """Imputed rows <- PPMI-weighted mean of their valid neighbours' rows (else the mean valid row)."""
    if invalid is None or not invalid.any():
        return Z
    Zn = Z.detach().cpu().numpy().copy()
    valid = ~invalid
    inv = np.flatnonzero(invalid)
    Mv = sp.csr_matrix(M)[inv][:, np.flatnonzero(valid)]
    num = np.asarray(Mv @ Zn[valid])
    den = np.asarray(Mv.sum(1)).ravel()
    mean = Zn[valid].mean(0)
    Zn[inv] = np.where(den[:, None] > 0, num / np.maximum(den, 1e-12)[:, None], mean[None, :])
    return torch.from_numpy(Zn).to(Z.device)


def raw_moments(raw):
    """(mean row mu, mean centred row norm c) of a raw feature matrix, without a float64 copy of it."""
    raw = np.asarray(raw, dtype=np.float32)
    mu = raw.mean(0, dtype=np.float64)
    sq = np.einsum('ij,ij->i', raw, raw, dtype=np.float64) - 2.0 * (raw @ mu.astype(np.float32)) + mu @ mu
    return mu, float(np.sqrt(np.maximum(sq, 0.0)).mean())


def moment_match(Z, raw):
    """F_i = mu + c * H [z_i / ||z_i||, 0]: Z carried into the raw feature space with the raw moments.

    The normalized directions are the "sphere" in SphereAlign; after export, rows share a radius rather
    than unit norm.

    mu is the raw mean row (which the preprocessing removed) and c the raw mean centred row norm. Every
    row gets the variation norm c, and the Householder reflection H (e_D <-> mu / ||mu||) makes the
    variation orthogonal to mu, so all rows share one norm and cos(F_i, F_j) is an increasing affine
    function of cos(z_i, z_j): the cosine neighbourhoods of Z are kept exactly, and the shared mean that
    models tuned on raw features rely on is restored (VBPR's norm penalty is absorbed by it; without it
    VBPR does not train, on raw features either). One axis holds the mean, so Z keeps its D - 1
    strongest directions; the weakest one is dropped only when Z already fills the raw width D.
    Returns float32 n x D on Z's device."""
    n, D = np.asarray(raw).shape
    mu, c = raw_moments(raw)
    m = float(np.linalg.norm(mu))
    keep = D - 1 if m > 0 else D
    Z = Z.float()[:, Z.shape[1] - min(keep, Z.shape[1]):]  # eigh order is ascending: last columns strongest
    F = torch.zeros(n, D, dtype=torch.float32, device=Z.device)
    F[:, :Z.shape[1]] = c * rownorm(Z)
    if m > 0:
        mu_t = torch.as_tensor(mu, dtype=torch.float32, device=Z.device)
        v = -mu_t / m
        v[-1] += 1.0
        if float(v.norm()) > 1e-6:
            v = v / v.norm()
            F.addr_(F @ v, v, alpha=-2.0)                   # F <- F (I - 2 v v^T), in place
        F += mu_t
    return F


def align_modality(U, S, M, beta, invalid, raw, method='ocbasa', M_full=None):
    """Aligned features of one modality (float32 CPU, raw width): blend (`method` 'ocbasa', or 'bapca'
    which ignores beta), complete, moment-match, so every model is built with the same layer shapes and
    input moments as on the raw features. Imputed rows are completed from `M_full` (default `M`: pass the
    unblocked PPMI when `M` is a cluster block)."""
    Z = (bapca_align(U, S, M) if method == 'bapca' else blend_align(U, S, M, beta)).cpu()
    return moment_match(complete_rows(Z, invalid, M if M_full is None else M_full), raw)


# ---------------------------------------------------------------------------
# Train-internal probe
# ---------------------------------------------------------------------------
def zrow(x):
    """Per-row standardisation (the scale the fusion wrapper puts every score on)."""
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-8)


def knn_graph(F, k=PROBE['k'], chunk=2048, device=None):
    """Item-kNN graph of the features F (scipy csr, n x n): row i holds the cosine similarities (clamped
    at 0) of its k nearest other items, the graph the models build from their feature inputs."""
    dev = torch.device(device) if device is not None else default_device()
    F = rownorm(torch.as_tensor(np.asarray(F), dtype=torch.float32, device=dev))
    n = F.shape[0]
    rows, cols, vals = [], [], []
    for s in range(0, n, chunk):
        sim = F[s:s + chunk] @ F.T
        b = sim.shape[0]
        sim[torch.arange(b, device=dev), torch.arange(s, s + b, device=dev)] = -float('inf')
        v, idx = sim.topk(k, dim=1)
        rows.append(np.repeat(np.arange(s, s + b), k))
        cols.append(idx.reshape(-1).cpu().numpy())
        vals.append(v.reshape(-1).clamp_min(0).cpu().numpy())
        del sim
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


class HybridProbe:
    """Held-out Recall@topn of hybrid rankings  w_cf z(EASE) + sum_g lambda_g z(R_u S_g)  (S_g item-kNN
    graphs), per probe user, chunked over users on `device`; fit items are masked. A W solved on the CPU
    is placed on `device` when it fits there (float32, else float16); otherwise it stays in CPU memory
    and only each chunk's prior rows are moved, so the rankings still run on `device`."""

    def __init__(self, W, R_fit, R_probe, users, topn=PROBE['topn'], device=None):
        from common.prior_fusion import PriorScorer          # lazy: prior_fusion imports this module
        dev = torch.device(device) if device is not None else (W.device if torch.is_tensor(W) else default_device())
        if torch.is_tensor(W) and W.device.type == 'cpu' and dev.type != 'cpu':
            W = W.numpy()
        self.scorer = PriorScorer(W, R_fit, device=dev)
        self.dev = dev
        self.R_fit, self.R_probe = sp.csr_matrix(R_fit), sp.csr_matrix(R_probe)
        self.users, self.topn = np.asarray(users), topn
        self.n = self.R_fit.shape[1]
        self.chunk = int(min(4096, max(64, (1 << 25) // self.n)))

    def run(self, graphs, combos, on_chunk=None):
        """graphs: {name: csr}; combos: {key: {'cf': w, name: lambda, ...}}. Returns {key: recall per user}
        (float32). Combos with the same non-zero weights share one ranking."""
        dev = self.dev
        sig = {key: tuple(sorted((g, float(l)) for g, l in w.items() if l != 0)) for key, w in combos.items()}
        uniq = sorted(set(sig.values()))
        res = {u: np.zeros(len(self.users), dtype=np.float32) for u in uniq}
        used = {g for u in uniq for g, _ in u if g != 'cf'}
        graphs = {g: sp.csr_matrix(graphs[g].T) for g in used}               # R_u S^T = sum_j in I_u S_.j
        n_chunks = -(-len(self.users) // self.chunk)
        for c, s in enumerate(range(0, len(self.users), self.chunk)):
            us = self.users[s:s + self.chunk]
            Rs = self.R_fit[us]
            feats = {'cf': zrow(self.scorer.rows(torch.as_tensor(us), device=dev))}
            for g, GT in graphs.items():
                feats[g] = zrow(torch.as_tensor(np.asarray((Rs @ GT).todense(), dtype=np.float32), device=dev))
            fit = Rs.tocoo()
            fr = torch.as_tensor(fit.row.astype(np.int64), device=dev)
            fc = torch.as_tensor(fit.col.astype(np.int64), device=dev)
            pr = self.R_probe[us].tocoo()
            hit = torch.zeros(len(us), self.n, dtype=torch.bool, device=dev)
            hit[torch.as_tensor(pr.row.astype(np.int64), device=dev),
                torch.as_tensor(pr.col.astype(np.int64), device=dev)] = True
            n_probe = torch.as_tensor(np.bincount(pr.row, minlength=len(us)), dtype=torch.float64).clamp_min(1)
            for u in uniq:
                if not u:                                        # no signal: an all-tie ranking
                    sc = torch.zeros(len(us), self.n, device=dev)
                else:
                    sc = feats[u[0][0]] * u[0][1]
                    for g, lam in u[1:]:
                        sc.add_(feats[g], alpha=lam)
                sc[fr, fc] = -float('inf')
                top = sc.topk(self.topn, dim=1).indices
                res[u][s:s + len(us)] = (hit.gather(1, top).sum(1).cpu().double() / n_probe).numpy()
                del sc
            del feats, hit
            if on_chunk is not None:
                on_chunk(c + 1, n_chunks)
        return {key: res[sig[key]] for key in combos}


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------
class OCBASA:
    """Caches per-dataset quantities (train split, PPMI, content bases, behaviour clusters)."""

    def __init__(self, data_dir, dataset, device=None, text_file='text_feat.npy', image_file='image_feat.npy',
                 cluster_k=1):
        self.data_dir, self.dataset = data_dir, dataset
        self.device = torch.device(device) if device is not None else default_device()
        self.df, self.n_users, self.n_items = load_split(data_dir, dataset)
        self.R_train = interaction_matrix(self.df, self.n_users, self.n_items, 0)
        self.M = build_ppmi(self.R_train)
        root = os.path.join(data_dir, dataset)
        self.root = root
        self.files = {'text': os.path.join(root, text_file), 'image': os.path.join(root, image_file)}
        self.raw = {m: np.load(p).astype(np.float32) for m, p in self.files.items()}
        for k, v in self.raw.items():
            if v.shape[0] != self.n_items:
                raise ValueError(f'{k} features have {v.shape[0]} rows, expected {self.n_items}')
        self.invalid = {m: detect_imputed(v) for m, v in self.raw.items()}
        self.invalid['text'][:] = False  # text is never imputed (unit-norm sentence embeddings)
        self._xhat, self._svd, self._emb = {}, {}, {}
        self.k, self.labels, self._M_target = 1, None, None
        self.set_clusters(cluster_k)

    # -- behaviour clusters -------------------------------------------------------------------------
    def embedding(self, M=None):
        """Spectral embedding of the full-train PPMI (cached)."""
        if M is not None:
            return spectral_embedding(M)
        if 'full' not in self._emb:
            self._emb['full'] = spectral_embedding(self.M)
        return self._emb['full']

    def cluster_path(self):
        return os.path.join(self.root, CLUSTER_FILE)

    def set_clusters(self, k):
        """Use K behaviour clusters of the full train PPMI as the behaviour target (K = 1: global)."""
        k = int(k)
        if k == self.k and (k == 1 or self.labels is not None):
            return
        self.k, self._M_target = k, None
        if k <= 1:
            self.k, self.labels = 1, None
            return
        labels, _, _ = behavior_clusters(self.M, k, self.embedding())
        self.labels = labels
        np.save(ensure_parent(self.cluster_path()), labels)

    @property
    def M_target(self):
        """Behaviour target of the full train split: the PPMI, or its within-cluster block."""
        if self.k <= 1:
            return self.M
        if self._M_target is None:
            self._M_target = block_ppmi(self.M, self.labels)
        return self._M_target

    def target(self, M):
        """Behaviour target of another PPMI M (a probe fold's): clusters are re-estimated on M itself,
        so a held-out part of the train split never shapes its own probe."""
        if self.k <= 1:
            return M
        return block_ppmi(M, behavior_clusters(M, self.k)[0])

    # -- content ------------------------------------------------------------------------------------
    def xhat(self, modality):
        if modality not in self._xhat:
            self._xhat[modality] = preprocess(self.raw[modality], self.device, self.invalid[modality])
        return self._xhat[modality]

    def svd(self, modality):
        """Full-rank (U, S) of X_hat for one modality (float64); computed on the CPU if the device is full."""
        if modality not in self._svd:
            out = None
            try:
                out = content_svd(self.xhat(modality))
            except (RuntimeError, MemoryError) as e:
                if not is_oom(e) or self.device.type == 'cpu':
                    raise
            if out is None:
                self._xhat.pop(modality, None)
                release_device(self.device)
                out = content_svd(preprocess(self.raw[modality], 'cpu', self.invalid[modality]))
            self._svd[modality] = out
        return self._svd[modality]

    def aligned(self, modality, beta, M=None, method='ocbasa', M_full=None):
        """Aligned features of one modality (float32 CPU, raw width) fitted on the behaviour target M
        (default: the train target, clustered when K > 1; a given M is a target already, and `M_full` the
        unblocked PPMI completing imputed rows, default M). `method='bapca'` gives the BaPCA baseline."""
        U, S = self.svd(modality)
        if M is None:
            M, M_full = self.M_target, self.M
        return align_modality(U, S, M, beta, self.invalid[modality], self.raw[modality], method, M_full=M_full)

    # -- probes -------------------------------------------------------------------------------------
    def _over_folds(self, fold_fn):
        """Mean over PROBE['folds'] of fold_fn(f, device) -> {key: per-user recall}; a fold that runs out
        of accelerator memory is redone on the CPU."""
        folds = PROBE['folds']
        acc = None
        for f in range(folds):
            rec = None
            try:
                rec = fold_fn(f, self.device)
            except (RuntimeError, MemoryError) as e:
                if not is_oom(e) or self.device.type == 'cpu':
                    raise
            if rec is None:
                release_device(self.device)
                rec = fold_fn(f, torch.device('cpu'))
            acc = {k: v / folds for k, v in rec.items()} if acc is None else \
                {k: acc[k] + rec[k] / folds for k in acc}
            del rec
        return acc

    def _probe_users(self):
        users = np.flatnonzero(np.diff(sp.csr_matrix(self.R_train).indptr) >= 3)     # held out in every fold
        if len(users) > PROBE['users']:
            users = np.sort(np.random.default_rng(PROBE['seed']).choice(users, PROBE['users'], replace=False))
        return users

    def _hybrid_recall(self, R_fit, R_probe, users, graphs, combos, step, advance, device, tag):
        from common.prior_fusion import collective_ease      # lazy: prior_fusion imports this module
        step(f'Probe {tag}: EASE on the fit split', f'{len(users):,} probe users')
        W, _, _ = collective_ease(R_fit, c=PROBE['ease_c'], device=device, as_tensor=True)
        hp = HybridProbe(W, R_fit, R_probe, users, device=device)
        del W
        step(f'Probe {tag}: hybrid rankings', f'{len(combos):,} per user')
        return hp.run(graphs, combos, on_chunk=lambda c, n: advance(c, f'chunk {c}/{n}'))

    def _probe_fold(self, f, users, arms, combos, modalities, step, advance, device):
        """Per-user recall of every combo on held-out fold `f` (refits EASE, PPMI and Z on its fit part)."""
        tag = f"fold {f + 1}/{PROBE['folds']}" + ('' if device == self.device else f' on {device.type}')
        R_fit, R_probe = split_probe(self.R_train, seed=PROBE['seed'] + f)
        M_fit = self.target(build_ppmi(R_fit))
        M_full = build_ppmi(R_fit) if self.k > 1 else M_fit
        graphs = {}
        for m in modalities:
            U, S = self.svd(m)
            ldev = linalg_device(device)         # float64 factors stay on the CPU when the device is MPS
            if U.device != ldev:
                U, S = U.to(ldev), S.to(ldev)
            step(f'Probe {tag}: {m} kNN graphs', f'{len(arms)} arms, rank {energy_rank(S)}/{len(S)}', total=len(arms))
            for i, arm in enumerate(arms):
                F = self.raw[m] if arm == 'raw' else \
                    align_modality(U, S, M_fit, float(arm[5:]), self.invalid[m], self.raw[m], M_full=M_full).numpy()
                graphs[f'{m}/{arm}'] = knn_graph(F, device=device)
                del F
                advance(i + 1, arm)
            del U, S
        return self._hybrid_recall(R_fit, R_probe, users, graphs, combos, step, advance, device, tag)

    def probe(self, modalities=('text', 'image'), betas=BETA_GRID, step=None, advance=None):
        """Train-internal complementarity probe; chooses one beta per modality (see the module docstring).

        For each of PROBE['folds'] held-out splits of the train items, EASE, PPMI and the aligned features
        are refitted on the fit part and every hybrid z(EASE) + sum_m lambda_m z(kNN_m) over the joint
        (arm per modality) x (lambda per modality) grid is scored per probe user; per-user recalls are
        averaged over the folds. Each arm combination keeps its best lambdas; the chosen betas are the
        combination with the smallest sum of betas whose mean recall is within PROBE['se'] paired
        standard errors of the best combination. Returns
        {'users', 'folds', 'ease', 'beta': {m: b}, 'grid': {'text=b|image=b': [recall, gap to best, SE]},
         'best', 'chosen', 'raw'} (arms 'raw' and 'beta=<b>'). Validation and test are never read."""
        import itertools
        step = step or (lambda *a, **k: None)
        advance = advance or (lambda *a, **k: None)
        arms = ['raw'] + [f'beta={b:g}' for b in betas]
        lams = PROBE['lams']
        users = self._probe_users()
        combos = {'ease': {'cf': 1.0}}
        for at in itertools.product(arms, repeat=len(modalities)):
            for ls in itertools.product(lams, repeat=len(modalities)):
                combos[('joint', at, ls)] = {'cf': 1.0, **{f'{m}/{a}': l for m, a, l in zip(modalities, at, ls)}}
        acc = self._over_folds(lambda f, dev: self._probe_fold(f, users, arms, combos, modalities, step, advance, dev))

        mean = lambda k: float(acc[k].mean())                                           # noqa: E731
        joint = {}
        for at in itertools.product(arms, repeat=len(modalities)):
            ls = max(itertools.product(lams, repeat=len(modalities)),
                     key=lambda ls: (mean(('joint', at, ls)), -sum(ls)))
            joint[at] = acc[('joint', at, ls)]
        cands = [at for at in joint if 'raw' not in at]
        top = max(cands, key=lambda at: float(joint[at].mean()))
        gap_se = {}
        for at in cands:
            d = joint[top].astype(np.float64) - joint[at]
            gap_se[at] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0)
        ok = [at for at in cands if gap_se[at][0] <= PROBE['se'] * gap_se[at][1]]
        chosen = min(ok, key=lambda at: (sum(float(a[5:]) for a in at), -float(joint[at].mean())))
        name = lambda at: '|'.join(f'{m}={a[5:] if a != "raw" else "raw"}' for m, a in zip(modalities, at))  # noqa: E731
        return {'users': int(len(users)), 'folds': PROBE['folds'], 'ease': mean('ease'),
                'beta': {m: float(a[5:]) for m, a in zip(modalities, chosen)},
                'grid': {name(at): [float(v.mean()), *gap_se.get(at, (None, None))] for at, v in joint.items()},
                'best': name(top), 'chosen': name(chosen), 'raw': float(joint[('raw',) * len(modalities)].mean())}

    def _cluster_fold(self, f, users, ks, beta, combos, modalities, step, advance, device):
        """Per-user recall of every cluster count in `ks` (K = 1: global OC-BASA) on held-out fold `f`; the
        clusters are re-estimated on the fit part's PPMI."""
        tag = f"fold {f + 1}/{PROBE['folds']}" + ('' if device == self.device else f' on {device.type}')
        R_fit, R_probe = split_probe(self.R_train, seed=PROBE['seed'] + f)
        M_fit = build_ppmi(R_fit)
        emb = spectral_embedding(M_fit) if any(k > 1 for k in ks) else None
        graphs = {}
        for m in modalities:
            U, S = self.svd(m)
            ldev = linalg_device(device)         # float64 factors stay on the CPU when the device is MPS
            if U.device != ldev:
                U, S = U.to(ldev), S.to(ldev)
            step(f'Probe {tag}: {m} cluster kNN graphs', f'K in {list(ks)}', total=len(ks))
            for i, k in enumerate(ks):
                Mk = M_fit if k <= 1 else block_ppmi(M_fit, behavior_clusters(M_fit, k, emb)[0])
                F = align_modality(U, S, Mk, beta[m], self.invalid[m], self.raw[m], M_full=M_fit).numpy()
                graphs[f'{m}/K{k}'] = knn_graph(F, device=device)
                del F
                advance(i + 1, f'K={k}')
            del U, S
        return self._hybrid_recall(R_fit, R_probe, users, graphs, combos, step, advance, device, tag)

    def probe_clusters(self, beta, modalities=('text', 'image'), step=None, advance=None):
        """Learns the number of behaviour clusters K at the chosen `beta` ({modality: beta}).

        The eigengap of the full-train PPMI gives K_eig; the candidates are K in {1, K_eig/2, K_eig,
        2 K_eig} (K = 1: global OC-BASA). Each candidate is scored like `probe` (per-user held-out
        Recall@20 of z(EASE) + sum_m lambda_m z(kNN_m) with the lambdas tuned per candidate, clusters
        re-estimated on every fold's fit part, 3 folds) and the chosen K is the smallest whose recall is
        within PROBE['se'] paired standard errors of the best candidate, so clusters are used only where
        they help. Returns {'k', 'k_eig', 'eigenvalues', 'grid': {K: [recall, gap to best, SE]}, 'best'}."""
        import itertools
        step = step or (lambda *a, **k: None)
        advance = advance or (lambda *a, **k: None)
        step('Behaviour clusters: spectral embedding', f'{self.n_items:,} items')
        lam = self.embedding()[0]
        k_eig = eigengap_k(lam)
        ks = sorted({1, max(2, k_eig // 2), k_eig, min(2 * k_eig, len(lam) - 1)})
        lams = PROBE['lams']
        users = self._probe_users()
        combos = {}
        for k in ks:
            for ls in itertools.product(lams, repeat=len(modalities)):
                combos[(k, ls)] = {'cf': 1.0, **{f'{m}/K{k}': l for m, l in zip(modalities, ls)}}
        acc = self._over_folds(
            lambda f, dev: self._cluster_fold(f, users, ks, beta, combos, modalities, step, advance, dev))
        best = {}
        for k in ks:
            ls = max(itertools.product(lams, repeat=len(modalities)),
                     key=lambda ls: (float(acc[(k, ls)].mean()), -sum(ls)))
            best[k] = acc[(k, ls)]
        top = max(ks, key=lambda k: float(best[k].mean()))
        gap_se = {}
        for k in ks:
            d = best[top].astype(np.float64) - best[k]
            gap_se[k] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0)
        ok = [k for k in ks if gap_se[k][0] <= CLUSTER['se'] * gap_se[k][1]]
        return {'k': int(min(ok)), 'k_eig': int(k_eig), 'best': int(top),
                'eigenvalues': [round(float(v), 5) for v in lam[:CLUSTER['kmax'] + 1]],
                'grid': {str(k): [float(best[k].mean()), *gap_se[k]] for k in ks}}


def file_fingerprint(*paths):
    h = hashlib.md5()
    for p in paths:
        st = os.stat(p)
        h.update(f'{os.path.basename(p)}|{st.st_size}|{int(st.st_mtime)}'.encode())
    return h.hexdigest()[:8]
