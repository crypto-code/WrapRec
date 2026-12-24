# `chase`: content-history auxiliary scorer

[`ChaseWrapper`](../../src/wrappers/chase.py) trains a content-history scorer alongside the backbone and selects how strongly to blend it on validation. It is standalone. [MUSE](muse.md) and [COMPASS](compass.md) extend this implementation.

## Formulation

[`ContentCode`](../../src/wrappers/modules/content.py) projects each present modality to fixed, centered PCA coordinates, scales and pads them to a shared width, and can rotate them with a learned orthogonal matrix. A LayerNorm and MLP over the concatenated codes yield item tokens $h_j\in\mathbb{R}^{d}$. The [history encoder](../../src/wrappers/modules/pseudo_user.py) summarizes the visible content tokens into $z_u\in\mathbb{R}^{d}$ using a Mamba-style scan, GRU, or masked mean. Item IDs index the content table but are not embedded by the scorer.

The gate $\sigma_u$ and query $w_u$ are linear projections of the summary, with a sigmoid on the gate:

$$
\begin{aligned}
\sigma_u &= \operatorname{sigmoid}(W_g z_u+b_g),\qquad w_u=W_w z_u+b_w,\\
g_{uj} &= \lambda_j\, h_j^\top(\sigma_u\odot w_u),\\
\lambda_j &= \operatorname{softplus}(b+w\phi_j),\qquad
\phi_j=\operatorname{clip}(\log 30-\log\max(f_j,1),-2,2).
\end{aligned}
$$

$f_j$ is the train interaction count for item $j$. The gate and query projections start at zero, so $g=0$ at initialization.

### Training and prediction

Exclude the batch positive from the history before masking it with dropout. The scorer's main loss is cross-entropy for the positive over candidates `[positive, negative, uniform draws]`. Standardize $g_u$ across the catalog using `g_floor`, multiply by `ce_temp`, gather the candidates, and mask other train items. Average the loss only over rows with visible history. The tuple returned to the trainer sums to

$$
L_B+\lambda_{\mathrm{ce}} L_{\mathrm{ce}}
   +\lambda_{\mathrm{view}}L_{\mathrm{NT\text{-}Xent}}
   +\lambda_{\mathrm{feat}}L_{\mathrm{MSE}}
   +\lambda_{\mathrm{bal}}L_{\mathrm{balance}}.
$$

The optional view loss matches two independently masked history views of each eligible batch row; feature prediction regresses to the positive's detached token. The balance term applies only to the optional user path. That path derives a soft prototype mixture from each user's history and projects it to replacement rows in the backbone's user table(s); the backbone loss can then update those wrapper parameters. With `wrapper_user=none`, the auxiliary scorer is independent of the backbone loss.

At evaluation, use the full stored train history. For a user with visible history, the blended score is $z(S_{B,u}) + c\,z(g_u)$, using [row standardization](README.md#notation). Users without history get zero scorer contribution. `c=0` takes a fast path that returns the current backbone's raw scores. When the user path is enabled, those scores can differ from the separately trained raw baseline.

## Implementation

`__init__(config, dataloader, backbone)` takes at least one item modality from the [backbone or the prepared dataset](../WRAPPERS.md#read-or-change-backbone-inputs), `dataloader.inter_matrix()` for train membership/counts, and the `.inter` file for [padded train histories](../DATA_PIPELINE.md#histories-for-content-scorers) (`hseq: [U, L]`, `-1` pad). User replacement uses `backbone.user_tables()` if supported. With `wrapper_c=auto`, the post-epoch hook separately reads split `1` for validation positives.

The bilinear and frequency terms are the [`_heads`, `_lam`, and `_scores`](../../src/wrappers/chase.py#L202-L218) path (`h: [N, d]`, `sigma` and `w: [B, d]`):

```python
def _scores(self, sigma, w, h):
    return (h @ (sigma * w).T).T * self._lam()[None, :]
```

In [`calculate_loss`](../../src/wrappers/chase.py#L264-L320), `keep1` and `keep2` control visibility, `ok` marks rows with history in the primary view, and `bad` masks other seen candidates. These lines turn the batch scores into $L_{\mathrm{ce}}$ (`cand` places the positive in column zero):

```python
bad = self.train_set.contains(users, cand)
bad[:, 0] = False
logits = (self.ce_temp * rowz(g, floor=self.g_floor).gather(1, cand)).masked_fill(bad, -1e9)
ce = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev), reduction='none')
terms.append(self.ce_weight * (ce * ok).sum() / denom)
```

[`_select_c`](../../src/wrappers/chase.py#L359-L383) tests a grid of `[0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]` for Recall@20 on up to `c_users` users with validation positives, with train items masked. Switching from the previous coefficient requires exceeding its recall by `c_hyst` relative; a nonzero coefficient must also reach at least `(1 + c_margin)` times the recall at zero. The chosen value is stored in the persistent `c_val` buffer. [`_blend`](../../src/wrappers/chase.py#L329-L333) applies it at scoring time.

| Method | Input -> output or effect |
| --- | --- |
| `calculate_loss` | Train user and positive rows, optionally a negative row -> tuple of backbone loss parts and scalar scorer/auxiliary losses. With two rows it draws a negative candidate for its own loss. |
| `forward` | Batch with users in row `0`, compatible with the backbone's score call -> `(backbone_scores, history_scores)`, both `[B, N]`. |
| `full_sort_predict` | `[users, train_mask]` -> `[B, N]` scores with the current blend, or raw backbone scores at `c=0`. |
| `post_epoch_processing()` | No batch -> delegates the backbone hook, updates `c_val` when auto-selection is enabled, and can return a validation log message. |
| `_extra_terms(interaction, g, ok, denom)` | Training batch, `[B, N]` scorer matrix, `[B]` history mask, and scalar normalization count -> list of additional scalar terms. CHASE returns `[]`; MUSE implements distillation here. |

## Configuration

Pass these suffixes as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults |
| --- | --- |
| Item codes and encoder | `dim=256`, `shared_dim=1024`, `rotate=1`; `encoder=mamba` (also `gru` or `mean`), `inner=128`, `state=8` |
| History and CE | `hist_len=24`, `hist_drop=0.3`, `ce_weight=1`, `ce_temp=2`, `ce_cand=62`, `g_floor=0.01` |
| Auxiliary losses | `view_weight=0.1`, `view_proj=64`, `view_tau=0.2`, `feat_weight=0.1` |
| User replacement | `user=auto` enables `repl` for VBPR and MVGAE if their tables are available; use `user=none` to disable. `protos=64`, `proto_dim=64`, `proto_tau=1`, `bal_weight=0.01` |
| Validation blend | `c=auto` or a fixed number, `c_margin=0.005`, `c_hyst=0.003`, `c_users=20000` |
| Optimizer group | `lr=0.002`, `wd=0.0001` |

```bash
./run_improved.sh --wrapper chase -m VBPR -d baby --cfg wrapper_user=none
```
