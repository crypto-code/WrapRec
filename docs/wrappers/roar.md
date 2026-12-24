# `roar`: feature injection, pseudo-users, and residual scoring

[`RoarWrapper`](../../src/wrappers/roar.py) shares one item encoder across an input feature transform, a history-conditioned user representation, and a residual scoring head. It is standalone.

## Formulation

### Item codes and input features

For modalities $m$, [ContentCode](../../src/wrappers/modules/content.py) stores a fixed PCA basis $P_m$, mean $\mu_m$, and scalar RMS scale $s_m$. Use the leading $\min(D_m,\texttt{shared_dim})$ components and right-pad feature columns with zeros. For a trainable square matrix $A_m$, the optional rotation is $Q_m=\exp(A_m-A_m^\top)$; it starts at the identity. The item tokens and residual inputs are

$$
Z_m=\operatorname{pad}\bigl((X_m-\mu_m)P_m/s_m\bigr)Q_m,\qquad
h=\operatorname{MLP}(\operatorname{LN}([Z_m]_m)),\qquad
X'_m=X_m+\alpha_m W_{m,2}(W_{m,1}h).
$$

Here $h$ is `[N, dim]`. The optional feature injector reuses the [adapter residual](adapter.md#formulation) with $h$ as conditioning instead of normalized raw features. Its final map starts at zero.

### Pseudo-user and residual scorer

The [pseudo-user encoder](../../src/wrappers/modules/pseudo_user.py) reads $h_j+e_j$, where $e_j$ is a learned item-ID residual. It summarizes the visible train items into $z_u$ after leave-one-out masking and history dropout during training. A softmax router mixes learnable prototypes to produce $p_u$. Optional backbone user-table changes add a learned projection of $p_u$ to the original user rows (`aug`), replace them (`repl`), or skip the update (`none`). `aug` starts at zero delta. Rows beyond the first $U$ are preserved.

[`ResidualScorer`](../../src/wrappers/modules/scorer.py) projects each $z_u$ together with a bucket embedding of $\lfloor\log_2(n_u+1)\rfloor$ for $n_u$ visible items to a query $q_u$. The item path self-attends to per-modality tokens, pools and adds $h_j$, then projects to $r_j$. With score rank $r$ the raw residual is $g_{uj}=q_u^\top r_j/\sqrt r$.

### Loss and prediction

The summed loss is the backbone's own objective (with the active input/user changes), plus sampled-softmax CE on the residual head and optional KL distillation into backbone scores. The CE uses catalog-standardized $g_u$, scales by `ce_temp`, and masks train candidates other than the positive. The KL uses the [candidate-mask and temperature rule](distill.md#formulation), with a detached residual teacher and linear warmup. Both scorer terms average over batch rows with visible history. Optional auxiliary terms align the two modality codes, penalize off-diagonal covariance of $h$, or balance the prototype assignments.

For scoring, let $z_B=z(S_{B,u})$ and $\sigma_B$ be the user's backbone-score standard deviation floored at $10^{-6}$. Project the residual away from $z_B$ and then apply an item-frequency gate:

$$
\begin{aligned}
g_u^\perp &= g_u - \frac{g_u^\top z_B}{z_B^\top z_B}\,z_B,\\
\lambda_j &= \operatorname{softplus}(b+w\,\operatorname{clip}(\log 30-\log\max(f_j,1),-2,2)),\\
S_{uj} &= S_{B,uj} + \mathbf{1}[n_u>0]\,c\,\lambda_j\,\sigma_B\,g_{uj}^\perp .
\end{aligned}
$$

$f_j$ is the item train count. When $z_B^\top z_B\le 10^{-6}$, `orth_project` keeps the original residual. With `c=auto`, validation Recall@20 selects $c$ on a fixed subset of users, testing `[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]` after train-item masking. Ties keep the earliest candidate. `c=0` turns off only the score residual.

## Implementation

`__init__(config, dataloader, backbone)` reads at least one [backbone or dataset feature table](../WRAPPERS.md#read-or-change-backbone-inputs) for the scorer. Feature injection is available only if the backbone exposes modality inputs. ROAR uses the train matrix for counts and membership, and re-reads the file's train rows for `[U, history]` [histories](../DATA_PIPELINE.md#histories-for-content-scorers). User conditioning uses `backbone.user_tables()` when available, and `_validation` reads validation positives only for automatic blend selection.

[`_push`](../../src/wrappers/roar.py#L236-L238) evaluates `self.injector(self.lat()[1])` to install $X'_m$ with $h$ as input, reusing the projected features across evaluation batches. During loss evaluation, `_new_step` first masks the positive and samples history dropout; user-table reads are intercepted by [`UserDelta`](../../src/wrappers/roar.py#L56-L70). [`_fuse`](../../src/wrappers/roar.py#L301-L308) implements the residual equation:

```python
g, n_u = self._scorer(users)
s = s_b.float()
sd = s.std(1, keepdim=True).clamp(min=1e-6)
gp = orth_project(g, (s - s.mean(1, keepdim=True)) / sd)
extra = sd * c * self.scorer.lam(self.phi)[None, :] * gp
return s_b + extra * (n_u > 0).float()[:, None]
```

| Method | Input -> output or effect |
| --- | --- |
| `calculate_loss` | User and positive rows, with optional negatives -> tuple of backbone parts, scalar scorer CE, optional KL and other enabled auxiliaries. With no negative row it draws a candidate for the wrapper's loss. |
| `forward` | Batch with user IDs at index `0`, compatible with backbone scoring -> `(backbone_scores, residual_scores)`, each `[B, N]`, for inspection. |
| `full_sort_predict` | `[users, train_mask]` -> `[B, N]` scores; installs features then uses `_fuse` for nonzero `c_val`. |
| `pre_epoch_processing()` | No batch -> performs any scheduled feature graph refresh, then calls the backbone hook. |
| `post_epoch_processing()` | No batch -> calls the backbone hook and, at the configured interval in auto mode, updates `c_val` and returns a log message. |

The raw catalog features and histories are reconstructed on reload. The PCA bases, selected `c_val`, and active feature graph state are checkpointed. Evaluation builds its user representation from the restored weights and the visible train history.

## Configuration

Pass settings as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults |
| --- | --- |
| Content and features | `dim=256`, `shared_dim=1024`, `rotate=1`, `inject=1`, `inject_rank=64`, `graph_refresh=5` |
| History and user path | `encoder=mamba` (also `gru`, `mean`), `user=aug` (also `repl`, `none`), `history=24`, `hist_dropout=0.2`, `mamba_inner=128`, `mamba_state=8`, `protos=128`, `proto_dim=64`, `proto_tau=1` |
| Scorer | `score_rank=64`, `ce_weight=1`, `ce_temp=2`, `ce_cand=62`, `g_floor=0.01` |
| Distillation | `kd_weight=0.5`, `kd_n=256`, `kd_warmup=1500`, `kd_temp=1`, `kd_floor=1` |
| Auxiliaries | `aln=0`, `div=0`, `balance=0` |
| Blend and optimizer | `c=auto` or a fixed number, `c_every=1`, `c_users=4096`, `lr=0.002`, `wd=0.0001` |

```bash
./run_improved.sh --wrapper roar -m VBPR -d baby --cfg wrapper_user=none
```
