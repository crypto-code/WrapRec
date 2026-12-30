# `roar`: feature injection, pseudo-users, and residual scoring

[`RoarWrapper`](../../src/wrappers/roar.py) shares one item encoder across an input feature transform, a history-conditioned user representation, and a residual scoring head. It is standalone.

## Architecture

The raw scorer supplies cross-entropy and, when enabled, a detached distillation teacher. The training objective also accepts optional content and prototype penalties. Only prediction and validation use the projected score correction. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: ROAR architecture
    accDescr: Shared item codes drive optional feature injection, optional prototype user conditioning, and a residual scorer. Training uses the raw scorer and prediction projects and blends its residual.
    feats(["Item modalities"]) --> tokens("1 · Build content codes and tokens")
    tokens -.-> inject("2 · Inject adapted features")
    history(["Train history and mask"]) --> userState("3 · Encode history with item IDs")
    tokens --> userState
    userState -.-> userTable("4 · Add or replace user rows")
    inject -.-> base("Backbone")
    userTable -.-> base
    tokens --> scorer("5 · Score item and user vectors")
    userState --> scorer
    scorer -->|Raw scorer| objective(["6 · Sum training terms"])
    base -->|Backbone loss| objective
    base -.->|Distillation student| objective
    base -->|Catalog scores| project("7 · Project, scale and add residual")
    scorer -->|Raw residual| project
    weight(["Validation-selected or fixed weight"]) --> project
    project --> scores(["Catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class feats,history input;
    class base backbone;
    class tokens,inject,userState,userTable,scorer module;
    class objective training;
    class weight,project,scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Item codes and input features

ROAR uses the same [PCA projection, scaling, padding, rotation and readout as CHASE](chase.md#content-codes-and-history-summaries). For each present modality $m$, let $Z_m$ be its code table of width `wrapper_shared_dim` after optional rotation. Let $h_j$ be the shared token for item $j$ from the readout over those codes, of width $d$ (`wrapper_dim`), and $h$ the table of tokens for all $N$ catalog items.

For a backbone modality with item vector $x_{m,j}$ of width $D_m$, the input injector uses the [adapter's residual map](adapter.md#formulation) with $h_j$ as input. Let $r_{\mathrm{inj}}$ be `wrapper_inject_rank`, $W_{m,1}$ the bias-free projection from $d$ to $r_{\mathrm{inj}}$, and $W_{m,2}$ the bias-free projection to $D_m$. At rank zero, the first map is the identity and the second is a dense map from $d$ to $D_m$. The scale $\alpha_m$ is the mean sample standard deviation of the original feature rows. The adapted item vector $x'_{m,j}$ is:

$$
x'_{m,j}=x_{m,j}+\alpha_m W_{m,2}(W_{m,1}(h_j)).
$$

The final map starts at zero, so the adapted table $X'_m$ initially equals the backbone's original table. Injection requires `wrapper_inject=1`, a trainable backbone, and at least one backbone modality input. A scorer can still use prepared dataset features when the backbone itself has no modality inputs.

### Pseudo-user and residual scorer

The [pseudo-user encoder](../../src/wrappers/modules/pseudo_user.py) reads $h_j+e_j$, where $e_j$ is a learned item-ID residual of width $d$. It summarizes each batch row's visible training items into $v_b\in\mathbb R^d$ and counts them as $n_b$. As in [CHASE](chase.md#training-views-and-sampled-cross-entropy), training excludes the positive and applies history dropout; with the user-table path active, it excludes all current batch positives for each affected user from the shared primary view. Evaluation uses the full stored history up to `wrapper_history` items. The [prototype mixture](chase.md#auxiliary-score-and-optional-user-table-replacement) produces a user vector $p_b$ from $v_b$ (or the mean prototype for an empty history). The router and bank use ROAR's `protos`, `proto_dim` and `proto_tau` settings.

Each exposed user table has a learned affine projection of the mixture to its row width. `wrapper_user=aug` adds the output to the original user rows and starts at zero delta; `repl` replaces the user rows using PyTorch's default affine-layer initialization; `none` skips the projection path. Rows beyond the first $U$ user rows are preserved, where $U$ is the user count. If no supported trainable user path is available, the wrapper uses `none`.

The [`ResidualScorer`](../../src/wrappers/modules/scorer.py) concatenates $v_b$ with the learned embedding of history bucket $\min(7,\lfloor\log_2(n_b+1)\rfloor)$ and maps it to query $q_b$ using a two-layer MLP with GELU. On the item side, it projects the modality code rows, applies one-head self-attention across modalities for that item, averages the outputs, and adds $h_j$. A two-layer map with GELU produces item vector $r_j$ and starts with its last layer at zero. Both $q_b$ and $r_j$ have width $r$ (`wrapper_score_rank`). The raw scorer entry for item $j$ in batch row $b$ is $g_{bj}=\langle q_b,r_j\rangle/\sqrt r$, initially zero.

### Training objective

Let $L_B$ be the [backbone loss](README.md#notation) with the active input and user changes. $L_{\mathrm{ce}}$ is [sampled cross-entropy](chase.md#training-views-and-sampled-cross-entropy) on the raw scorer, with weight $\lambda_{\mathrm{ce}}$ (`wrapper_ce_weight`); ROAR uses only the primary view. $L_{\mathrm{KD}}$ uses the [MUSE reduction and distillation rule](muse.md#training-objective), with the raw scorer as detached teacher. Its coefficient is $\lambda_{\mathrm{KD}}$ (`wrapper_kd_weight`) times the linear warmup $\rho_t=\min(1,t/t_{\mathrm{warmup}})$, where $t$ counts batches from 1 and $t_{\mathrm{warmup}}$ is `wrapper_kd_warmup` clamped to at least one. Distillation requires a positive weight and a backbone with trainable parameters. Both losses average over rows with nonempty visible history. The student-side path, and the backbone loss itself, can update the wrapper's active feature and user inputs.

ROAR has three optional penalties with coefficients $\lambda_{\mathrm{aln}}$, $\lambda_{\mathrm{div}}$, and $\lambda_{\mathrm{bal}}$ (`wrapper_aln`, `wrapper_div`, and `wrapper_balance`). Each requires a positive weight:

- **Modality alignment, $L_{\mathrm{aln}}$.** Requires both modalities. Draw up to 1,024 item IDs without replacement. For the sampled item in slot $a$, let $z_{v,a}$ and $z_{t,a}$ be its unit-normalized image and text code vectors from $Z_v$ and $Z_t$. Compare image slot $a$ to text slot $a'$ using logit $A_{aa'}=\langle z_{v,a},z_{t,a'}\rangle/0.1$. The target is the diagonal in both directions: $L_{\mathrm{aln}}$ averages the mean [cross-entropy](README.md#notation) of the rows and the mean cross-entropy of the columns, each targeting the matching slot. This term acts on the codes before the shared readout and can train the rotations when enabled.
- **Token decorrelation, $L_{\mathrm{div}}$.** Let $h_c$ be the token table $h$ with its catalog mean subtracted from each row. Its feature covariance is $C_h=h_c^\top h_c/N$. For feature coordinates $i$ and $j$ of that covariance, the penalty is $L_{\mathrm{div}}=d^{-1}\sum_{i\ne j}(C_h)_{ij}^2$, excluding the diagonal. It trains the shared content path across all item rows.
- **Prototype balance, $L_{\mathrm{balance}}$.** Uses the [entropy-gap penalty](chase.md#prototype-balance) but averages the prototype assignment probabilities over the **whole user table**, not just the current batch. It includes empty histories and is enabled only with `aug` or `repl` active.

The [loss tuple](../../src/wrappers/roar.py#L261-L299) sums to:

$$
\begin{aligned}
L_{\mathrm{ROAR}} &= L_B+\lambda_{\mathrm{ce}}L_{\mathrm{ce}}+\lambda_{\mathrm{KD}}\rho_t L_{\mathrm{KD}}\\
&\quad +\lambda_{\mathrm{aln}}L_{\mathrm{aln}}+\lambda_{\mathrm{div}}L_{\mathrm{div}}
+\lambda_{\mathrm{bal}}L_{\mathrm{balance}}.
\end{aligned}
$$

### Prediction

Let $S_{B,b}$ be the current [backbone score vector](README.md#notation) for batch row $b$ and $g_b$ its raw residual score vector. With the shared standardization $z$, let $z_{B,b}=z(S_{B,b})$ be the standardized backbone scores and $\sigma_{B,b}=\max(\operatorname{std}(S_{B,b}),10^{-6})$ the floored sample standard deviation. The projected residual $g_b^\perp$ removes the component parallel to $z_{B,b}$. If the squared norm $z_{B,b}^\top z_{B,b}$ is at most $10^{-6}$, [`orth_project`](../../src/wrappers/modules/scorer.py#L10-L14) keeps $g_b$ unchanged.

For item $j$, $S_{B,bj}$ and $g_{bj}^\perp$ are the corresponding backbone and projected residual entries. Let $f_j$ be the full train interaction count of that item and $\lambda_j$ its frequency gate, with scalar parameters $a_f,w_f$ and the [same clipping rule as CHASE](chase.md#auxiliary-score-and-optional-user-table-replacement). The indicator $I_b$ is 1 when $n_b>0$ and 0 otherwise. With blend weight $c$, the returned score for item $j$ is $S_{\mathrm{out},bj}$:

$$
\begin{aligned}
g_b^\perp &= g_b - \frac{g_b^\top z_{B,b}}{z_{B,b}^\top z_{B,b}}\,z_{B,b}\quad\text{when }z_{B,b}^\top z_{B,b}>10^{-6},\\
\lambda_j &= \operatorname{softplus}\bigl(a_f+w_f\,\operatorname{clip}(\log 30-\log\max(f_j,1),-2,2)\bigr),\\
S_{\mathrm{out},bj} &= S_{B,bj} + I_b\,c\,\lambda_j\,\sigma_{B,b}\,g_{bj}^\perp.
\end{aligned}
$$

Orthogonality is computed before applying the item-wise gate. The frequency gate starts at $0.5$ for all items; unlike the CHASE gate it is used only in no-gradient evaluation and validation, so this objective does not train its parameters. With `wrapper_c=auto`, validation Recall@20 selects $c$ every `wrapper_c_every` epochs on a fixed sample of up to `wrapper_c_users` users with validation positives. It tests `[0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]` after train-item masking; ties keep the earliest candidate. A numeric `wrapper_c` bypasses selection. At $c=0$, only the score residual is disabled; active feature and user-table changes still apply.

## Implementation

`__init__(config, dataloader, backbone)` reads at least one [backbone or dataset feature table](../WRAPPERS.md#read-or-change-backbone-inputs) for the scorer. ROAR uses the train matrix for counts and membership and re-reads the file's train rows for `[U, history]` [histories](../DATA_PIPELINE.md#histories-for-content-scorers). Compatibility requires user/positive batches; if no negative is supplied, the scorer draws one uniformly for its own loss. The wrapper reads validation positives only for automatic blend selection. Below, $B$ is the current batch size.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Build content codes and tokens | [`pca_basis`](../../src/wrappers/modules/content.py#L17-L30) produces the fixed PCA parameters; [`ContentCode.forward`](../../src/wrappers/modules/content.py#L77-L84) builds the shared tokens. |
| 2 · Inject adapted features | [`FeatureInjector.forward`](../../src/wrappers/modules/injector.py#L49-L55) adds the residual; [`_push` and `_refresh_graphs`](../../src/wrappers/roar.py#L236-L248) install the features and rebuild graph state when scheduled. |
| 3 · Encode history with item IDs | [`_new_step`](../../src/wrappers/roar.py#L189-L198) sets training visibility; [`PseudoUser.tokens` and `encode`](../../src/wrappers/modules/pseudo_user.py#L149-L153) add item-ID residuals and run the history encoder. |
| 4 · Add or replace user rows | [`_state` and `user_delta`](../../src/wrappers/roar.py#L200-L215) compute and project the mixture; [`UserDelta.forward`](../../src/wrappers/roar.py#L65-L70) adds or replaces the user rows. |
| 5 · Score item and user vectors | [`ResidualScorer.item_vectors`, `user_vectors`, and `scores`](../../src/wrappers/modules/scorer.py#L39-L49) implement attention, history bucketing, and the dot product. |
| 6 · Sum training terms | [`calculate_loss`](../../src/wrappers/roar.py#L261-L299) assembles the backbone and scorer terms. [`aux_losses`](../../src/wrappers/modules/content.py#L86-L101) computes alignment and decorrelation; [`PrototypeBank.balance`](../../src/wrappers/modules/pseudo_user.py#L134-L137) computes the prototype penalty. |
| 7 · Project, scale and add residual | [`orth_project`](../../src/wrappers/modules/scorer.py#L10-L14) removes the parallel component. [`_fuse` and `full_sort_predict`](../../src/wrappers/roar.py#L301-L316) apply the gate and correction; [`_select_c`](../../src/wrappers/roar.py#L328-L351) runs the validation grid. |

In the [alignment branch](../../src/wrappers/modules/content.py#L86-L95), `a` and `b` hold the selected modalities' normalized codes, `logits` is the cross-modal logit matrix $A$, and `lab` targets the diagonal in both directions. `tau` defaults to `0.1` and `n` to `1024`:

```python
idx = torch.randperm(h.shape[0], device=h.device)[:n]
a, b = (F.normalize(codes[k][idx], dim=1) for k in self.keys)
logits = a @ b.T / tau
lab = torch.arange(len(idx), device=h.device)
out['aln'] = aln * 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
```

In the [decorrelation branch](../../src/wrappers/modules/content.py#L96-L100), `hh` is $h_c$, `cov` is $C_h$, and `off` is the same covariance with its diagonal zeroed. `out['div']` already includes the weight:

```python
hh = h - h.mean(0, keepdim=True)
cov = hh.T @ hh / h.shape[0]
off = cov - torch.diag(torch.diag(cov))
out['div'] = div * off.pow(2).sum() / h.shape[1]
```

In [`_fuse`](../../src/wrappers/roar.py#L301-L308), `s_b` is the backbone's catalog score matrix, `sd` gives each row's floored standard deviation, `gp` is the projected residual, and `extra` is the scaled correction:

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
| `calculate_loss` | User and positive rows, with optional negatives -> backbone parts, weighted scorer CE, optional KL, and optional alignment, decorrelation, and prototype balance, in that order. |
| `forward` | Batch with user IDs at index `0`, compatible with backbone scoring -> `(backbone_scores, residual_scores)`, each `[B, N]`, for inspection. The call does not install fresh adapted features; `full_sort_predict` handles deployment. |
| `full_sort_predict` | `[users, train_mask]` -> `[B, N]` scores; installs features then uses `_fuse` for nonzero `c_val`. |
| `pre_epoch_processing()` | No batch -> performs any scheduled feature graph refresh, then calls the backbone hook. |
| `post_epoch_processing()` | No batch -> calls the backbone hook and, at the configured interval in auto mode, updates `c_val` and returns a log message. |

The raw catalog features and histories are reconstructed on reload. Checkpoints store learned weights, PCA parameters, `c_val`, trained step and epoch counters, and the active feature graph state when the backbone exposes it. As in [adapter](adapter.md#implementation), the first graph refresh at the default interval is before epoch 6, legacy checkpoints can rebuild missing graph state, and wrapper refreshes do not overwrite the raw feature graph cache.

## Configuration

Pass settings as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults | Meaning |
| --- | --- | --- |
| Content and features | `dim=256`, `shared_dim=1024`, `rotate=1`, `inject=1`, `inject_rank=64`, `graph_refresh=5` | Token and modality code widths, rotation and injection switches, injection rank, and graph refresh interval (`0` disables refresh). |
| History | `encoder=mamba`, `history=24`, `hist_dropout=0.2`, `mamba_inner=128`, `mamba_state=8` | Encoder choice (`mamba`, `gru`, or `mean`), history cap, dropout rate, and Mamba inner width and state size. |
| User path | `user=aug`, `protos=128`, `proto_dim=64`, `proto_tau=1` | User-table mode (`aug`, `repl`, or `none`), prototype count and width, and routing temperature. |
| Scorer | `score_rank=64`, `ce_weight=1`, `ce_temp=2`, `ce_cand=62`, `g_floor=0.01` | Dot-product width, scorer loss weight, logit multiplier, number of extra candidate draws, and score standardization floor. |
| Distillation | `kd_weight=0.5`, `kd_n=256`, `kd_warmup=1500`, `kd_temp=1`, `kd_floor=1` | Final weight, candidate draws, warmup steps, temperature, and student standard deviation floor. |
| Auxiliaries | `aln=0`, `div=0`, `balance=0` | Alignment, decorrelation, and prototype balance weights. |
| Blend and optimizer | `c=auto`, `c_every=1`, `c_users=4096`, `lr=0.002`, `wd=0.0001` | Auto or numeric blend weight, validation interval and user cap, and wrapper learning rate and weight decay. |

```bash
./run_improved.sh --protocol static --wrapper roar -m VBPR -d baby --cfg wrapper_user=none
```
