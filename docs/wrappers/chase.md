# `chase`: content-history auxiliary scorer

[`ChaseWrapper`](../../src/wrappers/chase.py) trains a content-history scorer alongside the backbone and selects how strongly to blend it on validation. It is standalone. [MUSE](muse.md) and [COMPASS](compass.md) extend this implementation.

## Architecture

The optional user-table path changes the backbone inputs in both phases. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: CHASE architecture
    accDescr: Shared item tokens feed the two masked training views and the full stored history at prediction. Prototype-based user replacement is optional, and the score blend is selected on validation.
    features(["Item modalities"]) --> tokens("1 · Build content tokens")
    history(["Stored train history"]) --> trainState("2 · Encode masked views")
    tokens --> trainState
    trainState --> auxLoss("4 · Scorer losses")
    trainState -.-> trainUser("3 · Replace user rows")
    trainUser -.-> baseLoss("Backbone training loss")
    trainUser -.->|Balance penalty| objective(["Trainer sums losses"])
    baseLoss --> objective
    auxLoss --> objective
    tokens --> evalState("5 · Score full stored history")
    history --> evalState
    evalState -.-> evalUser("3 · Replace user rows")
    evalUser -.-> baseScore("Backbone catalog scores")
    baseScore --> blend("6 · Blend or return backbone scores")
    evalState -->|Gated content scores| blend
    validation(["Validation-selected or fixed weight"]) --> blend

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class features,history input;
    class baseLoss,baseScore backbone;
    class tokens,trainState,trainUser,evalState,evalUser module;
    class auxLoss,objective training;
    class validation,blend prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Content codes and history summaries

For modality $m$, the input table $X_m$ has $N$ item rows and width $D_m$ ([catalog notation](README.md#notation)). Let $d_s$ be `wrapper_shared_dim`. [`pca_basis`](../../src/wrappers/modules/content.py#L17-L30) subtracts the column means $\mu_m$ from each item row and projects onto $P_m$, the leading $k_m=\min(D_m,d_s)$ principal component analysis (PCA) directions of the centered table. $Y_m$ is the projected table. Its scale $s_m$ is the root mean square of its entries, floored at $10^{-12}$; $\lVert Y_m\rVert_F^2$ is the sum of squared entries. The mean, basis, and scale are fixed.

$\operatorname{pad}_{d_s}$ appends zero columns up to width $d_s$. With rotation enabled, let $A_m$ be a learned square matrix of size $d_s$. The rotation $Q_m=\exp(A_m-A_m^\top)$ is the matrix exponential of the skew-symmetric difference of $A_m$ and its transpose, as used in [`rotation`](../../src/wrappers/modules/content.py#L69-L75). $A_m$ starts at zero, so $Q_m$ starts at the identity; with rotation disabled it stays the identity. The modality code table $Z_m$ is:

$$
Y_m=(X_m-\mu_m)P_m,\qquad
s_m=\max\!\left(\frac{\lVert Y_m\rVert_F}{\sqrt{N k_m}},10^{-12}\right),\qquad
Z_m=\operatorname{pad}_{d_s}(Y_m/s_m)Q_m.
$$

Concatenate an item's codes across modalities and apply layer normalization and a two-layer multilayer perceptron (MLP) with a Gaussian error linear unit (GELU) activation to get its token $h_j$ of width $d$ (`wrapper_dim`). Let $h$ denote the table of these tokens. The [history encoder](../../src/wrappers/modules/pseudo_user.py#L81-L118) reads only content tokens indexed by the stored train history, up to `wrapper_hist_len` items in [history order](../DATA_PIPELINE.md#histories-for-content-scorers). For batch row $b$ it outputs a summary $v_b\in\mathbb R^d$:

- [`mamba`](../../src/wrappers/modules/pseudo_user.py#L28-L78) uses a causal depthwise convolution of width 4 followed by a selective state-space scan. A masked position sets the scan step size to zero and leaves the state unchanged. The encoder reads the last visible position.
- `gru` uses a gated recurrent unit that updates its state only at visible positions. `mean` averages visible tokens.

All three return zero for an empty visible history. Item IDs index the token table; the scorer has no item-ID embeddings.

### Auxiliary score and optional user-table replacement

For each batch row $b$, the scorer uses a gate $\sigma_b$ and query $w_b$, both of width $d$. The affine projections have learned weights $W_\sigma, W_w$ and biases $a_\sigma,a_w$; $\odot$ denotes elementwise multiplication. For item $j$, $f_j$ is its count in the full train matrix and $\phi_j$ is its clipped log-frequency feature. Here $\operatorname{clip}$ clamps its first argument to the interval given by the last two arguments. The item multiplier $\lambda_j$ uses learned scalars $a_f,w_f$. With [sigmoid and softplus](README.md#notation) as the activations, the scorer's catalog entry $g_{bj}$ is:

$$
\begin{aligned}
\sigma_b &= \operatorname{sigmoid}(W_\sigma v_b+a_\sigma),\qquad w_b=W_w v_b+a_w,\\
\phi_j &= \operatorname{clip}(\log 30-\log\max(f_j,1),-2,2),\qquad
\lambda_j=\operatorname{softplus}(a_f+w_f\phi_j),\\
g_{bj} &= \lambda_j\, h_j^\top(\sigma_b\odot w_b).
\end{aligned}
$$

The gate and query projections start at zero, giving $\sigma_b=0.5$ in every coordinate and $w_b=0$. The frequency multiplier starts at $0.5$ for every item. The initial auxiliary score is zero.

With `wrapper_user=repl`, the [prototype bank](../../src/wrappers/modules/pseudo_user.py#L121-L137) forms a new vector for each user. Let $K$ be `wrapper_protos`, $p_k$ the learned prototype vector at index $k=1,\ldots,K$ (width `wrapper_proto_dim`), and $\tau_p$ the temperature `wrapper_proto_tau`. A learned affine map $R_p$ maps the user summary to $K$ logits. The probability vector $a_b=\operatorname{softmax}(R_p(v_b)/\tau_p)$ has entry $a_{bk}$ for prototype $k$. The mixed user vector is $\sum_{k=1}^{K}a_{bk}p_k$. For empty visible history, the bank uses the mean prototype but still computes $a_b$ for balance. A zero-initialized affine map per exposed user table projects the mixture to the table's width and [replaces the user rows](../../src/wrappers/modules/user_delta.py#L21-L25), preserving rows beyond the user count. The backbone loss can train this path. `wrapper_user=none` disables it; `auto` selects it only for VBPR and MVGAE when trainable parameters and user tables are available.

### Training and prediction

#### Training views and sampled cross-entropy

Let $B$ be the training batch size and $j_b^+$ the positive of row $b$. The two views independently drop train-history positions at rate `wrapper_hist_drop` after excluding padding and the positive. With user-table replacement the primary view is shared across references to a user: it excludes **all** that user's positives in the current batch from the cached whole-user table. The second view still excludes just the row's own positive. Let $v_b^{(1)}$ and $v_b^{(2)}$ be the resulting summaries. The second view uses detached item tokens, but the history encoder still receives gradients from both views. Let $\mathcal V$ be the batch rows with at least one visible item in the primary view and $M=|\mathcal V|$. An empty secondary view does not remove a row from $\mathcal V$.

Compute the catalog score vector $g_b$ from the primary view. Its candidate slots hold the positive at slot 0, the batch negative (a uniform item draw if not supplied), and `wrapper_ce_cand` independent uniform item draws with replacement. Standardize the full $g_b$ with $z_{\epsilon_g}$, where $\epsilon_g$ is the standard deviation floor `wrapper_g_floor`, scale it by `wrapper_ce_temp` (a multiplier), and gather at those slots. The resulting logits $a_b^{\mathrm{ce}}$ are set to $-10^9$ for any slot other than slot 0 containing an item already in the user's train history. Using [cross-entropy](README.md#notation) $\operatorname{CE}$, the unweighted scorer loss is:

$$
L_{\mathrm{ce}}=\frac{\sum_{b\in\mathcal V}\operatorname{CE}(a_b^{\mathrm{ce}},0)}{\max(1,M)}.
$$

#### Two-view contrastive loss

The normalized temperature-scaled cross-entropy (NT-Xent) term uses a shared two-layer projection $P_{\mathrm{view}}$ with GELU and output width `wrapper_view_proj`. For view $s\in\{1,2\}$, let $r_b^{(s)}=\operatorname{norm}_2(P_{\mathrm{view}}(v_b^{(s)}))$ be the [normalized projection](README.md#notation). Enumerate the eligible batch rows in order as $b_0,\ldots,b_{M-1}$. At temperature $\tau_v$ (`wrapper_view_tau`), the logit matrix $A$ has entry $A_{aa'}=\langle r_{b_a}^{(1)},r_{b_{a'}}^{(2)}\rangle/\tau_v$ for eligible row positions $a,a'=0,\ldots,M-1$. Each row is paired with its own second view; other positions are distractors, even if the batch contains the same user twice. $A_{a,:}$ and $A_{:,a}$ are the row and column at position $a$. Both directions target the diagonal:

$$
L_{\mathrm{NT\text{-}Xent}}=\frac{1}{2M}\sum_{a=0}^{M-1}\left[\operatorname{CE}(A_{a,:},a)+\operatorname{CE}(A_{:,a},a)\right]
\quad (M\ge 2).
$$

[`BehaviorCluster`](../../src/wrappers/modules/gate_ssm.py#L113-L158) returns zero when fewer than two rows qualify.

#### Feature prediction

The affine map $F_{\mathrm{feat}}$ predicts the positive item's token from the primary summary. The target $h_{j_b^+}$ is detached. The mean squared error (MSE) averages over the $d$ token coordinates and eligible rows, returning zero when none qualify:

$$
L_{\mathrm{MSE}}=\frac{\sum_{b\in\mathcal V}\lVert F_{\mathrm{feat}}(v_b^{(1)})-\operatorname{stopgrad}(h_{j_b^+})\rVert_2^2}{d\max(1,M)}.
$$

#### Prototype balance

With user-table replacement, let $\bar a_k=B^{-1}\sum_{b=0}^{B-1}a_{bk}$ be the mean assignment probability to prototype $k$ over **all training batch rows**, including empty histories. The penalty is the gap between the maximum entropy of $K$ prototypes and the entropy of the mean assignment, using a small constant inside the logarithm. Minimizing it encourages even aggregate usage:

$$
L_{\mathrm{balance}}=\log K+\sum_{k=1}^{K}\bar a_k\log(\bar a_k+10^{-9}).
$$

#### Total objective

Let $L_B$ be the [backbone training loss](README.md#notation), using the active user-table path if enabled. The coefficients $\lambda_{\mathrm{ce}},\lambda_{\mathrm{view}},\lambda_{\mathrm{feat}},\lambda_{\mathrm{bal}}$ are `wrapper_ce_weight`, `wrapper_view_weight`, `wrapper_feat_weight`, and `wrapper_bal_weight`, respectively. The view and feature terms are included only for positive weights; the balance term additionally requires user-table replacement. The [trainer sums the returned loss components](../../src/common/trainer.py#L192-L201):

$$
\begin{aligned}
L_{\mathrm{CHASE}} &= L_B+\lambda_{\mathrm{ce}}L_{\mathrm{ce}}+\lambda_{\mathrm{view}}L_{\mathrm{NT\text{-}Xent}}\\
&\quad +\lambda_{\mathrm{feat}}L_{\mathrm{MSE}}+\lambda_{\mathrm{bal}}L_{\mathrm{balance}}.
\end{aligned}
$$

With `wrapper_user=none`, the backbone and auxiliary losses have separate gradient paths. The auxiliary scorer is trained on its own scores, not the evaluation blend.

#### Prediction and blend selection

At evaluation, the scorer uses every position in the stored, capped train history without dropout or adding held-out interactions. Let $I_b$ be 1 if that history is nonempty and 0 otherwise. Let $S_{B,b}$ be the backbone catalog scores, $g_b$ the scorer vector, $c$ the blend weight, and $z$ the default [row standardization](README.md#notation). At nonzero $c$, the output is $z(S_{B,b})+c\,I_b z(g_b)$. At $c=0$, `full_sort_predict` returns $S_{B,b}$ directly. When user-table replacement is active, these scores already reflect the replaced user rows and can differ from a separately trained raw baseline.

[`_select_c`](../../src/wrappers/chase.py#L359-L384) runs after each epoch in `wrapper_c=auto` mode. It tests `[0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]` on a fixed sample of up to `wrapper_c_users` users with validation positives and masks their train items. It compares average Recall@20, the fraction of each user's validation positives in their top 20. The first grid value at the maximum is the candidate; switching from the previous coefficient requires strictly exceeding its recall multiplied by `1 + wrapper_c_hyst`. A nonzero coefficient must also reach at least `1 + wrapper_c_margin` times the recall at zero. `c_val` saves the selected weight in the checkpoint. A numeric `wrapper_c` uses that fixed weight and bypasses selection.

## Implementation

`__init__(config, dataloader, backbone)` takes at least one item modality from the [backbone or the prepared dataset](../WRAPPERS.md#read-or-change-backbone-inputs), `dataloader.inter_matrix()` for train membership and counts, and the `.inter` file for [padded train histories](../DATA_PIPELINE.md#histories-for-content-scorers). `hseq` stores `[U, L]` item IDs with `-1` padding, where $U$ is the user count and $L$ is `wrapper_hist_len`. Here $B$ is the batch size. User replacement uses `backbone.user_tables()` when available. Compatibility requires user/positive batches and rejects user-only batches; a negative row is optional. The post-epoch hook uses split `1` only for auto blend selection. Checkpoints store the PCA basis, means and scales, learned weights, and `c_val`; history and train-membership buffers are reconstructed from the dataset.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Build content tokens | [`pca_basis`](../../src/wrappers/modules/content.py#L17-L30) fits the fixed basis and scale; [`_build_z0`, `rotation`, and `ContentCode.forward`](../../src/wrappers/modules/content.py#L57-L84) pad, rotate and read out the tokens. |
| 2 · Encode masked views | [`calculate_loss`](../../src/wrappers/chase.py#L273-L285) constructs the masks and encodes the primary view; its [view-loss branch](../../src/wrappers/chase.py#L302-L305) encodes the detached-token view. [`HistoryEncoder._run`](../../src/wrappers/modules/pseudo_user.py#L95-L106) dispatches to the selected encoder. |
| 3 · Replace user rows | [`_make_keep`, `_state`, and `user_delta`](../../src/wrappers/chase.py#L221-L244) implement training replacement; [`_eval_state`](../../src/wrappers/chase.py#L246-L252) uses full history. [`PrototypeBank`](../../src/wrappers/modules/pseudo_user.py#L128-L137) mixes and balances assignments. |
| 4 · Scorer losses | [`calculate_loss`](../../src/wrappers/chase.py#L287-L314) assembles the backbone and auxiliary losses. [`BehaviorCluster.forward`](../../src/wrappers/modules/gate_ssm.py#L143-L158) computes the two-view reduction. |
| 5 · Score full stored history | [`_lam`, `_heads`, and `_scores`](../../src/wrappers/chase.py#L202-L211) implement frequency scaling and gated dot products; [`_user_scores`](../../src/wrappers/chase.py#L213-L218) supplies the full-history summaries. |
| 6 · Blend or return backbone scores | [`_blend` and `full_sort_predict`](../../src/wrappers/chase.py#L329-L345) combine scores and handle zero weight; [`_select_c`](../../src/wrappers/chase.py#L359-L384) scores the validation grid. |

In [`_scores`](../../src/wrappers/chase.py#L209-L211), the scorer multiplies `sigma` and `w` elementwise, scores against the item token table `h`, and broadcasts the frequency multipliers across the batch:

```python
return (h @ (sigma * w).T).T * self._lam()[None, :]
```

In [`calculate_loss`](../../src/wrappers/chase.py#L264-L320), the keep masks control visibility, `ok` is 1 for each row in $\mathcal V$, and `denom` is $\max(1,M)$. These lines mask candidates and append the **weighted** $L_{\mathrm{ce}}$ (`cand` places the positive in column zero):

```python
bad = self.train_set.contains(users, cand)
bad[:, 0] = False
logits = (self.ce_temp * rowz(g, floor=self.g_floor).gather(1, cand)).masked_fill(bad, -1e9)
ce = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=dev), reduction='none')
terms.append(self.ce_weight * (ce * ok).sum() / denom)
```

The [two-view helper](../../src/wrappers/modules/gate_ssm.py#L143-L158) indexes `idx`, the rows in $\mathcal V$. Its `sim` is the logit matrix $A$; the labels are diagonal positions:

```python
p1 = F.normalize(self.proj(z1[idx]), dim=1)   # [M, proj_dim]
p2 = F.normalize(self.proj(z2[idx]), dim=1)   # [M, proj_dim]

# Cosine similarity matrix: [M, M]
sim = p1 @ p2.T / self.tau

labels = torch.arange(idx.shape[0], device=z1.device)

# Symmetrised cross-entropy: treat (p1_i, p2_i) as the positive for BOTH directions.
loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
```

The [feature-prediction branch](../../src/wrappers/chase.py#L309-L312) uses `m` for primary-view eligibility, `z_u` for the primary summaries, and `pos` for the positive item IDs. The `.detach()` implements the stopped gradient on the targets:

```python
if self.feat_weight > 0:
    m = ok.bool()
    terms.append(self.feat_weight * (F.mse_loss(self.feat_pred(z_u)[m], h[pos].detach()[m])
                                     if m.any() else self.feat_pred(z_u).sum() * 0.0))
```

For prototype balance, the [following bank code](../../src/wrappers/modules/pseudo_user.py#L134-L137) receives `a_all[users]` from CHASE, so `m` here is the vector of assignment means $\bar a_k$:

```python
m = a.mean(0)
return math.log(self.k) + (m * torch.log(m + 1e-9)).sum()
```

| Method | Input -> output or effect |
| --- | --- |
| `calculate_loss` | Train user and positive rows, optionally a negative row -> backbone loss parts, weighted scorer CE, then enabled view, prototype balance, feature prediction, and subclass losses in that order. |
| `forward` | Batch with users in row `0`, compatible with the backbone's score call -> `(backbone_scores, history_scores)`, both `[B, N]`. |
| `full_sort_predict` | `[users, train_mask]` -> `[B, N]` scores with the current blend, or raw backbone scores at `c=0`. |
| `post_epoch_processing()` | No batch -> delegates the backbone hook, updates `c_val` when auto-selection is enabled, and can return a validation log message. |
| `_extra_terms(interaction, g, ok, denom)` | Training batch, `[B, N]` scorer matrix, `[B]` floating eligibility mask, and scalar normalization count -> list of additional scalar terms. CHASE returns `[]`; MUSE implements distillation here. |

## Configuration

Pass these suffixes as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults | Meaning |
| --- | --- | --- |
| Item codes and encoder | `dim=256`, `shared_dim=1024`, `rotate=1`, `encoder=mamba`, `inner=128`, `state=8` | Token width, per-modality code width, rotation switch, encoder choice (`mamba`, `gru`, or `mean`), Mamba inner width and state size. |
| History and CE | `hist_len=24`, `hist_drop=0.3`, `ce_weight=1`, `ce_temp=2`, `ce_cand=62`, `g_floor=0.01` | History cap and dropout rate; scorer loss weight, logit multiplier, number of extra uniform draws, and standard deviation floor. |
| Auxiliary losses | `view_weight=0.1`, `view_proj=64`, `view_tau=0.2`, `feat_weight=0.1` | Contrastive weight, projection width, and temperature; feature prediction weight. |
| User replacement | `user=auto`, `protos=64`, `proto_dim=64`, `proto_tau=1`, `bal_weight=0.01` | User-table mode, prototype count and width, routing temperature, and balance weight. |
| Validation blend | `c=auto`, `c_margin=0.005`, `c_hyst=0.003`, `c_users=20000` | Auto or numeric blend weight, margins against zero and the previous weight, and validation user cap. |
| Optimizer group | `lr=0.002`, `wd=0.0001` | Learning rate and weight decay for wrapper parameters. |

```bash
./run_improved.sh --protocol static --wrapper chase -m VBPR -d baby --cfg wrapper_user=none
```
