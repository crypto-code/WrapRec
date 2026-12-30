# `fusion`: content-head score fusion

[`ScoreFusionWrapper`](../../src/wrappers/fusion.py) trains a small content head alongside the backbone and blends their rankings at evaluation. It can be stacked.

## Architecture

The head trains separately and joins the backbone only at prediction. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: Content-head fusion architecture
    accDescr: The content head learns a leave-one-out pairwise loss beside the backbone. Prediction blends their two standardized score rows.
    features(["Detached item features"]) --> head("1 · Build item vectors")
    history(["Train history"]) --> pairLoss("2 · Pairwise head loss<br/>with positive left out")
    history --> full("3 · Full-history scores")
    head --> pairLoss
    head --> full
    base("Backbone") -->|Training loss| objective(["Sum backbone and head losses"])
    pairLoss --> objective
    base -->|Catalog scores| blend("4 · Standardize and blend<br/>with fixed weight")
    full --> blend
    blend --> scores(["Fused catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class features,history input;
    class base backbone;
    class head,full module;
    class pairLoss,objective training;
    class blend,scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Content scores and head loss

For catalog item $j$, let $x_{m,j}$ be the fixed feature vector from modality $m$. Normalize each modality with $\operatorname{norm}_2$ ([unit-length normalization](README.md#notation)), then concatenate the vectors, denoted by $[\cdot]_m$. The learned projection has weight $W$ and bias $a$ and produces `wrapper_head_dim` features. A learned affine layer normalization $\operatorname{LN}$ gives the item vector $c_j$.

For user $u$, $H_u$ is the collection of all their training item occurrences, and $d_u=|H_u|$ counts them. The user vector $q_u$ is the mean of their item vectors (zero for an empty history). Let $g_{uj}$ be the content score for user $u$ and item $j$, with cosine temperature $\tau_{\mathrm{head}}$ (`wrapper_head_tau`):

$$
\begin{aligned}
c_j &= \operatorname{LN}\bigl(W[\operatorname{norm}_2(x_{m,j})]_m+a\bigr),\\
q_u &= \frac{\sum_{i\in H_u} c_i}{\max(d_u,1)},\\
g_{uj} &= \frac{\langle\operatorname{norm}_2(q_u),\operatorname{norm}_2(c_j)\rangle}{\tau_{\mathrm{head}}}.
\end{aligned}
$$

In training row $b$, let $u_b$ be its user and $j_b^+,j_b^-$ the positive and negative items. Compute the leave-one-out score $g^{\mathrm{loo}}_{bj}$ by applying the same scoring rule with one copy of $c_{j_b^+}$ subtracted from the history sum and with the sum divided by $\max(d_{u_b}-1,1)$. Let $\mathcal V=\{b:d_{u_b}>1\}$ be the eligible rows. The head's Bayesian Personalized Ranking (BPR) loss is the average pairwise [softplus](README.md#notation) over those rows:

$$
L_{\mathrm{head}}=\frac{\sum_{b\in\mathcal V}\operatorname{softplus}(g^{\mathrm{loo}}_{b,j_b^-}-g^{\mathrm{loo}}_{b,j_b^+})}{\max(1,|\mathcal V|)}.
$$

The loss is zero if no rows qualify. Let $L_B$ be the [backbone loss](README.md#notation); the trainer minimizes $L_B+L_{\mathrm{head}}$. The feature snapshots are detached, so this head loss updates only the content head.

### Prediction

The head uses the full training history. For batch row $b$, let $S_{B,b}$ be the backbone's catalog scores, $g_b$ the content head's scores, and $\gamma$ the fixed `wrapper_gamma`. With [catalog-wide standardization](README.md#notation) $z$, the output vector $S_{\mathrm{out},b}$ is:

$$
S_{\mathrm{out},b}=z(S_{B,b})+\gamma z(g_b).
$$

At $\gamma=0$ the output is still standardized; its ordering is the backbone's. A user with an empty history has zero head scores, hence zero head contribution. The blend is used only at evaluation; the wrapper does not fit $\gamma$.

## Implementation

[`HeadWrapper.__init__`](../../src/wrappers/fusion.py#L22-L26) takes `config`, `dataloader`, and `backbone`, builds [`ContentHead`](../../src/wrappers/content_head.py) from at least one [backbone or dataset feature table](../WRAPPERS.md#read-or-change-backbone-inputs), and uses `dataloader.inter_matrix(form='coo')` for train histories and counts. The head is shared with [distill](distill.md) and uses edge-list aggregation on [MPS](../DEVICES.md#what-runs-on-mps).

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Build item vectors | [`ContentHead.__init__`](../../src/wrappers/content_head.py#L20-L26) normalizes frozen features; [`item_vectors`](../../src/wrappers/content_head.py#L37-L39) projects their concatenation to produce $c_j$. |
| 2 · Pairwise head loss | [`bpr_loss`](../../src/wrappers/content_head.py#L53-L64) leaves out one positive and averages over eligible rows; [`ScoreFusionWrapper.calculate_loss`](../../src/wrappers/fusion.py#L50-L53) appends it to the backbone loss. |
| 3 · Full-history scores | [`ContentHead.logits`](../../src/wrappers/content_head.py#L47-L51) scores from the full train history via [`_hist_sum`](../../src/wrappers/content_head.py#L41-L45). |
| 4 · Standardize and blend | [`ScoreFusionWrapper.forward` and `full_sort_predict`](../../src/wrappers/fusion.py#L46-L57) compute the two score streams and apply the fixed blend. |

In [`bpr_loss`](../../src/wrappers/content_head.py#L53-L64), `C` stacks the vectors $c_j$, `S` holds history sums, `n` holds the reduced history counts, `U` holds normalized history vectors, and `has_hist` marks $\mathcal V$:

```python
C = self.item_vectors()
S = self._hist_sum(C)[users]
n = (self.deg[users] - 1).clamp(min=1)[:, None]
U = F.normalize((S - C[pos]) / n, dim=1)
Cn = F.normalize(C, dim=1)
s_pos = (U * Cn[pos]).sum(1) / self.tau
s_neg = (U * Cn[neg]).sum(1) / self.tau
has_hist = self.deg[users] > 1
loss = F.softplus(s_neg - s_pos)
return (loss * has_hist).sum() / has_hist.sum().clamp(min=1)
```

The wrapper's [`calculate_loss`](../../src/wrappers/fusion.py#L50-L53) appends `self.head_loss(interaction)` to the backbone loss parts. It fits no blend weight in the epoch hooks. In [`full_sort_predict`](../../src/wrappers/fusion.py#L55-L57), `sb` and `sh` are backbone and head scores with shape `[B, N]`, where $B$ is the batch size and $N$ the catalog size:

```python
def full_sort_predict(self, interaction):
    sb, sh = self.forward(interaction)
    return rowz(sb) + self.gamma * rowz(sh)
```

| Method | Input -> output |
| --- | --- |
| `calculate_loss` | Training triplets `(users, pos, neg)` as the first three rows -> a tuple with backbone losses and one scalar head loss. The compatibility check requires negative sampling and rejects user-only batches. |
| `forward` | A batch with user IDs in row `0`, as in evaluation -> `(backbone_scores, head_scores)`, each `[B, N]`. |
| `full_sort_predict` | `[users, train_mask]` -> blended `[B, N]` scores. |

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_gamma` | `0.5` | Head contribution to the evaluation ranking. |
| `wrapper_head_dim` | `64` | Content projection width. |
| `wrapper_head_tau` | `0.1` | Temperature in the cosine score. |

```bash
./run_improved.sh --protocol static --wrapper fusion -m VBPR -d baby --cfg wrapper_gamma=0.25
```
