# `fusion`: content-head score fusion

[`ScoreFusionWrapper`](../../src/wrappers/fusion.py) trains a small content head alongside the backbone and blends their rankings at evaluation. It can be stacked.

## Formulation

Let $H_u$ be user $u$'s train items and $d_u=|H_u|$. Feature row $x_{mj}$ is normalized within each present modality before concatenation and projection:

$$
c_j=\operatorname{LN}\bigl(W[\operatorname{L2Norm}(x_{mj})]_m+b\bigr),\qquad
q_u=\frac{\sum_{i\in H_u} c_i}{\max(d_u,1)},\qquad
g_{uj}=\cos(q_u,c_j)/\tau.
$$

During training the head removes the current positive $i^+$ from the history sum and uses $\max(d_u-1,1)$ as its denominator, giving leave-one-out scores $g_u^{(-i^+)}$. It averages $\operatorname{softplus}(g_u^{(-i^+)}(i^-)-g_u^{(-i^+)}(i^+))$ over batch rows with $d_u>1$ (zero if none qualify). The total objective is $L_B+L_{\mathrm{head}}$. The head's features are detached at construction, and this auxiliary objective does not update backbone parameters.

At evaluation, the head uses the full training history and the wrapper returns

$$
S= z(S_B)+\gamma\,z(g),
$$

where $z$ is [catalog-wide row standardization](README.md#notation). With $\gamma=0$, the wrapper still returns standardized backbone scores, which preserve their ordering.

## Implementation

[`HeadWrapper.__init__`](../../src/wrappers/fusion.py#L22-L26) takes `config`, `dataloader`, and `backbone`, builds [`ContentHead`](../../src/wrappers/content_head.py) from at least one [backbone or dataset feature table](../WRAPPERS.md#read-or-change-backbone-inputs), and uses `dataloader.inter_matrix(form='coo')` for the train history and user degrees. This head is also used by [distill](distill.md). Its `_hist_sum` produces a `[U, head_dim]` table using edge-list aggregation on MPS. The `bpr_loss` method implements the leave-one-out pair:

```python
S = self._hist_sum(C)[users]
n = (self.deg[users] - 1).clamp(min=1)[:, None]
U = F.normalize((S - C[pos]) / n, dim=1)
Cn = F.normalize(C, dim=1)
s_pos = (U * Cn[pos]).sum(1) / self.tau
s_neg = (U * Cn[neg]).sum(1) / self.tau
```

The wrapper's [`calculate_loss`](../../src/wrappers/fusion.py#L50-L53) appends `self.head_loss(interaction)` to the backbone loss parts. The score equation is implemented directly:

```python
def full_sort_predict(self, interaction):
    sb, sh = self.forward(interaction)
    return rowz(sb) + self.gamma * rowz(sh)
```

| Method | Input -> output |
| --- | --- |
| `calculate_loss` | Training triplets `(users, pos, neg)` as the first three rows -> a tuple with backbone losses and one scalar head loss. The compatibility check skips no-negative backbones such as BM3. |
| `forward` | A batch with user IDs in row `0`, as in evaluation -> `(backbone_scores, head_scores)`, each `[B, N]`. |
| `full_sort_predict` | `[users, train_mask]` -> blended `[B, N]` scores. |

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_gamma` | `0.5` | Head contribution to the evaluation ranking. |
| `wrapper_head_dim` | `64` | Content projection width. |
| `wrapper_head_tau` | `0.1` | Temperature in the cosine score. |

```bash
./run_improved.sh --wrapper fusion -m VBPR -d baby --cfg wrapper_gamma=0.25
```
