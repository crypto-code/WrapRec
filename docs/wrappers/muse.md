# `muse`: distill the history scorer into the backbone

[`MuseWrapper`](../../src/wrappers/muse.py) inherits the [CHASE content-history scorer, optional user path, and validation blend](chase.md). It is standalone. Its addition is a loss on the backbone's scores over items outside each user's train interactions.

## Formulation

Let $g_u$ be the CHASE scorer's catalog scores, $S_{B,u}$ the backbone scores, $V_u$ an indicator for at least one visible train history item, and $C_u$ the uniform candidate slots after masking train items as in [distill](distill.md#formulation). With teacher and student score-standardization floors $\epsilon_g$ and $\epsilon_s$,

$$
\begin{aligned}
p_u &= \operatorname{softmax}_{C_u}\bigl(\operatorname{stopgrad}(z_{\epsilon_g}(g_u))/T\bigr),\\
q_u &= \operatorname{softmax}_{C_u}\bigl(z_{\epsilon_s}(S_{B,u})/T\bigr),\\
L_{\mathrm{MUSE}} &= L_{\mathrm{CHASE}}+\lambda\min(1,t/t_{\mathrm{warmup}})\,T^2
\frac{\sum_u V_u\, D_{\mathrm{KL}}(p_u\Vert q_u)}{\max(1,\sum_u V_u)}.
\end{aligned}
$$

The student standardizes over the catalog with detached row statistics, and $\epsilon_s$ bounds the factor $1/\max(\operatorname{std}(S_{B,u}),\epsilon_s)$ multiplying raw score gradients. The teacher receives no gradient from the distillation term. The validation blend and score formula stay the same as CHASE; `c=0` can still select a backbone that has learned from the scorer.

## Implementation

`__init__(config, dataloader, backbone)` uses the same modality tables, train matrix, histories, and optional user tables as CHASE. If the backbone is ID-only (such as BPR), MUSE reads the [dataset's feature tables](../DATA_PIPELINE.md#item-feature-files) for its content scorer. At least one modality must be present. `_extra_terms` runs after the backbone loss, so student scores can use the representation the backbone already computed. The distillation path uses the existing train-set mask and needs a student score computation that carries gradients.

[`_extra_terms`](../../src/wrappers/muse.py#L53-L64) maps $g$, $S_B$, and $V$ to `g`, `student`, and `ok`:

```python
student = self.backbone.full_sort_predict(interaction)
cm, bm = self.train_set.sample_nontrain(users, self.kd_n)
zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cm)
with torch.no_grad():
    zt = rowz(g.detach(), floor=self.g_floor).gather(1, cm)
kl = kl_distill(zt, zs, bm, self.kd_temp)
return [self.kd_weight * ramp * (kl * ok).sum() / denom]
```

| Method | Input -> output |
| --- | --- |
| `_extra_terms` | Original train batch, scorer `g: [B, N]`, history mask `ok: [B]`, and `denom = ok.sum().clamp(min=1)` -> a list holding one weighted scalar KL loss. Returns `[]` when `kd_weight <= 0` or the backbone has no trainable parameters. |
| `calculate_loss` (inherited) | User/positive rows and optional negative row -> the CHASE loss tuple, with the KL loss appended when enabled. |
| `forward` / `full_sort_predict` (inherited) | As [CHASE](chase.md#implementation): the score pair for inspection, or the `[B, N]` evaluation blend. |

## Configuration

In addition to the [CHASE settings](chase.md#configuration):

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_kd_weight` | `0.5` | Final weight of the KL term. Set `0` for the CHASE objective under the same settings. |
| `wrapper_kd_n` | `256` | Candidate draws per user before masking train items. |
| `wrapper_kd_warmup` | `100` | Steps to reach the final weight. |
| `wrapper_kd_temp` | `1.0` | $T$ in the candidate distributions. |
| `wrapper_kd_floor` | `1.0` | Student row-standardization floor $\epsilon_s$; the teacher uses `wrapper_g_floor`. |

```bash
./run_improved.sh --wrapper muse -m BPR -d baby --device auto --no-dashboard
```
