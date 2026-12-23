# `distill`: content head as a teacher

[`HeadDistillWrapper`](../../src/wrappers/distill.py) uses the [same content head and pairwise loss as `fusion`](fusion.md#formulation). The backbone learns from the head during training. Only the backbone scores are served. This wrapper can be stacked.

## Formulation

For each user, draw `wrapper_kd_n` item IDs uniformly with replacement, and mask the slots corresponding to that user's train items before computing the candidate distributions. If $C_u$ denotes the surviving candidate slots, the teacher and student distributions at temperature $T$ are

$$
p_u=\operatorname{softmax}_{C_u}\!\left(z(g_u)/T\right),\qquad
q_u=\operatorname{softmax}_{C_u}\!\left(z_{\epsilon_s}(S_{B,u})/T\right).
$$

Both score vectors are standardized over the **full catalog** before gathering the candidate slots. The teacher is detached; the student retains score gradients with detached mean and standard deviation and a configurable floor $\epsilon_s$. At step $t$ the summed loss is

$$
L=L_B+L_{\mathrm{head}}+\lambda\min(1,t/t_{\mathrm{warmup}})\,
T^2\frac{1}{B}\sum_u D_{\mathrm{KL}}(p_u\Vert q_u).
$$

## Implementation

The constructor takes the [standard three inputs](../WRAPPERS.md#constructor-inputs). As in `fusion`, it snapshots the present modality tables and uses the sparse train matrix for the head. The matrix also supplies train-set membership for the candidate mask. `supports` requires at least one trainable backbone parameter. Check that the student's scoring call actually carries gradients and accepts the training batch; some backbones score from their cached representation.

These lines of [`calculate_loss`](../../src/wrappers/distill.py#L44-L59) implement candidate selection, standardization, and the weighted loss when distillation is enabled:

```python
cand, bad = self.head.train_set.sample_nontrain(users, self.kd_n)
zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cand)
with torch.no_grad():
    zt = rowz(teacher).gather(1, cand)
kd = kl_distill(zt, zs, bad, self.kd_temp).mean()
ramp = min(1.0, self.steps / self.kd_warmup)
return parts + (head_loss, self.kd_weight * ramp * kd)
```

`sample_nontrain` returns sampled `torch.long [B, kd_n]` IDs and a Boolean mask of the same shape. [`kl_distill`](../../src/wrappers/modules/common.py) applies that mask to both softmaxes and multiplies by $T^2$. Sampling does not read validation or test targets. Setting `wrapper_kd_weight=0` skips the teacher/student comparison and returns a zero KL component.

| Method | Input -> output |
| --- | --- |
| `forward` | A batch with user IDs in row `0` that also works with the backbone's scoring call -> `(student, teacher)`, each `[B, N]`. Called from the training path with the original training tensor. |
| `calculate_loss` | Training triplets (including negatives for the content head) -> tuple of backbone loss components, scalar head loss, and scalar weighted KL. |
| `full_sort_predict` | `[users, train_mask]` -> the inner model's `[B, N]` scores, without adding the teacher. |

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_kd_weight` | `0.5` | Final KL coefficient. |
| `wrapper_kd_n` | `256` | Number of uniform candidate draws per user before masking. |
| `wrapper_kd_warmup` | `1500` | Steps in the linear ramp (clamped to at least one). |
| `wrapper_kd_temp` | `1.0` | $T$ in the softmaxes. |
| `wrapper_kd_floor` | `1.0` | Student score standard deviation floor. |
| `wrapper_head_dim`, `wrapper_head_tau` | `64`, `0.1` | Same content head settings as `fusion`. |

```bash
./run_improved.sh --wrapper distill -m VBPR -d baby --cfg wrapper_kd_weight=0.3
```
