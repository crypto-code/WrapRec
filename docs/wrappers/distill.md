# `distill`: content head as a teacher

[`HeadDistillWrapper`](../../src/wrappers/distill.py) uses the [same content head and pairwise loss as `fusion`](fusion.md#formulation). The backbone learns from the head during training. Only the backbone scores are served. This wrapper can be stacked.

## Architecture

The head teaches the backbone during training. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: Content-head distillation architecture
    accDescr: The head and backbone have their own losses. A detached full-history teacher score optionally supervises the backbone on masked candidates. Only backbone scores are served.
    inputs(["Detached features and train history"]) --> head("Content head")
    head -->|Positive left out| pairLoss("1 · Pairwise head loss")
    base("Backbone") -->|Training| baseLoss("2 · Backbone loss")
    head -.->|Detached scores| teacher("3 · Full-history teacher")
    teacher -.-> kd("4 · Masked-candidate distillation")
    base -.->|Student scores| kd
    candidates(["Uniform candidate draws"]) -.-> kd
    kd -.->|Warmup-weighted loss| objective(["Trainer sums losses"])
    pairLoss --> objective
    baseLoss --> objective
    base -->|Prediction| scores(["5 · Backbone catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class inputs,candidates input;
    class base backbone;
    class head,teacher module;
    class pairLoss,baseLoss,kd,objective training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Candidate distillation

In batch row $b$, the teacher is the content head's full-train-history score vector $g_b$; the student is the immediate backbone's catalog vector $S_{B,b}$. Use [catalog-wide row standardization](README.md#notation) $z_{\epsilon}$, with teacher floor $\epsilon_g=10^{-6}$ and student floor $\epsilon_s$ (`wrapper_kd_floor`). Detach the entire standardized teacher vector. For the student, detach only the mean and floored standard deviation, so the score itself still receives gradients.

Draw `wrapper_kd_n` item IDs per row uniformly with replacement from the full catalog. Gather the standardized teacher and student values at these IDs, divide each by the temperature $T$ (`wrapper_kd_temp`), and set both logits to $-10^9$ at slots that contain a train item for that user. Let $a_b^{\mathrm{teach}}$ and $a_b^{\mathrm{stud}}$ be the resulting vectors. The distributions $p_b$ and $q_b$ are softmaxes over the sampled **slots**, not unique item IDs; repeated IDs are allowed. For slot $\ell$, write their probabilities as $p_{b\ell}$ and $q_{b\ell}$. The per-row knowledge distillation (KD) loss $\ell_{\mathrm{KD},b}$ is the teacher-to-student Kullback-Leibler (KL) divergence scaled by $T^2$. The implementation uses a small constant inside the teacher log and computes the student log probabilities directly with `log_softmax`:

$$
\begin{aligned}
p_b &= \operatorname{softmax}(a_b^{\mathrm{teach}}),\qquad
q_b = \operatorname{softmax}(a_b^{\mathrm{stud}}),\\
\ell_{\mathrm{KD},b} &= T^2\sum_\ell p_{b\ell}\bigl[\log(p_{b\ell}+10^{-9})-\log q_{b\ell}\bigr].
\end{aligned}
$$

If all slots are masked, both distributions are uniform and the row supplies no score gradient. Sampling and masking use only train membership; the draws can include unseen items that are validation or test positives, without using their labels.

### Training objective and prediction

Let $L_B$ be the [backbone loss](README.md#notation) and $L_{\mathrm{head}}$ the head's [leave-one-out pairwise loss](fusion.md#content-scores-and-head-loss). Let $B$ be the training batch size, $t$ the number of distillation steps so far (the first enabled batch is step 1), and $t_{\mathrm{warmup}}$ the value of `wrapper_kd_warmup` clamped to at least one. The warmup multiplier is $\rho_t=\min(1,t/t_{\mathrm{warmup}})$, and $\lambda_{\mathrm{KD}}$ is `wrapper_kd_weight`. The trainer minimizes:

$$
L_{\mathrm{distill}}=L_B+L_{\mathrm{head}}+\lambda_{\mathrm{KD}}\rho_t\,\frac{1}{B}\sum_b\ell_{\mathrm{KD},b}.
$$

The KL term averages all batch rows. It trains the student through its score computation; the head is trained by $L_{\mathrm{head}}$. Prediction returns $S_B$, the backbone scores after training, with no blend.

## Implementation

The constructor takes the [standard three inputs](../WRAPPERS.md#constructor-inputs). As in `fusion`, it needs a feature table from the backbone or dataset, snapshots it for the head, and uses the sparse train matrix for history and candidate membership. Compatibility requires user/positive/negative batches and at least one trainable backbone parameter. The wrapper calls student scoring **after** the backbone loss so it can reuse representations computed in that call. The scoring path must accept a train batch and carry gradients for distillation to work.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Pairwise head loss | [`HeadWrapper.head_loss`](../../src/wrappers/fusion.py#L28-L29) calls [`ContentHead.bpr_loss`](../../src/wrappers/content_head.py#L53-L64). |
| 2 · Backbone loss | [`HeadDistillWrapper.calculate_loss`](../../src/wrappers/distill.py#L44-L52) runs the backbone loss before requesting teacher and student scores. |
| 3 · Full-history teacher | [`forward`](../../src/wrappers/distill.py#L40-L42) calls [`ContentHead.logits`](../../src/wrappers/content_head.py#L47-L51). The [teacher's standardization and gather](../../src/wrappers/distill.py#L55-L56) run without gradients. |
| 4 · Masked-candidate distillation | [`sample_nontrain`](../../src/wrappers/modules/common.py#L64-L68) draws and flags IDs; [`kl_distill`](../../src/wrappers/modules/common.py#L71-L75) masks and scores the slots. [`calculate_loss`](../../src/wrappers/distill.py#L53-L59) averages and weights the result. |
| 5 · Backbone catalog scores | [`full_sort_predict`](../../src/wrappers/distill.py#L61-L62) returns only the backbone's scores. |

In [`calculate_loss`](../../src/wrappers/distill.py#L44-L59), `cand` holds the sampled IDs and `bad` flags the slots to mask. `zs` and `zt` are standardized and gathered student and teacher scores before temperature scaling and masking:

```python
cand, bad = self.head.train_set.sample_nontrain(users, self.kd_n)
zs = rowz(student, detach_stats=True, floor=self.kd_floor).gather(1, cand)
with torch.no_grad():
    zt = rowz(teacher).gather(1, cand)
kd = kl_distill(zt, zs, bad, self.kd_temp).mean()
ramp = min(1.0, self.steps / self.kd_warmup)
return parts + (head_loss, self.kd_weight * ramp * kd)
```

[`sample_nontrain`](../../src/wrappers/modules/common.py#L64-L68) returns `torch.long [B, kd_n]` IDs and a Boolean mask of the same shape. [`kl_distill`](../../src/wrappers/modules/common.py#L71-L75) uses `pt` for $p_b$ and `ls` for $\log q_b$, and returns the per-row loss before the wrapper reduces or weights it:

```python
ls = F.log_softmax((student_z / temperature).masked_fill(bad, -1e9), 1)
pt = F.softmax((teacher_z / temperature).masked_fill(bad, -1e9), 1)
return (pt * (torch.log(pt + 1e-9) - ls)).sum(1) * temperature ** 2
```

Setting `wrapper_kd_weight=0` skips the teacher/student comparison and returns a zero KL component; the head still trains. The step counter is local to the wrapper instance and is not part of its saved weights. In the table, $N$ is the catalog size.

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
./run_improved.sh --protocol static --wrapper distill -m VBPR -d baby --cfg wrapper_kd_weight=0.3
```
