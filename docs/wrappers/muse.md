# `muse`: distill the history scorer into the backbone

[`MuseWrapper`](../../src/wrappers/muse.py) inherits the [CHASE content-history scorer, optional user path, and validation blend](chase.md). It is standalone. Its addition is a loss on the backbone's scores over items outside each user's train interactions.

## Architecture

MUSE keeps the [CHASE paths](chase.md#architecture) and adds distillation at training time. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: MUSE architecture
    accDescr: MUSE adds a masked-candidate distillation term to CHASE. The trained backbone and the history scorer still use the CHASE blend at prediction.
    train(["CHASE training batch"]) --> base("1 · Backbone and CHASE losses")
    train -.-> teach("2 · Primary-view teacher<br/>with scores detached")
    base -.-> stud("3 · Backbone student scores")
    teach -.-> kd("4 · Masked-candidate distillation<br/>on eligible rows")
    stud -.-> kd
    draws(["Uniform candidate draws"]) -.-> kd
    base --> objective(["Trainer sums losses"])
    kd -.->|Warmup-weighted loss| objective
    trained("Trained backbone scores") --> blend("5 · CHASE prediction blend")
    hist("Full stored history scores") --> blend
    weight(["Validation-selected or fixed weight"]) --> blend
    blend --> scores(["Catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class train,draws input;
    class stud,trained backbone;
    class teach,hist module;
    class base,kd,objective training;
    class weight,blend,scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Training objective

In training row $b$, the teacher is the CHASE catalog score vector $g_b$ from the primary masked history view. The student is the backbone's catalog score vector $S_{B,b}$, computed with any active user-table replacement. As in [candidate distillation](distill.md#candidate-distillation), standardize over the full catalog before gathering `wrapper_kd_n` uniform draws with replacement. Divide the gathered logits by temperature $T$ (`wrapper_kd_temp`) and mask train slots to $-10^9$ in both vectors. The per-row loss $\ell_{\mathrm{KD},b}$ is the resulting teacher-to-student Kullback-Leibler (KL) divergence with the $T^2$ multiplier defined there. MUSE uses `wrapper_g_floor` for the teacher's standard deviation floor and `wrapper_kd_floor` for the student's.

Let $\mathcal V$ be the batch rows with a nonempty primary view and $M=|\mathcal V|$, as in [CHASE](chase.md#training-views-and-sampled-cross-entropy). Let $L_{\mathrm{CHASE}}$ denote the [complete CHASE objective](chase.md#total-objective). The unweighted distillation loss $L_{\mathrm{KD}}$ averages only eligible rows. Its coefficient is $\lambda_{\mathrm{KD}}$ (`wrapper_kd_weight`) times the warmup multiplier $\rho_t=\min(1,t/t_{\mathrm{warmup}})$, where $t$ counts training batches starting at 1 and $t_{\mathrm{warmup}}$ is `wrapper_kd_warmup` clamped to at least one:

$$
L_{\mathrm{KD}}=\frac{\sum_{b\in\mathcal V}\ell_{\mathrm{KD},b}}{\max(1,M)},\qquad
L_{\mathrm{MUSE}}=L_{\mathrm{CHASE}}+\lambda_{\mathrm{KD}}\rho_t L_{\mathrm{KD}}.
$$

The teacher is detached. The student uses detached row statistics, so its raw score gradient is scaled by the reciprocal of the floored standard deviation. If user-table replacement is active, the student-side gradient can also reach that path. The distillation term is skipped when its weight is nonpositive or the backbone has no trainable parameters; in those cases MUSE uses the CHASE objective under the same settings.

### Prediction

MUSE inherits the [CHASE blend and validation-only selection](chase.md#prediction-and-blend-selection). A zero blend weight returns the current backbone scores, which may already reflect distillation and user-table replacement.

## Implementation

`__init__(config, dataloader, backbone)` uses the same modality tables, train matrix, histories, and optional user tables as CHASE. If the backbone is ID-only (such as BPR), MUSE reads the [dataset's feature tables](../DATA_PIPELINE.md#item-feature-files) for its content scorer. At least one modality must be present. A backbone with no trainable parameters, such as ItemKNNCBF, can still use the auxiliary scorer. `_extra_terms` runs after the backbone loss so student scores can reuse representations from that call. The student must support scoring the training batch with gradients for the distillation term to train it. The warmup counter is local to the instance; the checkpoint inherits the CHASE score and model state.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Backbone and CHASE losses | The inherited [`ChaseWrapper.calculate_loss`](../../src/wrappers/chase.py#L264-L320) assembles the loss components and calls the subclass hook. |
| 2 · Primary-view teacher | [CHASE's primary-view path](../../src/wrappers/chase.py#L273-L292) uses [`_scores`](../../src/wrappers/chase.py#L209-L211) to produce the teacher's catalog scores; [MUSE detaches them](../../src/wrappers/muse.py#L61-L62). |
| 3 · Backbone student scores | [`_extra_terms`](../../src/wrappers/muse.py#L53-L60) evaluates the backbone on the original training batch and standardizes with detached row statistics. |
| 4 · Masked-candidate distillation | [`kl_distill`](../../src/wrappers/modules/common.py#L71-L75) computes the per-row loss on masked candidates, and [`_extra_terms`](../../src/wrappers/muse.py#L53-L64) reduces it with eligibility and warmup. |
| 5 · CHASE prediction blend | The inherited [`full_sort_predict`](../../src/wrappers/chase.py#L335-L345) uses the learned backbone and auxiliary scorer; the inherited [`post_epoch_processing`](../../src/wrappers/chase.py#L386-L393) selects the weight in auto mode. |

In [`_extra_terms`](../../src/wrappers/muse.py#L53-L64), `g` and `student` hold the teacher and student catalog matrices. `cm` holds the sampled item IDs, `bm` is the Boolean train-item mask, `ok` is 1 at rows in $\mathcal V$ and 0 elsewhere, and `denom` is $\max(1,M)$. [`kl_distill`](../../src/wrappers/modules/common.py#L71-L75) returns the per-row KL, and `ramp` is $\rho_t$. Here $B$ is the current batch size and $N$ the catalog size:

```python
ramp = min(1.0, self.steps / self.kd_warmup)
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
| `_extra_terms` | Original train batch, scorer `g: [B, N]`, floating eligibility mask `ok: [B]`, and `denom = ok.sum().clamp(min=1)` -> a list holding one weighted scalar KL loss. Returns `[]` when `kd_weight <= 0` or the backbone has no trainable parameters. |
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
| `wrapper_kd_floor` | `1.0` | Student row-standardization floor; the teacher uses `wrapper_g_floor`. |

```bash
./run_improved.sh --protocol static --wrapper muse -m BPR -d baby --device auto --no-dashboard
```
