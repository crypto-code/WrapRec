# `preference_tomography`: robust collaborative preference tomography

[`PreferenceTomography`](../../src/wrappers/preference_tomography.py) estimates how an item should project along the content directions suggested by its consumers' earlier choices. It can change components supported by those directions while preserving components orthogonal to all of them.

## Architecture

```mermaid
flowchart TD
    accTitle: Robust collaborative preference tomography
    accDescr: Each reference consumer's prefix supplies a content direction and separate calibration events. Robust fitting produces a fixed displacement for the backbone's item features.
    earlier(["Before first retained occurrence"]) --> direction("1 · Earlier prefix estimates direction")
    earlier --> calibration("2 · Later prefix calibrates projections")
    features(["Original item features"]) --> direction
    features --> calibration
    direction --> calibration
    calibration --> fit("3 · Fit robust displacement")
    features --> fit
    fit --> residual("4 · Scale and add to original rows")
    features --> residual
    residual --> base("Multimodal backbone")
    base --> loss(["Backbone training loss"])
    base --> scores(["Next-item catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class earlier,features input;
    class direction,calibration,fit,residual module;
    class base backbone;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

For consumer $u$ and item $i$, take the events before the first occurrence of $i$ in the retained reference history. Require at least five such events. The first $\lfloor t/2\rfloor$ events, for prefix length $t$, define a direction $p_{ui}$: subtract the mean of reference-visible item features excluding $i$ from the first block's average feature, then normalize. Skip directions with norm below $10^{-8}$.

Project the remaining prefix events onto $p_{ui}$. Let $b_{ui}$ be the median projection and $s_{ui}$ be the larger of a configured floor and $1.4826$ times the median absolute deviation. For eligible consumers $U_i$, estimate an item displacement $d_i$ by minimizing

$$
\lambda\lVert d\rVert_2 + \frac{1}{|U_i|}\sum_{u\in U_i}\rho_c\left(\frac{p_{ui}^\top(x_i+d)-b_{ui}}{s_{ui}}\right),
$$

where $\rho_c$ is Huber loss. The proximal-gradient solver starts at zero. Every gradient is a combination of the consumer directions, and the proximal step only rescales it, so the displacement stays in their span. If no eligible consumers exist, the displacement is zero.

The corrected backbone input is $x'_i=x_i+\theta_m d_i$. The single signed gain per modality starts at zero and learns through the training objective. A negative gain reverses the estimated correction; better ranking alone does not establish feature recovery.

## Code mapping

| Stage | Source and behavior |
| --- | --- |
| 1-2 · Direction and calibration | [`reconstruct`](../../src/wrappers/preference_tomography.py) uses disjoint prefix positions, all before the target, and estimates each projection's center and scale. |
| 3 · Fit | The same function runs a fixed number of proximal-gradient steps on each supported item. It is a finite-iteration estimate, cached once per modality. |
| 4 · Apply | `PreferenceTomography.fit_evidence` stores the displacement. The [shared input wrapper](README.md#shared-input-wrapper-contract) scales it and installs the corrected tables. |

## Configuration

| Setting | Default | Meaning |
| --- | ---: | --- |
| `wrapper_anchor` | 0.1 | Strength $\lambda$ of the Euclidean displacement penalty. |
| `wrapper_huber` | 1.0 | Clipping threshold $c$ for the scaled projection error. |
| `wrapper_mad_floor` | 0.1 | Minimum projection scale. |
| `wrapper_steps` | 16 | Proximal-gradient iterations. |
| `wrapper_history` | 24 | Reference cap; at least six events are needed for a witness. |

Compare against robust neighbor averaging or squared-loss projection fitting under known modality corruption to distinguish the contribution of consumer directions from the estimator itself.

```bash
./run_improved.sh --wrapper preference_tomography -m FREEDOM -d baby --run-group tomography-study --cfg wrapper_steps=16
```
