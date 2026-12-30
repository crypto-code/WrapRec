# `trivial`: pass-through control

[`TrivialWrapper`](../../src/wrappers/trivial.py) tests the wrapper plumbing without adding parameters or changing the recommender. It can be stacked and has no wrapper-specific settings.

## Architecture

The two paths delegate directly to the backbone. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart LR
    accTitle: Trivial wrapper architecture
    accDescr: Training and evaluation inputs are forwarded directly to the corresponding backbone methods.
    train(["Training batch"]) --> lossCall("1 · Delegate loss")
    lossCall --> loss(["Backbone loss"])
    eval(["Evaluation batch"]) --> predictCall("2 · Delegate scoring")
    predictCall --> scores(["Backbone catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class train,eval input;
    class lossCall,predictCall backbone;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

Let $\mathcal T$ be the original training batch and $\mathcal E$ the evaluation batch. Let $L_B$ and $S_B$ denote the immediate backbone's [training loss and catalog scores](README.md#notation). The wrapper returns them unchanged:

$$
L_{\mathrm{trivial}}(\mathcal T)=L_B(\mathcal T),\qquad
S_{\mathrm{trivial}}(\mathcal E)=S_B(\mathcal E).
$$

## Implementation

The [inherited constructor](../WRAPPERS.md#constructor-inputs) takes `config`, the train `dataloader`, and `backbone`. The wrapper inherits the backbone's data, batch, and training requirements and delegates both epoch hooks.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Delegate loss | [`TrivialWrapper.calculate_loss`](../../src/wrappers/trivial.py#L15-L16) passes the original batch to [`backbone_loss`](../../src/wrappers/base.py#L74-L75). |
| 2 · Delegate scoring | [`TrivialWrapper.full_sort_predict`](../../src/wrappers/trivial.py#L18-L19) passes the original evaluation input to [`backbone_scores`](../../src/wrappers/base.py#L77-L78). |

The [delegation methods](../../src/wrappers/trivial.py#L12-L19) also expose the backbone's optional `forward` method:

```python
def forward(self, *args, **kwargs):
    return self.backbone(*args, **kwargs)

def calculate_loss(self, interaction):
    return self.backbone_loss(interaction)

def full_sort_predict(self, interaction):
    return self.backbone_scores(interaction)
```

| Method | Input -> output |
| --- | --- |
| `forward` | Backbone-specific positional and keyword arguments -> the backbone's own `forward` result. |
| `calculate_loss` | Original training tensor -> the same one-element tensor or tuple of loss components the backbone returns. |
| `full_sort_predict` | Evaluation `[users, train_mask]` -> the backbone's scores, with one row per batch user and one column per catalog item. |

## Configuration

There are no wrapper-specific settings. Compare the following run with a [matched raw run](../BASELINES.md#compare-the-same-cell). With the same seed, settings, and deterministic execution, both arms should give the same results.

```bash
./run_improved.sh --protocol static --wrapper trivial -m VBPR -d baby
```
