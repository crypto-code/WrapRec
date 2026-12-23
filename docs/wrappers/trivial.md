# `trivial`: pass-through control

[`TrivialWrapper`](../../src/wrappers/trivial.py) tests the wrapper plumbing without adding parameters or changing the recommender. It can be stacked and has no wrapper-specific settings.

## Formulation

For a training batch $X$ and evaluation batch $E$, the loss and scores pass through unchanged:

$$
L_{\mathrm{trivial}}(X)=L_B(X),\qquad
S_{\mathrm{trivial}}(E)=S_B(E)\in\mathbb{R}^{B\times N}.
$$

## Implementation

The [inherited constructor](../WRAPPERS.md#constructor-inputs) takes `config`, the train `dataloader`, and `backbone`. The wrapper uses the backbone's interfaces directly and requires no additional feature tables or data. Its [three methods](../../src/wrappers/trivial.py#L12-L19) implement the identity above:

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
| `full_sort_predict` | Evaluation `[users, train_mask]` -> the backbone's `[B, N]` scores. |

Use `./run_improved.sh --wrapper trivial -m VBPR -d baby` against a [matched raw run](../BASELINES.md#compare-the-same-cell). Under matching seeds, settings, and deterministic execution, these two arms should give the same results. This wrapper inherits the backbone's batch and training requirements.
