# `adapter`: low-rank feature residual

[`FeatureAdapterWrapper`](../../src/wrappers/adapter.py) sends trainable item features into the backbone before computing its ordinary loss or scores. It can be stacked.

## Formulation

For each present modality $m$, let $X_m\in\mathbb R^{N\times D_m}$ be the backbone's effective feature table when the wrapper is built. The adapter keeps item order and width:

$$
X'_m = X_m + \alpha_m W_{m,2}\!\left(W_{m,1}\operatorname{LN}(X_m)\right),
\qquad
\alpha_m=\frac{1}{N}\sum_{j=0}^{N-1}\operatorname{std}(X_{m,j:}).
$$

Here the linear maps act row-wise, with $W_{m,1}:D_m\to r$ and $W_{m,2}:r\to D_m$ and no biases. Layer normalization is per item row. With `wrapper_rank=0` the first map is identity and the second is dense. $W_{m,2}$ starts at zero, so $X'_m=X_m$ at construction. The objective and scoring rule are the backbone's with $X'$ installed: $L_B(X; X')$ for training batch $X$ and $S_B(E; X')$ for eval batch $E$.

## Implementation

`__init__(config, dataloader, backbone)` snapshots the present modality tensors from `backbone.modal_features`. The wrapper uses the training loader through the backbone; its own transform takes catalog features. It stores those tensors as fixed, non-persistent buffers in [`FeatureInjector`](../../src/wrappers/modules/injector.py). The feature path in [`FeatureInjector.forward`](../../src/wrappers/modules/injector.py#L49-L55) is:

```python
x = self.raw(k)
c = cond if cond is not None else F.layer_norm(x, x.shape[-1:])
out[k] = x + self.maps[k](c)
```

For `adapter`, `cond` is `None`; each `self.maps[k]` is a [`ZeroInitResidual`](../../src/wrappers/modules/injector.py#L8-L24) that includes the scale $\alpha_m$. `FeatureAdapterWrapper._push()` installs these tensors via `backbone.set_modal_features` before the two trainer calls.

| Method | Input -> output or effect |
| --- | --- |
| `forward()` | Stored feature buffers and learned maps -> a dict of present modality keys (`v`/`t`) with `[N, D_m]` tensors. |
| `calculate_loss(interaction)` | Original training batch -> the backbone's scalar or tuple after installing the features. Gradients to the adapter come through this loss. |
| `full_sort_predict(interaction)` | `[users, train_mask]` -> the backbone's `[B, N]` scores after installing the features. |
| `pre_epoch_processing()` | No batch -> refreshes supported feature graphs at the configured interval with gradients off, then runs the backbone hook. |

With the default interval, the first refresh is before epoch 6. Checkpoints store the active feature graph and the refresh epoch, so reloading does not change a graph that was last built several epochs earlier. Legacy checkpoints without graph state rebuild it on load if refreshes are enabled. This uses [the backbone graph hook](../WRAPPERS.md#read-or-change-backbone-inputs) without writing to its raw-feature disk cache. Use a backbone whose loss depends on live input features (for example, [VBPR](../../src/models/vbpr.py#L42-L48)). The adapter skips ItemKNNCBF because its closed-form loss cannot train a feature map.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_rank` | `64` | Hidden rank per modality; `0` uses one dense map. |
| `wrapper_graph_refresh` | `5` | Refresh interval in epochs; `0` disables wrapper refreshes. |

```bash
./run_improved.sh --wrapper adapter -m VBPR -d baby --cfg wrapper_rank=32
```
