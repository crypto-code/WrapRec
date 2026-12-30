# `adapter`: low-rank feature residual

[`FeatureAdapterWrapper`](../../src/wrappers/adapter.py) sends trainable item features into the backbone before computing its ordinary loss or scores. It can be stacked.

## Architecture

The learned features feed both trainer calls. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: Feature adapter architecture
    accDescr: The backbone receives a learned feature residual for both training and prediction; compatible feature graphs can be refreshed periodically.
    features(["Frozen features"]) --> residual("1 · Map normalized features")
    features --> addition("2 · Add residual")
    residual --> addition
    addition --> install("3 · Install adapted features")
    install --> base("Backbone")
    install -.-> refresh("4 · Refresh feature graph")
    refresh -.-> base
    base -->|Training| loss(["Backbone loss"])
    base -->|Prediction| scores(["Backbone catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class features input;
    class base backbone;
    class residual,addition,install,refresh module;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

For modality $m$, let $X_m$ be the backbone's effective feature table at construction, with $N$ item rows and $D_m$ columns. Its item-$j$ vector is $x_{m,j}$. The adapter freezes this input and learns a residual. For positive rank $r$ (`wrapper_rank`), $W_{m,1}:\mathbb R^{D_m}\to\mathbb R^r$ and $W_{m,2}:\mathbb R^r\to\mathbb R^{D_m}$ are two bias-free maps. $\operatorname{LN}$ is layer normalization over the features of one item, with no learned gain or bias. Let $\operatorname{std}$ be the sample standard deviation over a row's features and $\alpha_m$ its mean across item rows. The adapted item vector $x'_{m,j}$ is:

$$
\alpha_m=\frac{1}{N}\sum_{j=0}^{N-1}\operatorname{std}(x_{m,j}),\qquad
x'_{m,j}=x_{m,j}+\alpha_m W_{m,2}\!\left(W_{m,1}(\operatorname{LN}(x_{m,j}))\right).
$$

The sample standard deviation assumes $D_m>1$. At rank zero the first map is the identity and the second is one dense map from width $D_m$ to width $D_m$. The second map starts at zero, so the adapted table $X'_m$ initially equals $X_m$. The wrapper installs the adapted tables, then computes the backbone's usual loss $L_B$ or scores $S_B$ ([notation](README.md#notation)). There is no adapter-specific loss term; gradients reach the residual maps through $L_B$.

## Implementation

`__init__(config, dataloader, backbone)` snapshots the present modality tensors from `backbone.modal_features` as fixed, non-persistent buffers in [`FeatureInjector`](../../src/wrappers/modules/injector.py). If the backbone uses a [modality embedding table](../../src/common/abstract_recommender.py#L200-L220), the live adapted tensor replaces the original table's weight in the feature path. The wrapper uses the training loader through the backbone; its own transform reads catalog features.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Map normalized features | [`FeatureInjector.__init__`](../../src/wrappers/modules/injector.py#L35-L44) sets the scale; [`FeatureInjector.forward`](../../src/wrappers/modules/injector.py#L49-L55) normalizes each row; [`ZeroInitResidual`](../../src/wrappers/modules/injector.py#L11-L24) applies the two maps. |
| 2 · Add residual | [`FeatureInjector.forward`](../../src/wrappers/modules/injector.py#L49-L55) adds the scaled residual to the frozen feature table. |
| 3 · Install adapted features | [`_push`](../../src/wrappers/adapter.py#L43-L44) installs the adapted features before [`calculate_loss` or `full_sort_predict`](../../src/wrappers/adapter.py#L58-L64). |
| 4 · Refresh feature graph | [`_refresh_graphs` and `pre_epoch_processing`](../../src/wrappers/adapter.py#L46-L56) rebuild graphs on schedule with gradients off. |

The feature addition in [`FeatureInjector.forward`](../../src/wrappers/modules/injector.py#L49-L55) is:

```python
x = self.raw(k)
c = cond if cond is not None else F.layer_norm(x, x.shape[-1:])
out[k] = x + self.maps[k](c)
```

For `adapter`, `cond` is `None`, `x` is the input table, and `c` is its layer-normalized version. Each `self.maps[k]` is a [`ZeroInitResidual`](../../src/wrappers/modules/injector.py#L8-L24): `self.A` and `self.B` implement the first and second linear maps, and `self.scale` is $\alpha_m$, computed from the frozen input in the [injector constructor](../../src/wrappers/modules/injector.py#L35-L44). [`_push`](../../src/wrappers/adapter.py#L39-L50) installs the outputs before [loss or prediction](../../src/wrappers/adapter.py#L58-L64) and reuses the transform across no-gradient evaluation batches. In the method table, $B$ is the batch size.

```python
def forward(self, inp):
    return self.scale * self.B(self.A(inp))
```

| Method | Input -> output or effect |
| --- | --- |
| `forward()` | Stored feature buffers and learned maps -> a dict of present modality keys (`v`/`t`) with `[N, D_m]` tensors. |
| `calculate_loss(interaction)` | Original training batch -> the backbone's scalar or tuple after installing the features. Gradients to the adapter come through this loss. |
| `full_sort_predict(interaction)` | `[users, train_mask]` -> the backbone's `[B, N]` scores after installing the features. |
| `pre_epoch_processing()` | No batch -> refreshes supported feature graphs at the configured interval with gradients off, then runs the backbone hook. |

With the default interval, the first refresh is before epoch 6. Checkpoints store learned maps, active feature graph state when exposed, and the epoch counter. Legacy checkpoints without graph state rebuild it on load if refreshes are enabled. This uses [the backbone graph hook](../WRAPPERS.md#read-or-change-backbone-inputs) without writing to its raw-feature disk cache. The adapter requires at least one backbone modality and rejects a non-gradient backbone such as ItemKNNCBF. The loss must consume live input features (as in [VBPR](../../src/models/vbpr.py#L42-L48)) for the adapter to learn.

## Configuration

| Key | Default | Meaning |
| --- | --- | --- |
| `wrapper_rank` | `64` | Hidden rank per modality; `0` uses one dense map. |
| `wrapper_graph_refresh` | `5` | Refresh interval in epochs; `0` disables wrapper refreshes. |

```bash
./run_improved.sh --protocol static --wrapper adapter -m VBPR -d baby --cfg wrapper_rank=32
```
