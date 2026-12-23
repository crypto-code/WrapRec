# `compass`: co-purchase graphs and archetype-conditioned scoring

[`CompassWrapper`](../../src/wrappers/compass.py) extends [MUSE](muse.md) and [CHASE](chase.md) with item graphs, routed scoring experts, and an item prior. It is standalone. It uses `wrapper_user=none` and turns off distillation by default.

## Formulation

### Co-purchase graphs and item codes

Use capped train histories to construct $R\in\mathbb R^{U\times N}$, whose entries are counts of user/item occurrences (binary for histories without repeats). During training, a user of fold $f$ sees the graph built from users **outside** that fold; validation/test use a graph of all train users. [`CooccurrenceGraphs`](../../src/wrappers/modules/copurchase.py) builds weights for items $i,j$ as

$$
C_{ij}^{(f)}=\sum_{u\notin f}\frac{R_{ui}R_{uj}}{\log(2+\sum_l R_{ul})},\qquad
A_{ij}^{(f)}=\frac{C_{ij}^{(f)}}{\sqrt{C_{ii}^{(f)} C_{jj}^{(f)}}}\quad(i\ne j).
$$

The code floors the diagonal in the normalization, zeros self edges, and retains up to `cop_m` entries of each row. With row-normalized $\widehat{A}^{(f)}$, base item tokens $h$, and `hops` $H$, the item code and direct evidence readout are

$$
h^{(f)}=h+\sum_{l=1}^{H} W_l\left((\widehat{A}^{(f)})^l h\right),\qquad
e_{uj}=\sum_{i\;\mathrm{visible\ to}\;u} A_{ij}^{(f)}.
$$

The linear maps act per item row and start at zero. The history encoder and candidate scorer both use $h^{(f)}$. The evidence readout uses the original pruned edge weights, before row normalization.

### Archetype router, prior, and score

Average each user's visible items in a fixed PCA content space. [`ArchetypeRouter`](../../src/wrappers/modules/archetypes.py) compares that profile to learnable prototypes initialized with spherical K-means. A scaled cosine score (with added Gaussian noise only during training) selects top-$k$ prototypes, and a softmax over those entries gives mixture $\pi_u$. With routing and positive expert rank, low-rank expert projections $U_k,V_k$ augment the CHASE score:

$$
g_{uj}=g_{\mathrm{CHASE}}\bigl(u,j;h^{(f)}\bigr)
       +\sum_k\pi_{uk}\,\langle z_u U_k,\; h^{(f)}_j V_k\rangle ,
$$

where $z_u$ is the history encoder output. The routed prior is estimated from full training data: let $W_{uk}$ be the cached membership from routing each user's full stored train history and $R^{\mathrm{train}}$ the binary membership matrix of the uncapped train interactions. The prior matrix is $P_{kj}=\sum_u W_{uk}R_{uj}^{\mathrm{train}}/(1+\sum_u W_{uk})$. Mix its rows using $\pi_u$ to get $p_u=\pi_u P$. On the training positive column $i^+$, subtract $\sum_k\pi_{uk}W_{uk}/(1+\sum_v W_{vk})$ from $p_{u,i^+}$. The co-purchase graphs are cross-fitted over users; the prior instead uses this positive-specific subtraction.

When either the graph path or the routed prior is enabled, the scorer standardizes $g_u$ with `g_floor` and, with the graph path on, adds $\beta\,z_{0.01}(\log(1+e_u))$. Denote this score by $b_u$. With a routed prior it then applies evidence-based shrinkage:

$$
a_u=\frac{n_u}{n_u+\operatorname{softplus}(\kappa_{\mathrm{raw}})},\qquad
g^{\mathrm{out}}_u=a_u b_u + (1-a_u) z_{0.01}(p_u),
$$

where $n_u$ is the visible history count and the prior includes the positive correction during training. Without the prior, use $b_u$; when both graph and prior paths are off, use raw $g_u$. CHASE's [validation-selected blend](chase.md#implementation) combines the resulting scorer with the backbone at evaluation.

## Implementation

`__init__(config, dataloader, backbone)` uses the CHASE modality tables, train matrix and histories, plus a second history read capped at `cop_cap` for co-occurrence counts when `cop` is enabled. The fixed item coordinates (`prof_item`) for routing come from the PCA coordinates of the present modalities. The graph modules, fold assignments and prior are rebuilt from the available training data. The [epoch hooks and load method](../../src/wrappers/compass.py#L178-L196) refresh the prior before training, before validation blend selection, and after weights have been loaded.

[`_fold_h`](../../src/wrappers/compass.py#L127-L139) implements the multi-hop filter by applying `graphs.propagate(f, x)` once per hop and adding `lin(x)` to `out`. During training [`_by_fold`](../../src/wrappers/compass.py#L223-L232) groups batch rows by user fold for scoring and then restores their original order. In [`_compose`](../../src/wrappers/compass.py#L199-L221), `out` corresponds to $b_u$, `self.cop_beta` to $\beta$, and `keep` counts visible items:

```python
out = rowz(g, floor=self.g_floor)
if self.use_cop:
    out = out + self.cop_beta * rowz(torch.log1p(self.graphs.evidence(f, seq, keep)), floor=1e-2)
if self.use_route and self.use_prior:
    n = keep.sum(1, keepdim=True).float()
    a = n / (n + F.softplus(self.kappa_raw))
    out = a * out + (1.0 - a) * rowz(self._prior(pi, users, pos), floor=1e-2)
```

| Method | Input -> output or effect |
| --- | --- |
| `_compose(f, users, pos, seq, keep)` | Fold ID, batch user IDs, positive item IDs or `None`, history IDs `[B, L]` and a Boolean visibility mask -> scorer `[B, N]`, history vectors `[B, d]`, and routing probabilities `[B, K]` (or a zero placeholder `[B, 1]` for the early raw-score path or absent router). |
| `calculate_loss` | Train user/positive rows with optional negative row -> tuple of backbone parts, scorer CE, enabled two-view and feature-prediction losses, routing balance, and optional MUSE KL. The CE uses the [CHASE candidate and masking rule](chase.md#training-and-prediction). |
| `forward` / `full_sort_predict` (inherited) | Batch with users in row `0` for inspection, or evaluation `[users, train_mask]` -> score pair or blended `[B, N]` scores. The scorer uses graph index `folds`, which includes all train users. |
| `pre_epoch_processing()` | No batch -> runs the inherited hook and recomputes prior statistics if enabled. |

## Configuration

The [CHASE settings](chase.md#configuration) apply to the history encoder, loss and blend, with the user path off. The [MUSE distillation settings](muse.md#configuration) apply when `kd_weight` is positive. Pass these additions or overrides as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults |
| --- | --- |
| Graph | `cop=1`, `folds=4`, `cop_m=32`, `cop_cap=50`, `hops=2` |
| Routing | `route=1`, `archetypes=64`, `top_k=8`, `route_noise=0.5`, `prof_dim=256`, `rank=4`, `bal_weight=0.01` |
| Prior and shrinkage | `prior=1`, `kappa=1` |
| Backbone coupling | `user=none`, `kd_weight=0` |

Use `cop=0 route=0` for the base CHASE-style scorer without these additions. `rank=0` disables expert residuals without disabling the router. With both the graph path and routed prior off, `_compose` returns raw scores and a zero routing placeholder; in this branch the balance term does not train the router.

```bash
./run_improved.sh --wrapper compass -m VBPR -d baby --cfg wrapper_folds=4
```
