# `compass`: co-purchase graphs and archetype-conditioned scoring

[`CompassWrapper`](../../src/wrappers/compass.py) extends [CHASE](chase.md) with item graphs, routed scoring experts, and an item prior. It also supports [MUSE distillation](muse.md), which is off by default. It is standalone and uses no backbone user-table replacement.

## Architecture

Training excludes the user's fold from the graph; prediction uses the graph of all train users. The prior uses separate train-only statistics. See [Code mapping](#code-mapping) for the numbered stages.

```mermaid
flowchart TD
    accTitle: COMPASS architecture
    accDescr: Co-purchase filtering and evidence, routed experts, and an item prior supply the composed auxiliary score. Training uses the score in the CHASE losses and optional MUSE distillation; evaluation blends it with the backbone.
    feats(["Item modalities"]) --> tokens("Base content tokens")
    train(["Train histories and interactions"]) -.-> foldGraph("1 · Fold graph or all-train graph")
    train --> visible("Visible history for this phase")
    foldGraph -.-> encoder("2 · Filter tokens and score history")
    tokens --> encoder
    visible --> encoder
    tokens -.-> router("3 · Profiles and archetype routing")
    visible -.-> router
    foldGraph -.-> evidence("4 · Co-purchase evidence")
    visible -.-> evidence
    router -.-> experts("5 · Routed item prior and experts")
    encoder -.->|User and item vectors| experts
    train -.->|Prior counts| experts
    encoder --> compose("6 · Compose auxiliary scores")
    experts -.-> compose
    evidence -.-> compose
    compose -->|Training| objective(["7 · CHASE-style objective"])
    compose -->|Prediction| blend(["8 · CHASE prediction blend"])
    base("Backbone") -->|Backbone loss| objective
    base -.->|Distillation student| objective
    base -->|Catalog scores| blend
    weight(["Validation-selected or fixed weight"]) --> blend

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class feats,train input;
    class base backbone;
    class tokens,visible,foldGraph,encoder,router,evidence,experts,compose module;
    class objective training;
    class weight,blend prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

### Co-purchase graphs and item codes

Let $U$ and $N$ be the user and item counts. $R$ is a sparse `[U, N]` matrix whose entry $R_{ui}$ counts occurrences of item $i$ in user $u$'s last `wrapper_cop_cap` **train** interactions. Let $d_u^{\mathrm{cap}}=\sum_{j=0}^{N-1}R_{uj}$ be that capped history length, with $j$ indexing items. Users are assigned deterministically to $F$ folds (`wrapper_folds`) with IDs $f=0,\ldots,F-1$. For training graph $f$, the allowed user set $\mathcal U_f$ excludes everyone in fold $f$. The graph for validation and test uses $f=F$ and includes all train users. For items $i,j$, let $C_{ij}^{(f)}$ be the weighted co-occurrence and $\widetilde A_{ij}^{(f)}$ its diagonal-normalized weight before pruning:

$$
C_{ij}^{(f)}=\sum_{u\in\mathcal U_f}\frac{R_{ui}R_{uj}}{\log(2+d_u^{\mathrm{cap}})},\qquad
\widetilde A_{ij}^{(f)}=\frac{C_{ij}^{(f)}}{\sqrt{\max(C_{ii}^{(f)},10^{-12})\max(C_{jj}^{(f)},10^{-12})}}\quad(i\ne j).
$$

[`CooccurrenceGraphs`](../../src/wrappers/modules/copurchase.py) removes self-edges and keeps the largest up to `wrapper_cop_m` weights per row to get $A^{(f)}$. The pruned graph can be asymmetric. Its propagation matrix $\widehat A^{(f)}$ divides each row by its sum floored at $10^{-12}$; rows with no neighbors stay zero. Let $h$ be the base CHASE [content token table](chase.md#content-codes-and-history-summaries) with $N$ rows and width $d$ (`wrapper_dim`). Each of the $H$ hops (`wrapper_hops`) has its own zero-initialized, bias-free map $W_\ell$ of width $d$, acting row by row, where $\ell=1,\ldots,H$. For a batch row $b$, let $H_b$ list its visible training item occurrences and let $n_b$ count them. The filtered table $h^{(f)}$ and the co-occurrence evidence $e_{bj}$ connecting those items to candidate $j$ are:

$$
h^{(f)}=h+\sum_{\ell=1}^{H} W_\ell\left((\widehat A^{(f)})^\ell h\right),\qquad
e_{bj}=\sum_{i\in H_b} A_{ij}^{(f)}.
$$

The history encoder and candidate scorer both use $h^{(f)}$. The evidence readout uses pruned weights before row normalization. $H_b$ comes from the scorer's `wrapper_hist_len` history, which can have a different cap from the graph's history. With `wrapper_cop=0` there is no evidence branch and the filtered table is just $h$.

### Archetype router, prior, and score

The router averages each visible history in a fixed coordinate space. An item's profile concatenates the leading coordinates of each padded, unrotated principal component analysis (PCA) code, taking up to `max(1, prof_dim // number_of_modalities)` per modality. [`ArchetypeRouter`](../../src/wrappers/modules/archetypes.py) initializes $K$ learnable prototypes with spherical k-means (clustering by cosine similarity); $K$ is `wrapper_archetypes` capped by the number of users with history. For each prototype, use the cosine similarity between the prototype and the average profile, times a positive learned scale (initially 10). A softmax of the clean logits produces the dense probabilities used for balance. For scoring, add independent Gaussian noise of standard deviation `wrapper_route_noise` during training, then keep up to `wrapper_top_k` logits and softmax over those. This gives sparse probabilities $\pi_{bk}$ at prototype index $k=1,\ldots,K$, collected in the row vector $\pi_b$. A row without visible history gets zero sparse probabilities.

Let $v_b$ be the history encoder summary and $h_j^{(f)}$ the filtered token of item $j$. Let $g^{\mathrm{base}}_{bj}$ be the [CHASE score](chase.md#auxiliary-score-and-optional-user-table-replacement), computed with the filtered tokens for both history and candidates. For positive `wrapper_rank`, let $E_k^{\mathrm{user}}$ and $E_k^{\mathrm{item}}$ be the learned maps that project the summary and item token into that rank for expert $k$. The user-side maps start at zero. The resulting candidate score $g_{bj}$ is:

$$
g_{bj}=g^{\mathrm{base}}_{bj}
       +\sum_{k=1}^{K}\pi_{bk}\,\bigl\langle E_k^{\mathrm{user}}(v_b),\ E_k^{\mathrm{item}}(h_j^{(f)})\bigr\rangle.
$$

With routing off or rank zero the expert sum is omitted. With both routing and the prior enabled, let $W_{uk}$ be the cached sparse probability for user $u$ from routing their full stored scorer history without noise. Let $R_{uj}^{\mathrm{train}}$ indicate membership in the **uncapped** train interactions, and let $m_k=1+\sum_{u=0}^{U-1}W_{uk}$ be the smoothed mass of archetype $k$. The prior matrix $P$ has entries $P_{kj}=\sum_{u=0}^{U-1} W_{uk}R_{uj}^{\mathrm{train}}/m_k$. Mix its rows to get the item prior vector $p_b=\pi_b P$. In training row $b$ with user $u_b$ and positive $j_b^+$, subtract $\sum_{k=1}^{K}\pi_{bk}W_{u_b k}/m_k$ from $p_{b,j_b^+}$ only. This removes the positive's own count from that score; it does not recompute cached memberships or denominators, or cross-fit the whole prior.

Let $g_b$ and $e_b$ collect the base-plus-expert scores and graph evidence across the catalog. When the graph or routed prior is enabled, the intermediate score $s_b$ starts as $z_{\epsilon_g}(g_b)$, where $z_{\epsilon_g}$ is [catalog row standardization](README.md#notation) and $\epsilon_g$ is `wrapper_g_floor`. With the graph enabled, add $\beta\,z_{0.01}(\log(1+e_b))$ to it, using elementwise logarithms and the learned scalar $\beta$ (initialized to $0.5$). For the routed prior, the positive learned scale is $\kappa=\operatorname{softplus}(\kappa_{\mathrm{raw}})$, initialized to `wrapper_kappa`. Let $\eta_b$ be the history weight. The composed auxiliary scores $g_b^{\mathrm{out}}$ with the routed prior are:

$$
\eta_b=\frac{n_b}{n_b+\kappa},\qquad
g_b^{\mathrm{out}}=\eta_b s_b+(1-\eta_b)z_{0.01}(p_b).
$$

Without the routed prior, $g_b^{\mathrm{out}}=s_b$ when the graph is enabled. When both paths are off, $g_b^{\mathrm{out}}=g_b$ (which can still include experts).

### Training objective and prediction

Training uses the [CHASE primary and secondary views and sampled cross-entropy](chase.md#training-views-and-sampled-cross-entropy). The sampled cross-entropy $L_{\mathrm{ce}}$ uses the **composed** auxiliary scores, with CHASE's catalog standardization before gathering candidates. Its coefficient is $\lambda_{\mathrm{ce}}$ (`wrapper_ce_weight`). The [two-view loss](chase.md#two-view-contrastive-loss) $L_{\mathrm{NT\text{-}Xent}}$ and [feature prediction loss](chase.md#feature-prediction) $L_{\mathrm{MSE}}$ use CHASE's reductions and eligible rows, with weights $\lambda_{\mathrm{view}}$ (`wrapper_view_weight`) and $\lambda_{\mathrm{feat}}$ (`wrapper_feat_weight`). Both histories use their training fold's filtered tokens, but the detached feature target is the **base** token of the positive item. The secondary view detaches the whole filtered token table.

Let $L_{\mathrm{balance}}$ be the [entropy-gap penalty](chase.md#prototype-balance) applied to the mean **dense, no-noise** routing probabilities over rows with nonempty primary history. Its coefficient is $\lambda_{\mathrm{bal}}$ (`wrapper_bal_weight`). The term is enabled only with routing and positive weight, and gives zero for no eligible rows. With both the graph and routed prior off, the scorer returns a zero placeholder for the balance input: the term is constant for a nonempty eligible set and cannot train the router through balance.

Let $L_B$ be the [backbone loss](README.md#notation). If enabled, $L_{\mathrm{KD}}$ is the [MUSE distillation loss](muse.md#training-objective) with the composed scorer as the teacher, final weight $\lambda_{\mathrm{KD}}$ (`wrapper_kd_weight`), and multiplier $\rho_t$ from the MUSE warmup at training step $t$. The summed objective is:

$$
\begin{aligned}
L_{\mathrm{COMPASS}} &= L_B+\lambda_{\mathrm{ce}}L_{\mathrm{ce}}+\lambda_{\mathrm{view}}L_{\mathrm{NT\text{-}Xent}}\\
&\quad +\lambda_{\mathrm{feat}}L_{\mathrm{MSE}}+\lambda_{\mathrm{bal}}L_{\mathrm{balance}}
+\lambda_{\mathrm{KD}}\rho_t L_{\mathrm{KD}}.
\end{aligned}
$$

With the default distillation weight of zero, the backbone and scorer objectives have separate gradient paths. In evaluation the [CHASE blend](chase.md#prediction-and-blend-selection) uses the composed scorer on the all-train graph, with full stored histories and no positive subtraction. The auxiliary contribution is zero for empty histories. A nonzero validation blend changes only the deployed ranking; enabling distillation can also change the backbone's learned scores.

## Implementation

`__init__(config, dataloader, backbone)` uses the CHASE features, train matrix and histories, plus a second train history read for co-occurrence counts. It inherits CHASE's feature and user/positive batch requirements. `wrapper_user=none` is the default and required effective mode. The graphs and fold assignments are built from train data at construction; the checkpoint saves the learned router and other weights, PCA parameters and `c_val`. The prior is cached without gradients and refreshed at construction, before each training epoch, after training before blend selection, and after weights are loaded. The [load method](../../src/wrappers/compass.py#L190-L196) also rebuilds `prof_item`, the fixed PCA profile table, using the restored PCA parameters.

### Code mapping

| Diagram stage | Source and behavior |
| --- | --- |
| 1 · Fold graph or all-train graph | [`CooccurrenceGraphs.__init__`](../../src/wrappers/modules/copurchase.py#L96-L112) chooses the allowed users; [`cooc_adjacency`](../../src/wrappers/modules/copurchase.py#L66-L76) computes and prunes weights. |
| 2 · Filter tokens and score history | [`_fold_h`](../../src/wrappers/compass.py#L127-L139) accumulates hop residuals using [`_matrix` and `propagate`](../../src/wrappers/modules/copurchase.py#L122-L137); the [start of `_compose`](../../src/wrappers/compass.py#L199-L204) encodes and scores with the filtered tokens. |
| 3 · Profiles and archetype routing | [`_profile_items`](../../src/wrappers/compass.py#L147-L149) and [`history_profile`](../../src/wrappers/modules/archetypes.py#L19-L23) build profiles; [`ArchetypeRouter.forward`](../../src/wrappers/modules/archetypes.py#L53-L61) computes dense clean and sparse routing probabilities. |
| 4 · Co-purchase evidence | [`CooccurrenceGraphs.evidence`](../../src/wrappers/modules/copurchase.py#L114-L120) aggregates pruned neighbors of visible history items. |
| 5 · Routed item prior and experts | [`_refresh_prior` and `_prior`](../../src/wrappers/compass.py#L151-L176) cache and look up the prior, with positive subtraction. The [expert branch](../../src/wrappers/compass.py#L205-L211) adds routed dot products. |
| 6 · Compose auxiliary scores | [`_compose`](../../src/wrappers/compass.py#L212-L221) combines scorer, evidence and prior, with history-based shrinkage. |
| 7 · CHASE-style objective | [`calculate_loss`](../../src/wrappers/compass.py#L240-L291) groups rows by fold and adds the losses; [`balance`](../../src/wrappers/modules/archetypes.py#L63-L69) averages eligible rows' dense probabilities. |
| 8 · CHASE prediction blend | [`_user_scores`](../../src/wrappers/compass.py#L234-L238) selects the all-train graph. The inherited [`_blend` and `full_sort_predict`](../../src/wrappers/chase.py#L329-L345) combine scores. |

In [`_prior`](../../src/wrappers/compass.py#L170-L176), `self.prior` is $P$, `self.Wc` holds $W_{uk}$, and `self.inv_mass` holds the reciprocals of $m_k$. The batch size is $B$. `own` contains one positive-specific correction per batch row:

```python
def _prior(self, pi, users, pos):
    P = pi @ self.prior                                                         # [B, N]
    if pos is not None:                                                         # leave the positive out
        own = (pi * self.Wc[users] * self.inv_mass).sum(1)
        rows = torch.arange(len(pos), device=pos.device)
        P[rows, pos] = P[rows, pos] - own
    return P
```

In [`_compose`](../../src/wrappers/compass.py#L214-L220), `out` is the intermediate score $s_b$ before it becomes $g_b^{\mathrm{out}}$ when shrinkage is enabled. The Boolean `keep` mask determines $n_b$:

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
| `_compose(f, users, pos, seq, keep)` | Fold ID, batch user IDs, positive item IDs or `None`, history IDs and Boolean visibility mask -> composed catalog scores, history summaries, and dense routing probabilities (or one zero per row if routing is absent or the graph and routed prior are both off). |
| `calculate_loss` | Train user/positive rows with optional negative row -> tuple of backbone parts, scorer CE, enabled two-view and feature-prediction losses, routing balance, and optional MUSE KL, in that order. |
| `forward` / `full_sort_predict` (inherited) | Batch with users in row `0` for inspection, or evaluation `[users, train_mask]` -> a pair of catalog score matrices or the deployed catalog scores. The scorer uses graph index `folds`, which includes all train users. |
| `pre_epoch_processing()` | No batch -> runs the inherited hook and recomputes prior statistics if enabled. |

## Configuration

The [CHASE settings](chase.md#configuration) apply to the history encoder, loss and blend, with the user path off. The [MUSE distillation settings](muse.md#configuration) apply when `kd_weight` is positive. Pass these additions or overrides as `--cfg wrapper_<key>=VALUE`:

| Group | Settings and defaults | Meaning |
| --- | --- | --- |
| Graph | `cop=1`, `folds=4`, `cop_m=32`, `cop_cap=50`, `hops=2` | Graph switch, number of user folds, maximum neighbors per item, graph history cap, and propagation hops. |
| Routing | `route=1`, `archetypes=64`, `top_k=8`, `route_noise=0.5`, `prof_dim=256`, `rank=4`, `bal_weight=0.01` | Router switch, prototype cap, number of active weights, training noise scale, profile-width budget, expert rank, and routing balance weight. |
| Prior and shrinkage | `prior=1`, `kappa=1` | Enable the prior when routing is on, and initialize the learned shrinkage scale. |
| Backbone coupling | `user=none`, `kd_weight=0` | User-table replacement is disabled; the inherited distillation warmup defaults to 100 steps if distillation is enabled. |

Use `cop=0 route=0` for the base CHASE-style scorer without these additions. `rank=0` disables expert residuals without disabling the router. With both the graph path and routed prior off, `_compose` returns raw scores and a zero routing placeholder; in this branch the balance term does not train the router.

```bash
./run_improved.sh --protocol static --wrapper compass -m VBPR -d baby --cfg wrapper_folds=4
```
