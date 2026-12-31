# `replicated_scattering`: replicated collaborative scattering

[`ReplicatedScattering`](../../src/wrappers/replicated_scattering.py) looks for multiscale variation in item content that recurs in two disjoint groups of consumers. Each group is compared with rewired graphs that retain how often each item appears in its windows.

## Architecture

```mermaid
flowchart TD
    accTitle: Replicated collaborative scattering
    accDescr: Two groups supply independent window graphs. Second-order scattering is centered on the rewired graphs, then the two centered responses are multiplied.
    history(["Earlier reference users"]) --> halfA("1 · Audience A windows")
    history --> halfB("1 · Audience B windows")
    features(["Original item features"]) --> codes("2 · Fit shared PCA coordinates")
    halfA --> scatterA("3 · Scatter and subtract A null")
    halfB --> scatterB("3 · Scatter and subtract B null")
    codes --> scatterA
    codes --> scatterB
    scatterA --> product("4 · Multiply matching paths")
    scatterB --> product
    product --> residual("5 · Lift and add to original rows")
    features --> residual
    residual --> base("Multimodal backbone")
    base --> loss(["Backbone training loss"])
    base --> scores(["Next-item catalog scores"])

    classDef input fill:#F1F5F9,stroke:#8494AA,color:#172338;
    classDef backbone fill:#E8F1FF,stroke:#5077B3,color:#172338;
    classDef module fill:#F1EAFE,stroke:#8C6BB1,color:#291D42;
    classDef training fill:#FFF3DB,stroke:#A4722D,color:#33250F;
    classDef prediction fill:#E4F5EA,stroke:#488066,color:#163124;
    class history,features input;
    class halfA,halfB,codes,scatterA,scatterB,product,residual module;
    class base backbone;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

Randomly split reference users into two halves. In each half $h$, the binary matrix $R_h$ records which three distinct items occur in each consecutive window. Repeated windows count separately. Fit PCA per modality on reference-visible item rows, and use the same scaled PCA coordinates $Z$ in both halves. Non-reference rows start at zero in $Z$.

Let $D_h$ be the diagonal of item degrees. Apply sparse lazy diffusion $P_h=(I+D_h^{-1}R_h^\top R_h/3)/2$, using identity rows for isolated items. For scales $0\le j<k<J$, use

$$
\Psi_{h,j}=P_h^{2^j}-P_h^{2^{j+1}},\qquad
S^h_{jk}=P_h^{2^J}\left|\Psi_{h,k}\left|\Psi_{h,j}Z\right|\right|.
$$

The second filter acts on the magnitude of the first response. In each half, independently rewire the observed windows by swapping endpoints, preserving item counts and window size and rejecting duplicate items in a window. Subtract the mean surrogate coefficients to get $C^h_{jk}$. Concatenate $C^a_{jk}\odot C^b_{jk}$ over paths into $F$; items unsupported in either half have zero rows. Positive products can reflect joint deficits as well as excesses.

With PCA directions $V$ and projected RMS $s$, learn a per-modality lift and add $sFABV^\top$ to the original features. The bias-free final factor $B$ starts at zero. Rank zero uses a single zero-initialized dense map.

## Code mapping

| Stage | Source and behavior |
| --- | --- |
| 1-2 · Windows and coordinates | [`ReplicatedScattering.fit_evidence`](../../src/wrappers/replicated_scattering.py) constructs both halves and fits a single seeded randomized PCA per modality. |
| 3-4 · Fixed evidence | `incidence`, `rewire` and `scatter` compute second-order paths, center against the rewired windows and multiply. With $E$ incidences and $d$ coordinates, diffusion takes up to $O((M+1)J^2 2^J(E+N)d)$ operations for $M$ surrogates. |
| 5 · Apply | `correction` applies [`ZeroInitResidual`](../../src/wrappers/modules/injector.py) to the cached table and projects back. The [input wrapper](README.md#shared-input-wrapper-contract) installs the result; the checkpoint retains the fixed lift and evidence. |

## Configuration

| Setting | Default |
| --- | ---: |
| `wrapper_levels` (2-6) | 3 |
| `wrapper_surrogates` per half | 4 |
| `wrapper_split_seed` | 0 |
| `wrapper_pca_dim` (per modality) | 32 |
| `wrapper_lift_rank` (0 for dense) | 16 |
| `wrapper_history` | 24 |

The underlying [diffusion scattering transform](https://arxiv.org/abs/1806.08829) is established. To test whether replication matters, compare against pooled scattering and shuffle audience-B rows within matched degree groups.

```bash
./run_improved.sh --wrapper replicated_scattering -m FREEDOM -d baby --run-group scattering-study --cfg wrapper_levels=3
```
