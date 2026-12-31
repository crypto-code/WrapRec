# `companion_filter`: excess companion-pair filtering

[`CompanionFilter`](../../src/wrappers/companion_filter.py) asks which predecessor items tend to be chosen **together by the same user** before a particular successor. It subtracts a cross-user pairing expectation, then applies the resulting item-specific operator to the successor's content features.

## Architecture

```mermaid
flowchart TD
    accTitle: Excess companion-pair filtering
    accDescr: Observed predecessor pairs and cross-user pairs define the difference operator. Its powers act on the successor's features before a learned residual is added.
    history(["Earlier reference sequences"]) --> windows("1 · Collect pairs by successor")
    windows --> observed("2 · Same-user pairs")
    windows --> expected("2 · Cross-user expectation")
    observed --> powers("3 · Apply successive operator powers")
    expected --> powers
    features(["Original item features"]) --> powers
    powers --> residual("4 · Learn weights and add to original rows")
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
    class windows,observed,expected,powers,residual module;
    class base backbone;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

Use distinct consecutive triples $(j,k,i)$ where $i$ is the successor. Keep the latest eligible pair for each reference user and successor. The two predecessors are treated symmetrically. Features are centered on the mean of reference-visible items and normalized to unit length with a $10^{-12}$ denominator floor; denote the resulting row as a column vector $y_i$.

For a successor with $n\ge2$ eligible users, let $a_u=y_j$, $b_u=y_k$, $m_u=(a_u+b_u)/2$ and $s=\sum_u m_u$. The observed and expected operators are

$$
Q_i=\frac{1}{2n}\sum_u(a_ub_u^\top+b_ua_u^\top),\qquad
Q_i^0=\frac{ss^\top-\sum_u m_um_u^\top}{n(n-1)}.
$$

$Q_i^0$ draws one companion from each of two distinct reference users for the same successor. It does not condition on exposure or length of history. For $C_i=Q_i-Q_i^0$, the wrapper caches $r_{i,l}=C_i^l y_i$ and returns

$$x'_i=x_i+\sum_{l=1}^L\alpha_{m,l}r_{i,l}.$$

All $L$ coefficients for modality $m$ start at zero. Successors with fewer than two users have zero cached responses. The correction can amplify or attenuate directions; it is not constrained to denoise.

## Code mapping

| Stage | Source and behavior |
| --- | --- |
| 1-2 · Pairing | [`CompanionFilter.fit_evidence`](../../src/wrappers/companion_filter.py) collects the user-successor pairs and normalizes the reference content. |
| 3 · Operator powers | `excess_action` uses dot products and weighted sums rather than materializing a feature-by-feature matrix for each item. With $S$ retained pairs and feature width $D$, preprocessing is $O(LSD)$ plus allocation, with $O(LND)$ cached values. |
| 4 · Apply | `correction` weights the cached responses. The [shared input wrapper](README.md#shared-input-wrapper-contract) adds them before the backbone's native training and scoring calls. |

## Configuration

`wrapper_order=2` sets the maximum operator power (minimum 1). `wrapper_history=24` caps the reference sequence length. To isolate same-user pairing from general higher-order itemset effects, compare with re-paired predecessor endpoints, the observed operator alone and an order-one filter. [HOSLIM](https://doi.org/10.1007/978-3-319-06605-9_4) is related work on using higher-order itemsets.

```bash
./run_improved.sh --wrapper companion_filter -m FREEDOM -d baby --run-group companion-study --cfg wrapper_order=2
```
