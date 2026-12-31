# `homology_closure`: collaborative homology closure

[`HomologyClosure`](../../src/wrappers/homology_closure.py) learns an item-feature correction from **missing three-item combinations**. Three items can occur together in pairs without ever sharing a window. The wrapper distinguishes gaps that other observed triples already explain from gaps that would add genuinely new information about the local topology.

## Architecture

```mermaid
flowchart TD
    accTitle: Collaborative homology closure
    accDescr: Reference windows define observed triangle boundaries. Missing triangles are divided by whether their boundaries would increase rank, and the contrast supplies the feature correction.
    history(["Earlier reference sequences"]) --> windows("1 · Collect distinct three-item windows")
    windows --> basis("2 · Build a local boundary basis")
    basis --> gaps("3 · Classify missing triangles")
    gaps --> contrast("4 · Contrast companion feature products")
    features(["Original item features"]) --> contrast
    contrast --> residual("5 · Scale and add to original rows")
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
    class windows,basis,gaps,contrast,residual module;
    class base backbone;
    class loss training;
    class scores prediction;
    linkStyle default stroke:#8190A7,stroke-width:1.5px;
```

## Formulation

Each consecutive window of three distinct reference items defines an unordered face; duplicate faces count once. An edge exists if it occurs in a face. Around anchor $i$, keep the $b$ neighbors with the most distinct incident faces, breaking ties by item ID. The local boundary matrix $B_2$ has one column for each witnessed face contained in this neighborhood, including faces that do not contain $i$.

For an unwitnessed triangle $t=(i,j,k)$ whose edges all exist, compute

$$
q_t=\operatorname{rank}_{\mathbb F_2}[B_2\mid\partial t]-\operatorname{rank}_{\mathbb F_2} B_2.
$$

An empty remainder means $q_t=0$: existing faces already fill its boundary. If $q_t=1$, adding that face alone would remove a local first-homology class. Candidates are tested independently against the same witnessed basis; several may remove the same class.

In modality $m$, let $y_j=x_j/\max(\lVert x_j\rVert_2,10^{-12})$. If $G_q(i)$ lists the companion pairs for anchor $i$ with indicator $q$, the correction is

$$
\Delta_i=\operatorname{mean}_{(j,k)\in G_1(i)}(y_j\odot y_k)-\operatorname{mean}_{(j,k)\in G_0(i)}(y_j\odot y_k),
\qquad x'_i=x_i+\theta_m\Delta_i.
$$

If either group is empty, use $\Delta_i=0$. The backbone loss learns the single signed gain $\theta_m$ per modality, initially zero.

## Code mapping

| Stage | Source and behavior |
| --- | --- |
| 1-3 · Windows and closure | [`closure_groups`](../../src/wrappers/homology_closure.py) builds neighborhoods and enumerates gaps. `reduce_boundary` uses symmetric set difference for binary elimination. |
| 4 · Contrast | `HomologyClosure.fit_evidence` caches one displacement per item and modality. A cap of $b$ neighbors permits at most $b(b-1)/2$ gap tests per anchor; sparse elimination cost depends on boundary fill-in. |
| 5 · Apply | The [shared input wrapper](README.md#shared-input-wrapper-contract) installs the corrected feature tables for native training and prediction. |

## Configuration

`wrapper_neighbors=24` (minimum 3) caps the neighborhood; `wrapper_history=24` caps each reference user's history. A hole in a small neighborhood may be filled outside it. Report how many anchors support both groups, and compare against unclassified or shuffled gaps before attributing a benefit to the rank test. [Simplicial closure](https://doi.org/10.1073/pnas.1800683115) provides related background.

```bash
./run_improved.sh --wrapper homology_closure -m FREEDOM -d baby --run-group closure-study --cfg wrapper_neighbors=24
```
