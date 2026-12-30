# Built-in wrapper implementations

Use these guides to pick an existing wrapper or find a pattern for [your own wrapper](../CONTRIBUTING.md). Each guide shows its training and prediction paths, defines its objective and scores, and links to the implementation. All wrappers share the same [constructor and trainer contract](../WRAPPERS.md#contract).

| Wrapper | What changes | May stack? |
| --- | --- | --- |
| [`trivial`](trivial.md) | Nothing; a pass-through parity control. | Yes |
| [`adapter`](adapter.md) | Item feature inputs via a low-rank residual map. | Yes |
| [`fusion`](fusion.md) | Scoring via a separately trained content head. | Yes |
| [`distill`](distill.md) | The training objective: a content-head loss and distillation into the backbone. Prediction uses backbone scores. | Yes |
| [`roar`](roar.md) | Feature inputs, user tables, the objective, and residual scoring. | No |
| [`chase`](chase.md) | A content-history scorer trained on sampled candidates and blended on validation, with optional user-table replacement. | No |
| [`muse`](muse.md) | CHASE plus score distillation on non-train candidates. | No |
| [`compass`](compass.md) | CHASE-style scoring with co-purchase graphs, archetype experts and an empirical item prior. | No |
| [`homology_closure`](homology_closure.md) | Contrasts missing triples according to whether their boundaries are already explained by observed windows. | No |
| [`companion_filter`](companion_filter.md) | Filters content using excess pairing of the two items preceding an anchor. | No |
| [`replicated_scattering`](replicated_scattering.md) | Uses multiscale evidence replicated across two disjoint audiences above degree-preserving nulls. | No |
| [`preference_tomography`](preference_tomography.md) | Estimates a robust content correction from consumers' earlier preference projections. | No |

The last four wrappers run with [MMSeq in the default sequential protocol](../SEQUENTIAL.md). `trivial` and `adapter` support both protocols. Use `--protocol static` for `fusion`, `distill`, `roar`, `chase`, `muse` and `compass`.

### Shared sequential wrapper contract

The [sequential loader](../../src/utils/sequential.py) supplies bounded user histories from the first time period of the interaction file. The [shared input wrapper](../../src/wrappers/_feature_base.py) computes fixed evidence for each modality from those histories. The raw feature rows stay fixed; the wrapper learns a zero-initialized correction and adds it before MMSeq's modality projection. Rows without evidence keep their original features. An arm with no nonzero evidence is skipped and logs its coverage.

`calculate_loss` takes a `[B, L+2]` tensor (padded prefix, positive, negative), then computes the backbone's pairwise loss with the corrected inputs. `full_sort_predict` takes only the `[B, L]` prefix and returns `[B, N]` catalog scores for the evaluator. Training projects only the items requested by the batch. There is no auxiliary loss, score blending or validation gate. Checkpoint reload rebuilds the reference evidence from the same inputs; `replicated_scattering` also stores its fitted coordinates' lift and evidence to preserve the learned map's basis.

## Notation

| Symbol | Meaning |
| --- | --- |
| $U$, $N$, $B$ | Number of users, number of catalog items, and number of rows in the current batch. |
| $b$, $u_b$, $j$ | Batch row $b=0,\ldots,B-1$, its user ID $u_b$, and item ID $j=0,\ldots,N-1$. The same user can appear in multiple training rows. A sum over $b$ counts each row separately. |
| $j_b^+$, $j_b^-$ | Positive and negative item IDs of training row $b$, when the batch supplies them. The guides specify when a wrapper draws its own negative candidate. |
| $X_m$, $D_m$, $x_{m,j}$ | For present modality $m$ (`v` for image, `t` for text), $X_m$ is the feature table of shape `[N, D_m]`, $D_m$ is its width, and $x_{m,j}$ is its item-$j$ feature vector. |
| $S_B$, $S_{B,b}$, $L_B$ | Scores from the immediate backbone (possibly another wrapper), its catalog score vector at batch row $b$, and its training loss. Here the subscript $B$ labels the backbone. For a tuple of losses, $L_B$ is the sum; wrappers can return the separate components for logging. |
| $g$, $g_b$, $g_{bj}$ | Auxiliary scorer's catalog matrix, its row-$b$ vector, and that row's score for item $j$. Both $S_B$ and $g$ have shape `[B, N]` before masking. |

Let $s$ denote a vector of scores for one batch row. For a positive standard deviation floor $\epsilon$, [`rowz`](../../src/wrappers/modules/common.py#L9-L19) standardizes the vector across the **full catalog**:

$$
z_\epsilon(s)=\frac{s-\operatorname{mean}(s)}{\max(\operatorname{std}(s),\epsilon)},
\qquad z(s)=z_{10^{-6}}(s).
$$

Here $\operatorname{std}$ is the sample standard deviation. The guides state when the mean and standard deviation are detached from the gradient computation. For vectors $x$ and $y$, $\langle x,y\rangle$ is their dot product and $\lVert x\rVert_2$ is the Euclidean norm. $\operatorname{norm}_2(x)=x/\max(\lVert x\rVert_2,10^{-12})$ is PyTorch's default `F.normalize`. For any value $x$, $\operatorname{stopgrad}(x)$ returns the same value with no gradient to its input.

The scalar functions are $\operatorname{softplus}(x)=\log(1+\exp x)$ and $\operatorname{sigmoid}(x)=1/(1+\exp(-x))$, with $\log$ the natural logarithm unless a base is shown. For a vector $a$ of scores before softmax (logits), slot $\ell$ gets softmax probability $\exp(a_\ell)/\sum_k\exp(a_k)$, where $k$ ranges over the same slots. With target slot $y$, cross-entropy (CE) is $\operatorname{CE}(a,y)=-a_y+\log\sum_\ell \exp(a_\ell)$. Applied to a batch, CE is averaged over rows unless a guide specifies another reduction.

## Tensor and run conventions

All method tables use `torch.long` IDs and Boolean masks unless stated otherwise. Feature tables, loss components and scores are floating tensors (normally FP32) on the [selected device](../DEVICES.md); each loss component holds one value (`[]` or `[1]`). The **static** evaluator passes `users: torch.long [B]` and `train_mask: torch.long [2, M]` for the $M$ seen user-item pairs to exclude. The **sequential** evaluator ranks only the pre-validation catalog and allows repeats. Catalog scores in both protocols are returned before candidate filtering.

Each architecture diagram follows data from inputs to the training objective and prediction scores. Its numbered stages match the guide's **Code mapping** table. Dashed arrows mark optional paths. The colors have the same meaning throughout: **slate** for inputs, **blue** for backbone operations, **violet** for wrapper modules, **amber** for training losses, and **green** for prediction and blend selection. Labels distinguish the roles independently of color.

Catalog row standardization uses the sample variance, so it assumes at least two items. The validation-auto blend in CHASE, MUSE, COMPASS, and ROAR uses [a fixed top 20](../../src/wrappers/modules/common.py#L41-L46), so a smaller fixture needs a numeric `wrapper_c` and a compatible trainer `topk`.

[Stacking](../WRAPPERS.md#stack-wrappers) applies wrappers from inner to outer. Settings shown without a prefix in the tables use `--cfg wrapper_<key>=VALUE`. The [optimizer](../../src/common/trainer.py#L116-L133) can use separate learning rate and weight decay for wrapper parameters via `wrapper_lr` and `wrapper_wd`; absent overrides, `trivial`, `adapter`, `fusion`, and `distill` inherit the backbone settings. The other guides list their own optimizer defaults.

Run each example from the checkout root after [installation](../README.md#install) and [dataset setup](../DATA_PIPELINE.md#prepare-a-dataset). Options with a `wrapper_` prefix are passed through [`--cfg`](../CLI_REFERENCE.md#configuration). A successful run may reuse a saved result for the same cell; see [repeat or resume](../RESULTS.md#repeat-or-resume-a-run).
