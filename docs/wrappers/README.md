# Built-in wrapper implementations

Use these guides to pick an existing wrapper or find a pattern for [your own wrapper](../CONTRIBUTING.md). Each page gives the formulation used by the current code, the inputs and returns of its methods, and excerpts that show where the math is implemented. All wrappers share the same [constructor and trainer contract](../WRAPPERS.md#contract).

| Wrapper | What changes | May stack? |
| --- | --- | --- |
| [`trivial`](trivial.md) | Nothing; a pass-through parity control. | Yes |
| [`adapter`](adapter.md) | Item feature inputs via a low-rank residual map. | Yes |
| [`fusion`](fusion.md) | Scoring via a separately trained content head. | Yes |
| [`distill`](distill.md) | The backbone loss, using the content head as a teacher. | Yes |
| [`roar`](roar.md) | Feature inputs, user tables, the objective, and residual scoring. | No |
| [`chase`](chase.md) | Content-history scoring, with an optional user-table path. | No |
| [`muse`](muse.md) | CHASE plus score distillation on non-train candidates. | No |
| [`compass`](compass.md) | CHASE-style scoring with co-purchase graphs, archetype experts and an empirical item prior. | No |

## Notation

- $U$, $N$, and $B$ are the user count, item count, and current batch size. Score matrices are `[B, N]`; rows follow the batch's user order and column $j$ scores item ID $j$.
- $S_B$ is the score matrix of the immediate backbone (possibly another wrapper); $L_B$ denotes its training loss. When the backbone returns a tuple, equations use $L_B$ for the sum while the wrapper can preserve individual components for logging.
- Where used, $z_\epsilon(s) = (s-\operatorname{mean}(s))/\max(\operatorname{std}(s),\epsilon)$ standardizes one user's scores over the whole catalog with the sample standard deviation. The implementation is [`rowz`](../../src/wrappers/modules/common.py#L9-L17); the default floor is $10^{-6}$. Formulas use $z$ for that default unless a floor is shown.
- The catalog scores in these pages are **before** the trainer's [train-item mask and top-K](../RESULTS.md#evaluation-and-metrics).

All method tables use `torch.long` IDs and Boolean masks unless stated otherwise. Present modality tables, losses, and scores are floating tensors (normally FP32) on the [selected device](../DEVICES.md). A loss component holds one value (`[]` or `[1]`). The evaluation `train_mask` is an exception to the Boolean naming convention: it is a `torch.long [2, M]` coordinate list, supplied alongside `users: torch.long [B]`. See the [full contract](../WRAPPERS.md#contract) for each constructor argument and required method.

Run each example from the checkout root after [installation](../README.md#install) and [dataset setup](../DATA_PIPELINE.md#prepare-a-dataset). Options with a `wrapper_` prefix are passed through [`--cfg`](../CLI_REFERENCE.md#configuration). A successful run may reuse a saved result for the same cell; see [repeat or resume](../RESULTS.md#repeat-or-resume-a-run).
