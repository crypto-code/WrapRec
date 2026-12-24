# Wrapper API and built-in wrappers

A wrapper is a PyTorch module around a [`GeneralRecommender`](../src/common/abstract_recommender.py). The [builder](../src/utils/utils.py) constructs the backbone on the training loader, checks wrapper compatibility, then builds the selected wrapper or stack. The [trainer](../src/common/trainer.py) sees the outermost model and optimizes its registered parameters, including those of the backbone.

## Contract

Create a class derived from [`GeneralRecommenderWrapper`](../src/wrappers/base.py), and apply `@register_wrapper("name")` with a unique lowercase CLI ID. Put the class in a `.py` file directly under `src/wrappers/`, with no leading underscore. `raw` is the baseline tag; `+` separates stack members. Keep optional dependencies out of module-level imports if they would prevent discovery of other wrappers.

### Constructor inputs

WrapRec instantiates the class as `Wrapper(config, dataloader, backbone)`:

| Argument | Type and contents |
| --- | --- |
| `config` | The shared, resolved [`Config`](../src/utils/configurator.py), accessed as `config['key']` or `config.get('key', default)`. It includes the model and dataset IDs, wrapper spec, resolved device, seed, loader flags such as `use_neg_sampling`, backbone/trainer settings, and any `wrapper_*` overrides. The same object goes to the backbone, every wrapper in the stack, and the trainer. |
| `dataloader` | The **training** [`TrainDataLoader`](../src/utils/dataloader.py), also used by the backbone. `dataloader.dataset` is the train split; its counts still cover the full user and item ID spaces. Read its user/item rows or use `dataloader.inter_matrix(form="coo")` for sparse train interactions. Validation/test loaders and their labels are not constructor inputs. |
| `backbone` | An initialized `GeneralRecommender` (or the immediate inner wrapper in a stack) on the resolved device. It exposes catalog size, loss/scoring methods, and optional modality and user-table hooks. A fresh run starts with a newly built backbone. |

Call `super().__init__(config, dataloader, backbone)` if you override the constructor. It returns `None`, stores `self.config`, registers `self.backbone` as a child module, copies `n_users`, `n_items`, `device`, `batch_size`, `USER_ID`, `ITEM_ID`, and `NEG_ITEM_ID`, and delegates unknown attributes to the inner model. Save references to any data you need beyond construction and create trainable modules before the optimizer is built.

### Required methods and return values

Let `U` be the number of users, `N` the catalog size, and `B` the size of the current batch. All IDs are zero-based; item `0` is a real item.

| Method | Input | Required return value |
| --- | --- | --- |
| `calculate_loss(self, interaction)` | A `torch.long` training tensor on the configured device, usually `[3, B]` in `(users, positive_items, negative_items)` row order. It can also be `[2, B]` with no negatives, `[B]` for user-only sampling, or carry extra neighbor rows. See [training batches](DATA_PIPELINE.md#training-batches). | A finite, one-element floating tensor on the configured device or a tuple of such tensors. Use shape `[]` for new loss terms; shape `[1]` is also valid (for example, VBPR's loss). The trainer backpropagates the sum when the model trains, so keep the intended gradient paths attached and the tuple order stable. |
| `full_sort_predict(self, interaction)` | An evaluation list `[users, train_mask]`: `users` is `torch.long [B]`, `train_mask` is `torch.long [2, M]` with batch row offsets and item IDs for the `M` train pairs. See [evaluation batches](DATA_PIPELINE.md#evaluation-batches). | A writable floating score tensor `[B, N]` on the scoring device. Row `b` corresponds to `users[b]` and column `j` to item `j`; larger scores rank higher. The trainer masks seen items in place before top-K. Return fresh scores or clone a shared tensor before returning it. |

The trainer calls the loss in train mode and evaluates scores in eval mode under `torch.no_grad()`. Use `self.backbone_loss(interaction)` and `self.backbone_scores(interaction)` to call the immediate inner model. They return its loss and scores unchanged. Pass the original batch when delegating and keep any wrapper-specific remapping in your own computation. `inner_backbone()` returns the base model at the bottom of a stack if you need to inspect it.

## Optional hooks and settings

| Method | Input | Return value and purpose |
| --- | --- | --- |
| `forward(self, ...)` | Your choice, for calls you make from the wrapper or expose to research code. | Your choice, such as transformed features or auxiliary scores. The trainer calls the loss and scoring methods directly; define `forward` if your wrapper needs it. |
| `supports(cls, backbone, config)` | Class method; receives the original, unwrapped backbone and resolved config before wrapping. | `(True, "")` or `(False, "reason")`. An unsupported cell is marked `SKIPPED`. Use this to declare requirements such as features, sampled negatives, or a live gradient path. |
| `pre_epoch_processing(self)` | No batch or epoch argument. Called before each training epoch. | No return value needed. Use it for epoch-dependent preparation, such as refreshing a feature graph. |
| `post_epoch_processing(self)` | No batch or epoch argument. Called after training and before evaluation. | `None` or a log message. Use it for finalizing derived state or selecting a blend weight on validation. |
| `train(self, mode=True)` / `load_state_dict(self, state_dict, strict=True)` | Normal PyTorch mode and state arguments. | Keep the PyTorch return conventions (`self` for `train`, the load result for `load_state_dict`). Use these hooks to clear or rebuild caches after a mode change or checkpoint load. |

The base wrapper invokes both epoch hooks on the backbone. Delegate to the corresponding `super()` or backbone hook if you override one. Set `standalone = True` for a wrapper that must run alone. Set `side` to `input`, `output`, `both`, or `none` for the dashboard diagram. A class docstring describes the wrapper to the dashboard; `term_names` can label losses in the same order as the returned tuple.

`hp(key, default)` returns the value of `wrapper_<key>` from the resolved config, with `default` used if the value is missing or `None`. For example, `hp("rank", 64)` reads `--cfg wrapper_rank=32`.

Register learnable tensors as `nn.Parameter` or inside child modules. Register fixed tensors that must follow the model's device as buffers; `persistent=False` is useful for data-derived buffers you can reconstruct on load. Save state that affects predictions (for example, CHASE's `c_val`) as persistent state. The model is moved to `config['device']` by the builder; derive temporary tensor devices from inputs or buffers. Set `--cfg wrapper_lr=... wrapper_wd=...` to give wrapper-owned parameters across the stack their own optimizer group. Otherwise they share the backbone's settings unless the wrapper supplies defaults.

For a [device-portable wrapper](DEVICES.md#what-runs-on-mps), keep IDs as `torch.long` and use floating tensors on the input device for computed features and scores. MPS does not support PyTorch sparse COO tensors; [`edge_mm`](../src/utils/graph_ops.py) accepts a dense `torch.long [2, E]` edge list, floating `[E]` weights and a `[C, D]` operand on the same device and returns `[R, D]`, given `R` output rows. To validate an input transform with a periodically refreshed graph, score a fresh reload as well as the live model. A load-state post-hook runs when a wrapper is nested in a stack; an override of `load_state_dict` alone does not.

## Read or change backbone inputs

- **Modalities:** `backbone.modal_features` returns `{'v': image_or_none, 't': text_or_none}`. Each present tensor is `[N, D_m]`. It exposes the features the backbone loads or has processed (preferring an existing modality embedding table), so widths and normalization are model-dependent. Treat the tensors as read-only unless deliberately installing a replacement.
- **Independent content scorers:** [`load_scorer_features(backbone, config)`](../src/wrappers/modules/features.py) returns the same `v`/`t` mapping, preferring the backbone's effective tables. If neither is present, it reads the configured image and text `.npy` files as `float32 [N, D_m]` on the model's device. Those tensors belong to the scorer, so an ID-only backbone stays ID-only. Use `has_scorer_features(backbone, config)` in `supports` to check for either source without loading files.
- **Train interactions:** `dataloader.inter_matrix(form="coo")` or `form="csr"` gives a SciPy sparse `[U, N]` interaction matrix built from train rows. Use `dataloader.dataset.df` for the underlying user/item columns; use the [history helper](DATA_PIPELINE.md#histories-for-content-scorers) if you need timestamps. Validation and test data are not passed to the constructor.
- **Feature replacement:** Call `set_modal_features({"v": ..., "t": ...})` before delegating to the backbone. Keep item row order and the input widths expected by the backbone. The hook can consume differentiable tensors and calls the backbone's `_apply_modal_features()` to refresh derived holders. For backbones with feature graphs, call `rebuild_feature_graphs(use_cache=False)` at your refresh point; installing features alone does not rebuild those graphs. Verify that the backbone's loss or scoring path actually consumes your tensors.
- **User tables:** `backbone.user_tables()` returns the supported `(owner_module, attribute_name)` pairs. The first `U` rows are users; some tables also contain item rows. The list can be empty. See [CHASE](wrappers/chase.md#training-and-prediction) for an example of conditioning a user table while retaining the rest of the backbone.

## Stack wrappers

`--wrapper adapter+distill` means `Distill(Adapter(backbone))`. The registry checks **every** `supports` method against the fresh, unwrapped backbone before constructing any wrapper. Each constructor then receives the immediate inner model. Preserve its loss, score, and epoch calls as appropriate for your method. `--cfg wrapper_<key>=...` is shared across the stack, so use distinct keys for settings that belong to only one wrapper.

A stack can pass the registry checks and still be an invalid experiment. For example, a head can snapshot features in its constructor while an inner adapter later changes them, or a training-time scorer can require gradients through a prediction method that uses a detached cache. Verify your combination's data and gradient paths in the actual stack order.

## Built-in wrappers

The [wrapper implementation guides](wrappers/README.md) cover all eight built-ins. Each page traces the constructor inputs, loss and scoring functions, feature or history paths it uses, and the available settings.
