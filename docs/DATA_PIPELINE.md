# Data preparation and input format

WrapRec reads prepared implicit-feedback interactions and precomputed item features. The default [sequential protocol](SEQUENTIAL.md) builds global splits and target-specific prefixes from timestamps in memory. `--protocol static` uses the split label in [`RecDataset`](../src/utils/dataset.py). Neither protocol encodes media.

## Prepare a dataset

The four benchmark IDs are `baby`, `sports`, `clothing`, and `elec`. Put the prepared data under `data/<dataset>/` (see the [data download notes](../data/README.md) and [dataset config files](../src/configs/dataset/)). The default Baby layout is:

```text
data/baby/
  baby.inter
  image_feat.npy
  text_feat.npy
```

Provide the `.inter` file and the features the backbone and wrapper need. MMSeq needs numeric timestamps and at least one feature table. To work without downloading data, `python scripts/make_demo_data.py` generates timestamped interactions and both feature tables under `data/wrapper_demo/`. The [static text wrapper tutorial](CONTRIBUTING.md#prepare-the-demo-inputs) uses the generator's `--protocol static` option. Retain the original user and item mappings with your files. Some static backbones generate graph caches under `data/<dataset>/cache/`.

## Interactions and splits

For the four benchmark datasets, `<dataset>.inter` is a tab-separated table with a header. The general loader reads these columns:

| Column | Meaning |
| --- | --- |
| `userID` | Integer ID `0..U-1`. |
| `itemID` | Integer ID `0..N-1`. |
| `x_label` | `0` = train, `1` = validation, `2` = test. |

WrapRec uses IDs as array indices and determines `U` and `N` as the respective maximum ID in the **full** file plus one. It does not remap IDs. Use a stable zero-based mapping across all splits. With `filter_out_cod_start_users` enabled (the repository's key spelling), validation/test rows from users absent in training are removed. Training loaders and their interaction matrices contain only split `0` rows but keep the full catalog and user counts. `rating` is unused by the general loader; `timestamp` is used by history wrappers when present.

## Item feature files

| Default file | Wrapper key | Shape in the Amazon benchmark |
| --- | --- | --- |
| `image_feat.npy` | `v` | `[N, 4096]` CNN features |
| `text_feat.npy` | `t` | `[N, 384]` Sentence-BERT features |

Use numeric arrays with one row per item. Row `j` must describe `itemID=j` in the interaction file, including item `0`; there is no extra padding row. Backbones load present tables as floating PyTorch tensors when `is_multimodal_model` is true and `end2end` is false. An absent modality is `None`; a feature-using backbone needs at least one table and may require particular modalities. Built-in content scorers can also read the configured tables directly when wrapping an ID-only backbone. See the [wrapper feature inputs](WRAPPERS.md#read-or-change-backbone-inputs) for the distinction.

Use `--text_feature_file` or `--vision_feature_file` to select other filenames under the dataset folder. Keep item rows aligned even when the width changes. See [configuration](CLI_REFERENCE.md#configuration) for path overrides and [result reuse](RESULTS.md#repeat-or-resume-a-run) before rerunning with new files.

## Training batches

The layouts below describe the static loader. For MMSeq, [the sequential loader](../src/utils/sequential.py) yields `[B, L+2]` for training (prefix, positive, negative) and `[B, L]` for evaluation (prefix only). It keeps targets and the eligible catalog in the evaluation view.

Let `B` be the number of rows (or sampled users) in the batch. The trainer passes the result of [`TrainDataLoader`](../src/utils/dataloader.py) directly to `calculate_loss` as a `torch.long` tensor on the configured device. Inspect the backbone's config and preserve its batch when delegating.

| Loader settings | `interaction` layout |
| --- | --- |
| `use_neg_sampling=true`, `use_full_sampling=false` | `[3, B]`: `interaction[0]` = users, `[1]` = positives, `[2]` = negatives. Negatives come from items present in training, excluding the user's train history. With `use_neighborhood_loss`, two additional positive/negative item-neighbor rows follow. |
| `use_neg_sampling=false` | `[2, B]`: users and positives only (e.g. BM3 or SELFCFED_LGN). |
| `use_neg_sampling=true`, `use_full_sampling=true` | `[B]`: sampled user IDs only. A loss that needs positives or negatives must handle this explicitly or reject it in `supports`. |

## Evaluation batches

Both validation and test use `EvalDataLoader` with the train split as its `additional_dataset`. `full_sort_predict` receives `[users, train_mask]`:

- `users` is `torch.long [B]` with one ID per score row.
- `train_mask` is `torch.long [2, M]` for the `M` train pairs to mask in this batch. Row `0` contains **batch row offsets**, not global user IDs; row `1` contains item IDs. Both tensors are on the scoring device. For example, `[users=[12, 4], train_mask=[[0, 0, 1], [3, 9, 2]]]` means mask items `3` and `9` for user `12`, and item `2` for user `4`.

Held-out positive items are stored in the evaluation loader, not passed to the model. Return `[B, N]` catalog scores and let the trainer [mask and rank them](RESULTS.md#evaluation-and-metrics). Test uses the same train-only mask, without adding the validation positives.

## Histories for content scorers

[`train_histories`](../src/wrappers/modules/history.py) re-reads the interaction file, keeps split `0`, and sorts by `timestamp` within each user when that column is present (otherwise it preserves within-user file order). The result is a left-aligned `torch.long [U, L]` table of the last `L` training items, with `-1` in unused positions at the right; use `seq >= 0` as the validity mask. [CHASE](../src/wrappers/chase.py) excludes the batch positive from the visible history when training its scorer. The separate `valid_positives` helper reads split `1` for validation-only blend selection.

## Use your own interactions

Prepare the same tab-separated schema with your mapped IDs, split labels, and aligned feature arrays. Add `src/configs/dataset/<id>.yaml` using [`baby.yaml`](../src/configs/dataset/baby.yaml) as a template: set the field names, separator, interaction filename, and modality filenames. Store the files in `data/<id>/` and pass `-d <id>` explicitly. For an external data directory, see [configuration](CLI_REFERENCE.md#configuration).

Keep all evaluated users in training, and avoid splitting the same user/item pair into train and held-out positives because the trainer masks train pairs. For a small fixture, ensure each user has an eligible negative in the train item pool and enough unmasked items for the selected top-K. If you reduce `topk` via `--cfg`, use a matching `valid_metric`; the shipped auto-blend selection uses Recall@20 and the significance script scores up to 50 items.
