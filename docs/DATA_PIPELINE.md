# Data preparation and input format

WrapRec reads implicit-feedback events and precomputed item features. [`RecDataset`](../src/utils/dataset.py) builds [chronological leave-one-out splits](NEXT_ITEM.md#chronological-leave-one-out) from timestamps in memory. There is no required split label or media encoding step.

## Prepare a dataset

The four benchmark IDs are `baby`, `sports`, `clothing`, and `elec`. Put the prepared data under `data/<dataset>/` (see the [data download notes](../data/README.md) and [dataset config files](../src/configs/dataset/)). The default Baby layout is:

```text
data/baby/
  baby.inter
  image_feat.npy
  text_feat.npy
```

Provide the `.inter` file and the features the selected backbone and wrapper need. `python scripts/make_demo_data.py` generates timestamped interactions and both feature tables under `data/wrapper_demo/`. Retain the original user and item mappings with your files. Generated graph caches live under `data/<dataset>/cache/next_item/`; interaction-derived caches use a separate key for each visible history snapshot.

## Interactions and splits

For the four benchmark datasets, `<dataset>.inter` is a tab-separated table with a header. The general loader reads these columns:

| Column | Meaning |
| --- | --- |
| `userID` | Integer ID `0..U-1`. |
| `itemID` | Integer ID `0..N-1`. |
| `timestamp` | Numeric event time; orders events within each user. |

WrapRec uses IDs as array indices and determines `U` and `N` as the respective maximum ID in the **full** file plus one. It does not remap IDs. An existing `x_label` is ignored. The penultimate and last retained events are withheld from fitting. The validation snapshot contains training events; the test snapshot adds each user's penultimate event. Both use the same train-observed ranking catalog.

## Item feature files

| Default file | Wrapper key | Shape in the Amazon benchmark |
| --- | --- | --- |
| `image_feat.npy` | `v` | `[N, 4096]` CNN features |
| `text_feat.npy` | `t` | `[N, 384]` Sentence-BERT features |

Use numeric arrays with one row per item. Row `j` must describe `itemID=j` in the interaction file, including item `0`; there is no extra padding row. Backbones load present tables as floating PyTorch tensors when `is_multimodal_model` is true and `end2end` is false. An absent modality is `None`; a feature-using backbone needs at least one table and may require particular modalities. Built-in content scorers can also read the configured tables directly when wrapping an ID-only backbone. See the [wrapper feature inputs](WRAPPERS.md#read-or-change-backbone-inputs) for the distinction.

Use `--text_feature_file` or `--vision_feature_file` to select other filenames under the dataset folder. Keep item rows aligned even when the width changes. See [configuration](CLI_REFERENCE.md#configuration) for path overrides and [result reuse](RESULTS.md#repeat-or-resume-a-run) before rerunning with new files.

## Training batches

Each backbone retains its native training batch layout and uses only the training interactions.

Let `B` be the number of rows (or sampled users) in the batch. The trainer passes the result of [`TrainDataLoader`](../src/utils/dataloader.py) directly to `calculate_loss` as a `torch.long` tensor on the configured device. Inspect the backbone's config and preserve its batch when delegating.

| Loader settings | `interaction` layout |
| --- | --- |
| `use_neg_sampling=true`, `use_full_sampling=false` | `[3, B]`: `interaction[0]` = users, `[1]` = positives, `[2]` = negatives. Negatives come from items present in training, excluding the user's train history. With `use_neighborhood_loss`, two additional positive/negative item-neighbor rows follow. |
| `use_neg_sampling=false` | `[2, B]`: users and positives only (e.g. BM3 or SELFCFED_LGN). |
| `use_neg_sampling=true`, `use_full_sampling=true` | `[B]`: sampled user IDs only. A loss that needs positives or negatives must handle this explicitly or reject it in `supports`. |

## Evaluation batches

`full_sort_predict` receives `[users, empty_mask]` under leave-one-out:

- `users` is `torch.long [B]` with one ID per score row.
- `empty_mask` is `torch.long [2, 0]`, retained for compatibility. Previous items remain eligible so repeat targets are not masked.

The single held-out item per user stays in the loader, not the prediction batch. Return `[B, N]` catalog scores; the evaluator ranks only train-observed items. At test time the backbone is rebuilt with the penultimate events visible, while its weights and the research wrappers' fitted evidence come from training.

## Histories for content scorers

[`train_histories`](../src/wrappers/modules/history.py) reads the visible interaction view and returns the last `L` items per user in time order, left-aligned with trailing `-1` padding. [CHASE](../src/wrappers/chase.py) excludes the batch positive when training its history scorer. The validation view exposes penultimate targets for blend selection. The research input wrappers always read the original training prefixes for their fixed evidence, including when the scorer sees the longer test history.

## Use your own interactions

Prepare the same tab-separated schema with your mapped IDs, split labels, and aligned feature arrays. Add `src/configs/dataset/<id>.yaml` using [`baby.yaml`](../src/configs/dataset/baby.yaml) as a template: set the field names, separator, interaction filename, and modality filenames. Store the files in `data/<id>/` and pass `-d <id>` explicitly. For an external data directory, see [configuration](CLI_REFERENCE.md#configuration).

For a small fixture, keep at least three unambiguous events per evaluated user and enough train-observed items for the configured top-K. Pairwise samplers need at least one eligible negative. If you reduce `topk`, use a matching `valid_metric`; the significance script is intended for the default reporting metrics.
