# Next-item prediction

WrapRec evaluates the original recommendation backbones on **chronological leave-one-out**. A backbone such as FREEDOM keeps its graph-based training and scoring; the benchmark changes what it can observe and which item it must rank. The four [collaborative input wrappers](wrappers/README.md#shared-input-wrapper-contract) learn feature corrections on these same backbones.

## Launch commands

After [installation](README.md#install) and [data setup](DATA_PIPELINE.md#prepare-a-dataset), train the raw and wrapped arms with the same model, dataset, seed, device, and run group. For a short first comparison:

```bash
./run_baseline.sh -m FREEDOM -d baby --run-group loo-v1 -e 5 --device cpu --no-dashboard
./run_improved.sh --wrapper companion_filter -m FREEDOM -d baby --run-group loo-v1 -e 5 --device cpu --no-dashboard
```

Use `-m multimodal` on both launchers to select all 17 multimodal backbones. The four input wrappers are [`companion_filter`](wrappers/companion_filter.md), [`homology_closure`](wrappers/homology_closure.md), [`replicated_scattering`](wrappers/replicated_scattering.md), and [`preference_tomography`](wrappers/preference_tomography.md). Compare one wrapper per run. A wrapper with no nonzero evidence on a dataset is reported as **SKIPPED**.

## Chronological leave-one-out

[`RecDataset`](../src/utils/dataset.py) reads the configured interaction file, ignores supplied split labels, and sorts numeric timestamps per user. Exact duplicate events collapse. When one user has multiple distinct items at the same timestamp, that group is removed instead of imposing an order. Users need at least three remaining events. The last-two split follows the usual setup in sequential work such as [SASRec](https://arxiv.org/abs/1808.09781).

| Phase | Label | History visible to the model |
| --- | --- | --- |
| Training | Original backbone objective | All retained events before each user's final two. |
| Validation | Penultimate item | Training interactions only. |
| Test | Final item | Training interactions plus the now-observed penultimate event. |

Validation selects weights. At test time, WrapRec constructs the same backbone with the extended interaction snapshot, restores the selected weights, and scores once without fitting again. A graph or history model can use the added event; a model that scores from learned user IDs alone will still use its fitted user state. The new wrappers keep their evidence fixed to the original training histories in both snapshots. Interaction-dependent graph caches are keyed by the snapshot, so they cannot reuse graphs from a different split.

The evaluator ranks the **full catalog of train-observed items** for both phases. Repeat targets are eligible. A held-out item outside the catalog is skipped without substituting another target. WrapRec logs the dropped timestamp groups and cold-target counts, which should be reported alongside metrics. This is a per-user temporal split: interactions from other users need not all predate a given target on one global clock. The benchmark assumes the supplied item feature tables are available as side information.

## Read and compare results

`--run-group NAME` places artifacts in `reports/next_item/NAME/` and `saved/next_item/NAME/` (or the same subfolder of a custom checkpoint root). Older results used different targets and are not reused. For each backbone and dataset, train a fresh raw leave-one-out baseline; that checkpoint can be reused across wrappers in the same matched setting. Use a new group for a different seed, feature file, or ablation, or `--force_retrain` to replace a cell.

```bash
python scripts/eval_significance.py --wrapper companion_filter -m FREEDOM -d baby --run-group loo-v1 --device cpu
```

The scorer checks the split signature and matching users and targets before computing paired deltas. The default reporting metrics include Recall@K and NDCG@K. For a fixture with fewer than 50 training items, set a smaller `--cfg 'topk=[2,5]' valid_metric=Recall@5`.

[`scripts/check_feature_wrappers.py`](../scripts/check_feature_wrappers.py) is a standalone integration check using temporary synthetic data. It exercises splitting, native model feature gradients, candidate ranking, and the validation-selected test snapshot.
