# Sequential recommendation

WrapRec defaults to **MMSeq** for next-item prediction. It reads the existing timestamped `.inter` files and image/text tables, then builds chronological splits in memory. The [wrapper guides](wrappers/README.md#shared-sequential-wrapper-contract) explain how the four sequential wrappers use the reference phase. Use `--protocol static` to run the older benchmark on its supplied `x_label` splits.

## Launch commands

After [installation](README.md#install) and [data setup](DATA_PIPELINE.md#prepare-a-dataset), run the baseline and a wrapped arm with the same dataset, group, seed and backbone settings. These examples select one dataset and run a short first experiment:

```bash
./run_baseline.sh --run-group paper-v1 -d baby \
  -e 5 -b 128 --device cpu --no-dashboard
./run_improved.sh --run-group paper-v1 -d baby \
  --wrapper companion_filter -e 5 -b 128 --device cpu --no-dashboard
```

The other research wrappers are [`homology_closure`](wrappers/homology_closure.md), [`replicated_scattering`](wrappers/replicated_scattering.md) and [`preference_tomography`](wrappers/preference_tomography.md). Run each as a separate arm. `adapter` and `trivial` are compatible controls. `python main.py -d baby` uses the same protocol without starting the dashboard. An arm with no nonzero reference evidence is reported as **SKIPPED**; examine reference history and coverage before changing cutoffs.

## What the splits mean

[`NextItemDataset`](../src/utils/sequential.py) reads only user ID, item ID and numeric timestamp. It collapses exact duplicates and removes the entire user–timestamp group when more than one distinct item remains. That avoids imposing an item order on simultaneous observations. It logs dropped events, phase sizes, query counts and eligible item counts. Use those counts to judge suitability of day-level data for sequence analysis.

Three global timestamp boundaries $c_0<c_1<c_2$ define four phases. A timestamp equal to a boundary belongs to the phase on its right. All phases share the same item mapping.

| Phase | Time range | How the events are used |
| --- | --- | --- |
| Reference | $t<c_0$ | Construct the research evidence. Earlier events are also available as prefix context to the raw backbone. |
| Supervision | $c_0\le t<c_1$ | Learn from every eligible target with a nonempty earlier prefix and an available negative. |
| Validation | $c_1\le t<c_2$ | Rank the last eligible next item per user; select the checkpoint. |
| Test | $t\ge c_2$ | Rank the last eligible next item per user using the validation-selected weights. |

Each query uses at most `seq_max_len` immediately preceding retained events for **that user**. Training negatives are sampled uniformly from items observed before the target timestamp, excluding the target itself. Validation and test rank against items observed before $c_1$; a held-out target outside this fixed catalog is not evaluated. Repeats are eligible. In rolling context, an earlier validation or test event can enter a later prefix once observed; model parameters and collaborative evidence stay fixed after training. There is no test scoring during checkpoint selection. Item features must be available at the time their item is used; the timestamps of the feature exports themselves cannot be validated from the interaction files.

### Configuration

| Setting | Default | Meaning |
| --- | --- | --- |
| `seq_split` | `[0.4, 0.8, 0.9]` | Cumulative event fractions for the three boundaries after duplicate/tie handling. Snap each boundary to an observed timestamp. Times with many events can move the actual proportions. |
| `seq_cutoffs` | unset | Override the three boundaries in the dataset's numeric time units. Use the same values in all comparison arms. |
| `seq_max_len` | `24` | Maximum earlier events per prediction prefix. |
| `seq_encoder` | `gru` | GRU, `mamba`, or the order-insensitive `mean` control. |
| `seq_dropout` | `0.1` | Dropout on the training query vector. |
| `wrapper_history` | `24` | Maximum earlier reference events per user for the research wrapper. Independent of `seq_max_len`. |
| `wrapper_history_shuffle_seed` | unset | Shuffle within each retained reference history for an order ablation. Does not shuffle prediction prefixes. |

For example, pass `--cfg 'seq_split=[0.5,0.8,0.9]' seq_max_len=24 seed=999`. If the boundaries collapse to the same timestamp or a phase has no usable examples, the launcher requests different cutoffs. The default top-K list requires at least 50 items in the training catalog; on a smaller fixture override it with a matching metric, e.g. `--cfg 'topk=[2,5]' valid_metric=Recall@5`.

## Implementation and results

MMSeq [L2-normalizes and projects the requested rows](../src/models/mmseq.py) of each present modality and adds them to trainable item-ID tokens. The [history encoder](../src/wrappers/modules/pseudo_user.py) reads only the padded prefix, and the candidate score is its dot product with the item token. The training objective is one-negative pairwise ranking loss. The [research wrapper base](../src/wrappers/_feature_base.py) supplies corrected input rows before those projections. The correction is fixed evidence with a trainable final map or gain; epoch updates train the backbone and correction together.

Each `--run-group NAME` uses `reports/sequential/NAME/` and `saved/sequential/NAME/` (or the same subfolder of a custom checkpoint root). Within a group, result reuse is keyed by dataset, model and wrapper. Use a **new group** for a new split, seed, feature snapshot or ablation, or `--force_retrain` to deliberately replace an existing cell. Checkpoint reload verifies the event and prefix signature; paired evaluation also checks matching held-out users and items. For a matched comparison after both arms have finished:

```bash
python scripts/eval_significance.py --run-group paper-v1 \
  -w companion_filter -m MMSeq -d baby --device cpu
```

[`scripts/check_feature_wrappers.py`](../scripts/check_feature_wrappers.py) is a self-contained synthetic integration check for when execution is wanted. It builds temporary timestamped inputs, exercises all four wrappers, and checks split ordering, repeat eligibility, score parity, parameter updates, checkpoint reload and validation-selected test scoring. It does not require or read the benchmark datasets.
