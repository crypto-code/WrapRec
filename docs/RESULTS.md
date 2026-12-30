# Results, checkpoints, and monitoring

Each cell trains one backbone on one dataset in one mode (`raw` or a wrapper spec). The trainer tracks the best validation score (default Recall@20) and reports test metrics for the selected weights. With the default sequential protocol, test scoring happens after checkpoint selection.

## Files from a run

Sequential runs use `reports/sequential/<group>/` and `saved/sequential/<group>/` with model name `MMSeq`. An unwrapped arm in that same sequential group is required for comparison; the shipped static scores and checkpoints cannot serve as sequential baselines. The table below gives example paths for `--protocol static`.

| Artifact | Raw baseline | Wrapper `adapter+distill` (example) |
| --- | --- | --- |
| Report | `reports/baseline.md` | `reports/adapter_distill_results.md` |
| Cell records | `reports/baseline_results.json` | `reports/adapter_distill_results.json` |
| Best weights and resolved config (`VBPR` on `baby`) | `saved/baseline/VBPR-baby-raw-best.pth` | `saved/adapter_distill/VBPR-baby-adapter+distill-best.pth` |

`--checkpoint_dir` changes the `saved/` root. `+` becomes `_` in directory and report names; it stays `+` in the checkpoint basename. A `-best.pth` contains the model `state_dict`, its config and validation-selected metrics. A `-latest.pth` also has optimizer and scheduler state for resuming. It is written at evaluation checkpoints (each epoch by default) and removed on normal completion once the best checkpoint exists. A `-result.json` next to the checkpoint can recover a finished cell if its report is lost.

## Repeat or resume a run

[`results_store.py`](../src/utils/results_store.py) looks up completed results by dataset, model, and wrapper spec (or `raw`) within the protocol's report directory. A finished record can skip training even when weights are absent. `SKIPPED` and `FAILED` cells are not reusable. Zero Recall@20 is a valid completed result for sequential runs.

Use a fresh `--run-group` for sequential experiments with new inputs, seeds, or settings, or use `--force_retrain` to replace an existing cell. Settings are not part of the lookup key. Changing only the checkpoint directory does not change which reports are consulted. An interrupted run can resume from a compatible `-latest.pth`; `--no_save_latest` disables writing new resume files.

## Evaluation and metrics

The [trainer](../src/common/trainer.py) gets catalog scores for each evaluated user. Sequential evaluation ranks the fixed pre-validation catalog, allows repeated items, and uses a single held-out next item for each evaluated prefix. Static evaluation masks the user's [train pairs](DATA_PIPELINE.md#evaluation-batches) and can evaluate multiple held-out positives per user. Both paths use the [same metrics](../src/utils/topk_evaluator.py).

The defaults are Recall, NDCG, Precision, and MAP at `K = 5, 10, 20, 50`, averaged across users. Recall@K is the fraction of positives retrieved; NDCG@K discounts hits at later ranks and normalizes by the ideal ranking for that user. The Markdown table shows test Recall/NDCG at 10, 20 and 50, plus run status and time. Aggregate deltas in the wrapper report use the stored baseline record for the same cell.

## Paired significance

Paired evaluation needs both best checkpoints, matching prepared data, and the wrapper code. Train a raw checkpoint if only the shipped baseline metric is present. The evaluator loads datasets from this checkout's `data/` directory by default, regardless of the paths stored in the checkpoints:

```bash
python scripts/eval_significance.py --wrapper homology_closure --run-group closure-study -m MMSeq -d baby
python scripts/eval_significance.py --protocol static --wrapper muse --vs chase -m VBPR -d baby
```

For data outside the checkout, pass `--data-dir` with the directory **containing** `baby/`, `sports/`, and other dataset folders. The two checkpoints can be copied from other machines without editing their saved paths. Automatic significance scoring uses the current run's data directory. Use the same interactions, splits, ID mapping, and features used for training.

Use canonical model capitalization to match checkpoint filenames and pass `--checkpoint_dir` if you used a custom root. The [script](../scripts/eval_significance.py) reloads both arms, stores per-user scores and top-50 lists in `per_user/` under the scoped checkpoint root, and checks that they evaluate the same users and targets. For sequential comparisons it verifies the rebuilt splits and prefix settings. Use `--force` to recompute cached scores and `--split valid` for validation rather than the default test comparison.

Results go to `reports/<wrapper>_significance.{md,json}` (or `reports/<wrapper>_vs_<other>_significance.*`). The paired table reports a two-sided Wilcoxon test for Recall@20 and NDCG@20, Holm-adjusted across the stored cells per metric, and a paired bootstrap interval for relative gain. These tests pair users within the checkpoints being compared. Keep the data split, item mapping, and evaluation users aligned, and repeat across matched seeds separately to measure run-to-run variation.

Significance uses the **validation-selected best checkpoint** for each model. When a training result is available, the evaluator checks the selected epoch and saved metrics against it. A **checkpoint mismatch** means the saved weights do not correspond to the displayed training result; copy the matching `*-best.pth` before retrying. A **rescore mismatch** means the checkpoint's per-user scores do not reproduce its saved metrics; try the original evaluation device or `--device cpu`. Neither mismatch is labeled better or worse. Verified rows in the dashboard show the scores used by the paired test.

## Live dashboard

By default the shell scripts start a dashboard at `http://127.0.0.1:8765` or the next free port. It shows the run queue, epoch curves, the wrapper/backbone diagram, and recorded comparisons. With [parallel jobs](CLI_REFERENCE.md#run-cells-in-parallel), active cells have live indicators in the same queue; click one to inspect its progress. While attached to a terminal, the dashboard stays open after training until `q` or Ctrl-C. Use `--no-dashboard` to run just training. With live reporting enabled, finished wrapped cells can trigger significance tests when baseline checkpoints exist. Parallel runs defer those tests until the training queue drains.

Finished curves and diagrams live under the protocol's report root. To reopen a sequential group's results, run `python scripts/dashboard.py --reports-dir reports/sequential/closure-study --host 127.0.0.1 --port 8765`. Use `--reports-dir reports` to view the static results.
