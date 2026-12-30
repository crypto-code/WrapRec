# Backbone baselines

A baseline is the selected backbone trained without a wrapper. Compare it with the same backbone trained inside the wrapper on the same features and split. The default [sequential baseline](SEQUENTIAL.md#launch-commands) is MMSeq. The repository also ships [static baseline metrics](../reports/baseline.md) and a [JSON results table](../reports/baseline_results.json) for the 21 original models on all four benchmark datasets.

## Choose a backbone

Use MMSeq for sequential experiments. The selectors below apply with `--protocol static`.

| Shell selector | Models | Good starting points |
| --- | --- | --- |
| `-m cf` | `BPR`, `LightGCN`, `LayerGCN`, `SELFCFED_LGN` | [BPR](../src/models/bpr.py) for a quick triplet-based parity control, [LightGCN](../src/models/lightgcn.py) for train interaction graphs. |
| `-m multimodal` | `ItemKNNCBF`, `VBPR`, `GRCN`, `MGCN`, `MSCA`, `MVGAE`, `SLMRec`, `SMORE`, `MMGCN`, `FREEDOM`, `PGL`, `DualGNN`, `BM3`, `LGMRec`, `DRAGON`, `MMGCF`, `LATTICE` | [VBPR](../src/models/vbpr.py) for input or score wrappers with negatives, [BM3](../src/models/bm3.py) for testing the no-negative batch path, [FREEDOM](../src/models/freedom.py) for testing feature graph refresh. |
| `-m all` | Both groups above | Use an explicit model and dataset first, then expand the sweep. |

The ID-only backbones can run without modality files. A content scorer such as [MUSE](wrappers/muse.md) can wrap BPR by reading the prepared item features for its own branch. An input adapter instead needs a backbone that consumes item features. [`ItemKNNCBF`](../src/models/itemknncbf.py) fixes its item neighbors at construction and computes scores per user batch. Its zero loss has no training gradient, so use a separate trainable scorer if wrapping it.

## Compare the same cell

Both launchers use the backbone and dataset settings curated in [`run_baseline.sh`](../run_baseline.sh). Inspect the per-cell flags or run the two arms:

```bash
./run_baseline.sh --print-args VBPR baby
./run_baseline.sh --protocol static -m VBPR -d baby --no-dashboard
./run_improved.sh --protocol static --wrapper trivial -m VBPR -d baby --no-dashboard
```

`trivial` should reproduce the unwrapped backbone under matching settings and deterministic execution. Use the same interaction split, item mapping, features, seed, device and training budget in both runs. The shipped baseline table can satisfy the first launcher's result lookup. To compare actual checkpoints or reproduce parity under new settings, add `--force_retrain` to the corresponding commands; it replaces the existing result for that cell. See [paired significance](RESULTS.md#paired-significance) for checkpoint comparisons.
