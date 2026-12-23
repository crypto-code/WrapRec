# Backbone baselines

A baseline is the selected backbone trained without a wrapper. Compare it with the same backbone trained inside the wrapper on the same feature files and interaction split. The repository ships [baseline metrics](../reports/baseline.md) and a [JSON results table](../reports/baseline_results.json) for the 21 models on all four benchmark datasets.

## Choose a backbone

| Shell selector | Models | Good starting points |
| --- | --- | --- |
| `-m cf` | `BPR`, `LightGCN`, `LayerGCN`, `SELFCFED_LGN` | [BPR](../src/models/bpr.py) for a quick triplet-based parity control, [LightGCN](../src/models/lightgcn.py) for train interaction graphs. |
| `-m multimodal` | `ItemKNNCBF`, `VBPR`, `GRCN`, `MGCN`, `MSCA`, `MVGAE`, `SLMRec`, `SMORE`, `MMGCN`, `FREEDOM`, `PGL`, `DualGNN`, `BM3`, `LGMRec`, `DRAGON`, `MMGCF`, `LATTICE` | [VBPR](../src/models/vbpr.py) for input or score wrappers with negatives, [BM3](../src/models/bm3.py) for testing the no-negative batch path, [FREEDOM](../src/models/freedom.py) for testing feature graph refresh. |
| `-m all` | Both groups above | Use an explicit model and dataset first, then expand the sweep. |

The groups describe which models use features in their recommender. Feature loading itself is controlled by the backbone's config: BPR and LightGCN turn it off, while LayerGCN and SELFCFED_LGN inherit the default multimodal loader setting even though their scoring is ID-only. Inspect the actual [backbone hooks](WRAPPERS.md#read-or-change-backbone-inputs) before assuming a wrapper can change its scores through an input feature transform. [`ItemKNNCBF`](../src/models/itemknncbf.py) computes a fixed score matrix and returns a zero loss; a feature-only adapter cannot learn through that loss.

## Compare the same cell

Both launchers use the backbone and dataset settings curated in [`run_baseline.sh`](../run_baseline.sh). Inspect the per-cell flags or run the two arms:

```bash
./run_baseline.sh --print-args VBPR baby
./run_baseline.sh -m VBPR -d baby --no-dashboard
./run_improved.sh --wrapper trivial -m VBPR -d baby --no-dashboard
```

`trivial` should reproduce the unwrapped backbone under matching settings and deterministic execution. Use the same interaction split, item mapping, features, seed, device and training budget in both runs. The shipped baseline table can satisfy the first launcher's result lookup. To compare actual checkpoints or reproduce parity under new settings, add `--force_retrain` to the corresponding commands; it replaces the existing result for that cell. See [paired significance](RESULTS.md#paired-significance) for checkpoint comparisons.
