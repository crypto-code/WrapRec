# SphereAlign-MMRec

> Behaviour-aligned item features and a trainable prior-fusion wrapper. Every feature-using recommender is retrained from scratch on the aligned features only, as one network with a frozen, closed-form prior built from the aligned features and the timing of each user's purchases.

![SphereAlign: aligned features, temporal collective-EASE prior and the PriorFusionNetwork wrapper](images/MMRec-Improved.png)

## Overview

Multimodal recommenders use text and images to fight interaction sparsity, but often do no better than text alone. Two reasons: the encoders produce features in different spaces and scales (384-d unit-norm text vs. 4096-d image features with norm ~= 77), and raw content similarity is not the similarity users act on.

SphereAlign addresses this in three steps:

1. **Align** each modality's spherical feature directions with train co-consumption, keeping the raw width, scale and every content direction.
2. **Build a prior**: a frozen item-item map from the train interactions, their timing and the aligned features.
3. **Retrain** each model from scratch on aligned features, wrapped in `PriorFusionNetwork`, which adds a learned amount of the prior to the model's scores.

Alignment choices never use validation or test data: they are made on held-out train items.

## Method

- **Aligned features** (`src/common/spectral_aligner.py`): blended BASA per modality. The content subspace holding 99.9% of its Frobenius energy is reweighted by a blend of content and train PPMI; the beta per modality is chosen by a train-internal complementarity probe (3 folds, 10% of each user's train items held out). The aligned unit directions are moment-matched to the raw features (same width, mean row and scale), so existing hyperparameters still apply.
- **Temporal collective-EASE prior** (`src/common/prior_fusion.py`): `A = RTR + ηK_τ + μFFT + γI`, `P = A-1`, `W_ij = -P_ij/P_jj`. `K_τ` relates items bought close in time; `F` is the aligned text/image content. The recipe (τ, η, modality weights, ridge) is chosen per dataset by a second train-internal probe. `W` is frozen after the closed-form solve.
- **Fusion**: `PriorFusionNetwork` holds any `GeneralRecommender` unmodified as its base. Training minimises the base loss plus a BPR loss on

  `S(u,i) = z_u(s_θ(u,i)) + α · z_u(R_u W)`, `α = softplus(a)`,

  where `z_u` standardises scores over all items. Base scores enter the fusion loss detached, so the learned `α` is the only fusion parameter. Train positives use a cached rank-2 Woodbury correction so they see the prior as unobserved items do. `full_sort_predict` returns `S` only in eval/no-grad mode.

## Data and models

Four Amazon 5-core datasets, split 8:1:1 into train/validation/test. Text features are 384-d (Sentence-BERT), image features 4096-d (CNN).

| Dataset | # Users | # Items | # Interactions | Sparsity |
| :--- | ---: | ---: | ---: | ---: |
| Baby | 19,445 | 7,050 | 160,792 | 99.8827% |
| Sports | 35,598 | 18,357 | 296,337 | 99.9547% |
| Clothing | 39,387 | 23,033 | 278,677 | 99.9693% |
| Elec | 192,403 | 63,001 | 1,689,188 | 99.9861% |

The experiment registry has 21 models: 17 that read item features (ItemKNNCBF, VBPR, GRCN, MGCN, MSCA, MVGAE, SLMRec, SMORE, MMGCN, FREEDOM, PGL, DualGNN, BM3, LGMRec, DRAGON, MMGCF, LATTICE) form the aligned sweep, and 4 ID-only baselines (BPR, LightGCN, LayerGCN, SELFCFED_LGN) are baselines only. `src/models/` also contains an unregistered DAMRS implementation that is not part of these runs.

Beta and the prior recipe are chosen on held-out train items, the epoch on validation Recall@20, and test is scored once.

## Results

All runs are complete. Detailed tables and per-run history are in [`reports/`](reports), including [`MMRec-reports.pdf`](reports/MMRec-reports.pdf).

### Alignment probes (Recall@20 on held-out train items)

| Dataset | β (text, image) | Hybrid: raw -> aligned | EASE | Raw side | Aligned side + temporal | Prior alone (val R@20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baby | 1, 0 | 0.0766 -> 0.0778 | 0.0665 | 0.0792 | **0.0849** (+7.1%) | 0.1020 |
| Sports | 1, 0 | 0.0871 -> 0.0881 | 0.0736 | 0.0962 | **0.0988** (+2.7%) | 0.1144 |
| Clothing | 1, 0.25 | 0.0745 -> 0.0758 | 0.0381 | 0.0838 | **0.0854** (+1.9%) | 0.1000 |
| Elec | 0, 1 | 0.0579 -> 0.0582 | 0.0538 | 0.0616 | **0.0621** (+0.7%) | 0.0726 |

Aligned features beat raw features as prior side information on all four datasets. Chosen recipes and the full probe output are in [`reports/alignment_report.md`](reports/alignment_report.md).

### Full sweep: aligned features + `PriorFusionNetwork` vs. raw baselines

| Dataset | Pairs | Significant R@20 (Holm) | Significant NDCG@20 (Holm) | Median ΔR@20 | Median ΔR@50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baby | 17 | 17/17 | 17/17 | +27.6% | +24.6% |
| Clothing | 17 | 15/17 | 15/17 | +31.9% | +33.3% |
| Elec | 17 | 17/17 | 17/17 | +26.9% | +22.8% |
| Sports | 17 | 17/17 | 17/17 | +24.4% | +19.3% |
| **All** | **68** | **66/68** | **66/68** | **+27.4%** | **+22.4%** |

The two non-significant cases are PGL and SMORE on Clothing (+0.9% and +0.8% R@20). See [`reports/aligned_report.md`](reports/aligned_report.md) for every cell and [`reports/improvement_significance.md`](reports/improvement_significance.md) for paired Wilcoxon tests, bootstrap CIs, McNemar tests and Holm correction.

## Reproducing

```bash
pip install -r requirements.txt

./run_baseline.sh -m all -d all     # raw baselines     -> reports/baseline_report.md
./run_alignment.sh                  # features + prior  -> reports/alignment_report.md
./run_aligned.sh                    # aligned training  -> reports/aligned_report.md
                                    #                     reports/improvement_significance.md
python main.py --ablation -d all -m all --resume   # factorial ablation -> reports/ablation.md
python scripts/generate_report_figures.py          # diagrams (adds 11_ablation_factorial.png)

./run_aligned.sh -m "FREEDOM BM3" -d baby   # a subset
./run_aligned.sh --force                    # retrain cells that are already complete
```

| Step | Command | Main outputs |
| :--- | :--- | :--- |
| Baselines | `python main.py -m <models> -d <datasets>` | `saved/<Model>-<dataset>-raw-best.pth` |
| Alignment | `python main.py --align -d all` | aligned features and prior caches under `data/<dataset>/` |
| Aligned | `python main.py --aligned -m all -d all` | `saved/<Model>-<dataset>-aligned-best.pth`, per-user dumps in `saved/per_user/` |
| Ablation | `python main.py --ablation -d all -m all --resume` | `reports/ablation.md` (or `ablation_<dataset>.md`), `reports/ablation_<dataset>.json` |

Steps 1 and 2 are independent; step 3 needs step 2, and its significance tests need step 1's checkpoints. The ablation needs the matched raw/aligned history from steps 1 and 3 plus the current aligned features/prior from step 2. Completed cells are skipped. Fusion options (`--cfg key=value`): `fusion_alpha` (default 0.5), `fusion_lr` (default 0.01, own optimiser group) and `fusion_users` (caps users per fused batch for small devices).

```bash
python scripts/eval_significance.py -m all -d all --base raw --treat aligned
python tests/test_prior_fusion.py [--slow]
```

Generated features, caches and checkpoints are gitignored; the reports are committed.

## Repository layout

```
|-- main.py                  # entry point: raw, --align, --aligned
|-- run_baseline.sh          # step 1
|-- run_alignment.sh         # step 2
|-- run_aligned.sh           # step 3 + significance
|-- scripts/
|   |-- eval_fusion.py       # alignment driver (called by --align)
|   |-- eval_significance.py # per-user dumps and paired tests
|   |-- ablation_baby.py     # factorial ablation (any dataset, standalone too)
|   |-- generate_report_figures.py
|   |-- visualize_spherical_spaces.py
|-- tests/                   # test_prior_fusion.py
|-- reports/                 # generated reports and run history
|-- images/                  # diagrams
|-- preprocessing/           # dataset preprocessing
|-- evaluation/              # upstream MMRec reference results
|-- data/                    # datasets, generated features and prior caches (gitignored)
|-- saved/                   # checkpoints and per-user metrics (gitignored)
|-- log/                     # run logs
|-- src/
|   |-- common/              # spectral_aligner.py, prior_fusion.py, trainer.py, ...
|   |-- configs/             # YAML configurations
|   |-- models/              # model implementations (unchanged by the aligned pipeline)
|   |-- utils/               # data loading, evaluation, model builder, UI
|-- requirements.txt
|-- LICENSE
```

## License

MIT, see [LICENSE](LICENSE). Built on [MMRec](https://github.com/enoche/MMRec) (*Zhou et al., arXiv:2302.04473*); the prior builds on EASE (*Steck, WWW 2019*) and collective EASE (*Jeunen et al., RecSys 2020*).
