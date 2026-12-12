# CRAFT-MMRec

> **C**omplement-Space **R**ealignment with **A**daptive **F**requency-Conditioned **T**emporal Prior for backbone-agnostic multimodal recommendation. Every feature-using recommender is retrained from scratch on OC-BASA features only, wrapped in one network with a frozen closed-form temporal prior and a frequency-conditioned fusion gate.

![CRAFT: cluster-aware OC-BASA features, temporal collective-EASE prior and the Freq-SAPF PriorFusionNetwork wrapper](images/CRAFT-Overview.png)

## Overview

CRAFT retrains every feature-using multimodal recommender from scratch in three stages:

1. **Align** text and image features with train co-consumption using **OC-BASA** (*Orthogonal-Complement Behavioral Anchored Spectral Alignment*, `src/common/ocbasa_aligner.py`). The blend weight is per content direction, `β_k = β(1 - S_k2/S_12)`, so the dominant content direction is kept exactly. The behavior target is the within-cluster block of the train PPMI; the number of clusters K is learned on held-out train items (`K = 1` is global OC-BASA).
2. **Build a prior**: a frozen, closed-form temporal collective-EASE item-item map from train interactions, their timing and the OC-BASA features (`src/common/prior_fusion.py`).
3. **Fuse** the prior with each model's scores inside `PriorFusionNetwork` through **Freq-SAPF** (*Frequency-Conditioned Adaptive Score-Level Prior Fusion*): `S(u,i) = z_u(s(u,i)) + α_i · z_u(R_u W)_i`, with `α_i = softplus(b + ω·φ(f_i))` and `φ` a clipped log of the item's train frequency `f_i`. Only `b` and `ω` are learned; the gate starts at `α = 0.5`.

BaPCA (top PPMI eigendirections inside the content subspace, no content blend) is an ablation baseline. Alignment choices (β, K, prior recipe) use held-out train items only; the epoch is chosen on validation and test is scored once. Whether the learned K beats global OC-BASA on test is not guaranteed by the probe and must be shown by the ablation.

## Data and models

Four Amazon 5-core datasets, with the benchmark's fixed train/validation/test split (the `x_label` column of the interaction files, about 74:13:13 by interaction count). Text features are 384-d (Sentence-BERT), image features 4096-d (CNN). The datasets live in `data/<dataset>/`.

| Dataset | # Users | # Items | # Interactions | Sparsity |
| :--- | ---: | ---: | ---: | ---: |
| Baby | 19,445 | 7,050 | 160,792 | 99.8827% |
| Sports | 35,598 | 18,357 | 296,337 | 99.9547% |
| Clothing | 39,387 | 23,033 | 278,677 | 99.9693% |
| Elec | 192,403 | 63,001 | 1,689,188 | 99.9861% |

The experiment registry has 21 models: 17 that read item features (ItemKNNCBF, VBPR, GRCN, MGCN, MSCA, MVGAE, SLMRec, SMORE, MMGCN, FREEDOM, PGL, DualGNN, BM3, LGMRec, DRAGON, MMGCF, LATTICE) form the CRAFT sweep, and 4 ID-only baselines (BPR, LightGCN, LayerGCN, SELFCFED_LGN) are baselines only.

## Results

### CRAFT: pending

### Raw baselines (Recall@20 / NDCG@20)

Test results of the 21 models on raw features (`reports/baseline_report.md`, `reports/benchmark_history.json`, 84 records; Recall/NDCG@10/50 are in the report).

| Model | Baby | Sports | Clothing | Elec |
| :--- | :---: | :---: | :---: | :---: |
| BPR | 0.0546 / 0.0234 | 0.0634 / 0.0289 | 0.0283 / 0.0129 | 0.0363 / 0.0159 |
| LightGCN | 0.0688 / 0.0299 | 0.0792 / 0.0356 | 0.0465 / 0.0208 | 0.0477 / 0.0223 |
| LayerGCN | 0.0803 / 0.0349 | 0.0885 / 0.0395 | 0.0547 / 0.0248 | 0.0559 / 0.0261 |
| SELFCFED_LGN | 0.0620 / 0.0283 | 0.0866 / 0.0385 | 0.0559 / 0.0249 | 0.0359 / 0.0154 |
| MGCN | 0.0946 / 0.0414 | 0.1071 / 0.0475 | 0.0900 / 0.0407 | 0.0619 / 0.0286 |
| SLMRec | 0.0792 / 0.0361 | 0.1011 / 0.0459 | 0.0673 / 0.0302 | 0.0659 / 0.0304 |
| FREEDOM | 0.0977 / 0.0417 | 0.1076 / 0.0478 | 0.0906 / 0.0405 | 0.0574 / 0.0256 |
| BM3 | 0.0857 / 0.0370 | 0.0959 / 0.0425 | 0.0612 / 0.0276 | 0.0637 / 0.0297 |
| SMORE | 0.1020 / 0.0454 | 0.1143 / 0.0507 | 0.0977 / 0.0442 | 0.0631 / 0.0290 |
| LGMRec | 0.0998 / 0.0441 | 0.1089 / 0.0485 | 0.0822 / 0.0366 | 0.0610 / 0.0278 |
| GRCN | 0.0833 / 0.0362 | 0.0879 / 0.0392 | 0.0654 / 0.0283 | 0.0527 / 0.0240 |
| MMGCN | 0.0615 / 0.0267 | 0.0592 / 0.0249 | 0.0332 / 0.0139 | 0.0333 / 0.0142 |
| PGL | 0.1013 / 0.0448 | 0.1172 / 0.0526 | 0.1042 / 0.0468 | 0.0658 / 0.0303 |
| ItemKNNCBF | 0.0415 / 0.0182 | 0.0565 / 0.0238 | 0.0751 / 0.0321 | 0.0204 / 0.0088 |
| DRAGON | 0.0987 / 0.0436 | 0.1129 / 0.0509 | 0.0935 / 0.0425 | 0.0655 / 0.0300 |
| MSCA | 0.1032 / 0.0461 | 0.1147 / 0.0509 | 0.0922 / 0.0417 | 0.0571 / 0.0262 |
| LATTICE | 0.0833 / 0.0366 | 0.0950 / 0.0423 | 0.0688 / 0.0313 | 0.0570 / 0.0263 |
| DualGNN | 0.0803 / 0.0351 | 0.0881 / 0.0396 | 0.0628 / 0.0280 | 0.0529 / 0.0243 |
| VBPR | 0.0718 / 0.0308 | 0.0853 / 0.0375 | 0.0498 / 0.0232 | 0.0241 / 0.0093 |
| MMGCF | 0.0848 / 0.0370 | 0.0896 / 0.0397 | 0.0605 / 0.0270 | 0.0572 / 0.0258 |
| MVGAE | 0.0735 / 0.0319 | 0.0728 / 0.0314 | 0.0434 / 0.0186 | 0.0453 / 0.0197 |

**Raw checkpoints are not included.** `main.py` skips a baseline cell only when its history record *and* its `saved/<Model>-<dataset>-raw-best.pth` checkpoint exist, and the paired significance tests need those checkpoints. Without them `./run_baseline.sh` retrains the raw cells and replaces the shipped numbers with the new run (retraining is deterministic only up to hardware and seed); to reuse the shipped baseline, put the matching `saved/*-raw-*.pth` files into `saved/`.

## Reproducing

```bash
pip install -r requirements.txt

./run_baseline.sh -m all -d all     # raw baselines      -> reports/baseline_report.md
./run_alignment.sh --bapca          # features + prior   -> reports/alignment_report.md
./run_craft.sh                      # CRAFT training     -> reports/craft_report.md
                                    #                       reports/improvement_significance.md
./run_ablation.sh -m all -d all --resume       # ablation -> reports/ablation.md
./run_all.sh                        # all four steps in order

python scripts/generate_report_figures.py      # figures  -> images/report_figures/
python scripts/visualize_ocbasa_spaces.py      # feature-space figures -> images/ocbasa_feature_exploration/
python scripts/build_dashboard.py              # refresh the data inlined in index.html

./run_craft.sh -m "FREEDOM BM3" -d baby        # a subset
./run_craft.sh --force_retrain                 # retrain cells that are already complete
./run_ablation.sh -d baby --smoke              # 2-epoch wiring check of the ablation
```

Every script has `--help` and picks its Python from `$VIRTUAL_ENV`, `./.venv`, `../.venv` or `python3`. They use `${var^^}` and so need bash >= 4 (Linux, or `brew install bash` on macOS).

| Step | Command | Main outputs |
| :--- | :--- | :--- |
| Baselines | `python main.py -m <models> -d <datasets>` | `saved/<Model>-<dataset>-raw-best.pth` |
| Alignment | `python main.py --align -d all [--bapca] [--force]` | `data/<dataset>/craft/features/{text,image}_feat_ocbasa.npy` (+ `behavior_clusters.npy`), `craft/craft_features.json` (β, K, recipe), `craft/prior/craft_W_*` |
| CRAFT | `python main.py --craft -m all -d all` | `saved/<Model>-<dataset>-craft-best.pth`, per-user dumps in `saved/per_user/` |
| Ablation | `python main.py --ablation -d all -m all --resume` | `reports/ablation.md`, `reports/ablation_<dataset>.json` |

Steps 1 and 2 are independent; step 3 needs step 2, and its significance tests need step 1's checkpoints. The ablation needs the matched raw/CRAFT history from steps 1 and 3 plus the current features/prior from step 2. Completed cells are skipped. Fusion options (`--cfg key=value`): `fusion_gate` (`freq`/`sapf`/`fixed`), `fusion_alpha` (initial α at φ = 0, default 0.5), `fusion_omega` (initial ω of the `freq` gate, default 0), `fusion_cphi` (clip of φ, default `log 30`), `fusion_lr` (default 0.01, own optimiser group) and `fusion_users` (caps users per fused batch for small devices).

```bash
python scripts/eval_significance.py -m all -d all --base raw --treat craft
```

Generated features, caches and checkpoints are gitignored; the reports are committed.

**Checkpoints.** Only `saved/<Model>-<dataset>-<raw|craft>-best.pth` is kept per finished cell (weights plus config and best metrics, no optimizer state). While a cell trains, `*-latest.pth` (weights plus Adam and scheduler state, about 2.5x larger) is written every epoch as the mid-run resume point, so an interrupted run continues from its last epoch instead of epoch 0. It is deleted automatically once the cell finishes (early stop or last epoch), and kept if the run is interrupted or diverges. Resume is automatic for baseline and CRAFT cells and is discarded if the OC-BASA features were re-exported since. Ablation cells resume only with `--resume`; a plain ablation run always retrains. Pass `--no_save_latest` (any run script, `./run_all.sh --no_save_latest` forwards it to every step) to skip the resume file, in which case an interrupted cell restarts from epoch 0.

### Ablation arms

Every arm changes one ingredient and is compared with the matched `raw` / `craft` cells:

| Arm | Features | Prior wrapper / gate | Question |
| :--- | :--- | :--- | :--- |
| `raw` | raw | none | baseline (history) |
| `ocbasa_only` | OC-BASA | none | what does the alignment alone give? check: not below `raw` for MMGCN and VBPR on any dataset |
| `bapca_only` | BaPCA | none | does the content anchoring of OC-BASA matter? |
| `raw_fixed` | raw | `α = 0.5` frozen | the prior without any learned gate |
| `raw_sapf` | raw | one learned α (`fusion_gate=sapf`) | does learning α help? |
| `raw_freqsapf` | raw | `α_i(f)` (`fusion_gate=freq`) | does conditioning on frequency help? |
| `craft` | OC-BASA | `α_i(f)` | the full method (history) |

## Repository layout

```
|-- main.py                  # entry point: raw, --align, --craft, --ablation
|-- run_baseline.sh          # step 1
|-- run_alignment.sh         # step 2
|-- run_craft.sh             # step 3 + significance
|-- run_ablation.sh          # step 4
|-- run_all.sh               # steps 1-4
|-- index.html               # interactive dashboard (data inlined by scripts/build_dashboard.py)
|-- scripts/
|   |-- eval_fusion.py       # alignment driver (called by --align)
|   |-- eval_significance.py # per-user dumps and paired tests
|   |-- ablation.py          # ablation arms (standalone too)
|   |-- generate_report_figures.py
|   |-- visualize_ocbasa_spaces.py
|   |-- build_dashboard.py
|-- reports/                 # baseline report and history (CRAFT reports are written here)
|-- images/                  # CRAFT overview figure (.drawio source + .png)
|-- evaluation/              # upstream MMRec reference results
|-- data/                    # datasets (gitignored); data/<ds>/ keeps only the raw files, generated ones go to
|                            #   data/<ds>/craft/ (features/, prior/, craft_features.json) and data/<ds>/cache/ (kNN graphs)
|-- saved/                   # checkpoints and per-user metrics (gitignored)
|-- src/
|   |-- common/              # ocbasa_aligner.py, prior_fusion.py, trainer.py, ...
|   |-- configs/             # YAML configurations
|   |-- models/              # model implementations (unchanged by the CRAFT pipeline)
|   |-- utils/               # data loading, evaluation, model builder, UI
|-- requirements.txt
|-- LICENSE
```

`images/CRAFT-Overview.drawio` is the editable source of the overview figure (hand-edited in draw.io, with a few embedded icon images; re-export with `drawio -x -f png -s 3 -o images/CRAFT-Overview.png images/CRAFT-Overview.drawio`); `images/MMRec.png` is the upstream MMRec framework figure.

## License

MIT, see [LICENSE](LICENSE). Built on [MMRec](https://github.com/enoche/MMRec) (*Zhou et al., arXiv:2302.04473*); the prior builds on EASE (*Steck, WWW 2019*) and collective EASE (*Jeunen et al., RecSys 2020*).
