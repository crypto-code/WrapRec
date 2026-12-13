# CRAFT-MMRec

A small benchmark for multimodal recommenders, built on [MMRec](https://github.com/enoche/MMRec): the same backbone trained on its raw features (**baseline**) versus the same backbone inside a **wrapper** that is trained together with it from scratch (**improved**). Two scripts, two kinds of report.

## Data and models

Four Amazon 5-core datasets, with the benchmark's fixed train/validation/test split (the `x_label` column of the interaction files, about 74:13:13 by interaction count). Text features are 384-d (Sentence-BERT), image features 4096-d (CNN). The datasets live in `data/<dataset>/`.

| Dataset | # Users | # Items | # Interactions | Sparsity |
| :--- | ---: | ---: | ---: | ---: |
| Baby | 19,445 | 7,050 | 160,792 | 99.8827% |
| Sports | 35,598 | 18,357 | 296,337 | 99.9547% |
| Clothing | 39,387 | 23,033 | 278,677 | 99.9693% |
| Elec | 192,403 | 63,001 | 1,689,188 | 99.9861% |

The experiment registry has 21 models: 17 that read item features (ItemKNNCBF, VBPR, GRCN, MGCN, MSCA, MVGAE, SLMRec, SMORE, MMGCN, FREEDOM, PGL, DualGNN, BM3, LGMRec, DRAGON, MMGCF, LATTICE) are the wrapper sweep, and 4 ID-only baselines (BPR, LightGCN, LayerGCN, SELFCFED_LGN) are baselines only.

## Results

## Baseline results (Recall@20 / NDCG@20)

Test results of the 21 models on raw features (`reports/baseline.md`, `reports/benchmark_history.json`, 84 records; Recall/NDCG@10/50 are in the report).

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

**Stored results are enough to skip a cell.** A cell is not retrained when its result is stored; `main.py` looks it up in `reports/benchmark_history.json`, then (for a wrapper) in `reports/<wrapper>_results.json`, then in the report's own HTML table (`reports/baseline.md`, `reports/<wrapper>_results.md`), so the shipped 84 baseline numbers are reused without any checkpoint and a report copied on its own restores its results (the history and report files are rewritten from the union, never shrunk). Checkpoints (`saved/*-raw-best.pth`) are only needed for the paired significance tests; `--force_retrain` retrains regardless.

## Running

```bash
pip install -r requirements.txt

./run_baseline.sh                                     # raw backbones, ALL models x ALL datasets (the default) -> reports/baseline.md
./run_improved.sh --wrapper trivial -m VBPR -d baby   # wrapped backbones       -> reports/trivial_results.md
./run_improved.sh --wrapper adapter                   # all 21 models x all datasets (the default; unsupported cells SKIPPED)
./run_improved.sh --wrapper adapter -m multimodal -d all
./run_improved.sh --wrapper adapter+distill -m "MGCN FREEDOM" -d baby    # stacked wrappers, inner first
./run_improved.sh --wrapper distill -m VBPR -d baby --cfg wrapper_kd_weight=0.3   # wrapper hyper-parameters

python scripts/eval_significance.py --wrapper adapter    # paired tests vs baseline -> reports/adapter_significance.md
```

**Live dashboard.** Both run scripts start a web page (default `http://127.0.0.1:8765`, dark theme; `--dashboard-port N`, `--no-dashboard` to skip) that shows the queue, the cell being trained with its loss/validation/test curves, an auto-drawn data-flow diagram of the wrapper stack around the backbone (read from the live module tree, so new wrappers appear without extra code; saved in `reports/model_graphs.json`, and for cells never built here drawn from the wrapper sources, so the model is shown even when every cell is already stored), and baseline vs wrapper results. After each finished wrapped cell a paired significance test runs in the background and fills in the table (`pending` until it finishes). The run script owns the server: when every cell is done (or skipped because it is already stored, which still shows up in the dashboard) the dashboard stays live with the results until you press `q` or Ctrl-C, then the server stops and `reports/live/` (a scratch folder, rebuilt on every launch) is deleted. Without a terminal (nohup, CI) the dashboard stops with the run unless you pass `--keep-dashboard`. A server already started by another run is reused. On a remote machine use `ssh -L 8765:127.0.0.1:8765 <host>`. It can also be started alone: `python scripts/dashboard.py` (add `--clean_on_exit` to delete its live folder when it stops).

`run_improved.sh` reads each cell's hyper-parameters from `run_baseline.sh --print-args`, so the wrapper is the only difference between a baseline and an improved cell. Both use the same trainer and evaluation protocol; finished cells (stored result, see above) are skipped, `--force_retrain` redoes them. Cells a wrapper cannot wrap (for example a trainable adapter around the non-gradient ItemKNNCBF) are listed as `SKIPPED` with the reason. The scripts need bash >= 4 (`brew install bash` on macOS) and pick their Python from `$VIRTUAL_ENV`, `./.venv`, `../.venv` or `python3`.

Reports use the HTML tables of `reports/baseline.md`; the wrapper report adds a "wrapper vs Baseline" section. Run state lives in `reports/benchmark_history.json` (key: dataset, model, feature mode = `raw` or the wrapper name), mirrored by `reports/<wrapper>_results.json` for wrapper runs; checkpoints are `saved/<Model>-<dataset>-<raw|wrapper>-best.pth` (`+` stays in the tag, `_` in the report file name). While a cell trains, `*-latest.pth` is written each epoch so an interrupted run resumes (`--no_save_latest` to disable).

## Wrappers

A wrapper is a `GeneralRecommender` that holds another `GeneralRecommender` (`self.backbone`) and decides the loss and the prediction. The trainer sees only the wrapper, so any backbone works unchanged.

| Wrapper | What it does |
| :--- | :--- |
| `trivial` | calls the backbone as is; must reproduce the baseline exactly (parity control) |
| `adapter` | per-modality low-rank residual adapter on the item features (zero-initialised, so step 0 equals the baseline); kNN graphs are rebuilt from the adapted features |
| `fusion` | output-level fusion of the backbone scores with a content-head score (row z-scores, `wrapper_gamma`) |
| `distill` | content head as a teacher: KL on non-train candidates strengthens the backbone; the deployed score is the backbone's |
| `roar` | stand-alone: history pseudo-user (Mamba/GRU/mean), prototype bank, residual scorer with its own loss, validation-selected blend `c` (see `src/wrappers/roar.py`) |

Stacking: `--wrapper a+b` builds `B(A(backbone))`; put input-side wrappers (`adapter`) first and output-side ones (`fusion`, `distill`) last. `roar` cannot be stacked.

**Writing a wrapper** = one file in `src/wrappers/`:

```python
from wrappers import register_wrapper
from wrappers.base import GeneralRecommenderWrapper

@register_wrapper("mine")
class Mine(GeneralRecommenderWrapper):
    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.head = nn.Linear(...)                 # parameters must exist now (the optimiser is built once)
    def calculate_loss(self, interaction):         # scalar tensor, or a tuple summed by the trainer
        return self.backbone.calculate_loss(interaction) + ...
    def full_sort_predict(self, interaction):      # [batch, n_items] scores
        return self.backbone.full_sort_predict(interaction)
```

It is picked up automatically (`--wrapper mine`). Hyper-parameters come from `self.hp("key", default)` and are set with `--cfg wrapper_key=value`; `supports(backbone, config)` can reject a backbone; `wrapper_params()` lists the wrapper's own parameters (optional `wrapper_lr` / `wrapper_wd` group). Backbones expose `set_modal_features`, `rebuild_feature_graphs` and `user_tables` so wrappers can change features or user tables without knowing the model.

## Repository layout

```
|-- main.py                  # entry point: baseline, or --wrapper NAME
|-- run_baseline.sh          # raw backbones + the per-cell hyper-parameter registry
|-- run_improved.sh          # wrapped backbones
|-- scripts/eval_significance.py   # per-user dumps and paired tests, baseline vs wrapper
|-- scripts/dashboard.py + dashboard.html   # live web dashboard (stdlib server, single page)
|-- scripts/start_dashboard.sh     # sourced by the run scripts to launch it
|-- scripts/fonts/                 # bundled Ubuntu font (Ubuntu Font Licence, UFL.txt)
|-- reports/                 # baseline.md, <wrapper>_results.md, <wrapper>_significance.md, benchmark_history.json
|-- images/                  # upstream MMRec figure and logo
|-- evaluation/              # upstream MMRec reference results
|-- data/                    # datasets (gitignored); data/<ds>/cache/ holds kNN graphs
|-- saved/                   # checkpoints and per-user metrics (gitignored)
|-- src/
|   |-- wrappers/            # GeneralRecommenderWrapper, the registry and the wrappers
|   |-- common/              # trainer, GeneralRecommender, losses, encoders
|   |-- configs/             # YAML configurations
|   |-- models/              # backbones
|   |-- utils/               # data loading, evaluation, model builder, terminal UI
|-- requirements.txt
|-- LICENSE
```

## License

MIT, see [LICENSE](LICENSE). Built on [MMRec](https://github.com/enoche/MMRec) (*Zhou et al., arXiv:2302.04473*).
