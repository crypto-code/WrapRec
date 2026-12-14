<div>
  <h1>
    <img src="./images/logo.png" height=80px align="left"/>
    WrapRec: Model-Agnostic Plug-In Wrappers<br/>for Multimodal Recommendation
  </h1>
</div>

WrapRec is a wrapper framework for multimodal recommender backbones. It wraps any recommender (such as VBPR, MGCN, or FREEDOM) in a stackable, jointly trained plug-in for adapters, distillation, or content scoring. It then benchmarks each wrapped model against its raw baseline on Amazon 5-core datasets.

Built on [MMRec](https://github.com/enoche/MMRec).

The same backbone is trained on its raw features (**baseline**) versus the same backbone inside a **wrapper** that is trained together with it from scratch (**improved**). Two scripts produce two kinds of reports.

## Data and models

Four Amazon 5-core datasets, with the benchmark's fixed train/validation/test split (the `x_label` column of the interaction files, about 74:13:13 by interaction count). Text features are 384-d (Sentence-BERT), image features 4096-d (CNN). The datasets live in `data/<dataset>/`.

| Dataset | # Users | # Items | # Interactions | Sparsity |
| :--- | ---: | ---: | ---: | ---: |
| Baby | 19,445 | 7,050 | 160,792 | 99.8827% |
| Sports | 35,598 | 18,357 | 296,337 | 99.9547% |
| Clothing | 39,387 | 23,033 | 278,677 | 99.9693% |
| Elec | 192,403 | 63,001 | 1,689,188 | 99.9861% |

The experiment registry has 21 models: 17 that read item features (ItemKNNCBF, VBPR, GRCN, MGCN, MSCA, MVGAE, SLMRec, SMORE, MMGCN, FREEDOM, PGL, DualGNN, BM3, LGMRec, DRAGON, MMGCF, LATTICE) are the wrapper sweep, and 4 ID-only baselines (BPR, LightGCN, LayerGCN, SELFCFED_LGN) are baselines only.

## Baseline results (Recall@20 / NDCG@20)

Test results of the 21 models on raw features (`reports/baseline.md`, `reports/baseline_results.json`, 84 records; Recall/NDCG@10/50 are in the report).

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

## Quick start

```bash
pip install -r requirements.txt

./run_baseline.sh                                     # raw backbones, all models x all datasets -> reports/baseline.md
./run_improved.sh --wrapper adapter                   # every backbone inside a wrapper         -> reports/adapter_results.md
./run_improved.sh --wrapper trivial -m VBPR -d baby   # one model, one dataset (parity check: equals the baseline)
./run_improved.sh --wrapper adapter+distill -m "MGCN FREEDOM" -d baby   # stacked wrappers, inner first
./run_improved.sh --wrapper compass -m multimodal     # the 17 feature-reading backbones x all datasets (chase / muse work the same way)
```

- Finished cells are not retrained: a result already stored in `reports/` is reused (`--force_retrain` redoes it).
- `run_improved.sh` uses each cell's hyper-parameters from `run_baseline.sh`, so the wrapper is the only difference.
- Wrapper options are passed as `--cfg wrapper_<key>=VALUE`.
- Weights are saved to `saved/baseline/` and `saved/<wrapper>/` (a stack `a+b` goes to `saved/a_b/`).
- Paired significance tests against the baseline: `python scripts/eval_significance.py --wrapper adapter`.
- Needs bash >= 4 (`brew install bash` on macOS).

Both scripts also open a live dashboard (default `http://127.0.0.1:8765`, the next free port if busy) with the queue, training curves, a diagram of the model and baseline vs wrapper results. It stays up after the run until you press `q` or Ctrl-C. Use `--no-dashboard` to skip it.

## Wrappers

A wrapper is a `GeneralRecommender` that holds another one (`self.backbone`) and controls its loss and prediction, so any backbone works unchanged and wrappers can be stacked (`--wrapper a+b`).

`./run_improved.sh --help` lists the registered wrappers. There are eight:

| Wrapper | Acts on | Stackable | What it does |
| :--- | :--- | :---: | :--- |
| `trivial` | nothing | yes | calls the backbone as is (parity control: must equal the baseline) |
| `adapter` | input | yes | low-rank residual adapter on the item features; kNN graphs follow the adapted features |
| `fusion` | output | yes | fuses backbone scores with a content-head score |
| `distill` | training | yes | content head as a teacher for the backbone; the deployed score is the backbone's |
| `roar` | both | no | history-based pseudo-user with a residual scorer and its own loss (`src/wrappers/roar.py`) |
| `chase` | output (both with the optional user path) | no | CHASE (Content-History Auxiliary Scorer, Evaluation-gated): untouched backbone plus a content-only Mamba scorer over the user's history, ranked as `z(backbone) + c * z(scorer)` with `c` chosen on validation (`c=0` is the baseline); optional user path for weak ID backbones (`src/wrappers/chase.py`) |
| `muse` | both | no | MUSE: `chase` plus distillation of the scorer into the backbone on non-training items (`wrapper_kd_weight=0` gives `chase`; `src/wrappers/muse.py`) |
| `compass` | output (both if `kd_weight>0`) | no | COMPASS: the `chase`/`muse` scorer made co-purchase-aware (cross-fitted train-only item graph filtering the item codes, plus a direct evidence channel), conditioned on user archetypes (top-k routed over an over-provisioned bank, with an archetype prior and experts) and gated by evidence-based shrinkage `a = n/(n+kappa)`; the backbone is trained as in the baseline unless `kd_weight>0` (`src/wrappers/compass.py`, `src/wrappers/modules/copurchase.py`, `src/wrappers/modules/archetypes.py`) |

Notes on the content-scorer wrappers (`chase`, `muse`, `compass`):

- They need at least one modality feature tensor, cannot be stacked, and keep `c = 0` (the plain backbone) among the candidate blend weights, so a cell can fall back to the baseline.
- Options are `--cfg wrapper_<key>=VALUE`; each wrapper's docstring lists its keys. For COMPASS the main switches are `cop` (co-purchase), `route` (archetypes), `prior`, `rank`, `archetypes`, `top_k` and `kd_weight`; `cop=0 route=0` reduces it to the plain scorer.
- Backbones trained without negative sampling (BM3) get one random negative per user in the scorer's loss.
- Theory documents (one level above this folder): `scratchpad.md` (MUSE and the scorer now called CHASE, still titled WEAVE there) and `scratchpad_compass.md` (COMPASS).
- `python scripts/eval_significance.py --wrapper compass --vs muse` pairs two wrappers instead of a wrapper against the baseline.

**Add a wrapper** by dropping one file into `src/wrappers/`:

```python
from wrappers import register_wrapper
from wrappers.base import GeneralRecommenderWrapper

@register_wrapper("mine")
class Mine(GeneralRecommenderWrapper):
    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        self.head = nn.Linear(...)                 # create parameters here
    def calculate_loss(self, interaction):         # scalar tensor, or a tuple
        return self.backbone.calculate_loss(interaction) + ...
    def full_sort_predict(self, interaction):      # [batch, n_items] scores
        return self.backbone.full_sort_predict(interaction)
```

It is picked up automatically: `./run_improved.sh --wrapper mine`.

## Repository layout

```
main.py              entry point (baseline, or --wrapper NAME)
run_baseline.sh      raw backbones + per-cell hyper-parameters
run_improved.sh      wrapped backbones
scripts/             significance tests, live dashboard
src/wrappers/        wrapper base class and the wrappers
src/models/          backbones
src/common/          trainer, base recommender, losses
reports/             baseline.md + baseline_results.json, <wrapper>_results.md + <wrapper>_results.json
saved/               checkpoints (gitignored)
data/                datasets (gitignored)
```

## License

MIT, see [LICENSE](LICENSE). Built on [MMRec](https://github.com/enoche/MMRec) (*Zhou et al., arXiv:2302.04473*).
