# Add a research wrapper

Add one Python module to [`src/wrappers/`](../src/wrappers/) and register its class with `@register_wrapper("name")`. The trainer calls `calculate_loss` for training batches and `full_sort_predict` for evaluation batches. Use `__init__(config, dataloader, backbone)` to define any new parameters, buffers, and hyperparameters. The [wrapper contract](WRAPPERS.md#contract) lists what the framework supplies and which hooks are optional.

## Choose what to wrap

| Research change | Start from | Define in your wrapper |
| --- | --- | --- |
| Verify the wrapper plumbing | [`trivial`](../src/wrappers/trivial.py) | Delegate the loss and scores to the backbone. |
| Change item features before the backbone reads them | [`adapter`](../src/wrappers/adapter.py) | Define the feature transform and when to install it; refresh any derived feature graphs when needed. |
| Change the recommendation ranking | [`fusion`](../src/wrappers/fusion.py) | Define the auxiliary scorer, how it is trained, and how its scores combine with the backbone. |
| Change the objective while serving the backbone's scores | [`distill`](../src/wrappers/distill.py) | Define the extra loss and which parameters it can update. |
| Add history-based scoring with validation tuning | [`chase`](../src/wrappers/chase.py) and [`muse`](../src/wrappers/muse.py) | Define the train-only history representation, training visibility, and validation-only selection rule. |

Before choosing a backbone, check its [batch layout](DATA_PIPELINE.md#training-batches) and declare the compatible `protocols` on your class. The default training protocol is sequential; this tutorial explicitly runs static because its loss expects user/item triplets. For MMSeq input wrappers, use the [sequential contract](wrappers/README.md#shared-sequential-wrapper-contract). Use `supports` to declare feature or scoring prerequisites.

## Prepare the demo inputs

From the checkout root, [install the dependencies](README.md#install) and activate `.venv`. Generate the registered `wrapper_demo` dataset once; this command refuses to overwrite an existing demo folder:

```bash
python scripts/make_demo_data.py --protocol static
```

| File created under `data/wrapper_demo/` | Contents |
| --- | --- |
| `wrapper_demo.inter` | 16 users, 64 items, five train interactions plus one validation and one test interaction per user. The loader uses `userID`, `itemID`, and `x_label`; timestamps are also included. |
| `text_feat.npy` | `float32 [64, 8]`; row `j` describes item `j`. This is the tutorial head's input. |
| `image_feat.npy` | `float32 [64, 12]`; VBPR can use both feature tables. |

The example uses VBPR, which supplies user/positive/negative triplets and a scoring method for the full catalog. The demo is generated locally and needs no dataset download.

## Implement a text score bias

This example learns an item-level prior from text features. A shared linear head ranks the batch's positive text features above its sampled negatives. The backbone keeps its own loss; the prediction adds the head's score to each item column. The head starts at zero, so it initially leaves the backbone's scores unchanged.

From the checkout root, create `src/wrappers/text_bias.py` and paste the entire block into that file:

```python
from torch import nn
from torch.nn import functional as F

from . import register_wrapper
from .base import GeneralRecommenderWrapper


@register_wrapper("text_bias")
class TextBias(GeneralRecommenderWrapper):
    """Add a trainable text-based item bias to full-catalog scores."""

    side = "output"

    @classmethod
    def supports(cls, backbone, config):
        if backbone.modal_features["t"] is None:
            return False, "text_bias needs text item features"
        if not config["use_neg_sampling"] or config["use_full_sampling"]:
            return False, "text_bias needs (user, positive, negative) batches"
        return True, ""

    def __init__(self, config, dataloader, backbone):
        super().__init__(config, dataloader, backbone)
        text = backbone.modal_features["t"]
        self.register_buffer("text", F.normalize(text.detach().float(), dim=-1), persistent=False)
        self.head = nn.Linear(text.shape[1], 1, bias=False)
        nn.init.zeros_(self.head.weight)
        self.scale = float(self.hp("text_bias_scale", 0.1))

    def forward(self, features):
        return self.head(features).squeeze(-1)

    def calculate_loss(self, interaction):
        base_loss = self.backbone_loss(interaction)
        pos, neg = interaction[1], interaction[2]
        bias_loss = F.softplus(self(self.text[neg]) - self(self.text[pos])).mean()
        parts = base_loss if isinstance(base_loss, tuple) else (base_loss,)
        return (*parts, bias_loss)

    def full_sort_predict(self, interaction):
        scores = self.backbone_scores(interaction)
        return scores + self.scale * self(self.text)  # [B, N] + [N]
```

| Example method | Input | Return value or effect |
| --- | --- | --- |
| `supports` | The fresh VBPR backbone and resolved config | `(True, "")` for text features with triplet sampling; otherwise `(False, reason)` and the cell is skipped. |
| `__init__` | `config`, the training `dataloader`, and `backbone` | Returns `None`. Registers the normalized text buffer `[64, 8]` and a trainable linear head with weight `[1, 8]`. |
| `forward` | Text rows `float32 [K, 8]`, same device as the head | `float32 [K]`, one bias per row. `K` is the number of selected items or the full catalog. |
| `calculate_loss` | `torch.long [3, B]`: users, positives, negatives | `(base_loss, bias_loss)` with one element in each term. The private head is trained by `softplus(bias(neg) - bias(pos))`, averaged over the batch. |
| `full_sort_predict` | `[users, train_mask]`, described in the [evaluation contract](WRAPPERS.md#required-methods-and-return-values) | A new `[B, 64]` tensor: VBPR's scores plus `scale * bias`, broadcast across users. The trainer applies the mask after the call. |

`text` is reconstructed from the matching text file on reload. `head` is a trainable child module and its weight is checkpointed. `hp("text_bias_scale", 0.1)` reads `wrapper_text_bias_scale`; the default lives in the class. Module discovery uses the decorator in `src/wrappers/text_bias.py`.

## Run the wrapper

From the checkout root, confirm that `text_bias` appears in the launcher's `Wrappers:` line, then train one epoch on the demo:

```bash
./run_improved.sh --help
./run_improved.sh --protocol static --wrapper text_bias -m VBPR -d wrapper_demo -e 1 -b 16 --no-dashboard \
  --device auto --cfg eval_batch_size=4 wrapper_text_bias_scale=0.1
```

The run writes `saved/text_bias/VBPR-wrapper_demo-text_bias-best.pth` and `reports/text_bias_results.md`. `--device auto` selects CUDA, MPS, or CPU in that order; use `--device mps` to require Metal or `--device cpu` to compare against CPU. If you rerun this cell after editing the wrapper, add `--force_retrain` to replace its saved result. For a research trial, select the real dataset in place of `wrapper_demo` and [match the baseline settings](BASELINES.md#compare-the-same-cell).

## Reload and score

[`load_checkpoint_model`](../scripts/eval_significance.py) rebuilds the backbone and wrapper from the saved model config and this checkout's `data/` directory before loading their weights. For data stored elsewhere, pass `data_dir=` with the parent directory of `wrapper_demo/`. With the same files and wrapper module in place:

```bash
PYTHONPATH=src python - <<'PY'
import torch

from scripts.eval_significance import load_checkpoint_model

run = load_checkpoint_model("VBPR", "wrapper_demo", "text_bias", "saved", "auto")
batch = next(iter(run.valid_data))
users, train_mask = batch
with torch.no_grad():
    scores = run.model.full_sort_predict(batch)
assert users.shape == (4,) and users.dtype == train_mask.dtype == torch.long
assert train_mask.shape == (2, 20)  # five train pairs for each of the four users
assert scores.shape == (4, 64) and scores.device == users.device
assert torch.isfinite(scores).all()
print(f"scores={tuple(scores.shape)}, dtype={scores.dtype}, device={scores.device}")
PY
```

Expect `scores=(4, 64), dtype=torch.float32, device=...`. These are pre-mask scores; column `j` is item `j`. For a checkpoint comparison, use the [paired evaluator](RESULTS.md#paired-significance).

## Check your own wrapper

- Run a real batch through `calculate_loss` and backpropagate the sum. Check finite loss components and gradients on the intended wrapper and backbone parameters. Test the unsupported batch or modality paths you declare in `supports`.
- Check evaluation scores on a real user batch: shape `[B, N]`, column `j` for item `j`, and a fresh writable tensor (the trainer masks it in place). For a no-op setting, compare raw scores with the same backbone weights.
- If you change item features, verify the backbone actually reads the new values and refreshes any derived graphs as intended. If you cache a representation or fit a blend weight, verify it can be rebuilt or restored from the same train data and saved state. Tune any selection rule on validation only.
- If you claim stack support, run the intended order and reload a checkpoint for the entire stack. Keep the wrapper code and resolved settings with the experiment so it can be scored later.
