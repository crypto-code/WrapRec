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

Before choosing a backbone, check which [training batch](DATA_PIPELINE.md#training-batches) it emits. Use `supports` to declare prerequisites such as a modality, sampled negatives, or a usable feature/score path. Keep objects derived from the train split reproducible from the same IDs and files.

## Implement a text score bias

This example learns an item-level prior from text features. A shared linear head ranks the batch's positive text features above its sampled negatives. The backbone keeps its own loss; the prediction adds the head's score to each item column. The head starts at zero, so it initially leaves the backbone's scores unchanged.

Save this as `src/wrappers/text_bias.py`:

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

`text` is a fixed `[N, D_text]` buffer, reconstructed from the backbone's text table on reload. `head` is a trainable child module, so the trainer's optimizer and the checkpoint both include it. `hp("text_bias_scale", 0.1)` reads `wrapper_text_bias_scale`; the default lives in the class. Module discovery needs only the decorator and the file under `src/wrappers/`.

## Run the wrapper

From the checkout root after [installing](README.md#install) and [preparing `baby`](DATA_PIPELINE.md#prepare-a-dataset) with its text features:

```bash
./run_improved.sh --help
./run_improved.sh --wrapper text_bias -m VBPR -d baby -e 1 --no-dashboard \
  --cfg use_gpu=false eval_batch_size=256 wrapper_text_bias_scale=0.1
```

The help output lists `text_bias`. The run uses VBPR's triplet batches and writes `saved/text_bias/VBPR-baby-text_bias-best.pth` and `reports/text_bias_results.md`. A backbone without text or negative sampling is reported as `SKIPPED`. For a full trial after this one-epoch check, use `--force_retrain` to replace the smoke run, and [match the baseline settings](BASELINES.md#compare-the-same-cell).

## Reload and score

[`load_checkpoint_model`](../scripts/eval_significance.py) rebuilds the backbone and wrapper from the saved config and data before loading their weights. With the same files and wrapper module in place:

```bash
PYTHONPATH=src python - <<'PY'
import torch

from scripts.eval_significance import load_checkpoint_model

run = load_checkpoint_model("VBPR", "baby", "text_bias", "saved", "cpu")
batch = next(iter(run.valid_data))
with torch.no_grad():
    scores = run.model.full_sort_predict(batch)
assert scores.shape == (batch[0].numel(), run.model.n_items)
assert torch.isfinite(scores).all()
print(tuple(scores.shape))
PY
```

These are pre-mask scores. For a checkpoint comparison, use the [paired evaluator](RESULTS.md#paired-significance).

## Check your own wrapper

- Run a real batch through `calculate_loss` and backpropagate the sum. Check finite loss components and gradients on the intended wrapper and backbone parameters. Test the unsupported batch or modality paths you declare in `supports`.
- Check evaluation scores on a real user batch: shape `[B, N]`, column `j` for item `j`, and a fresh writable tensor (the trainer masks it in place). For a no-op setting, compare raw scores with the same backbone weights.
- If you change item features, verify the backbone actually reads the new values and refreshes any derived graphs as intended. If you cache a representation or fit a blend weight, verify it can be rebuilt or restored from the same train data and saved state. Tune any selection rule on validation only.
- If you claim stack support, run the intended order and reload a checkpoint for the entire stack. Keep the wrapper code and resolved settings with the experiment so it can be scored later.
