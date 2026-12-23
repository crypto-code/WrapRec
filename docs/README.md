# Run a WrapRec experiment

WrapRec compares a **backbone** (a recommender such as VBPR) with the same backbone inside a **wrapper** (a plug-in that changes its inputs, loss, or scores). Each arm is built and trained from scratch on the same split. Start with the [wrapper tutorial](CONTRIBUTING.md) to add a research method, or use a [built-in wrapper](WRAPPERS.md#built-in-wrappers).

## Install

From the checkout root, use a Python environment with a PyTorch build for your platform:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The shell launchers require Bash 4+. On macOS, install a recent Bash (for example, `brew install bash`) and make sure `bash --version` finds it on `PATH`. On an Intel Mac, use Python 3.12 to create the environment; the requirements select NumPy 1.x for the available PyTorch wheel. For CUDA, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install a build for your driver before installing the requirements. [Device selection](DEVICES.md) defaults to CUDA -> MPS -> CPU.

## First benchmark

Place `baby.inter` in `data/baby/` (see [dataset setup](DATA_PIPELINE.md#prepare-a-dataset)). Run one epoch of the pass-through wrapper around the ID-only BPR model on CPU:

```bash
./run_improved.sh --wrapper trivial -m BPR -d baby -e 1 --no-dashboard \
  --device cpu --cfg eval_batch_size=256
```

Read `reports/trivial_results.md` for the finished cell (one model/dataset pair). This is a pipeline check. For a parity comparison, run [both arms](BASELINES.md#compare-the-same-cell) with the same seed and training settings. If a cell already has results, the launcher can reuse them; see [repeat or resume a run](RESULTS.md#repeat-or-resume-a-run).

## Run on multimodal data

Add the [aligned item features](DATA_PIPELINE.md#item-feature-files) for `baby` and try an input adapter:

```bash
./run_improved.sh --wrapper adapter -m VBPR -d baby --cfg wrapper_rank=32
```

The launcher uses the baseline's per-cell backbone settings and opens a [live dashboard](RESULTS.md#live-dashboard). Keep `-m` and `-d` explicit when trying a wrapper; the shell launcher otherwise queues all 21 backbones on all four benchmark datasets.

| Goal | Guide |
| --- | --- |
| Implement, register, and run a new wrapper | [Add a wrapper](CONTRIBUTING.md) |
| Look up the required methods, inputs, and optional hooks | [Wrapper contract](WRAPPERS.md#contract) |
| Choose a wrapper or read how an existing method is implemented | [Individual wrapper guides](wrappers/README.md) |
| Combine compatible wrappers | [Stacking](WRAPPERS.md#stack-wrappers) |
| Prepare data, align features, or inspect batch shapes | [Data pipeline](DATA_PIPELINE.md) |
| Choose a backbone or set up a matched comparison | [Baselines](BASELINES.md) |
| Configure a run, device, or stack | [CLI reference](CLI_REFERENCE.md) |
| Run on an Intel Mac, tune memory, or verify MPS support | [Devices and memory](DEVICES.md) |
| Find checkpoints, compare metrics, or open the dashboard | [Results](RESULTS.md) |
