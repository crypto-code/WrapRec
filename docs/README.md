# Run a WrapRec experiment

WrapRec compares a **backbone** with the same model inside a **wrapper** that changes its inputs, loss, or scores. Each arm trains from scratch on the same [chronological leave-one-out split](NEXT_ITEM.md) and ranks one held-out next item per user.

## Install

From the checkout root, use a Python environment with a PyTorch build for your platform:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The shell launchers require Bash 4+. On macOS, install a recent Bash (for example, `brew install bash`) and make sure `bash --version` finds it on `PATH`. On an Intel Mac, use Python 3.12 to create the environment; the requirements select NumPy 1.x for the available PyTorch wheel. For CUDA, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install a build for your driver before installing the requirements. [Device selection](DEVICES.md) defaults to CUDA -> MPS -> CPU.

## First benchmark

Place `baby.inter` and its [aligned features](DATA_PIPELINE.md#item-feature-files) in `data/baby/`. Train matched raw and wrapped FREEDOM arms with the same run group:

```bash
./run_baseline.sh -m FREEDOM -d baby -e 1 --run-group first --device cpu --no-dashboard
./run_improved.sh --wrapper trivial -m FREEDOM -d baby -e 1 --run-group first --device cpu --no-dashboard
```

Read `reports/next_item/first/trivial_results.md` for the pass-through result. For parity, use the same seed, device and training settings in both arms. A completed cell can be reused; see [repeat or resume](RESULTS.md#repeat-or-resume-a-run).

## Try a collaborative wrapper

[`companion_filter`](wrappers/companion_filter.md) learns a correction from patterns in the earlier reference sequences:

```bash
./run_improved.sh --wrapper companion_filter -m FREEDOM -d baby -e 1 --run-group first --device cpu --no-dashboard
```

See the [next-item benchmark](NEXT_ITEM.md) for splitting and comparison rules. Omit `--no-dashboard` to open the [live dashboard](RESULTS.md#live-dashboard). Use `-m multimodal` for the 17 multimodal backbones; the shell launchers use all four datasets if `-d` is omitted.

| Goal | Guide |
| --- | --- |
| Implement, register, and run a new wrapper | [Add a wrapper](CONTRIBUTING.md) |
| Look up the required methods, inputs, and optional hooks | [Wrapper contract](WRAPPERS.md#contract) |
| Choose a wrapper or read how an existing method is implemented | [Individual wrapper guides](wrappers/README.md) |
| Combine compatible wrappers | [Stacking](WRAPPERS.md#stack-wrappers) |
| Prepare data, align features, or inspect batch shapes | [Data pipeline](DATA_PIPELINE.md) |
| Train and evaluate for next-item prediction | [Chronological leave-one-out](NEXT_ITEM.md) |
| Choose a backbone or set up a matched comparison | [Baselines](BASELINES.md) |
| Configure a run, device, or stack | [CLI reference](CLI_REFERENCE.md) |
| Run on an Intel Mac, tune memory, or verify MPS support | [Devices and memory](DEVICES.md) |
| Find checkpoints, compare metrics, or open the dashboard | [Results](RESULTS.md) |
