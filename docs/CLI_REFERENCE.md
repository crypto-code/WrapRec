# Command-line reference

Run from the checkout root after [installation](README.md#install). `./run_baseline.sh --help`, `./run_improved.sh --help`, and `python main.py --help` list their flags. The improved launcher's help also lists discovered wrappers.

## Select models and datasets

| Entry point | Selection |
| --- | --- |
| `./run_baseline.sh` | Train raw MMSeq. For `--protocol static`, use the per-cell backbone flags curated in the shell script. |
| `./run_improved.sh --wrapper NAME` | Train the corresponding wrapped model using the same protocol and backbone defaults. `--wrapper a+b` builds `B(A(backbone))` where supported. |
| `python main.py` | Use the Python entry point directly, optionally with `--wrapper NAME`. Defaults to MMSeq on `sports` (FREEDOM with `--protocol static`). |

The shell launchers take one quoted list for `-m` and `-d`, for example `--protocol static -m "MGCN FREEDOM" -d "baby sports"`. They default to MMSeq on all four datasets. Under `--protocol static`, the default suite contains 21 models; use `-m multimodal` for feature-using backbones or `-m cf` for ID-only models.

For `main.py`, pass separate arguments or comma-separated lists (`--protocol static -m MGCN FREEDOM -d baby,sports`). In static mode, `-m all` expands to the 21 backbones for raw runs or the 17 multimodal backbones with `--wrapper`. Use lowercase dataset IDs from the [data guide](DATA_PIPELINE.md#prepare-a-dataset).

The [sequential guide](SEQUENTIAL.md) lists MMSeq's split, prefix and wrapper settings.

## Training and output options

| Option | Effect |
| --- | --- |
| `-e`, `--epochs` | Maximum epochs (default `1000`). Raw or pass-through ItemKNNCBF is configured for one epoch. |
| `-s`, `--stopping_step` | Validation stopping patience (launcher default `15`, with per-cell overrides). |
| `-b`, `--batch_size` | Training batch size (default `2048` static, `256` sequential). Set `eval_batch_size` with `--cfg` for evaluation. |
| `--protocol sequential\|static` | Build causal next-item splits from timestamps (default), or read supplied split labels for the original benchmark. |
| `--run-group NAME` | Namespace sequential reports and checkpoints; use a distinct name for a different comparison. Default: `default`. |
| `--lr` | Base learning rate (default `0.001`, with per-cell overrides). |
| `--device auto\|cuda\|cuda:N\|mps\|cpu` | Override device selection. `auto` prefers CUDA, then MPS, then CPU. An unavailable explicit backend is an error. See [devices and memory](DEVICES.md). |
| `--gpu_id` / `--cfg use_gpu=false` | Choose the CUDA ordinal for `auto`/`cuda`, or force CPU with the legacy setting when `--device` is omitted. |
| `--cfg KEY=VALUE ...` | Set config values, parsed as YAML (booleans, numbers, lists, etc.). Wrapper methods use `wrapper_<key>` for their own settings. Quote an override containing spaces or a list. |
| `--checkpoint_dir DIR` | Use a different checkpoint root (default `saved`). The results lookup still checks `reports/`. |
| `--report_file FILE` | Write an extra Markdown report. The mode's default report and JSON are still written. |
| `--force_retrain` / `--no_save_latest` | Start from scratch despite saved outputs, or disable writing new mid-run resume checkpoints. See [repeat or resume](RESULTS.md#repeat-or-resume-a-run). |
| `-j N`, `--jobs N` | Shell-only: run up to `N` model/dataset pairs at once. Default: `1`. |
| `--no-dashboard` / `--dashboard-port PORT` | Shell-only: disable the live web view, or choose the first port to try (default `8765`). |

## Run cells in parallel

```bash
./run_baseline.sh -d "baby sports" --jobs 2
./run_improved.sh --wrapper companion_filter -d "baby sports" --jobs 2
```

Each slot runs one model on one dataset. When a slot frees up, the next cell starts. The limit applies per launcher, and all workers use the selected device, so they share its memory. Parallel worker output is saved in `log/queue-*/`; the terminal shows starts, completions, and failures. An individual failure doesn't stop the remaining cells. Ctrl-C stops active workers, including their subprocesses. See [device and memory guidance](DEVICES.md#parallel-jobs-on-one-gpu) before increasing concurrency on a single GPU.

## Configuration

The resolved config loads [`src/configs/overall.yaml`](../src/configs/overall.yaml), then the dataset and model YAMLs, then `mg.yaml` if `--mg` is used, followed by launcher or Python overrides. The shell launchers apply cell-specific flags after common training flags. User `--cfg` overrides can set the resulting keys, for example `--cfg learning_rate=0.0005 seed=999 wrapper_rank=32`. Wrapper defaults live in the wrapper Python code; each [implementation guide](wrappers/README.md) lists its settings. With the default grid-search setting, the runner takes the first value of a list-valued hyperparameter.

Run with smaller evaluation batches if a full `[B, N]` score tensor is too large:

```bash
./run_improved.sh --wrapper adapter -d baby --no-dashboard \
  --device mps --cfg eval_batch_size=64 wrapper_rank=32
```

By default the loader uses `data/<dataset>/` relative to the checkout. Override the parent with `--cfg 'data_path=/path/to/my data/'`, including the trailing separator because the loader appends the dataset name. See the [dataset file format](DATA_PIPELINE.md#interactions-and-splits).

For a reproducible comparison, record the commit, feature files and item mapping, the seed, per-cell flags, `--cfg` overrides, and device. Save these with each arm before reusing its mode name for an ablation.
