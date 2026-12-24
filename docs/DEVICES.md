# Devices and memory

WrapRec's default `--device auto` selects **CUDA -> MPS -> CPU**. The resolved device is used for batches, model parameters, scores, and the dashboard. Checkpoint scoring uses the same policy by default and can be pinned to a specific device.

| Setting | Effect |
| --- | --- |
| `--device auto` | Pick the first available backend. |
| `--device mps` | Require the Mac's Metal GPU. An unavailable device is an error. |
| `--device cpu` | Run on CPU. The legacy `--cfg use_gpu=false` is equivalent when no `--device` is supplied. |
| `--device cuda` / `--device cuda:1` | Require CUDA. `--gpu_id` sets the ordinal when `cuda:N` does not already give one. Ordinals are relative to the visible devices. |

For example, after [installing](README.md#install) and [preparing Baby](DATA_PIPELINE.md#prepare-a-dataset):

```bash
./run_baseline.sh -m VBPR -d baby --device mps --no-dashboard
./run_improved.sh --wrapper adapter -m VBPR -d baby --device mps --no-dashboard
python scripts/eval_significance.py --wrapper adapter -m VBPR -d baby --device mps
```

These commands can reuse stored results. To exercise a fresh run, use `--force_retrain` for the selected cell; it replaces that cell's saved result. For a separate check, use the [demo dataset](CONTRIBUTING.md#prepare-the-demo-inputs) or the smoke test below.

## Intel Mac installation

Use Python 3.12 and a project-local virtual environment on Intel macOS. `requirements.txt` selects an Intel-compatible PyTorch wheel and NumPy 1.x. In particular, PyTorch 2.2.2 cannot use the NumPy 2.x ABI on this platform. If `_ARRAY_API not found` appears and the traceback points to a system Python directory, activate the checkout's `.venv` (or use `.venv/bin/python`) and [install the requirements there](README.md#install).

## What runs on MPS

The model's dense layers, graph propagation, kNN similarities, loss gradients, optimizer steps, and top-K scoring stay on MPS. Sparse graph files are constructed and stored on CPU. On MPS, the graph helper transfers compact edge lists and uses bounded gather-and-sum blocks in both forward and backward. It does not allocate a dense adjacency. ItemKNNCBF also keeps its top-k neighbor table and scores the current users on demand, so it no longer needs full item-by-item and user-by-item score matrices.

PyTorch 2.2.2 on Intel macOS lacks some Metal kernels. SMORE's FFT, GRCN's detached grouped maximum, and the content wrappers' PCA eigensolve and matrix exponential use explicit CPU operations. The matrix exponential and FFT move their outputs back without detaching, so their gradients are preserved. SciPy parsing, sparse graph construction, and PGL's optional SVD also run on CPU. These paths work without enabling PyTorch's implicit fallback.

## Memory controls

- The default MPS evaluator caps the score tile at about four million entries (16 MiB in FP32), up to 4,096 users. Set `--cfg eval_batch_size=32` for smaller explicit batches when a wrapper needs several score matrices. Lower `-b` if the training loss needs less memory; batch composition affects training objectives that use in-batch negatives.
- kNN construction uses blocks, but still compares all item pairs. A cold graph build on a large catalog takes longer than reusing an existing graph. The launchers respect PyTorch's allocator defaults and any memory settings configured before launch.

## Parallel jobs on one GPU

`--jobs` controls how many independent cells run at once. It does not split a model across GPUs. Start by measuring a single job at your preferred training batch size, including graph construction and validation. On CUDA, sample both utilization and memory:

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 1
```

For example, if one job at `-b 16384` already uses **11,355 of 16,384 MiB**, keep `--jobs 1` at that batch size. Two similar jobs would need more memory than the GPU has. To see whether concurrency improves throughput on a smaller dataset, compare one large job with `--jobs 2 -b 4096` and `--cfg eval_batch_size=128`. Increase the batch size only if the two-worker run has memory headroom through training and validation. Compare elapsed time for the same set of cells; CPU usage alone does not tell you whether GPU concurrency will help.

Start `elec` separately with `--jobs 1`, a smaller training batch (for example `-b 2048`), and `--cfg eval_batch_size=64`. MUSE holds several full-catalog training score matrices, and `elec` has 63,001 items. Set `--no-dashboard` for training-only timing; run [paired significance](RESULTS.md#paired-significance) separately. Use matching training batch sizes when reporting raw-vs-wrapped results, since changing the batch also changes some training objectives.

## Verify on a Mac

The smoke checker always disables implicit MPS fallback. With no input files it generates a temporary fixture, runs every baseline and every built-in wrapper on VBPR (plus `adapter+distill`), and checks cold scoring, finite gradients, checkpoint reload, and a resumed optimizer step. Add `--matrix` to check all registered wrappers against all backbones; unsupported pairings are marked `SKIP`. The checker uses smaller wrapper widths while keeping the default algorithm paths.

```bash
python scripts/check_devices.py --device mps
python scripts/check_devices.py --device mps --data-dir data --dataset baby --steps 1 --baselines-only
```

The second command uses the full Baby tables, linked into a temporary directory so graph caches and checkpoints from existing experiments stay separate. All 21 baseline models and BPR with MUSE passed short train/score/reload checks on full Baby on the Intel Radeon Pro 5500M with PyTorch 2.2.2 and NumPy 1.26.4. On the demo dataset, all 21 baselines completed a full epoch through the trainer. These are functional checks rather than full runs to convergence.

Sampled live MPS tensor allocations during short Baby smoke cycles (one initial training batch of 512, evaluation batches of 64, reload and a resumed step): BPR **38 MiB**, MGCN **729 MiB**, VBPR + Adapter **1,028 MiB**. These are sampled tensor-memory peaks, not the GPU driver's total reserved memory or full-dataset training requirements.
