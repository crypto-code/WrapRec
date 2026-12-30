"""Smoke-check WrapRec's model and wrapper paths on a selected device."""

import argparse
import gc
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

# Catch implicit CPU execution even when the caller usually enables fallback.
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

import torch

from main import ALL_MODELS, SEQUENTIAL_MODELS
from make_demo_data import DATASET, SEQ_CUTOFFS, make_demo_data, make_sequential_demo
from utils.configurator import Config
from utils.data_pipeline import make_loaders
from utils.device import resolve_device
from utils.results_store import load_state_strict
from utils.utils import build_model, init_seed
from wrappers import WrapperNotSupported, available_wrappers, get_wrapper


def run_case(model_name, wrapper, dataset, root, device, *, steps, protocol='sequential', extra=None):
    settings = dict(device=device, data_path=str(root) + os.sep, wrapper=wrapper, protocol=protocol,
                    train_batch_size=16, eval_batch_size=8, seed=999)
    if wrapper:
        # Exercise the default operators (including Mamba, rotation, and auto c)
        # at small widths so the matrix is practical on a 4 GB device.
        settings.update(wrapper_dim=16, wrapper_shared_dim=16, wrapper_score_rank=8,
                        wrapper_hist_len=8, wrapper_history=8, wrapper_inner=16,
                        wrapper_mamba_inner=16, wrapper_state=4, wrapper_mamba_state=4,
                        wrapper_archetypes=8, wrapper_top_k=3, wrapper_prof_dim=16,
                        wrapper_kd_n=32, wrapper_c_users=32)
    settings.update(extra or {})
    config = Config(model_name, dataset, settings)
    for key in config['hyper_parameters']:
        if isinstance(config[key], list):
            config[key] = config[key][0]
    train_loader, val_loader, _ = make_loaders(config)
    init_seed(config['seed'])
    train_loader.pretrain_setup()
    model = build_model(config, train_loader)
    batch = next(iter(val_loader))

    def score(model):
        init_seed(123)
        model.eval()
        with torch.no_grad():
            scores = model.full_sort_predict(batch)
            users = batch if protocol == 'sequential' else batch[0]
            assert scores.device == users.device and scores.is_floating_point()
            assert scores.shape == (len(users), model.n_items)
            assert torch.isfinite(scores).all()
            if protocol == 'sequential':
                top = val_loader.catalog[scores.index_select(1, val_loader.catalog).topk(20, dim=1).indices]
            else:
                scores[batch[1][0], batch[1][1]] = -1e10
                top = scores.topk(20, dim=1).indices
            assert top.device == scores.device
        return scores.cpu()

    score(model)  # cold full-sort, before a training cache could exist
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config['learning_rate']))
    if config['req_training']:
        def step(model, opt, interaction):
            opt.zero_grad(set_to_none=True)
            loss = model.calculate_loss(interaction)
            parts = loss if isinstance(loss, tuple) else (loss,)
            assert all(t.numel() == 1 and t.device == interaction.device and torch.isfinite(t).all() for t in parts)
            sum(parts).backward()
            grads = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
            assert grads, 'No parameter received a gradient'
            bad = [n for n, g in grads if g.device != interaction.device or not torch.isfinite(g).all()]
            assert not bad, f'Invalid gradients: {bad}'
            opt.step()

        train_batches = iter(train_loader)
        model.train()
        model.pre_epoch_processing()
        for _ in range(steps):
            step(model, optimizer, next(train_batches))
        model.post_epoch_processing()

    expected = score(model)
    # Exercise serialized cross-device loading, including optimizer state on resume.
    with tempfile.TemporaryFile() as file:
        torch.save((model.state_dict(), optimizer.state_dict()), file)
        file.seek(0)
        weights, optim = torch.load(file, map_location='cpu', weights_only=True)
    del model, optimizer
    init_seed(config['seed'])
    restored = build_model(config, train_loader)
    load_state_strict(restored, weights)
    torch.testing.assert_close(score(restored), expected, atol=2e-4, rtol=2e-4)
    if config['req_training']:
        optimizer = torch.optim.Adam(restored.parameters(), lr=float(config['learning_rate']))
        optimizer.load_state_dict(optim)
        restored.train()
        restored.pre_epoch_processing()
        step(restored, optimizer, next(iter(train_loader)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--protocol', choices=('static', 'sequential'), default='sequential')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--wrapper', nargs='+', help='Check only these wrappers on the selected models')
    parser.add_argument('--baselines-only', action='store_true')
    parser.add_argument('--matrix', action='store_true', help='Check all registered wrappers against all selected models')
    parser.add_argument('--data-dir', type=Path, help='Optional parent of a real prepared dataset')
    parser.add_argument('--dataset', default='baby', help='Real dataset ID when using --data-dir')
    parser.add_argument('--steps', type=int, default=2, help='Training batches before checkpoint reload')
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.steps < 1:
        parser.error('--steps must be positive')
    sequential = args.protocol == 'sequential'
    args.models = args.models or (SEQUENTIAL_MODELS if sequential else ALL_MODELS)
    if sequential and any(name not in SEQUENTIAL_MODELS for name in args.models):
        parser.error('Use MMSeq for the sequential check or --protocol static for the original models')
    torch.set_num_threads(2)
    print(f'PyTorch {torch.__version__}; device={device}; protocol={args.protocol}; implicit MPS fallback disabled',
          flush=True)

    cases = [] if args.wrapper else [(m, None, {}) for m in args.models]
    if args.wrapper or not args.baselines_only:
        wrappers = args.wrapper or [w for w in available_wrappers() if args.protocol in get_wrapper(w).protocols]
        if not args.wrapper and not sequential:
            wrappers.append('adapter+distill')
        models = args.models if args.matrix or args.wrapper else ['MMSeq' if sequential else 'VBPR']
        cases.extend((m, w, {}) for w in wrappers for m in models)
    if not args.wrapper and not args.data_dir:
        if 'LayerGCN' in args.models:
            cases.append(('LayerGCN', None, {'dropout': 0.2}))
        if 'PGL' in args.models:
            cases.append(('PGL', None, {'mode': 'global'}))
    failures = skips = passes = 0
    with tempfile.TemporaryDirectory(prefix='wraprec-device-') as temp:
        root = Path(temp)
        if args.data_dir:
            dataset = args.dataset
            (root / dataset).mkdir()
            for name in (f'{dataset}.inter', 'image_feat.npy', 'text_feat.npy', 'user_graph_dict.npy'):
                source = args.data_dir.resolve() / dataset / name
                if source.is_file():
                    (root / dataset / name).symlink_to(source)
        else:
            dataset = DATASET
            (make_sequential_demo if sequential else make_demo_data)(root)
        for model, wrapper, extra in cases:
            start = time.monotonic()
            label = f'{model}/{wrapper or "raw"}' + (f' {extra}' if extra else '')
            try:
                fixture = {'seq_cutoffs': SEQ_CUTOFFS} if sequential and not args.data_dir else {}
                run_case(model, wrapper, dataset, root, device, steps=args.steps, protocol=args.protocol,
                         extra={**fixture, **extra})
                print(f'PASS {label} ({time.monotonic() - start:.2f}s)', flush=True)
                passes += 1
            except WrapperNotSupported as exc:
                print(f'SKIP {label}: {exc}', flush=True)
                skips += 1
            except Exception:
                print(f'FAIL {label}', flush=True)
                traceback.print_exc()
                failures += 1
            finally:
                gc.collect()
                if device.type == 'mps':
                    torch.mps.empty_cache()
    print(f'{passes} passed, {skips} skipped, {failures} failed')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
