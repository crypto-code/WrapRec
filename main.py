# coding: utf-8
"""
WrapRec: a plain benchmark of multimodal recommenders, raw vs wrapped.

    # Sequential benchmark (MMSeq by default)
    python main.py -d sports baby
    python main.py --wrapper companion_filter -d baby

    # Original static benchmark
    python main.py --protocol static --wrapper adapter -m MGCN -d baby
"""

import os
import sys
import argparse
import itertools
import json
import traceback
import yaml

# Ensure src/ is on sys.path
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CUR_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils.results_store import (artifact_scope, checkpoint_locks, report_cell_lock, load_results,
                                 is_done, find_ckpt, recover_record, save_cell_record)
from utils.file_io import atomic_open
from utils.device import device_label, resolve_device

ALL_DATASETS = ['baby', 'sports', 'clothing', 'elec']

def parse_list_arg(arg_val):
    """Parses space-separated or comma-separated list of arguments."""
    if not arg_val:
        return []
    items = []
    for item in arg_val:
        for sub in item.split(','):
            sub = sub.strip()
            if sub:
                items.append(sub)
    return items


MULTIMODAL_MODELS = ('ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE MMGCN FREEDOM PGL DualGNN BM3 LGMRec '
                     'DRAGON MMGCF LATTICE').split()
ALL_MODELS = ['BPR', 'LightGCN', 'LayerGCN', 'SELFCFED_LGN'] + MULTIMODAL_MODELS
SEQUENTIAL_MODELS = ['MMSeq']


def run_significance(wrapper, model, dataset, ckpt_dir, live_dir, device, *, data_dir, protocol, run_group):
    """Score a cell now, or ask the parallel launcher to score it after training."""
    import subprocess
    ckpt_dir = os.path.join(CUR_DIR, ckpt_dir)
    scoped = os.path.join(ckpt_dir, artifact_scope(protocol, run_group))
    data_dir = os.path.abspath(data_dir)
    if find_ckpt(scoped, model, dataset, 'raw') is None or find_ckpt(scoped, model, dataset, wrapper) is None:
        return
    request = os.environ.get('CRAFT_DEFER_SIGNIFICANCE')
    if request:
        try:
            with atomic_open(request) as stream:
                json.dump(dict(wrapper=wrapper, model=model, dataset=dataset, checkpoint_dir=ckpt_dir,
                               device=str(device), data_dir=data_dir, protocol=protocol, run_group=run_group), stream)
        except OSError as exc:
            print(f'Could not queue significance for {model}/{dataset}: {exc}', file=sys.stderr)
        return
    try:
        log = open(os.path.join(live_dir, 'significance.log'), 'a')
    except OSError:  # live folder gone: the dashboard is closed, nothing to feed
        return
    with log:
        try:
            subprocess.run([sys.executable, os.path.join(CUR_DIR, 'scripts', 'eval_significance.py'), '--wrapper', wrapper,
                            '-m', model, '-d', dataset, '--checkpoint_dir', ckpt_dir,
                             '--device', str(device), '--data-dir', data_dir,
                             '--protocol', protocol, '--run-group', run_group],
                           stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False)
        except OSError as e:
            log.write(f'significance test of {model}/{dataset} could not start: {e}\n')


def main():
    parser = argparse.ArgumentParser(description="WrapRec: multimodal recommender benchmark, raw backbones vs backbones inside a wrapper")
    parser.add_argument('--models', '-m', nargs='+', default=None,
                        help='One or more model names, or "all" for the active suite. Defaults: MMSeq for sequential, '
                             'FREEDOM for static.')
    parser.add_argument('--datasets', '-d', nargs='+', default=None,
                        help='One or more dataset names, or "all" (baby sports clothing elec). Default: sports.')
    parser.add_argument('--wrapper', '-w', type=str, default=None,
                        help='Wrap every backbone with this wrapper from src/wrappers/ (e.g. trivial, adapter, fusion, '
                             'distill, roar; "a+b" stacks, inner first). Trained from scratch; results go to '
                             'reports/<wrapper>_results.md. Wrapper hyper-parameters: --cfg wrapper_<key>=VALUE.')
    parser.add_argument('--protocol', choices=('static', 'sequential'), default='sequential',
                        help='Build global next-item splits (default) or use the original fixed split labels')
    parser.add_argument('--run-group', default='default', help='Name of the sequential artifact group')
    parser.add_argument('--live', action='store_true', default=False,
                        help='Write live run state for the web dashboard (scripts/dashboard.py); run_*.sh set this up')
    parser.add_argument('--epochs', '-e', type=int, default=1000, help='Max epochs for recommender training')
    parser.add_argument('--stopping_step', '-s', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--batch_size', '-b', type=int, help='Training batch size (2048 static, 256 sequential)')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--text_feature_file', '-t', type=str, default=None, help='Custom text feature filename')
    parser.add_argument('--vision_feature_file', '-v', type=str, default=None, help='Custom vision feature filename')
    parser.add_argument('--mm_image_weight', type=float, default=None, help='FREEDOM multimodal image graph weight')
    parser.add_argument('--reg_weight', type=float, default=None, help='Regularization weight (e.g. 0.0001)')
    parser.add_argument('--dropout', type=float, default=None, help='Dropout rate (e.g. 0.8)')
    parser.add_argument('--knn_k', type=int, default=None, help='k for kNN graph')
    parser.add_argument('--n_layers', type=int, default=None, help='Number of graph convolution layers')
    parser.add_argument('--gpu_id', type=int, help='CUDA ordinal within CUDA_VISIBLE_DEVICES (default: 0)')
    parser.add_argument('--device', help='auto (CUDA > MPS > CPU), cuda[:N], mps, or cpu')
    parser.add_argument('--mg', action='store_true', default=False, help='Enable Mirror Gradient')
    parser.add_argument('--checkpoint_dir', type=str, default='saved', help='Root directory for model weights: <dir>/baseline/ for the raw backbones, <dir>/<wrapper>/ for a wrapper')
    parser.add_argument('--no_save_model', action='store_true', default=False, help='Disable saving checkpoints')
    parser.add_argument('--save_latest', action='store_true', default=True,
                        help='(default, kept for compatibility) write <model>-<dataset>-<tag>-latest.pth (weights + '
                             'optimizer state) every epoch so an interrupted cell resumes mid-run; it is deleted '
                             'when the cell finishes, so only -best.pth stays')
    parser.add_argument('--no_save_latest', dest='save_latest', action='store_false',
                        help='Do not write the mid-run -latest.pth (an interrupted cell restarts from epoch 0)')
    parser.add_argument('--force_retrain', action='store_true', default=False, help='Ignore existing checkpoint and train from epoch 0')
    parser.add_argument('--report_file', type=str, default=None, help='Extra path for the markdown report')
    parser.add_argument('--cfg', nargs='*', default=[], action='extend',
                        help='Config overrides KEY=VALUE (YAML-parsed), e.g. --cfg beta=1 n_ui_layers=2 wrapper_rank=32')

    args = parser.parse_args()
    try:
        scope = artifact_scope(args.protocol, args.run_group)
    except ValueError as exc:
        parser.error(str(exc))

    from utils.configurator import Config
    from utils.quick_start import quick_start
    from utils.ui_monitor import TrainingStudioMonitor
    from wrappers import WrapperNotSupported

    wrapper = (args.wrapper or '').strip().lower() or None
    if wrapper:
        from wrappers import available_wrappers, get_wrapper, wrapper_names
        names = wrapper_names(wrapper)
        known = available_wrappers()
        unknown = [w for w in names if w not in known]
        if unknown:
            parser.error(f"unknown wrapper(s) {unknown}; available: {', '.join(known)}")
        for name in names:
            modes = get_wrapper(name).protocols
            if args.protocol not in modes:
                parser.error(f'{name} requires --protocol {" or ".join(modes)}')

    sequential = args.protocol == 'sequential'
    models_list = parse_list_arg(args.models) or (SEQUENTIAL_MODELS if sequential else ['FREEDOM'])
    datasets_list = parse_list_arg(args.datasets) or ['sports']
    if any(d.lower() == 'all' for d in datasets_list):
        datasets_list = list(ALL_DATASETS)
    if [m.lower() for m in models_list] == ['all']:
        models_list = SEQUENTIAL_MODELS if sequential else list(MULTIMODAL_MODELS if wrapper else ALL_MODELS)
    canon = {m.lower(): m for m in ALL_MODELS + SEQUENTIAL_MODELS}
    models_list = [canon.get(m.lower(), m) for m in models_list]
    if sequential and any(m not in SEQUENTIAL_MODELS for m in models_list):
        parser.error(f'The sequential protocol uses {", ".join(SEQUENTIAL_MODELS)}; '
                     'pass --protocol static for the original benchmark models')
    if not sequential and any(m in SEQUENTIAL_MODELS for m in models_list):
        parser.error('MMSeq requires --protocol sequential')

    # Build queue pairs: (dataset, model)
    queue = list(itertools.product(datasets_list, models_list))
    if not queue:
        print("No models or datasets specified to run.")
        return 1

    # feature_mode / checkpoint tag / report name: 'raw' for baselines, else the wrapper spec
    mode_tag = wrapper or 'raw'

    # Base configuration dictionary
    base_config = {
        'protocol': args.protocol,
        'run_group': args.run_group,
        'epochs': args.epochs,
        'stopping_step': args.stopping_step,
        'train_batch_size': args.batch_size if args.batch_size is not None else (256 if sequential else 2048),
        'learning_rate': args.lr,
        'checkpoint_dir': args.checkpoint_dir,
        'save_latest': args.save_latest,
        'resume': not args.force_retrain,
        'force_retrain': args.force_retrain,
    }
    if wrapper:
        base_config.update(wrapper=wrapper, feature_tag=mode_tag)
    if args.mm_image_weight is not None:
        base_config['mm_image_weight'] = args.mm_image_weight
    if args.reg_weight is not None:
        base_config['reg_weight'] = [args.reg_weight]
    if args.dropout is not None:
        base_config['dropout'] = [args.dropout]
    if args.knn_k is not None:
        base_config['knn_k'] = args.knn_k
    if args.n_layers is not None:
        base_config['n_layers'] = [args.n_layers]
    for kv in args.cfg:
        # generic YAML-parsed override, e.g. --cfg beta=1 learn_id_pref=False (used by run_baseline.sh)
        if '=' not in kv:
            raise SystemExit(f'--cfg expects KEY=VALUE, got {kv!r}')
        k, v = kv.split('=', 1)
        if k in ('protocol', 'run_group'):
            parser.error(f'Use --{k.replace("_", "-")} instead of --cfg {k}=...')
        v = yaml.safe_load(v)
        if isinstance(v, str):
            try:
                v = float(v)            # YAML 1.1 reads '3e-7' (no dot) as a string
            except ValueError:
                pass
        base_config[k] = v

    if args.device is not None:
        base_config['device'] = args.device
    if args.gpu_id is not None:
        base_config['gpu_id'] = args.gpu_id

    if args.text_feature_file is not None:
        base_config['text_feature_file'] = args.text_feature_file
    if args.vision_feature_file is not None:
        base_config['vision_feature_file'] = args.vision_feature_file
    if sequential:
        base_config['feature_tag'] = mode_tag
        # Group the score dumps with their matching report/checkpoint namespace.
        base_config['recommend_topk'] = os.path.join(base_config.get('recommend_topk', 'recommend_topk'), scope)
        if int(base_config['epochs']) < 1 or int(base_config.get('eval_step', 1)) < 1:
            parser.error('Sequential runs need positive epochs and eval_step')

    try:
        device = resolve_device(base_config.get('device'), use_gpu=base_config.get('use_gpu', True),
                                gpu_id=base_config.get('gpu_id', 0))
    except ValueError as exc:
        parser.error(str(exc))
    reports_dir = os.path.join(CUR_DIR, 'reports', scope)
    live = None
    if args.live or os.environ.get('CRAFT_LIVE_DIR'):
        from utils.live_state import LiveState
        live = LiveState(wrapper or 'raw', queue, device_name=device_label(device), reports_dir=reports_dir)
    monitor = TrainingStudioMonitor(queue_jobs=queue, feature_mode=mode_tag,
                                    device_name=device_label(device), live=live)
    monitor.protocol = args.protocol
    monitor.run_group = args.run_group

    # Reports are rewritten after every job, so an interrupted queue keeps its finished records
    report_name = 'baseline.md' if mode_tag == 'raw' else f"{mode_tag.replace('+', '_')}_results.md"
    report_paths = {mode_tag: [os.path.join(reports_dir, report_name)]}
    if args.report_file:
        report_paths[mode_tag].append(args.report_file)

    # A launcher schedules cells in separate processes. This also supports a
    # sequential queue when main.py is called directly with several cells.
    failed_jobs = []
    for dataset_name, model_name in queue:
        cfg_dict = dict(base_config)

        # Set model specific defaults if not overridden
        # ItemKNNCBF is closed form: one epoch, unless a wrapper trains parameters around it
        if model_name.upper() == 'ITEMKNNCBF' and (not wrapper or set(wrapper.split('+')) == {'trivial'}):
            cfg_dict['epochs'] = 1
            cfg_dict['stopping_step'] = 1
        if model_name.upper() == 'FREEDOM':
            if args.dropout is None and 'dropout' not in cfg_dict:
                cfg_dict['dropout'] = [0.8]
            if args.reg_weight is None and 'reg_weight' not in cfg_dict:
                cfg_dict['reg_weight'] = [0.001]
            if args.knn_k is None and 'knn_k' not in cfg_dict:
                cfg_dict['knn_k'] = 10
            if args.mm_image_weight is None and 'mm_image_weight' not in cfg_dict:
                cfg_dict['mm_image_weight'] = 0.1
        if model_name.upper() == 'BM3':
            if args.dropout is None and 'dropout' not in cfg_dict:
                cfg_dict['dropout'] = [0.5]
            if args.reg_weight is None and 'reg_weight' not in cfg_dict:
                cfg_dict['reg_weight'] = [0.01]
            if args.n_layers is None and 'n_layers' not in cfg_dict:
                cfg_dict['n_layers'] = [1]

        try:
            config = Config(model_name, dataset_name, cfg_dict, args.mg)
        except ValueError as exc:
            parser.error(str(exc))
        device = config['device']
        ckpt_root = os.path.abspath(os.path.join(CUR_DIR, config['checkpoint_dir'] or 'saved'))
        ckpt_dir = os.path.join(ckpt_root, scope)
        config['checkpoint_dir'] = ckpt_dir
        monitor.device_name = device_label(device)
        if live:
            live.s['device'] = monitor.device_name

        with report_cell_lock(reports_dir, model_name, dataset_name, mode_tag), \
                checkpoint_locks(ckpt_dir, model_name, dataset_name, (mode_tag, config['feature_tag'])):
            # Recheck cache state after taking the claim: another launcher may
            # have finished this cell while we waited for it.
            hist_rec = recovered = None
            if not args.force_retrain:
                hist_rec = load_results(reports_dir, mode_tag).get((dataset_name.lower(), model_name.lower()))
                if not is_done(hist_rec):
                    recovered = recover_record(ckpt_dir, model_name, dataset_name, mode_tag)
                    hist_rec = recovered or hist_rec
            if is_done(hist_rec):
                src = {'json': 'results json', 'history': 'benchmark_history.json', 'report': 'report table', 'checkpoint folder': 'checkpoint folder', 'checkpoint': 'checkpoint (no results file)'}.get(hist_rec.get('_source'), 'stored')
                monitor.console.print(f"\n[bold green]⏭ Skipping {model_name} on {dataset_name} ({mode_tag}): result already stored ({src}); --force_retrain to redo.[/bold green]")
                monitor.render_single_job_result(hist_rec)
                monitor.results_ledger.append(hist_rec)
                if live:
                    live.cached(hist_rec)
                if recovered:
                    monitor.export_html_markdown_report(report_paths, [recovered])
                rec = hist_rec
            else:
                monitor.start_job(dataset=dataset_name, model=model_name, total_epochs=config['epochs'],
                                  feature_mode=mode_tag)
                try:
                    quick_start(model=model_name, dataset=dataset_name, config_dict=config,
                                save_model=not args.no_save_model, mg=args.mg, monitor=monitor)
                except WrapperNotSupported as e:
                    monitor.console.print(f"[yellow]SKIPPED {model_name} on {dataset_name}: {e}[/yellow]")
                    monitor.finish_job(best_valid_score=0.0, best_test_result={}, best_epoch=0, status=f"SKIPPED ({e})")
                except Exception as e:
                    print(f"\n[ERROR running {model_name} on {dataset_name}]: {e}")
                    traceback.print_exc()
                    failed_jobs.append(f"{model_name}/{dataset_name}")
                    monitor.finish_job(best_valid_score=0.0, best_test_result={}, best_epoch=0,
                                       status=f"FAILED ({type(e).__name__})")
                rec = monitor.results_ledger[-1]
                if not args.no_save_model and is_done(rec):
                    save_cell_record(ckpt_dir, rec)
                monitor.export_html_markdown_report(report_paths, [rec])

        if live and wrapper and not args.no_save_model and rec.get('status') in ('✓ CONVERGED', '✓ COMPLETED'):
            run_significance(wrapper, model_name, dataset_name, ckpt_root, live.dir, device,
                             data_dir=config['data_path'], protocol=args.protocol, run_group=args.run_group)

    # Render Final Rich Summary Table
    monitor.render_final_summary()
    # Refresh projections for cached-only runs, or when an extra report was requested.
    if args.report_file or all(is_done(r) and r.get('_source') for r in monitor.results_ledger):
        monitor.export_html_markdown_report(report_paths)

    if failed_jobs:  # a failed job must not look like success to run_*.sh / CI
        print(f"[FAILED] {len(failed_jobs)} job(s): {', '.join(failed_jobs)}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main() or 0)
