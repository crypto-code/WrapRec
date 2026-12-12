# coding: utf-8
"""
CRAFT-MMRec: main entry point for Complement-Space Realignment with Adaptive Frequency-Conditioned Temporal
Prior for backbone-agnostic multimodal recommendation (OC-BASA features + Freq-SAPF prior fusion).

    # 1. Baselines (run_baseline.sh): train recommenders on the provided (raw) features.
    python main.py -m FREEDOM BM3 VBPR -d sports baby

    # 2. Alignment (run_alignment.sh): OC-BASA features per modality (beta chosen by a train-internal probe,
    #    the number of behaviour clusters K learned by a second one), exported to
    #    data/<ds>/craft/features/{text,image}_feat_ocbasa.npy (+ _bapca.npy with --bapca), plus the frozen temporal
    #    collective-EASE prior of the fusion wrapper (OC-BASA features as side information, recipe chosen
    #    by a third probe). Closed form, train split only. Writes reports/alignment_report.md.
    python main.py --align -d all

    # 3. CRAFT (run_craft.sh): train every model from scratch on the OC-BASA features only, wrapped
    #    (unmodified) in PriorFusionNetwork: one network = model + Freq-SAPF fusion with the prior
    #    (src/common/prior_fusion.py). Checkpoints <M>-<ds>-craft-best.pth, reports/craft_report.md,
    #    then the paired significance tests craft vs raw (reports/improvement_significance.md).
    python main.py --craft -m all -d all

    # 4. Ablation (run_ablation.sh): ocbasa_only, raw_sapf, raw_freqsapf, raw_fixed and bapca_only cells.
    python main.py --ablation -d all -m all --resume
"""

import os
import sys
import json
import argparse
import itertools
import traceback
import yaml

# Ensure src/ and scripts/ are on sys.path
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(CUR_DIR, 'src')
SCRIPTS_DIR = os.path.join(CUR_DIR, 'scripts')
for _p in (SRC_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.quick_start import quick_start
from utils.ui_monitor import TrainingStudioMonitor

ALL_DATASETS = ['baby', 'sports', 'clothing', 'elec']

os.environ['NUMEXPR_MAX_THREADS'] = '48'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'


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


def run_alignment(args, datasets):
    """Step 2: OC-BASA features + prior for every dataset; writes reports/alignment_report.md."""
    import eval_fusion as EF
    EF.main_align(argparse.Namespace(datasets=datasets, force=args.force, bapca=args.bapca))


def checkpoint_gate(path):
    """Freq-SAPF gate stored in a CRAFT best checkpoint ({} if unavailable): alpha = softplus(b) at an item
    degree of 30, the slope omega, and the mean alpha_i of tail (f < 30) and head (f >= 30) items, the
    latter from the train degrees of the dataset recorded in the checkpoint's config."""
    import torch
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        sd = ckpt['state_dict']
    except Exception:
        return {}
    if 'fusion_alpha' not in sd:
        return {}
    b = float(sd['fusion_alpha'])
    w = float(sd['fusion_omega']) if 'fusion_omega' in sd else 0.0
    out = {'alpha': round(float(torch.nn.functional.softplus(torch.tensor(b))), 4), 'omega': round(w, 4)}
    try:
        from common.prior_fusion import item_degrees, gate_alpha_groups
        cfg = ckpt.get('config') or {}
        out.update({k: None if v is None else round(v, 4)
                    for k, v in gate_alpha_groups(b, w, item_degrees(cfg['data_path'], cfg['dataset'])).items()})
    except Exception:
        pass
    return out


def main():
    parser = argparse.ArgumentParser(description="CRAFT-MMRec: complement-space realignment with an adaptive frequency-conditioned temporal prior (multimodal recommendation studio)")
    parser.add_argument('--models', '-m', nargs='+', default=None,
                        help='One or more model names (e.g. -m FREEDOM BM3 VBPR), or "all". Training defaults to '
                             'FREEDOM; --craft defaults to the 17 feature-using models.')
    parser.add_argument('--datasets', '-d', nargs='+', default=None,
                        help='One or more dataset names, or "all" (baby sports clothing elec). Training defaults '
                             'to sports; --align / --craft default to all.')
    parser.add_argument('--align', action='store_true', default=False,
                        help='Step 2: export the OC-BASA features and build the prior of each dataset')
    parser.add_argument('--craft', action='store_true', default=False,
                        help='Step 3: train on the OC-BASA features inside the Freq-SAPF prior-fusion wrapper')
    parser.add_argument('--bapca', action='store_true', default=False,
                        help='With --align: also export the BaPCA features (ablation arm bapca_only)')
    parser.add_argument('--ablation', action='store_true', default=False,
                        help='Run the ablation (ocbasa_only, raw_sapf, raw_freqsapf, raw_fixed, bapca_only arms)')
    parser.add_argument('--arms', nargs='+', default=None,
                        help='Ablation arms: ocbasa_only, raw_sapf, raw_freqsapf, raw_fixed, bapca_only')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='With --ablation: skip completed factorial cells')
    parser.add_argument('--smoke', action='store_true', default=False,
                        help='With --ablation: run a 2-epoch wiring check')
    parser.add_argument('--render_only', '--render-only', action='store_true', default=False,
                        help='With --ablation: rebuild the report without training')
    parser.add_argument('--skip_significance', action='store_true', default=False,
                        help='With --craft: do not run the significance tests after training')
    parser.add_argument('--force', action='store_true', default=False,
                        help='With --align: redo the probes, export and prior of current datasets')
    parser.add_argument('--epochs', '-e', type=int, default=1000, help='Max epochs for recommender training')
    parser.add_argument('--stopping_step', '-s', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--batch_size', '-b', type=int, default=2048, help='Training batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--text_feature_file', '-t', type=str, default=None, help='Custom text feature filename')
    parser.add_argument('--vision_feature_file', '-v', type=str, default=None, help='Custom vision feature filename')
    parser.add_argument('--mm_image_weight', type=float, default=None, help='FREEDOM multimodal image graph weight')
    parser.add_argument('--reg_weight', type=float, default=None, help='Regularization weight (e.g. 0.0001)')
    parser.add_argument('--dropout', type=float, default=None, help='Dropout rate (e.g. 0.8)')
    parser.add_argument('--knn_k', type=int, default=None, help='k for kNN graph')
    parser.add_argument('--n_layers', type=int, default=None, help='Number of graph convolution layers')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU device ID')
    parser.add_argument('--mg', action='store_true', default=False, help='Enable Mirror Gradient')
    parser.add_argument('--checkpoint_dir', type=str, default='saved', help='Directory to persist and resume model weights')
    parser.add_argument('--no_save_model', action='store_true', default=False, help='Disable saving checkpoints')
    parser.add_argument('--save_latest', action='store_true', default=True,
                        help='(default, kept for compatibility) write <model>-<dataset>-<tag>-latest.pth (weights + '
                             'optimizer state) every epoch so an interrupted cell resumes mid-run; it is deleted '
                             'when the cell finishes, so only -best.pth stays. With --ablation, resuming also needs --resume')
    parser.add_argument('--no_save_latest', dest='save_latest', action='store_false',
                        help='Do not write the mid-run -latest.pth (an interrupted cell restarts from epoch 0)')
    parser.add_argument('--force_retrain', action='store_true', default=False, help='Ignore existing checkpoint and train from epoch 0')
    parser.add_argument('--report_file', type=str, default=None, help='Path to output markdown report')
    parser.add_argument('--cfg', nargs='*', default=[], action='extend',
                        help='Config overrides KEY=VALUE (YAML-parsed), e.g. --cfg beta=1 n_ui_layers=2')

    args = parser.parse_args()

    if args.ablation:
        import ablation as AB
        return AB.run_ablation(
            datasets=args.datasets,
            models=args.models,
            arms=args.arms,
            gpu=args.gpu_id,
            epochs=args.epochs,
            stopping_step=args.stopping_step,
            batch_size=args.batch_size,
            lr=args.lr,
            checkpoint_dir=None if args.checkpoint_dir == 'saved' else args.checkpoint_dir,
            report_file=args.report_file,
            resume=args.resume,
            smoke=args.smoke,
            render_only=args.render_only,
            save_latest=args.save_latest,
        )

    models_list = parse_list_arg(args.models)
    datasets_list = parse_list_arg(args.datasets) or (['sports'] if not (args.align or args.craft) else ['all'])
    if any(d.lower() == 'all' for d in datasets_list):
        datasets_list = list(ALL_DATASETS)

    if args.align:
        run_alignment(args, datasets_list)
        return
    if args.craft:
        models_list = models_list or ['all']
    models_list = models_list or ['FREEDOM']
    if [m.lower() for m in models_list] == ['all']:
        models_list = list(MULTIMODAL_MODELS if args.craft else ALL_MODELS)
    canon = {m.lower(): m for m in ALL_MODELS}
    models_list = [canon.get(m.lower(), m) for m in models_list]

    # CRAFT mode needs the current OC-BASA features of every dataset (main.py --align)
    alignment = {}
    if args.craft:
        import eval_fusion as EF
        for ds in list(datasets_list):
            info = EF.current_alignment(ds)
            if info is None:
                print(f"[SKIP {ds}] no current OC-BASA features: run `python main.py --align -d {ds}` first")
                datasets_list.remove(ds)
            else:
                alignment[ds] = info['hash']

    # Build queue pairs: (dataset, model)
    queue = list(itertools.product(datasets_list, models_list))
    if not queue:
        print("No models or datasets specified to run.")
        return 1

    mode_tag = 'craft' if args.craft else 'raw'

    # Initialize Terminal Studio Monitor
    monitor = TrainingStudioMonitor(queue_jobs=queue, feature_mode=mode_tag)

    # Base configuration dictionary
    base_config = {
        'gpu_id': args.gpu_id,
        'epochs': args.epochs,
        'stopping_step': args.stopping_step,
        'train_batch_size': args.batch_size,
        'learning_rate': args.lr,
        'checkpoint_dir': args.checkpoint_dir,
        'save_latest': args.save_latest,
        'resume': not args.force_retrain,
        'force_retrain': args.force_retrain,
    }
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
        v = yaml.safe_load(v)
        if isinstance(v, str):
            try:
                v = float(v)            # YAML 1.1 reads '3e-7' (no dot) as a string
            except ValueError:
                pass
        base_config[k] = v

    if args.text_feature_file is not None:
        base_config['text_feature_file'] = args.text_feature_file
    if args.vision_feature_file is not None:
        base_config['vision_feature_file'] = args.vision_feature_file
    if args.craft:
        # OC-BASA features are the only feature input; the wrapper adds the frozen prior
        import eval_fusion as EF
        base_config.update(text_feature_file=EF.OCBASA_FILES['text'], vision_feature_file=EF.OCBASA_FILES['image'],
                           prior_fusion=True, feature_tag=mode_tag)

    # Export Reports (after every job, so an interrupted queue keeps its finished records)
    report_paths = {
        'raw': [os.path.join(CUR_DIR, 'reports', 'baseline_report.md')],
        'craft': [os.path.join(CUR_DIR, 'reports', 'craft_report.md')],
    }
    report_paths = {mode_tag: report_paths[mode_tag]}
    if args.report_file:
        report_paths[mode_tag].append(args.report_file)

    # Load benchmark history to detect already completed runs
    history_file = os.path.join(CUR_DIR, 'reports', 'benchmark_history.json')
    history_map = {}
    if os.path.exists(history_file):
        try:
            with open(history_file, 'r', encoding='utf-8') as f:
                recs = json.load(f)
                for r in recs:
                    history_map[(r['dataset'].lower(), r['model'].lower(),
                                 r.get('feature_mode', 'raw').lower())] = r
        except Exception:
            pass

    # Sequential Queue Execution
    failed_jobs = []
    for dataset_name, model_name in queue:
        best_ckpt = os.path.join(CUR_DIR, args.checkpoint_dir, f"{model_name}-{dataset_name}-{mode_tag}-best.pth")
        hist_rec = history_map.get((dataset_name.lower(), model_name.lower(), mode_tag))
        is_completed = (
            hist_rec is not None and
            hist_rec.get('status') in ['✓ CONVERGED', '✓ COMPLETED'] and
            float(hist_rec.get('recall@20', 0.0)) > 0.0 and
            os.path.exists(best_ckpt) and
            hist_rec.get('alignment') == alignment.get(dataset_name)
        )

        if is_completed and not args.force_retrain:
            monitor.console.print(f"\n[bold green]⏭ Skipping {model_name} on {dataset_name} ({mode_tag}): Already completed.[/bold green]")
            monitor.render_single_job_result(hist_rec)
            monitor.results_ledger.append(hist_rec)
            continue

        monitor.start_job(dataset=dataset_name, model=model_name, total_epochs=args.epochs,
                          feature_mode=mode_tag)
        cfg_dict = dict(base_config)
        if args.craft:
            cfg_dict['alignment_hash'] = alignment[dataset_name]

        # Set model specific defaults if not overridden
        if model_name.upper() == 'ITEMKNNCBF' and not args.craft:   # closed form; CRAFT trains the fusion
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
            quick_start(
                model=model_name,
                dataset=dataset_name,
                config_dict=cfg_dict,
                save_model=not args.no_save_model,
                mg=args.mg,
                monitor=monitor
            )
        except Exception as e:
            print(f"\n[ERROR running {model_name} on {dataset_name}]: {e}")
            traceback.print_exc()
            failed_jobs.append(f"{model_name}/{dataset_name}")
            monitor.finish_job(
                best_valid_score=0.0,
                best_test_result={},
                best_epoch=0,
                status=f"FAILED ({type(e).__name__})"
            )
        if args.craft and monitor.results_ledger:
            rec = monitor.results_ledger[-1]
            if rec.get('model') == model_name and rec.get('dataset') == dataset_name:
                rec['alignment'] = alignment[dataset_name]
                rec.update(checkpoint_gate(best_ckpt))
        if not args.no_save_model:
            monitor.export_html_markdown_report(report_paths)

    # Render Final Rich Summary Table
    monitor.render_final_summary()
    monitor.export_html_markdown_report(report_paths)

    if args.craft and not args.skip_significance and not args.no_save_model:
        import eval_significance as ES
        ES.main(['-m', *models_list, '-d', *datasets_list, '--base', 'raw', '--treat', 'craft',
                 '--checkpoint_dir', os.path.join(CUR_DIR, args.checkpoint_dir)])

    if failed_jobs:  # a failed job must not look like success to run_*.sh / CI
        print(f"[FAILED] {len(failed_jobs)} job(s): {', '.join(failed_jobs)}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main() or 0)
