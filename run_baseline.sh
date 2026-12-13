#!/usr/bin/env bash
# ==============================================================================
# CRAFT-MMRec: Baseline Runner
# Stores the optimal model hyperparameters and trains the recommenders on the raw
# features (python main.py -m ... -d ...). Checkpoints go to saved/baseline/, results to
# reports/benchmark_history.json and reports/baseline.md.
# ./run_improved.sh trains the same models, with the same hyperparameters (read
# via --print-args below), wrapped by a wrapper from src/wrappers/.
#
# With no -m / -d it covers ALL models on ALL datasets. A cell whose result is already
# stored is skipped, never retrained: results are looked up in reports/benchmark_history.json,
# then in the report's own table (reports/baseline.md), so the 84 shipped baseline records
# (21 models x 4 datasets) need no checkpoints. --force_retrain re-runs everything.
# The live dashboard shows the stored results and model diagrams even when every cell is skipped.
#
# Usage Examples:
#   ./run_baseline.sh                         # all models x all datasets (stored cells are skipped)
#   ./run_baseline.sh -m FREEDOM -d sports
#   ./run_baseline.sh -m "FREEDOM BM3" -d sports
#   ./run_baseline.sh -m FREEDOM -d "sports baby clothing elec"
#   ./run_baseline.sh -m all -d sports
#   ./run_baseline.sh -m multimodal -d baby
# ==============================================================================

set -e
if [ "${BASH_VERSINFO[0]:-0}" -lt 4 ]; then
    echo "run_baseline.sh needs bash >= 4 (found ${BASH_VERSION}); on macOS install a newer bash and put it first on PATH." >&2
    exit 1
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

# Auto-detect Python binary
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "$VIRTUAL_ENV" ] && [ -f "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif [ -f "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif [ -f "$SCRIPT_DIR/../.venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/../.venv/bin/python"
else
    PYTHON="python3"
fi

# The repository root is the working directory (main.py lives next to this script)
WORKDIR="$SCRIPT_DIR"

# Pre-defined Model Suites (Ordered by Efficiency: Fastest -> Heaviest)
ALL_CF_MODELS="BPR LightGCN LayerGCN SELFCFED_LGN"
ALL_MULTIMODAL_MODELS="ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE MMGCN FREEDOM PGL DualGNN BM3 LGMRec DRAGON MMGCF LATTICE"
ALL_MODELS="BPR LightGCN LayerGCN SELFCFED_LGN ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE MMGCN FREEDOM PGL DualGNN BM3 LGMRec DRAGON MMGCF LATTICE"

# Pre-defined Dataset Suite (Ordered by Efficiency: Smallest -> Largest Catalog)
ALL_DATASETS="baby clothing sports elec"

# Defaults
MODELS="$ALL_MODELS"      # default: everything (-m / -d narrow it down)
DATASETS="$ALL_DATASETS"
EPOCHS=1000
STOPPING_STEP=15
BATCH_SIZE=2048
LR=0.001
EXTRA_ARGS=""
DASHBOARD=1
DASHBOARD_PORT=8765

# ==============================================================================
# Optimal Model Hyperparameter Registry (All 21 Recommender Models)
# ==============================================================================
get_base_model_args() {
    local model_name="$1"
    case "${model_name^^}" in
        BPR)
            echo "--reg_weight 0.01"
            ;;
        LIGHTGCN)
            echo "--reg_weight 0.0001"
            ;;
        LAYERGCN)
            echo "--reg_weight 0.0001"
            ;;
        SELFCFED_LGN)
            echo "--reg_weight 0.0001"
            ;;
        ITEMKNNCBF)
            echo ""
            ;;
        VBPR)
            # no code bug: EmbLoss (non-squared norm / batch) is the only control on the projection of the
            # 4096-d raw image features (row norm ~77), so VBPR needs O(1) reg. Selected on validation:
            # baby val 0.0376 (0.01) -> 0.0663 (2.0) -> 0.0709 (3.0); clothing 0.0417 (2.0) -> >=0.0488 (3.0).
            # 5.0 collapses; if a dataset stalls past patience at 3.0, fall back to 2.0 for it.
            echo "--reg_weight 3.0"
            ;;
        GRCN)
            echo "--reg_weight 0.001"
            ;;
        MGCN)
            echo "--reg_weight 0.0001 --knn_k 10"
            ;;
        MSCA)
            # fixed co-occurrence graph (msca.py, cache struct_adj_10_cooc2.pt); paper-scale reg 3e-7
            # (1e-4 was ~333x too large); cl 0.001 avoids the early dip that patience 15 cannot ride out.
            # baby val 0.0451 -> 0.1013 (selected on validation among 3 configs)
            echo "--reg_weight 3e-7 --knn_k 10 --n_layers 2 --cfg fusion_coeff=0.4 cl_weight=0.001"
            ;;
        MVGAE)
            # mvgae.py fixed (item ids offset by n_users in the loss, recon_loss on raw scores, eval-mode
            # forward in full_sort_predict, collaborative stored once); ID/preference tables fixed buffers as
            # upstream (learn_id_pref=False: baby val 0.0701 vs 0.0683 trainable). lr/beta on validation.
            echo "--lr 0.01 --cfg beta=1 learn_id_pref=False"
            ;;
        SLMREC)
            echo "--reg_weight 0.0001"
            ;;
        SMORE)
            echo "--reg_weight 0.0001 --dropout 0.0"
            ;;
        MMGCN)
            # mmgcn.py fixed: id_embedding / preference are fixed buffers as in upstream MMRec and the
            # original code (trainable, they overfit in <6 epochs); lr on validation
            # (baby val 0.0545 -> 0.0629, clothing 0.0248 -> 0.0333)
            echo "--reg_weight 0.0001 --lr 0.0005"
            ;;
        FREEDOM)
            echo "--dropout 0.8 --reg_weight 0.001 --knn_k 10 --mm_image_weight 0.1"
            ;;
        PGL)
            # reg_weight is PGL's SSL weight (pgl.py: mf_loss + reg_weight * cl_loss); 0.0 disabled the SSL
            # objective. Official PGL logs: baby 0.05/0.2 (validated here: val 0.0957 -> 0.1012).
            echo "--dropout 0.2 --reg_weight 0.05 --knn_k 10 --mm_image_weight 0.1"
            ;;
        DUALGNN)
            # no code bug; lr 1e-3 peaked at epoch 1-3. lr selected on validation
            # (baby val 0.0688 -> 0.0809, clothing 0.0540 -> 0.0630)
            echo "--reg_weight 0.0001 --lr 0.00001"
            ;;
        BM3)
            echo "--dropout 0.5 --reg_weight 0.01 --n_layers 1"
            ;;
        LGMREC)
            echo "--reg_weight 0.001"
            ;;
        DRAGON)
            # paper-suggested lr 1e-4 (validated on baby: val 0.0938 -> 0.0966); overrides the global --lr
            echo "--reg_weight 0.001 --knn_k 10 --lr 0.0001"
            ;;
        MMGCF)
            # mmgcf.py fixed as in the official code: features row-L2-normalised, projection frozen
            # (raw image row norm ~77 swamped text/ID, trainable projection drifted). Layers on validation:
            # baby val 0.0776 (L1), 0.0833 (L2), 0.0683 (L3).
            echo "--reg_weight 0.0001 --cfg n_ui_layers=2"
            ;;
        LATTICE)
            # lattice.py fixed: fuse raw top-k similarities, normalise once
            echo "--reg_weight 0.0001 --knn_k 10"
            ;;
        *)
            echo ""
            ;;
    esac
}

# Dataset-specific overrides, selected on VALIDATION only. They are appended after
# the model defaults, so they take precedence (argparse keeps the last value).
get_dataset_model_args() {
    local model_name="$1"
    local dataset_name="${2:-}"
    case "${model_name^^}:${dataset_name,,}" in
        # --- validated on baby validation R@20 ---
        BM3:baby)
            echo "--dropout 0.3 --reg_weight 0.1"           # val 0.0822 -> 0.0852 (paper grid)
            ;;
        LATTICE:clothing)
            echo "--lr 0.005"                               # val 0.0592 -> 0.0705 (lr 1e-3 dips past patience 15; baby keeps 1e-3)
            ;;
        # --- configs from the papers / official repos, kept where they beat the defaults on
        #     VALIDATION R@20 ---
        PGL:clothing)
            echo "--dropout 0.1 --reg_weight 0.5"           # official PGL log
            ;;
        PGL:sports)
            echo "--dropout 0.05 --reg_weight 0.1"          # official PGL log
            ;;
        BM3:elec)
            echo "--n_layers 2"                             # BM3 paper
            ;;
        LGMREC:sports)
            echo "--cfg n_ui_layers=4 n_hyper_layer=1 hyper_num=4 keep_rate=0.4 alpha=0.6"   # LGMRec paper Tab. 4
            ;;
        LGMREC:clothing)
            echo "--cfg n_ui_layers=3 n_hyper_layer=2 hyper_num=64 keep_rate=0.2 alpha=0.2"  # LGMRec paper Tab. 4
            ;;
        # SMORE official-repo configs. Their val R@20 dips after epoch 1 and recovers slowly (above epoch 1
        # again only at epoch ~22), so they need --stopping_step 40: patience 15 keeps the epoch-1 value.
        SMORE:baby)
            # val 0.0977 -> 0.0996 (best epoch 61)
            echo "--stopping_step 40 --cfg n_ui_layers=4 image_knn_k=40 text_knn_k=15 dropout_rate=0.1"
            ;;
        SMORE:sports)
            # val 0.1103 -> 0.1105 (best epoch 43)
            echo "--stopping_step 40 --cfg cl_loss=0.03"
            ;;
        SMORE:clothing)
            # val 0.0961 -> 0.0979 (best epoch 87)
            echo "--reg_weight 1e-5 --cfg image_knn_k=40"
            ;;
        GRCN:sports|GRCN:elec)
            echo "--reg_weight 0.01"                        # overfitting curves (peak then decay)
            ;;
        *)
            echo ""
            ;;
    esac
}

get_model_args() {
    echo "$(get_base_model_args "$1") $(get_dataset_model_args "$1" "${2:-}")"
}

# Parse Command-Line Arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --print-args)
            # `--print-args MODEL DATASET`: print the registry arguments of one cell and exit
            # (run_improved.sh reads them so wrapped cells train with the baseline hyperparameters)
            get_model_args "$2" "$3"
            exit 0
            ;;
        --all-models)
            MODELS="$ALL_MODELS"
            shift
            ;;
        --all-multimodal)
            MODELS="$ALL_MULTIMODAL_MODELS"
            shift
            ;;
        --all-cf)
            MODELS="$ALL_CF_MODELS"
            shift
            ;;
        --all-datasets)
            DATASETS="$ALL_DATASETS"
            shift
            ;;
        --no-dashboard|--no_dashboard)
            DASHBOARD=0
            shift
            ;;
        --dashboard-port)
            DASHBOARD_PORT="$2"
            shift 2
            ;;
        --keep-dashboard)
            DASH_KEEP=1
            shift
            ;;
        --force_retrain)
            EXTRA_ARGS="$EXTRA_ARGS --force_retrain"
            shift
            ;;
        --no_save_latest|--no-save-latest)
            EXTRA_ARGS="$EXTRA_ARGS --no_save_latest"
            shift
            ;;
        --save_latest|--save-latest)
            shift   # already the default
            ;;
        -m|--model|--models)
            MODELS="$2"
            shift 2
            ;;
        -d|--dataset|--datasets)
            DATASETS="$2"
            shift 2
            ;;
        -e|--epochs)
            EPOCHS="$2"
            shift 2
            ;;
        -s|--stopping_step)
            STOPPING_STEP="$2"
            shift 2
            ;;
        -b|--batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./run_baseline.sh [OPTIONS]"
            echo ""
            echo "Execution Targets:"
            echo "  --all-models         Run all 21 models (CF & Multimodal, efficiency-ordered)"
            echo "  --all-multimodal     Run all 17 Multimodal models (efficiency-ordered)"
            echo "  --all-cf             Run all 4 ID-only Collaborative Filtering baselines"
            echo "  --all-datasets       Run across all 4 datasets (baby clothing sports elec)"
            echo "  -m, --models STR     Specific model(s) (e.g. 'FREEDOM', 'BM3', 'all', 'multimodal', 'cf'); default: all"
            echo "  -d, --datasets STR   Specific dataset(s) (e.g. 'sports', 'baby', 'all'); default: all"
            echo "  Cells with a stored result (benchmark_history.json / baseline.md) are skipped, not retrained"
            echo "  --no-dashboard       Do not start the live web dashboard (default: http://127.0.0.1:8765, or the next free port; --dashboard-port N = first port tried)"
            echo "                       After the runs it stays up until q / Ctrl-C (--keep-dashboard: also without a terminal)"
            echo "  --force_retrain      Ignore existing checkpoints and restart from epoch 0"
            echo "  --no_save_latest     Do not write the mid-run <M>-<ds>-<tag>-latest.pth. By default it is written each"
            echo "                       epoch so an interrupted run resumes, and deleted when the cell finishes (only -best.pth stays)"
            echo ""
            echo "Training Controls:"
            echo "  -e, --epochs INT     Max epochs (default: 1000)"
            echo "  -s, --stopping INT   Early stopping patience (default: 15)"
            echo "  -b, --batch_size INT Training batch size (default: 2048)"
            echo "  --lr FLOAT           Learning rate (default: 0.001)"
            exit 0
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Expand keywords if specified via -m or -d
case "${MODELS,,}" in
    all)
        MODELS="$ALL_MODELS"
        ;;
    multimodal)
        MODELS="$ALL_MULTIMODAL_MODELS"
        ;;
    cf)
        MODELS="$ALL_CF_MODELS"
        ;;
esac

if [ "${DATASETS,,}" = "all" ]; then
    DATASETS="$ALL_DATASETS"
fi

echo "=================================================================="
echo "  CRAFT-MMRec Baseline Runner (raw features)"
echo "  Models:   $MODELS"
echo "  Datasets: $DATASETS"
echo "  Epochs:   $EPOCHS (patience: $STOPPING_STEP)"
echo "  Python:   $PYTHON"
echo "=================================================================="

cd "$WORKDIR"
if [ "$DASHBOARD" = "1" ]; then
    CELLS=""; for d in $DATASETS; do for m in $MODELS; do CELLS="$CELLS $d/$m"; done; done
    source "$WORKDIR/scripts/start_dashboard.sh"
    start_dashboard "$PYTHON" "$WORKDIR" "${CELLS# }" "$DASHBOARD_PORT"
fi
FAILED_RUNS=""

# Run queued combinations
for d in $DATASETS; do
    for m in $MODELS; do
        MODEL_ARGS=$(get_model_args "$m" "$d")
        echo ""
        echo ">>> Queueing: $m on $d with hyperparameters: $MODEL_ARGS"
        "$PYTHON" main.py -m "$m" -d "$d" -e "$EPOCHS" --stopping_step "$STOPPING_STEP" \
        -b "$BATCH_SIZE" --lr "$LR" $MODEL_ARGS $EXTRA_ARGS || FAILED_RUNS="$FAILED_RUNS $m/$d"
    done
done

echo ""
echo "=================================================================="
STATUS=0
if [ -n "$FAILED_RUNS" ]; then
    echo "  FAILED runs:$FAILED_RUNS (see the traceback above)"
    STATUS=1
else
    echo "  All baseline runs completed."
    echo "  Reports updated: reports/baseline.md"
    echo "  Next: ./run_improved.sh --wrapper trivial (or adapter, fusion, distill, roar)"
fi
echo "=================================================================="
if type dashboard_wait > /dev/null 2>&1; then dashboard_wait; fi   # stay up until q / Ctrl-C
exit $STATUS
