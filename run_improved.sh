#!/usr/bin/env bash
# ==============================================================================
# WrapRec: Improved Runner
# Trains the same recommenders as ./run_baseline.sh, with the same hyperparameters,
# but every backbone is wrapped by a wrapper from src/wrappers/ and trained from
# scratch as one model (same trainer, same evaluation protocol).
# Sequential runs write to saved/sequential/<group>/ and reports/sequential/<group>/.
# Static runs write to saved/<wrapper>/ and reports/<wrapper>_results.{md,json}.
# Completed cells reuse results for the selected protocol and group; --force_retrain redoes them.
#
# Usage Examples:
#   ./run_improved.sh --wrapper companion_filter -d baby      # MMSeq, next-item prediction
#   ./run_improved.sh --wrapper trivial -d baby               # sequential pass-through
#   ./run_improved.sh --protocol static --wrapper adapter -m "MGCN FREEDOM" -d baby
#   ./run_improved.sh --protocol static --wrapper adapter+distill --all-multimodal -d baby
# Wrapper hyper-parameters are passed as --cfg wrapper_<key>=VALUE (see each wrapper's docstring).
# Add a wrapper: drop a file with one @register_wrapper("name") class into src/wrappers/.
# ==============================================================================

set -e
if [ "${BASH_VERSINFO[0]:-0}" -lt 4 ]; then
    echo "run_improved.sh needs bash >= 4 (found ${BASH_VERSION}); on macOS install a newer bash and put it first on PATH." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "$VIRTUAL_ENV" ] && [ -f "$VIRTUAL_ENV/bin/python" ]; then PYTHON="$VIRTUAL_ENV/bin/python"
elif [ -f "$SCRIPT_DIR/.venv/bin/python" ]; then PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif [ -f "$SCRIPT_DIR/../.venv/bin/python" ]; then PYTHON="$SCRIPT_DIR/../.venv/bin/python"
else PYTHON="python3"; fi

ALL_CF_MODELS="BPR LightGCN LayerGCN SELFCFED_LGN"
ALL_MULTIMODAL_MODELS="ItemKNNCBF VBPR GRCN MGCN MSCA MVGAE SLMRec SMORE MMGCN FREEDOM PGL DualGNN BM3 LGMRec DRAGON MMGCF LATTICE"
ALL_MODELS="$ALL_CF_MODELS $ALL_MULTIMODAL_MODELS"
ALL_DATASETS="baby clothing sports elec"

WRAPPER=""; MODELS=all; DATASETS="$ALL_DATASETS"   # default: active suite (-m / -d narrow it down)
PROTOCOL=sequential; RUN_GROUP=default
EPOCHS=1000; STOPPING_STEP=15; BATCH_SIZE=""; LR=0.001
EXTRA_ARGS=()
DASHBOARD=1
DASHBOARD_PORT=8765
JOBS=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-dashboard|--no_dashboard) DASHBOARD=0; shift ;;
        --dashboard-port) DASHBOARD_PORT="$2"; shift 2 ;;
        --keep-dashboard) DASH_KEEP=1; shift ;;
        --protocol) PROTOCOL="$2"; shift 2 ;;
        --run-group) RUN_GROUP="$2"; shift 2 ;;
        -j|--jobs)
            if [[ $# -lt 2 ]]; then echo "--jobs needs a positive integer" >&2; exit 2; fi
            JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#*=}"; shift ;;
        -j[0-9]*) JOBS="${1#-j}"; shift ;;
        -w|--wrapper) WRAPPER="$2"; shift 2 ;;
        --all-models) MODELS=all; shift ;;
        --all-multimodal) MODELS=multimodal; shift ;;
        --all-cf) MODELS=cf; shift ;;
        --all-datasets) DATASETS="$ALL_DATASETS"; shift ;;
        -m|--model|--models) MODELS="$2"; shift 2 ;;
        -d|--dataset|--datasets) DATASETS="$2"; shift 2 ;;
        -e|--epochs) EPOCHS="$2"; shift 2 ;;
        -s|--stopping_step) STOPPING_STEP="$2"; shift 2 ;;
        -b|--batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --cfg)  # --cfg k=v [k=v ...]: everything up to the next flag
            EXTRA_ARGS+=(--cfg); shift
            while [[ $# -gt 0 && "$1" != -* ]]; do EXTRA_ARGS+=("$1"); shift; done ;;
        -h|--help) sed -n 2,21p "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            echo "Options: --wrapper NAME  -m MODELS|all|multimodal|cf  -d DATASETS|all  --all-models  --all-multimodal  --all-cf  --all-datasets"
            echo "         --protocol sequential (default, MMSeq)|static  --run-group NAME"
            echo "         -j, --jobs N   Concurrent model/dataset pairs (default: 1)"
            echo "         --device auto|cuda[:N]|mps|cpu (auto: CUDA > MPS > CPU)"
            echo "         -e EPOCHS  -s PATIENCE  -b BATCH  --lr LR  --cfg k=v ...  --force_retrain  --no_save_latest  --no-dashboard  --dashboard-port N (first port tried)  --keep-dashboard"
            echo "Wrappers: $("$PYTHON" -c "import sys; sys.path.insert(0, '$SCRIPT_DIR/src'); from wrappers import available_wrappers as a; print(' '.join(a()))")"
            exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [ -z "$WRAPPER" ]; then echo "run_improved.sh: --wrapper NAME is required (e.g. --wrapper adapter)" >&2; exit 2; fi
if [[ "$PROTOCOL" == sequential ]]; then
    case "${MODELS,,}" in all|multimodal) MODELS=MMSeq ;; esac
    BATCH_SIZE="${BATCH_SIZE:-256}"
else
    case "${MODELS,,}" in all) MODELS="$ALL_MODELS" ;; multimodal) MODELS="$ALL_MULTIMODAL_MODELS" ;; cf) MODELS="$ALL_CF_MODELS" ;; esac
    BATCH_SIZE="${BATCH_SIZE:-2048}"
fi
if [ "${DATASETS,,}" = "all" ]; then DATASETS="$ALL_DATASETS"; fi

echo "=================================================================="
echo "  WrapRec Improved Runner (wrapper: $WRAPPER)"
echo "  Protocol: $PROTOCOL"
echo "  Models:   $MODELS"
echo "  Datasets: $DATASETS"
echo "  Epochs:   $EPOCHS (patience: $STOPPING_STEP)"
echo "  Jobs:     $JOBS"
echo "=================================================================="

QUEUE_OPTIONS=()
if [[ "$DASHBOARD" == 0 ]]; then QUEUE_OPTIONS+=(--no-dashboard); fi
if [[ "${DASH_KEEP:-0}" == 1 ]]; then QUEUE_OPTIONS+=(--keep-dashboard); fi
exec "$PYTHON" "$SCRIPT_DIR/scripts/run_queue.py" --models "$MODELS" --datasets "$DATASETS" --wrapper "$WRAPPER" \
    --jobs "$JOBS" --epochs "$EPOCHS" --stopping-step "$STOPPING_STEP" --batch-size "$BATCH_SIZE" --lr "$LR" \
    --protocol "$PROTOCOL" --run-group "$RUN_GROUP" \
    --dashboard-port "$DASHBOARD_PORT" "${QUEUE_OPTIONS[@]}" -- "${EXTRA_ARGS[@]}"
