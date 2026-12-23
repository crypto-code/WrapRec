#!/usr/bin/env bash
# ==============================================================================
# WrapRec: Improved Runner
# Trains the same recommenders as ./run_baseline.sh, with the same hyperparameters,
# but every backbone is wrapped by a wrapper from src/wrappers/ and trained from
# scratch as one model (same trainer, same evaluation protocol).
# Checkpoints: saved/<wrapper>/<M>-<ds>-<wrapper>-best.pth (stack a+b -> saved/a_b/; baseline weights are in saved/baseline/); results: reports/<wrapper>_results.md
# (same layout as reports/baseline.md, plus a "<wrapper> vs Baseline" section) and
# reports/<wrapper>_results.json. With no -m / -d it covers ALL models on ALL datasets (cells a
# wrapper does not support are SKIPPED). A cell whose result is already stored (<wrapper>_results.json
# or <wrapper>_results.md, or recovered from its checkpoint folder if reports/ was cleaned) is not retrained, only its
# paired significance test is filled in when missing; --force_retrain redoes it.
#
# Usage Examples:
#   ./run_improved.sh --wrapper adapter                       # all models x all datasets
#   ./run_improved.sh --wrapper trivial -m VBPR -d baby       # parity check: must equal the baseline
#   ./run_improved.sh --wrapper adapter -m "MGCN FREEDOM" -d baby
#   ./run_improved.sh --wrapper adapter+distill --all-multimodal -d baby   # stack: adapter inside, distill outside
#   ./run_improved.sh --wrapper roar -m multimodal --all-datasets
#   ./run_improved.sh --wrapper chase -m MGCN -d baby --cfg wrapper_user=none
#   ./run_improved.sh --wrapper distill -m VBPR -d baby --cfg wrapper_kd_weight=0.3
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

WRAPPER=""; MODELS="$ALL_MODELS"; DATASETS="$ALL_DATASETS"   # default: everything (-m / -d narrow it down)
EPOCHS=1000; STOPPING_STEP=15; BATCH_SIZE=2048; LR=0.001
EXTRA_ARGS=()
DASHBOARD=1
DASHBOARD_PORT=8765

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-dashboard|--no_dashboard) DASHBOARD=0; shift ;;
        --dashboard-port) DASHBOARD_PORT="$2"; shift 2 ;;
        --keep-dashboard) DASH_KEEP=1; shift ;;
        -w|--wrapper) WRAPPER="$2"; shift 2 ;;
        --all-models) MODELS="$ALL_MODELS"; shift ;;
        --all-multimodal) MODELS="$ALL_MULTIMODAL_MODELS"; shift ;;
        --all-cf) MODELS="$ALL_CF_MODELS"; shift ;;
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
             echo "         --device auto|cuda[:N]|mps|cpu (auto: CUDA > MPS > CPU)"
            echo "         -e EPOCHS  -s PATIENCE  -b BATCH  --lr LR  --cfg k=v ...  --force_retrain  --no_save_latest  --no-dashboard  --dashboard-port N (first port tried)  --keep-dashboard"
            echo "Wrappers: $("$PYTHON" -c "import sys; sys.path.insert(0, '$SCRIPT_DIR/src'); from wrappers import available_wrappers as a; print(' '.join(a()))")"
            exit 0 ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [ -z "$WRAPPER" ]; then echo "run_improved.sh: --wrapper NAME is required (e.g. --wrapper adapter)" >&2; exit 2; fi
case "${MODELS,,}" in all) MODELS="$ALL_MODELS" ;; multimodal) MODELS="$ALL_MULTIMODAL_MODELS" ;; cf) MODELS="$ALL_CF_MODELS" ;; esac
if [ "${DATASETS,,}" = "all" ]; then DATASETS="$ALL_DATASETS"; fi

echo "=================================================================="
echo "  WrapRec Improved Runner (wrapper: $WRAPPER)"
echo "  Models:   $MODELS"
echo "  Datasets: $DATASETS"
echo "  Epochs:   $EPOCHS (patience: $STOPPING_STEP)"
echo "=================================================================="

cd "$SCRIPT_DIR"
if [ "$DASHBOARD" = "1" ]; then
    CELLS=""; for d in $DATASETS; do for m in $MODELS; do CELLS="$CELLS $d/$m"; done; done
    source "$SCRIPT_DIR/scripts/start_dashboard.sh"
    start_dashboard "$PYTHON" "$SCRIPT_DIR" "${CELLS# }" "$DASHBOARD_PORT"
fi
FAILED_RUNS=""
for d in $DATASETS; do
    for m in $MODELS; do
        # the baseline's per-cell hyperparameters, so the wrapper is the only difference
        MODEL_ARGS=$(./run_baseline.sh --print-args "$m" "$d")
        echo ""
        echo ">>> Queueing: $m on $d with wrapper $WRAPPER and hyperparameters: $MODEL_ARGS"
        "$PYTHON" main.py -m "$m" -d "$d" -e "$EPOCHS" --stopping_step "$STOPPING_STEP" -b "$BATCH_SIZE" --lr "$LR" \
            $MODEL_ARGS --wrapper "$WRAPPER" "${EXTRA_ARGS[@]}" || FAILED_RUNS="$FAILED_RUNS $m/$d"
    done
done

echo ""
echo "=================================================================="
STATUS=0
if [ -n "$FAILED_RUNS" ]; then
    echo "  FAILED runs:$FAILED_RUNS (see the traceback above)"
    STATUS=1
else
    echo "  All $WRAPPER runs completed."
    echo "  Report updated: reports/${WRAPPER//+/_}_results.md"
    echo "  Significance:   python scripts/eval_significance.py --wrapper $WRAPPER"
fi
echo "=================================================================="
if type dashboard_wait > /dev/null 2>&1; then dashboard_wait; fi   # stay up until q / Ctrl-C
exit $STATUS
