#!/usr/bin/env bash
# ==============================================================================
# CRAFT-MMRec: Ablation Runner (step 4, python main.py --ablation)
#
# One ingredient of CRAFT changes per arm, each trained from scratch with the
# baseline hyperparameters and compared with the matched raw / craft cells in
# reports/benchmark_history.json:
#
#   ocbasa_only   OC-BASA features, no prior wrapper         (alignment alone)
#   bapca_only    BaPCA features (no content blend), no wrapper
#                 (needs ./run_alignment.sh --bapca)
#   raw_fixed     raw features + prior wrapper, alpha = 0.5 frozen
#   raw_sapf      raw features + prior wrapper, one learned alpha
#   raw_freqsapf  raw features + prior wrapper, frequency-conditioned alpha_i
#
# Phase-3 gate: ocbasa_only must not fall below raw for MMGCN and VBPR on any
# dataset (the report flags every negative cell). Per-dataset resume state is
# kept in reports/ablation_<ds>.json, the report is reports/ablation_<ds>.md (one dataset) or reports/ablation.md (several).
# Pipeline: run_baseline.sh -> run_alignment.sh -> run_craft.sh -> run_ablation.sh (this)
#
# Usage Examples:
#   ./run_ablation.sh -d baby --resume              # MMGCN VBPR FREEDOM SMORE on baby
#   ./run_ablation.sh -m all -d all --resume
#   ./run_ablation.sh -d baby --arms "ocbasa_only raw_freqsapf"
#   ./run_ablation.sh -d baby --smoke               # 2-epoch wiring check
#   ./run_ablation.sh -d all --render-only          # rebuild the report only
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Auto-detect Python binary
if [ -n "$VIRTUAL_ENV" ] && [ -f "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif [ -f "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif [ -f "$SCRIPT_DIR/../.venv/bin/python" ]; then
    PYTHON="$SCRIPT_DIR/../.venv/bin/python"
else
    PYTHON="python3"
fi

MODELS=""
DATASETS="baby"
ARMS=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model|--models)
            MODELS="$2"
            shift 2
            ;;
        -d|--dataset|--datasets)
            DATASETS="$2"
            shift 2
            ;;
        --arms)
            ARMS="$2"
            shift 2
            ;;
        --resume|--smoke|--render-only|--render_only|--no_save_latest)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_ablation.sh [OPTIONS]"
            echo ""
            echo "  -m, --models STR     Model(s): 'all' or e.g. 'MMGCN VBPR' (default: MMGCN VBPR FREEDOM SMORE)"
            echo "  -d, --datasets STR   Dataset(s): 'all' or e.g. 'baby sports' (default: baby)"
            echo "  --arms STR           Arms: ocbasa_only bapca_only raw_fixed raw_sapf raw_freqsapf (default: all)"
            echo "  --resume             Skip cells that are already done"
            echo "  --no_save_latest     Skip the mid-run -latest.pth (written by default, deleted when the cell finishes; --resume continues an interrupted cell from it)"
            echo "  --smoke              2-epoch wiring check"
            echo "  --render-only        Rebuild the ablation report without training"
            echo "  (other options, e.g. -e, -s, -b, --lr, --gpu_id, are passed to scripts/ablation.py)"
            exit 0
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

CMD=("$PYTHON" main.py --ablation -d $DATASETS)
if [ -n "$MODELS" ]; then CMD+=(-m $MODELS); fi
if [ -n "$ARMS" ]; then CMD+=(--arms $ARMS); fi

echo "=================================================================="
echo "  CRAFT-MMRec Ablation Runner"
echo "  Models:   ${MODELS:-default (MMGCN VBPR FREEDOM SMORE)}"
echo "  Datasets: $DATASETS"
echo "  Arms:     ${ARMS:-all}"
echo "  Python:   $PYTHON"
echo "=================================================================="

"${CMD[@]}" $EXTRA_ARGS

echo ""
echo "=================================================================="
echo "  Report:  reports/ablation_<dataset>.md (one dataset) or reports/ablation.md (several)"
echo "  State:   reports/ablation_<dataset>.json"
echo "=================================================================="
