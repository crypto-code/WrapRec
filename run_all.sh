#!/usr/bin/env bash
# ==============================================================================
# CRAFT-MMRec: full pipeline
#   1. run_baseline.sh   raw baselines (cells with a history record + checkpoint are skipped)
#   2. run_alignment.sh  OC-BASA features (+ BaPCA) and the frozen temporal prior
#   3. run_craft.sh      17 multimodal models on the OC-BASA features + Freq-SAPF, significance
#   4. run_ablation.sh   ocbasa_only / bapca_only / raw_fixed / raw_sapf / raw_freqsapf
#
# Usage Examples:
#   ./run_all.sh                              # everything, all datasets
#   ./run_all.sh -d baby                      # one dataset (all steps)
#   ./run_all.sh -d baby -m "FREEDOM BM3"     # custom models for steps 1 and 3
#   ./run_all.sh --skip-baseline              # baselines already done
# ==============================================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS="all"
DATASETS="all"
SKIP_BASELINE=0
ABL_MODELS=""
LATEST=()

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
        --ablation-models)
            ABL_MODELS="$2"
            shift 2
            ;;
        --no_save_latest|--no-save-latest)
            LATEST=(--no_save_latest)
            shift
            ;;
        --save_latest|--save-latest)
            shift   # already the default
            ;;
        --skip-baseline|--skip_baseline)
            SKIP_BASELINE=1
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_all.sh [OPTIONS]"
            echo ""
            echo "  -m, --models STR        Models for the baseline (step 1) and CRAFT (step 3) runs"
            echo "                          (default: 'all'; step 3 trains the 17 multimodal ones)"
            echo "  -d, --datasets STR      'all' or e.g. 'baby sports' (default: all)"
            echo "  --ablation-models STR   Models of the ablation (default: MMGCN VBPR FREEDOM SMORE)"
            echo "  --no_save_latest        No mid-run resume files (default: written each epoch, deleted as each cell finishes)"
            echo "  --skip-baseline         Skip step 1"
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (see --help)" >&2
            exit 1
            ;;
    esac
done

if [ "$SKIP_BASELINE" = "0" ]; then
    "$SCRIPT_DIR/run_baseline.sh" -m "$MODELS" -d "$DATASETS" "${LATEST[@]}"
fi
"$SCRIPT_DIR/run_alignment.sh" -d "$DATASETS" --bapca
"$SCRIPT_DIR/run_craft.sh" -m "$MODELS" -d "$DATASETS" "${LATEST[@]}"
if [ -n "$ABL_MODELS" ]; then
    "$SCRIPT_DIR/run_ablation.sh" -m "$ABL_MODELS" -d "$DATASETS" --resume "${LATEST[@]}"
else
    "$SCRIPT_DIR/run_ablation.sh" -d "$DATASETS" --resume "${LATEST[@]}"
fi
