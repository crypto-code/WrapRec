#!/usr/bin/env bash
# ==============================================================================
# SphereAlign-MMRec: Alignment Runner (step 2, python main.py --align)
#
# Per dataset, closed form, train split only (validation/test never touched):
#   1. Blended BASA: per modality, full-rank features Z whose Gram matrix blends
#      the content similarity with the train co-consumption PPMI by beta;
#      imputed rows are completed from PPMI neighbours; the export is
#      moment-matched to the raw features (raw mean row + equal-norm variation
#      orthogonal to it, raw width and scale). beta is chosen by a train-internal item-kNN probe (10% of each
#      user's train items held out). Exported as
#      data/<ds>/{text,image}_feat_aligned.npy (+ aligned_features.json).
#   2. Temporal collective EASE prior W (frozen part of the fusion wrapper):
#      A = R^T R + eta*K_tau + mu*F F^T + gamma*I, where K_tau links items a
#      user bought close in time (train timestamps) and F are the exported
#      aligned text/image features. The recipe (tau, eta, text weight, image
#      beta, mu, gamma) is picked by a train-internal prior probe. W, diag(P)
#      and per-user prior statistics (incl. label-flipped train scores) are
#      cached as data/<ds>/sapf_W_* (elec: 15 GB; solved on the accelerator in
#      fp32 when it fits, else CPU LAPACK). The prior alone is scored on
#      validation once.
# Datasets whose aligned features and prior are current are skipped
# (--force redoes them).
# Report: reports/alignment_report.md (chosen beta, raw vs aligned probes,
# prior recipe).
# Pipeline: run_baseline.sh -> run_alignment.sh (this) -> run_aligned.sh
#
# Usage Examples:
#   ./run_alignment.sh                         # all datasets
#   ./run_alignment.sh -d "baby sports"
#   ./run_alignment.sh --force                 # redo probes, export and prior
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

DATASETS="all"
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--dataset|--datasets)
            DATASETS="$2"
            shift 2
            ;;
        --force)
            EXTRA_ARGS="$EXTRA_ARGS --force"
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_alignment.sh [OPTIONS]"
            echo ""
            echo "  -d, --datasets STR   Dataset(s): 'all' or e.g. 'sports', 'baby clothing' (default: all)"
            echo "  --force              Redo the beta probe, feature export, prior probe and prior solve"
            exit 0
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

echo "=================================================================="
echo "  SphereAlign-MMRec Alignment Runner (blended BASA + temporal collective EASE)"
echo "  Datasets: $DATASETS"
echo "  Python:   $PYTHON"
echo "=================================================================="

"$PYTHON" main.py --align -d $DATASETS $EXTRA_ARGS

echo ""
echo "=================================================================="
echo "  Aligned features: data/<dataset>/{text,image}_feat_aligned.npy"
echo "  Prior:            data/<dataset>/sapf_W_*.npy"
echo "  Report:           reports/alignment_report.md"
echo "  Next: ./run_aligned.sh trains the models on them"
echo "=================================================================="
