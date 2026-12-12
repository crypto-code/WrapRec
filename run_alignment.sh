#!/usr/bin/env bash
# ==============================================================================
# CRAFT-MMRec: Alignment Runner (step 2, python main.py --align)
#
# Per dataset, closed form, train split only (validation/test never touched):
#   1. Cluster-aware OC-BASA: per modality, full-rank features Z whose Gram matrix
#      blends the content similarity with the train co-consumption PPMI. The
#      blend is per direction: beta_k = beta * (1 - S_k^2 / S_1^2), so the
#      dominant content direction stays untouched (beta_1 = 0) while the weaker
#      ones follow behaviour. The behavioural target is the within-cluster block
#      of the PPMI (clusters from the spectral embedding of the PPMI, K from the
#      eigengap and then validated by a probe: K = 1 is the global OC-BASA);
#      imputed rows are completed from PPMI neighbours; the export is
#      moment-matched to the raw features. beta and K are chosen by train-internal
#      item-kNN probes (10% of each user's train items held out). Exported as
#      data/<ds>/craft/features/{text,image}_feat_ocbasa.npy (+ behavior_clusters.npy;
#      the sidecar craft/craft_features.json). With --bapca also
#      craft/features/{text,image}_feat_bapca.npy (ablation arm bapca_only).
#      Every generated file lives under data/<ds>/craft/ (or data/<ds>/cache/ for the
#      models' kNN graphs); the dataset's root keeps only the raw files.
#   2. Temporal collective EASE prior W (frozen part of the fusion wrapper):
#      A = R^T R + eta*K_tau + lambda_F*F F^T + gamma*I, where K_tau links items a
#      user bought close in time (train timestamps) and F are the exported
#      OC-BASA text/image features. The recipe (tau, eta, text weight, image
#      beta, lambda_F, gamma) is picked by a train-internal prior probe. W, diag(P)
#      and per-user prior statistics (incl. label-flipped train scores) are
#      cached as data/<ds>/craft/prior/craft_W_* (elec: 15 GB; solved on the accelerator in
#      fp32 when it fits, else CPU LAPACK). The prior alone is scored on
#      validation once.
# Datasets whose features and prior are current are skipped (--force redoes them).
# Report: reports/alignment_report.md, rewritten after every dataset (chosen beta and K, beta_k profile, raw vs
# OC-BASA probes, prior recipe).
# Pipeline: run_baseline.sh -> run_alignment.sh (this) -> run_craft.sh
#           -> run_ablation.sh
#
# Usage Examples:
#   ./run_alignment.sh                         # all datasets
#   ./run_alignment.sh -d "baby sports"
#   ./run_alignment.sh --bapca                 # also export the BaPCA ablation features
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
        --bapca)
            EXTRA_ARGS="$EXTRA_ARGS --bapca"
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_alignment.sh [OPTIONS]"
            echo ""
            echo "  -d, --datasets STR   Dataset(s): 'all' or e.g. 'sports', 'baby clothing' (default: all)"
            echo "  --bapca              Also export the BaPCA features (ablation arm bapca_only)"
            echo "  --force              Redo the beta/K probes, feature export, prior probe and prior solve"
            exit 0
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

echo "=================================================================="
echo "  CRAFT-MMRec Alignment Runner (cluster-aware OC-BASA + temporal collective EASE)"
echo "  Datasets: $DATASETS"
echo "  Python:   $PYTHON"
echo "=================================================================="

"$PYTHON" main.py --align -d $DATASETS $EXTRA_ARGS

echo ""
echo "=================================================================="
echo "  OC-BASA features: data/<dataset>/craft/features/{text,image}_feat_ocbasa.npy"
echo "  Sidecar:          data/<dataset>/craft/craft_features.json (beta, K, recipe)"
echo "  Prior:            data/<dataset>/craft/prior/craft_W_*.npy"
echo "  Report:           reports/alignment_report.md"
echo "  Next: ./run_craft.sh trains the models on them"
echo "=================================================================="
