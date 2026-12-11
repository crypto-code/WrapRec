#!/usr/bin/env bash
# ==============================================================================
# SphereAlign-MMRec: Aligned Runner (step 3)
#
# Trains every feature-using model from scratch on the aligned features only
# (data/<ds>/{text,image}_feat_aligned.npy from ./run_alignment.sh), wrapped,
# unmodified, in PriorFusionNetwork (src/common/prior_fusion.py):
#     S(u, .) = z_u(model(u, .)) + alpha * z_u(R_u W)
# W is the frozen temporal collective-EASE prior built from the aligned
# features and the train purchase times; alpha is learned together with the
# model by the model's own loss plus a fused ranking loss on S. Nothing is
# trained at validation/test. Same hyperparameters as the raw baseline
# (run_baseline.sh registry). After each cell the paired significance tests
# aligned vs raw are run (scripts/eval_significance.py: Wilcoxon, bootstrap CI,
# McNemar, Holm, pooled permutation) and accumulate across runs.
# Pipeline: run_baseline.sh -> run_alignment.sh -> run_aligned.sh (this)
#
# Outputs: saved/<M>-<ds>-aligned-best.pth, reports/aligned_report.md,
#          reports/improvement_significance.md, aligned records in
#          reports/benchmark_history.json
#
# Usage Examples:
#   ./run_aligned.sh                           # 17 multimodal models x 4 datasets
#   ./run_aligned.sh -m "FREEDOM BM3" -d baby
#   ./run_aligned.sh --force_retrain           # retrain cells that are already done
#   ./run_aligned.sh --skip-significance
# ==============================================================================

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS="multimodal"
DATASETS="all"
ARGS=()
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
        --force)
            ARGS+=(--force_retrain)
            shift
            ;;
        --skip-significance|--skip_significance)
            ARGS+=(--skip_significance)
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_aligned.sh [OPTIONS]  (other options as in ./run_baseline.sh --help)"
            echo ""
            echo "  -m, --models STR      'all' / 'multimodal' (17 models) or e.g. 'FREEDOM BM3' (default: all 17)"
            echo "  -d, --datasets STR    'all' or e.g. 'sports', 'baby clothing' (default: all)"
            echo "  --force_retrain       Retrain cells that are already done"
            echo "  --skip-significance   Only train and write reports/aligned_report.md (no p values)"
            exit 0
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

exec "$SCRIPT_DIR/run_baseline.sh" --aligned -m "$MODELS" -d "$DATASETS" "${ARGS[@]}"
