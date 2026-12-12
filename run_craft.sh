#!/usr/bin/env bash
# ==============================================================================
# CRAFT-MMRec: CRAFT Runner (step 3)
#
# Trains every feature-using model from scratch on the OC-BASA features only
# (data/<ds>/craft/features/{text,image}_feat_ocbasa.npy from ./run_alignment.sh), wrapped,
# unmodified, in PriorFusionNetwork (src/common/prior_fusion.py):
#     S(u, i) = z_u(model(u, i)) + alpha_i * z_u(R_u W)_i,
#     alpha_i = softplus(b + omega * phi(f_i))          (Freq-SAPF)
# W is the frozen temporal collective-EASE prior built from the OC-BASA
# features and the train purchase times; phi(f_i) is the clipped log-frequency
# of item i in train. b and omega are learned together with the model by the
# model's own loss plus a fused ranking loss on S (omega = 0 is the single
# global alpha). Nothing is trained at validation/test. Same hyperparameters as
# the raw baseline (run_baseline.sh registry). After each cell the paired
# significance tests craft vs raw are run (scripts/eval_significance.py:
# Wilcoxon, bootstrap CI, McNemar, Holm, pooled permutation) and accumulate
# across runs.
# Pipeline: run_baseline.sh -> run_alignment.sh -> run_craft.sh (this)
#           -> run_ablation.sh
#
# Outputs: saved/<M>-<ds>-craft-best.pth, reports/craft_report.md,
#          reports/improvement_significance.md, craft records in
#          reports/benchmark_history.json
#
# Usage Examples:
#   ./run_craft.sh                           # 17 multimodal models x 4 datasets
#   ./run_craft.sh -m "FREEDOM BM3" -d baby
#   ./run_craft.sh --force_retrain           # retrain cells that are already done
#   ./run_craft.sh --skip-significance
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
        --force|--force_retrain)
            ARGS+=(--force_retrain)
            shift
            ;;
        --no_save_latest|--no-save-latest)
            ARGS+=(--no_save_latest)
            shift
            ;;
        --save_latest|--save-latest)
            shift   # already the default
            ;;
        --skip-significance|--skip_significance)
            ARGS+=(--skip_significance)
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_craft.sh [OPTIONS]  (other options as in ./run_baseline.sh --help)"
            echo ""
            echo "  -m, --models STR      'all' / 'multimodal' (17 models) or e.g. 'FREEDOM BM3' (default: all 17)"
            echo "  -d, --datasets STR    'all' or e.g. 'sports', 'baby clothing' (default: all)"
            echo "  --force_retrain       Retrain cells that are already done"
            echo "  --no_save_latest      Skip the mid-run resume file (-latest.pth is written by default, deleted when the cell finishes)"
            echo "  --skip-significance   Only train and write reports/craft_report.md (no p values)"
            exit 0
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

exec "$SCRIPT_DIR/run_baseline.sh" --craft -m "$MODELS" -d "$DATASETS" "${ARGS[@]}"
