#!/bin/bash
# =====================================================================================
# How much noise the flow head leaves where it cannot write (levelb/flow_null_diag.py):
# real vs sampled residual variance inside and outside col(W_out). No training.
#
#   sbatch --qos=gpulongjobs --export=ALL scripts/levelb/flow_null_diag.sbatch   # RUN=branch_adarq
# =====================================================================================
#SBATCH --job-name=flow-null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
RUN="${RUN:-branch_adarq}"
[ -f "$LEVELB_ROOT/$RUN/final_heads.pt" ] || die "$LEVELB_ROOT/$RUN has not finished"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -m levelb.flow_null_diag --data "$LEVELB_ROOT/imagenet256" --tok "$LEVELB_ROOT/adarq_tok" \
    --run "$LEVELB_ROOT/$RUN" --out "results/levelb/flow_null_diag_${RUN}.json"
echo "=== flow null diag done: results/levelb/flow_null_diag_${RUN}.json ==="
