#!/bin/bash
# =====================================================================================
# Numbers behind the regression-bottleneck analysis (levelb.theory_stats): spectra of the
# total and within-class patch-latent covariance, the isotropic-noise bound, and the share
# of within-class variance decided by the Stage-0 codes. Real latents only; no model.
#
#   TOK=$LEVELB_ROOT/adarq_tok sbatch scripts/levelb/theory_stats.sbatch
# =====================================================================================
#SBATCH --job-name=theory-stats
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
TOK="${TOK:-$LEVELB_ROOT/adarq_tok}"
[ -f "$TOK/tokenizer.pt" ] || die "$TOK/tokenizer.pt missing"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
OUTJ="results/levelb/theory_stats_$(basename "$TOK").json"
python -m levelb.theory_stats --data "$LEVELB_ROOT/imagenet256" --tok "$TOK" \
    --per-class "${PER_CLASS:-50}" --out "$OUTJ"
echo "=== theory stats: $OUTJ ==="
