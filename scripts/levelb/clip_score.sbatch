#!/bin/bash
# =====================================================================================
# Caption agreement of a text-to-image sample set (levelb.clip_score) on one H200.
#
#   sbatch --qos=gpulongjobs --export=ALL,SAMPLES=<folder>/samples_5000.npz scripts/levelb/clip_score.sbatch
#
# SAMPLES: merged samples of levelb.sample / levelb.oracle_render made on a caption directory
# (run the FID scoring job first: it merges the shards); several, comma-separated, are
# scored in turn. DATA: that caption directory (default: the COCO val directory).
# Writes <stem>.clip.metrics.json next to each: CLIP score, R@1, R@5 (OpenAI CLIP ViT-L/14),
# and the same for the real images of those rows.
# =====================================================================================
#SBATCH --job-name=clip-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
DATA="${DATA:-$LEVELB_ROOT/coco256_val}"
SAMPLES="${SAMPLES:?set SAMPLES=<samples_N.npz>[,...] (merged; run the FID scoring job first)}"
[ -f "$DATA/captions.json" ] || die "$DATA is not a caption directory"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # the CLIP weights
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -r -a LIST <<< "$SAMPLES"
for s in "${LIST[@]}"; do [ -e "$s" ] || die "$s missing"; done   # a merged npz or a sample folder
for s in "${LIST[@]}"; do python -m levelb.clip_score --samples "$s" --data "$DATA"; done
echo "=== caption agreement done ==="
