#!/bin/bash
# =====================================================================================
# Cross-family study: one backbone's data directory (levelb.precompute_backbone).
#
#   VLM=OpenGVLab/InternVL2_5-1B NAME=internvl2_5_1b LEVELB_SPLIT=split_in100.npz \
#       sbatch scripts/levelb/precompute_backbone.sbatch
#
# Copies the subset's crops/labels/text embeddings from $LEVELB_ROOT/imagenet256 and writes
# the backbone's own 64-token bridge latents to $LEVELB_ROOT/imagenet256_in100_$NAME
# (resumable). Needs the split written by scripts/levelb/subset_setup.sbatch.
# =====================================================================================
#SBATCH --job-name=precompute-backbone
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
VLM="${VLM:?set VLM, e.g. OpenGVLab/InternVL2_5-1B}"
NAME="${NAME:?set NAME, e.g. internvl2_5_1b}"
SPLIT="${LEVELB_SPLIT:?set LEVELB_SPLIT, e.g. split_in100.npz}"
SUB="${SPLIT#split_}"; SUB="${SUB%.npz}"
SRC="$LEVELB_ROOT/imagenet256"
OUT="${OUT:-$LEVELB_ROOT/imagenet256_${SUB}_${NAME}}"
[ -f "$SRC/$SPLIT" ] || die "$SRC/$SPLIT missing: run scripts/levelb/subset_setup.sbatch"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # the backbone's weights and pinned remote code
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# InternVL's remote code imports timm and einops; fail early with a clear message
python -c "import timm, einops" 2>/dev/null || die "the environment lacks timm or einops (pip install timm einops)"
python -m levelb.precompute_backbone --src "$SRC" --split "$SPLIT" --backbone "$VLM" --out "$OUT"
echo "=== $OUT ready (DATA=$OUT VLM=$VLM) ==="
