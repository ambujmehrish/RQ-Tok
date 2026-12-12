#!/bin/bash
# =====================================================================================
# Cross-family recipe, step 0: the class-subset split and its test reference.
#
#   LEVELB_SPLIT=split_in100.npz EVERY=10 sbatch scripts/levelb/subset_setup.sbatch
#
# Writes $LEVELB_ROOT/imagenet256/$LEVELB_SPLIT (levelb.make_subset_split: the rows of
# split_seed0 whose class is every EVERY-th class) and the FID reference
# $LEVELB_ROOT/imagenet256/refs/val_<name>.npz: the ImageNet VALIDATION images of those
# classes (50 per class), same crop as training (levelb.val_ref --classes-from). Idempotent.
# =====================================================================================
#SBATCH --job-name=subset-setup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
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
IMAGENET_ROOT="${IMAGENET_ROOT:-$HOME/work/imagenet}"
SPLIT="${LEVELB_SPLIT:?set LEVELB_SPLIT, e.g. split_in100.npz}"
NAME="${SPLIT#split_}"; NAME="${NAME%.npz}"
DATA="$LEVELB_ROOT/imagenet256"
REFS="$DATA/refs"
mkdir -p "$REFS"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

python -m levelb.make_subset_split --data "$DATA" --every "${EVERY:-10}" --out "$SPLIT"
REF="$REFS/val_${NAME}.npz"
[ -f "$REF" ] || python -m levelb.val_ref --imagenet "$IMAGENET_ROOT/hf" \
  --classes-from "$DATA/$SPLIT" --out "$REF"
python -c "import numpy as np,sys; print(sys.argv[1], np.load(sys.argv[1])['arr_0'].shape)" "$REF"
echo "=== subset ready: $DATA/$SPLIT, reference $REF (score with REF=val_${NAME}) ==="
