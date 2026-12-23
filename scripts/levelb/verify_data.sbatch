#!/bin/bash
# =====================================================================================
# Verify a Level-B data directory against the real dataset (levelb.verify_data).
#
#   sbatch --qos=gpulongjobs scripts/levelb/verify_data.sbatch                 # full ImageNet dir
#   DATA=$LEVELB_ROOT/imagenet256_in100_smolvlm_500m SRC=$LEVELB_ROOT/imagenet256 \
#       sbatch --qos=gpulongjobs --export=ALL scripts/levelb/verify_data.sbatch
#
# Full directory: class names, every label, sampled crops and their latents are compared
# with the downloaded ImageNet ($IMAGENET_ROOT/hf). Cross-family directory (SRC set): rows,
# labels, crops, split and text embeddings are compared with the full directory, and the
# latents with the named backbone run again. CHECK_TEXT=1 also recomputes a few FLUX text
# embeddings (full directory). A pass writes $DATA/VERIFIED.json, which the experiment
# entry points require; the report goes to results/levelb/verify_data_<name>.json.
# =====================================================================================
#SBATCH --job-name=verify-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs results/levelb
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
IMAGENET_ROOT="${IMAGENET_ROOT:-$HOME/work/imagenet}"
DATA="${DATA:-$LEVELB_ROOT/imagenet256}"
[ -f "$DATA/meta.json" ] || die "$DATA is not a data directory"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
[ "${ADARQ_ALLOW_STAND_INS:-}" = 1 ] && die "ADARQ_ALLOW_STAND_INS is set: unit tests only"
OUT="results/levelb/verify_data_$(basename "$DATA").json"
ARGS=(--data "$DATA" --out "$OUT" --n "${N:-256}")
if [ -n "${SRC:-}" ]; then
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # a cross-family backbone's pinned files
  ARGS+=(--src "$SRC")
else
  [ -f "$IMAGENET_ROOT/hf/classes.py" ] || die "$IMAGENET_ROOT/hf is not the downloaded ImageNet"
  ARGS+=(--imagenet "$IMAGENET_ROOT/hf")
  if [ "${CHECK_TEXT:-0}" = 1 ]; then
    export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
    ARGS+=(--flux black-forest-labs/FLUX.1-dev)
  fi
fi
python -m levelb.verify_data "${ARGS[@]}" || die "verification failed: see $OUT"
echo "=== $DATA verified: $OUT ==="
