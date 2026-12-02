#!/bin/bash
# =====================================================================================
# Teacher-forced renders (levelb/tf_render.py): masked patches of 2,000 held-out images
# replaced by one-step predictions from real context, rendered by the unchanged ControlNet.
# Locates why AdaRQ-Flow's latents lose class information in rendering. Validation only.
#
#   sbatch --qos=gpulongjobs --export=ALL,VARIANT=codes_flow scripts/levelb/tf_render.sbatch
#   VARIANT: true | codes_true | codes_flow | own_greedy | own_greedy_g2 | bifrost
# =====================================================================================
#SBATCH --job-name=tf-render
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
VARIANT="${VARIANT:?set VARIANT}"
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
RUN="${RUN:-branch_adarq}"
CN="$LEVELB_ROOT/controlnet/final_controlnet.pt"
BB="$LEVELB_ROOT/branch_bifrost/final_trainable.pt"
ND=(); SUF=""
[ "${NULL_DENOISE:-0}" = 1 ] && { ND=(--null-denoise); SUF="_nd"; }
OUT="${OUT:-$LEVELB_ROOT/samples/tf_${VARIANT}${SUF}_seed100}"
[ -f "$CN" ] || die "$CN missing"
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
python -m levelb.tf_render --variant "$VARIANT" --data "$LEVELB_ROOT/imagenet256" \
    --tok "$LEVELB_ROOT/adarq_tok" --run "$LEVELB_ROOT/$RUN" --bifrost-branch "$BB" \
    --controlnet "$CN" --n "${N:-2000}" --out "$OUT" "${ND[@]+"${ND[@]}"}"
echo "=== teacher-forced render $VARIANT done: $OUT ==="
