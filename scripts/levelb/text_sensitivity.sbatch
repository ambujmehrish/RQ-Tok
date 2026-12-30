#!/bin/bash
# =====================================================================================
# Caption-swap check (levelb.text_sensitivity): does a bridge read its prompt? One H200.
#
#   ARM=bifrost RUN=coco_bifrost_eq DATA=$LEVELB_ROOT/coco256 sbatch --qos=gpulongjobs --export=ALL \
#       scripts/levelb/text_sensitivity.sbatch
#   ARM=adarq RUN=coco_adarq_xflow_e2 TOK=$LEVELB_ROOT/coco_adarq_tok DATA=$LEVELB_ROOT/coco256 ...
#
# Scores real images' latents under their own prompt, a paraphrase and other images' prompts
# (no image is generated). ROWS=heldout (default) or train; N images (default 2000);
# LEVELB_SPLIT as for the trainers (e.g. the full ImageNet split for the calibration run).
# Output: results/levelb/text_sensitivity_<NAME>.json (NAME default: <RUN>_<data>_<ROWS>).
# =====================================================================================
#SBATCH --job-name=text-sens
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs results/levelb
die() { echo "FAILED: $*" >&2; exit 1; }
ARM="${ARM:?set ARM=bifrost or adarq}"
RUN="${RUN:?set RUN=<run folder under LEVELB_ROOT>}"
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
DATA="${DATA:-$LEVELB_ROOT/coco256}"
ROWS="${ROWS:-heldout}"
BRANCH="$LEVELB_ROOT/$RUN/final_trainable.pt"
[ -f "$DATA/meta.json" ] || die "$DATA is not a data directory"
[ -f "$BRANCH" ] || die "$BRANCH missing"
EXTRA=()
if [ "$ARM" = "adarq" ]; then
  HEADS="$LEVELB_ROOT/$RUN/final_heads.pt"
  TOK="${TOK:?ARM=adarq needs TOK=<tokenizer dir holding the codes of DATA>}"
  [ -f "$HEADS" ] || die "$HEADS missing"
  [ -f "$TOK/codes_train.npy" ] || die "$TOK/codes_train.npy missing"
  EXTRA=(--heads "$HEADS" --tok "$TOK")
fi
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# NEGATIVES=colour | number | position: the image's own caption with that one word swapped
# (does the bridge encode the attribute?); default: other images' prompts
NEG="${NEGATIVES:-rows}"
SUFFIX=""
if [ "$NEG" != rows ]; then EXTRA+=(--negatives "$NEG"); SUFFIX="_$NEG"; fi
NAME="${NAME:-${RUN}_$(basename "$DATA")_${ROWS}${SUFFIX}}"
OUT="results/levelb/text_sensitivity_${NAME}.json"
python -m levelb.text_sensitivity --arm "$ARM" --branch "$BRANCH" "${EXTRA[@]+"${EXTRA[@]}"}" \
    --data "$DATA" --rows "$ROWS" --n "${N:-2000}" --candidates "${CANDIDATES:-8}" \
    --ratios "${RATIOS:-1.0,0.5}" --batch "${BATCH:-64}" --out "$OUT"
echo "=== caption-swap check done: $OUT ==="
