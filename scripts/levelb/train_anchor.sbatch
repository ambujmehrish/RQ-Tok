#!/bin/bash
# =====================================================================================
# Anchored bridge: train the deviation head (levelb/train_anchor.py) on the frozen
# Bifrost-1 branch. Head-only training; the MLLM and the branch run without gradients.
#
#   sbatch --qos=gpulongjobs --export=ALL scripts/levelb/train_anchor.sbatch
#   EPOCHS (default 4), OUT (default $LEVELB_ROOT/anchor_dev). Resubmit to resume.
#   CODES=1: the code-based variant (OUT default $LEVELB_ROOT/anchor_codes, TOK anchor_tok).
# =====================================================================================
#SBATCH --job-name=levelb-anchor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }

LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
DATA="$LEVELB_ROOT/imagenet256"
if [ "${CODES:-0}" = 1 ]; then OUT="${OUT:-$LEVELB_ROOT/anchor_codes}"; fi
OUT="${OUT:-$LEVELB_ROOT/anchor_dev}"
BRANCH="${BRANCH:-$LEVELB_ROOT/branch_bifrost/final_trainable.pt}"
[ -f "$DATA/meta.json" ] || die "run scripts/levelb/precompute.sbatch first"
[ -f "$BRANCH" ] || die "$BRANCH missing: the Bifrost-1 branch has not finished"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u   # conda's activate.d/deactivate.d scripts read unset variables; nounset off for conda only
conda activate "$BIFROST_ENV"
set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# one job per output folder: a second copy of the same run would corrupt its checkpoint
mkdir -p "$OUT"
if [ -f "$OUT/RUNNING_JOB" ]; then
  other=$(cat "$OUT/RUNNING_JOB")
  if [ "$other" != "${SLURM_JOB_ID:-}" ] && squeue -h -t R -j "$other" 2>/dev/null | grep -q .; then
    die "job $other is already training into $OUT"
  fi
fi
echo "${SLURM_JOB_ID:-local}" > "$OUT/RUNNING_JOB"

# CODES=1: anchored AdaRQ-Flow (adaptive residual codes for the deviation + flow); its
# deviation tokenizer is fitted first if missing. Default: the flow-only deviation head.
TOKARG=()
if [ "${CODES:-0}" = 1 ]; then
  TOK="${TOK:-$LEVELB_ROOT/anchor_tok}"
  if [ ! -f "$TOK/tokenizer.pt" ]; then
    echo "### Stage 0: fitting the deviation tokenizer"
    python -m levelb.anchor_tokenizer --data "$DATA" --branch "$BRANCH" --out "$TOK"
  fi
  TOKARG=(--tok "$TOK")
fi
python -m levelb.train_anchor --data "$DATA" --branch "$BRANCH" --out "$OUT" \
    --epochs "${EPOCHS:-4}" --micro-batch "${MICRO:-64}" "${TOKARG[@]+"${TOKARG[@]}"}" &
PID=$!
# SLURM signals the batch shell (B:USR1); forward it so Python checkpoints and exits.
trap 'echo "### USR1: asking trainer to checkpoint"; kill -USR1 "$PID"' USR1
set +e
wait "$PID"; rc=$?
[ "$rc" -gt 128 ] && { wait "$PID"; rc=$?; }      # wait was interrupted by the trap
set -e
[ "$rc" -eq 0 ] || die "trainer exited with $rc"
[ -f "$OUT/final_dev_head.pt" ] && echo "=== deviation head complete: $OUT ===" \
  || echo "=== not finished yet: resubmit this job to continue ==="
