#!/bin/bash
# =====================================================================================
# Level B Stage 1: train the Bifrost-1 vision branch on one H200 (resumable).
#
#   sbatch --qos=gpulongjobs scripts/levelb/train_branch.sbatch
#
# 16 epochs at batch 128 is ~159k steps, more than one 24 h job. The script checkpoints
# every 2000 steps and again when SLURM warns 10 minutes before the limit; resubmitting
# the SAME command continues from the latest checkpoint. Needs scripts/levelb/precompute.sbatch.
# =====================================================================================
#SBATCH --job-name=levelb-branch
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
DATA="${DATA:-$LEVELB_ROOT/imagenet256}"
# cross-family study: DATA=<a backbone's data dir (levelb.precompute_backbone)> and
# VLM=<its hub id> (also used as --processor: the conversation must be the backbone's own)
VLMARGS=()
[ -n "${VLM:-}" ] && VLMARGS=(--vlm "$VLM" --processor "$VLM")
OUT="${OUT:-$LEVELB_ROOT/branch_bifrost}"
[ -f "$DATA/meta.json" ] || die "run scripts/levelb/precompute.sbatch first"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u   # conda's activate.d/deactivate.d scripts read unset variables; nounset off for conda only
conda activate "$BIFROST_ENV"
set -u
# a cross-family backbone's tokenizer files are fetched from the Hub (pinned revision)
[ -n "${VLM:-}" ] && export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

# one job per output folder: a second copy of the same run would corrupt its checkpoint
mkdir -p "$OUT"
# a finished run keeps no checkpoint (removed at the end of this script): never train into it
if [ -f "$OUT/final_trainable.pt" ] && [ ! -f "$OUT/ckpt.pt" ]; then
  echo "=== $OUT is already finished: nothing to do ==="; exit 0
fi
if [ -f "$OUT/RUNNING_JOB" ]; then
  other=$(cat "$OUT/RUNNING_JOB")
  if [ "$other" != "${SLURM_JOB_ID:-}" ] && squeue -h -t R -j "$other" 2>/dev/null | grep -q .; then
    die "job $other is already training into $OUT"
  fi
fi
echo "${SLURM_JOB_ID:-local}" > "$OUT/RUNNING_JOB"

# SLURM signals the batch shell (B:USR1); forward it so Python checkpoints and exits.
# batch 128 does not fit 141 GB in one pass (3B frozen + 2.8B trainable branch);
# accumulate micro-batches of MICRO (default 32): the update equals the full-batch one
# no PYTORCH_CUDA_ALLOC_CONF=expandable_segments: the vhpc H200 nodes reject it
# ("CUDA driver error: operation not supported", jobs 1506492/1506493)
# equal-budget control (EXPERIMENTS.md): INIT_FROM=<finished run dir> TRAIN_ONLY=head
# TOTAL_STEPS LR WARMUP EMA continue the linear head only, as AdaRQ-Flow's head-only training
CTL=()
[ -n "${INIT_FROM:-}" ] && CTL+=(--init-from "$INIT_FROM")
[ -n "${TRAIN_ONLY:-}" ] && CTL+=(--train-only "$TRAIN_ONLY")
[ -n "${TOTAL_STEPS:-}" ] && CTL+=(--total-steps "$TOTAL_STEPS")
# EPOCHS: the budget in epochs of the active split (LEVELB_SPLIT), e.g. the cross-family recipe
[ -n "${EPOCHS:-}" ] && CTL+=(--epochs "$EPOCHS")
[ -n "${LR:-}" ] && CTL+=(--lr "$LR")
[ -n "${WARMUP:-}" ] && CTL+=(--warmup "$WARMUP")
[ -n "${EMA:-}" ] && CTL+=(--ema "$EMA")
# capacity control: HEAD=wide (HEAD_WIDTH, HEAD_DEPTH) adds the AdaRQ flow-head network to
# the linear head as a regression head (levelb/wide_head.py)
[ -n "${HEAD:-}" ] && CTL+=(--head "$HEAD")
[ -n "${HEAD_WIDTH:-}" ] && CTL+=(--head-width "$HEAD_WIDTH")
[ -n "${HEAD_DEPTH:-}" ] && CTL+=(--head-depth "$HEAD_DEPTH")
# code checks only (a few steps of a run, e.g. the text-to-image smoke): EVAL_EVERY, EVAL_N
[ -n "${EVAL_EVERY:-}" ] && CTL+=(--eval-every "$EVAL_EVERY")
[ -n "${EVAL_N:-}" ] && CTL+=(--eval-n "$EVAL_N")
python -m levelb.train_branch --data "$DATA" --out "$OUT" --micro-batch "${MICRO:-32}" \
    "${VLMARGS[@]+"${VLMARGS[@]}"}" \
    "${CTL[@]+"${CTL[@]}"}" &
PID=$!
trap 'echo "### USR1: asking trainer to checkpoint"; kill -USR1 "$PID"' USR1
set +e
wait "$PID"; rc=$?
[ "$rc" -gt 128 ] && { wait "$PID"; rc=$?; }      # wait was interrupted by the trap
set -e
[ "$rc" -eq 0 ] || die "trainer exited with $rc"
grep -q '"heldout_mse"' "$OUT/metrics.jsonl" || echo "note: no held-out eval logged yet"
if [ -f "$OUT/final_trainable.pt" ]; then
  # the checkpoint (model + optimiser state, ~30 GB for a branch) only serves to resume an
  # unfinished run; later stages read the final_* files (disk quota, 2026-12-27)
  rm -f "$OUT/ckpt.pt"
  echo "=== Stage 1 complete: $OUT ==="
else
  echo "=== not finished yet: resubmit this job to continue ==="
fi
