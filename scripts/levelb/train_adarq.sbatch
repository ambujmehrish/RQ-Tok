#!/bin/bash
# =====================================================================================
# Level B Stage 1, AdaRQ-Flow arm: Stage 0 tokenizer (once) + branch with AdaRQ heads (resumable).
#
#   sbatch --qos=gpulongjobs scripts/levelb/train_adarq.sbatch
#
# 16 epochs at batch 128 is ~159k steps, more than one 24 h job. The script checkpoints
# every 2000 steps and again when SLURM warns 10 minutes before the limit; resubmitting
# the SAME command continues from the latest checkpoint. Needs scripts/levelb/precompute.sbatch.
# =====================================================================================
#SBATCH --job-name=levelb-adarq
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
OUT="${OUT:-$LEVELB_ROOT/branch_adarq}"
TOK="${TOK:-$LEVELB_ROOT/adarq_tok}"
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
if [ -f "$OUT/final_heads.pt" ] && [ ! -f "$OUT/ckpt.pt" ]; then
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
if [ ! -f "$TOK/tokenizer.pt" ]; then
  if [ -n "${FROM_TOK:-}" ]; then
    # a run that continues heads trained with another tokenizer (text-to-image: the ImageNet
    # one) codes its own data with that tokenizer, unchanged
    [ -f "$FROM_TOK/tokenizer.pt" ] || die "$FROM_TOK/tokenizer.pt missing"
    echo "### Stage 0: coding $DATA with the tokenizer of $FROM_TOK"
    python -m levelb.adarq_tokenizer --data "$DATA" --out "$TOK" --from-tok "$FROM_TOK"
  else
    echo "### Stage 0: fitting the adaptive RVQ tokenizer on the train split"
    python -m levelb.adarq_tokenizer --data "$DATA" --out "$TOK"
  fi
fi
# batch 128 does not fit 141 GB in one pass (3B frozen + 2.8B trainable branch);
# accumulate micro-batches of MICRO (default 32): the update equals the full-batch one
# no PYTORCH_CUDA_ALLOC_CONF=expandable_segments: the vhpc H200 nodes reject it
# ("CUDA driver error: operation not supported", jobs 1506492/1506493)
# TOTAL_STEPS: training budget in steps (default: 16 epochs, the pre-registered run)
# SOFT=1: distance-based soft code targets (the declared soft-target variant)
# fine-tune options (semantic flow loss, EXPERIMENTS.md): INIT_FROM=<run dir>,
# TRAIN_ONLY=flow, SEM_PROBE=<probe.pt>, SEM_WEIGHT=<lambda>, LR, WARMUP
FT=()
[ -n "${INIT_FROM:-}" ] && FT+=(--init-from "$INIT_FROM")
[ -n "${TRAIN_ONLY:-}" ] && FT+=(--train-only "$TRAIN_ONLY")
[ -n "${SEM_PROBE:-}" ] && FT+=(--sem-probe "$SEM_PROBE")
[ -n "${SEM_WEIGHT:-}" ] && FT+=(--sem-weight "$SEM_WEIGHT")
# SEM_WEIGHT_FROM=<sem_diag JSON> + SEM_WEIGHT_MULT=<k>: weight = k x its balanced weight
[ -n "${SEM_WEIGHT_FROM:-}" ] && FT+=(--sem-weight-from "$SEM_WEIGHT_FROM" --sem-weight-mult "${SEM_WEIGHT_MULT:-1}")
# new flow head on a finished run (EXPERIMENTS.md, full-width flow head): FRESH_FLOW=1 with
# INIT_FROM and TRAIN_ONLY=flow; FLOW_WIDTH, FLOW_DEPTH, FLOW_PARAM=x (clean-target
# prediction), EMA=<decay> (final_heads.pt = the average)
[ "${FRESH_FLOW:-0}" = 1 ] && FT+=(--fresh-flow)
[ -n "${FLOW_WIDTH:-}" ] && FT+=(--flow-width "$FLOW_WIDTH")
[ -n "${FLOW_DEPTH:-}" ] && FT+=(--flow-depth "$FLOW_DEPTH")
[ -n "${FLOW_PARAM:-}" ] && FT+=(--flow-param "$FLOW_PARAM")
[ -n "${EMA:-}" ] && FT+=(--ema "$EMA")
# NO_CODES=1: the "why codes?" ablation (flow head models the whole latent; needs FRESH_FLOW)
[ "${NO_CODES:-0}" = 1 ] && FT+=(--no-codes)
[ -n "${LR:-}" ] && FT+=(--lr "$LR")
# EPOCHS: the budget in epochs of the active split (LEVELB_SPLIT), e.g. the cross-family recipe
[ -n "${EPOCHS:-}" ] && FT+=(--epochs "$EPOCHS")
[ -n "${WARMUP:-}" ] && FT+=(--warmup "$WARMUP")
# code checks only (a few steps of a run, e.g. the text-to-image smoke): EVAL_EVERY, EVAL_N
[ -n "${EVAL_EVERY:-}" ] && FT+=(--eval-every "$EVAL_EVERY")
[ -n "${EVAL_N:-}" ] && FT+=(--eval-n "$EVAL_N")
python -m levelb.train_adarq --data "$DATA" --tok "$TOK" --out "$OUT" --micro-batch "${MICRO:-32}" \
    "${VLMARGS[@]+"${VLMARGS[@]}"}" \
    ${TOTAL_STEPS:+--total-steps "$TOTAL_STEPS"} ${SOFT:+--soft-targets} "${FT[@]+"${FT[@]}"}" &
PID=$!
trap 'echo "### USR1: asking trainer to checkpoint"; kill -USR1 "$PID"' USR1
set +e
wait "$PID"; rc=$?
[ "$rc" -gt 128 ] && { wait "$PID"; rc=$?; }      # wait was interrupted by the trap
set -e
[ "$rc" -eq 0 ] || die "trainer exited with $rc"
grep -q '"heldout_mse"' "$OUT/metrics.jsonl" || echo "note: no held-out eval logged yet"
if [ -f "$OUT/final_heads.pt" ]; then
  # the checkpoint (model + optimiser state, ~30 GB for a branch) only serves to resume an
  # unfinished run; later stages read the final_* files (disk quota, 2026-12-27)
  rm -f "$OUT/ckpt.pt"
  echo "=== AdaRQ-Flow Stage 1 complete: $OUT ==="
else
  echo "=== not finished yet: resubmit this job to continue ==="
fi
