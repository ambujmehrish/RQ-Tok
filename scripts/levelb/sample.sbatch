#!/bin/bash
# =====================================================================================
# Level B sampling: 10,000 class-conditional 256x256 images for one arm and one seed.
#
#   sbatch --qos=gpulongjobs --export=ALL,ARM=bifrost,SEED=0 scripts/levelb/sample.sbatch
#   # split across jobs if needed:
#   for k in 0 1; do sbatch --qos=gpulongjobs --export=ALL,ARM=bifrost,SEED=0,SHARD=$k,NSHARDS=2 \
#       scripts/levelb/sample.sbatch; done
#
# Needs the finished Stage 1 (branch) and Stage 2 (ControlNet) checkpoints. When the last
# shard of a (arm, seed) set is written, merge with:
#   python -c "from levelb.sample import merge; print(merge('<out>', NSHARDS, 10000))"
# =====================================================================================
#SBATCH --job-name=levelb-sample
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }

ARM="${ARM:?set ARM=bifrost, adarq, flux or anchor}"
# anchor: the anchored bridge reads the frozen Bifrost-1 branch
[ "$ARM" = "anchor" ] && RUN="${RUN:-branch_bifrost}"
# RES (default 256, the protocol) and BATCH: only the evaluation search changes RES
SEED="${SEED:?set SEED (0, 1, 2)}"
SHARD="${SHARD:-0}"; NSHARDS="${NSHARDS:-1}"
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
RUN="${RUN:-branch_${ARM}}"   # Stage-1 run folder, e.g. RUN=branch_adarq_tuned
TAG="${TAG:-$ARM}"            # sample folder name, e.g. TAG=adarq_tuned
BRANCH="${BRANCH:-$LEVELB_ROOT/$RUN/final_trainable.pt}"
CN="${CN:-$LEVELB_ROOT/controlnet/final_controlnet.pt}"
OUT="${OUT:-$LEVELB_ROOT/samples/${TAG}_seed${SEED}}"
if [ "$ARM" != "flux" ]; then   # flux: the backbone alone, no trained parts
  [ -f "$BRANCH" ] || die "$BRANCH missing: Stage 1 has not finished"
  [ -f "$CN" ] || die "$CN missing: Stage 2 has not finished"
fi

# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u   # conda's activate.d/deactivate.d scripts read unset variables; nounset off for conda only
conda activate "$BIFROST_ENV"
set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # diffusers 0.33.1 sharded-load Hub lookup
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

EXTRA=()
if [ "$ARM" = "adarq" ]; then
  HEADS="$LEVELB_ROOT/$RUN/final_heads.pt"
  [ -f "$HEADS" ] || die "$HEADS missing: AdaRQ-Flow Stage 1 has not finished"
  # TOK: the run's Stage-0 tokenizer (default: the full-ImageNet one)
  EXTRA=(--heads "$HEADS" --tok "${TOK:-$LEVELB_ROOT/adarq_tok}")
fi
if [ "$ARM" = "anchor" ]; then
  # anchored bridge: the frozen Bifrost-1 branch + the trained deviation head (DEV_RUN)
  BRANCH="$LEVELB_ROOT/branch_bifrost/final_trainable.pt"
  DEV_HEAD="$LEVELB_ROOT/${DEV_RUN:-anchor_dev}/final_dev_head.pt"
  [ -f "$BRANCH" ] || die "$BRANCH missing: the Bifrost-1 branch has not finished"
  [ -f "$DEV_HEAD" ] || die "$DEV_HEAD missing: the deviation head has not finished"
  EXTRA=(--dev-head "$DEV_HEAD" --dev-beta "${DEV_BETA:?set DEV_BETA for ARM=anchor}")
fi
if [ "$ARM" != "flux" ]; then EXTRA+=(--branch "$BRANCH" --controlnet "$CN"); fi
# validation pilots (EXPERIMENTS.md, code-sampling sweep): N, BALANCED and the AdaRQ code
# sampler; defaults reproduce the protocol (10,000 samples, temperature 1, no filtering)
[ -n "${CODE_TEMPS:-}" ] && EXTRA+=(--code-temps "$CODE_TEMPS")
[ -n "${TOP_P:-}" ] && EXTRA+=(--top-p "$TOP_P")
[ "${GREEDY:-0}" = 1 ] && EXTRA+=(--greedy-codes)
[ -n "${RESIDUAL_SCALE:-}" ] && EXTRA+=(--residual-scale "$RESIDUAL_SCALE")
# MAR_STEPS=<k>: MLLM decoding steps (default: one per token); the decoding-steps study
[ -n "${MAR_STEPS:-}" ] && EXTRA+=(--mar-steps "$MAR_STEPS")
[ "${BALANCED:-0}" = 1 ] && EXTRA+=(--class-balanced)
# guidance weight and its negative branch (NEG_PROMPT=random-class: guidance for a model
# trained without prompt dropout); TOKEN_NOISE: the Bifrost-1 + noise baseline
[ -n "${CFG_WEIGHT:-}" ] && EXTRA+=(--cfg-weight "$CFG_WEIGHT")
[ -n "${NEG_PROMPT:-}" ] && EXTRA+=(--neg-prompt "$NEG_PROMPT")
if [ -n "${TOKEN_NOISE_REL:-}" ]; then
  # the dose as a fraction of the run's own held-out regression RMS (levelb.noise_dose), so a
  # fix row can be requested before the baseline has finished training
  [ -z "${TOKEN_NOISE:-}" ] || die "set TOKEN_NOISE or TOKEN_NOISE_REL, not both"
  TOKEN_NOISE=$(python -m levelb.noise_dose --run "$LEVELB_ROOT/$RUN" --rel "$TOKEN_NOISE_REL") \
    || die "no noise dose for $RUN"
  echo "token noise $TOKEN_NOISE = $TOKEN_NOISE_REL x the held-out RMS of $RUN"
fi
[ -n "${TOKEN_NOISE:-}" ] && EXTRA+=(--token-noise "$TOKEN_NOISE")
# adarq: separate guidance weight for the residual flow, halting from unguided logits, and
# the anchor mix with the Bifrost-1 branch (tokens = mu + ANCHOR_BETA * (sample - mu))
[ -n "${FLOW_CFG_WEIGHT:-}" ] && EXTRA+=(--flow-cfg-weight "$FLOW_CFG_WEIGHT")
[ "${NO_GUIDE_HALT:-0}" = 1 ] && EXTRA+=(--no-guide-halt)
# NULL_DENOISE=1: remove the initial noise left where the flow head cannot write
[ "${NULL_DENOISE:-0}" = 1 ] && EXTRA+=(--null-denoise)
# RES_BETA=<b>: residual temperature, mean + b * (sample - mean), mean from the flow head
[ -n "${RES_BETA:-}" ] && EXTRA+=(--res-beta "$RES_BETA" --res-mean-draws "${RES_MEAN_DRAWS:-4}")
if [ -n "${ANCHOR_BETA:-}" ]; then
  AB="$LEVELB_ROOT/branch_bifrost/final_trainable.pt"
  [ -f "$AB" ] || die "$AB missing: the Bifrost-1 branch has not finished"
  EXTRA+=(--anchor-branch "$AB" --anchor-beta "$ANCHOR_BETA")
fi
# text-to-image (DATA=<a caption directory, levelb.precompute_coco>): CAPTION_ROWS=heldout
# takes the prompts from the training directory's held-out rows (tuning); default: all rows
[ -n "${CAPTION_ROWS:-}" ] && EXTRA+=(--caption-rows "$CAPTION_ROWS")
# cross-family study: DATA=<backbone data dir>, VLM=<hub id> (also the --processor)
[ -n "${VLM:-}" ] && EXTRA+=(--vlm "$VLM" --processor "$VLM")
python -m levelb.sample --arm "$ARM" "${EXTRA[@]+"${EXTRA[@]}"}" \
    --data "${DATA:-$LEVELB_ROOT/imagenet256}" --seed "$SEED" --n "${N:-10000}" \
    --shard "$SHARD" --nshards "$NSHARDS" --out "$OUT" \
    --res "${RES:-256}" --batch "${BATCH:-16}"
echo "=== shard $SHARD/$NSHARDS of $ARM seed $SEED done: $OUT ==="
