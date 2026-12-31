#!/bin/bash
# =====================================================================================
# GenEval prompt directory for levelb.sample (text-to-image mode), from the official
# prompt file of the pinned GenEval checkout (scripts/bench/geneval_setup.sbatch).
#
#   sbatch --qos=gpulongjobs scripts/levelb/geneval_prompts.sbatch
#
# Writes $LEVELB_ROOT/geneval_prompts: 553 prompts x 4 rows. Then, per model row:
#   DATA=$LEVELB_ROOT/geneval_prompts N=2212 ... scripts/levelb/sample.sbatch
#   SAMPLES=<sample folder> scripts/levelb/geneval_score.sbatch
# =====================================================================================
#SBATCH --job-name=geneval-prompts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
# project rule: jobs run on H200 nodes only (this one needs no GPU and takes seconds)
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BENCH_ROOT="${BENCH_ROOT:-$HOME/work/bench}"
[ -f "$BENCH_ROOT/geneval_env.sh" ] || die "run scripts/bench/geneval_setup.sbatch first"
# shellcheck disable=SC1091
source "$BENCH_ROOT/geneval_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$GENEVAL_ENV"; set -u
[ "$(git -C "$GENEVAL_CODE" rev-parse HEAD)" = "$GENEVAL_COMMIT" ] || die "geneval checkout moved"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
OFFICIAL="$GENEVAL_CODE/prompts/evaluation_metadata.jsonl"
if [ "${VALIDATION:-0}" = 1 ]; then
  # validation prompts (EXPERIMENTS.md 2026-12-31): GenEval's own generator at this commit,
  # seed 44, the first 100 two-object / position / colour-attribution prompts that are neither
  # test prompts nor captions of the tuning set; anything chosen for our method is chosen here
  OUT="$LEVELB_ROOT/geneval_val_prompts"
  python -m levelb.geneval_io prompts --metadata levelb/data_lists/geneval_val_metadata.jsonl \
      --expect 300 --disjoint-from "$OFFICIAL" --out "$OUT" --latent-width "${LATENT_WIDTH:-2048}"
else
  OUT="$LEVELB_ROOT/geneval_prompts"
  python -m levelb.geneval_io prompts --metadata "$OFFICIAL" \
      --out "$OUT" --latent-width "${LATENT_WIDTH:-2048}"
fi
echo "=== GenEval prompts ready: $OUT ==="
