#!/bin/bash
# =====================================================================================
# Where does AdaRQ-Flow lose class information (levelb/sem_diag.py): a linear class probe on
# true latents (saved for the semantic flow loss), then teacher-forced probe accuracy with
# true vs predicted codes and residuals. Validation data only.
#
#   sbatch --qos=gpulongjobs --export=ALL scripts/levelb/sem_diag.sbatch
#   RUN (default branch_adarq), N (default 2000)
# =====================================================================================
#SBATCH --job-name=sem-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
mkdir -p logs
die() { echo "FAILED: $*" >&2; exit 1; }
LEVELB_ROOT="${LEVELB_ROOT:-$HOME/work/levelb}"
BIFROST_ROOT="${BIFROST_ROOT:-$HOME/work/bifrost1}"
RUN="${RUN:-branch_adarq}"
[ -f "$LEVELB_ROOT/$RUN/final_heads.pt" ] || die "$LEVELB_ROOT/$RUN has not finished"
[ -f "$LEVELB_ROOT/adarq_tok/codes_train.npy" ] || die "Stage-0 codes missing"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# TOK, PROBE_OUT: overrides for a class-subset split (LEVELB_SPLIT), e.g. the cross-family
# recipe's own tokenizer and probe
# cross-family study: DATA=<backbone data dir>, VLM=<hub id> (also the --processor)
VLMARGS=()
[ -n "${VLM:-}" ] && VLMARGS=(--vlm "$VLM" --processor "$VLM")
python -m levelb.sem_diag "${VLMARGS[@]+"${VLMARGS[@]}"}" --data "${DATA:-$LEVELB_ROOT/imagenet256}" --tok "${TOK:-$LEVELB_ROOT/adarq_tok}" \
    --run "$LEVELB_ROOT/$RUN" --n "${N:-2000}" \
    --out "results/levelb/sem_diag_${RUN}.json" \
    --probe-out "${PROBE_OUT:-$LEVELB_ROOT/sem_probe/probe.pt}"
echo "=== sem_diag done: results/levelb/sem_diag_${RUN}.json ==="
