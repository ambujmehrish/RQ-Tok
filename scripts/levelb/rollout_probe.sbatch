#!/bin/bash
# =====================================================================================
# Is class information lost in the rollout (levelb/rollout_probe.py)? The sem_diag probe
# reads fully generated latents (AdaRQ-Flow sampler F, unguided and guided; Bifrost-1's own
# decoding) for the classes of 2,000 held-out images. No renderer, no training.
#
#   sbatch --qos=gpulongjobs --export=ALL scripts/levelb/rollout_probe.sbatch
#   RUN (default branch_adarq), N (default 2000)
# =====================================================================================
#SBATCH --job-name=rollout-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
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
PROBE="$LEVELB_ROOT/sem_probe/probe.pt"
BB="$LEVELB_ROOT/branch_bifrost/final_trainable.pt"
[ -f "$LEVELB_ROOT/$RUN/final_heads.pt" ] || die "$LEVELB_ROOT/$RUN has not finished"
[ -f "$PROBE" ] || die "$PROBE missing: run scripts/levelb/sem_diag.sbatch first"
[ -f "$BB" ] || die "$BB missing"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
python -m levelb.rollout_probe --data "$LEVELB_ROOT/imagenet256" --tok "$LEVELB_ROOT/adarq_tok" \
    --run "$LEVELB_ROOT/$RUN" --probe "$PROBE" --bifrost-branch "$BB" --n "${N:-2000}" \
    --out "results/levelb/rollout_probe_${RUN}.json"
echo "=== rollout probe done: results/levelb/rollout_probe_${RUN}.json ==="
