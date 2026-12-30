#!/bin/bash
# =====================================================================================
# Caption data from Hub WebDataset archives (BLIP3-o sets) -> Qwen latents + captions.
#
#   STAGE=parts    NAME=blip3o_pre500k HUB=BLIP3o/BLIP3o-Pretrain-Long-Caption \
#       SHARD=0 NSHARDS=3 sbatch scripts/levelb/precompute_wds.sbatch   # one job per shard
#   STAGE=assemble NAME=blip3o_pre500k ROWS=500000 sbatch scripts/levelb/precompute_wds.sbatch
#
# NAME selects the archive list levelb/data_lists/$NAME.txt and the output
# $LEVELB_ROOT/$NAME. parts: each archive is downloaded into $LEVELB_ROOT/wds_work/$NAME,
# encoded and removed again (resumable per archive). assemble: one data directory in the
# trainers' layout; needs every part. EXCLUDE_GENEVAL=1 drops pairs whose caption is one of
# the 553 GenEval test prompts (and counts them). Needs internet on the compute node.
# =====================================================================================
#SBATCH --job-name=wds-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpus
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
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
BENCH_ROOT="${BENCH_ROOT:-$HOME/work/bench}"
STAGE="${STAGE:?STAGE=parts|assemble}"
NAME="${NAME:?NAME=<list in levelb/data_lists, without .txt>}"
LIST="$REPO/levelb/data_lists/$NAME.txt"
[ -f "$LIST" ] || die "no archive list $LIST"
WORK="$LEVELB_ROOT/wds_work/$NAME"
OUT="$LEVELB_ROOT/$NAME"
# shellcheck disable=SC1091
source "$BIFROST_ROOT/bifrost1_env.sh"
# shellcheck disable=SC1090
source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u; conda activate "$BIFROST_ENV"; set -u
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
[[ "$gpu" == *H200* ]] || die "expected an H200, got '${gpu:-no GPU}'"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0   # the archives come from the Hub

case "$STAGE" in
  parts)
    HUB="${HUB:?HUB=<Hub dataset id>}"
    extra=()
    if [ "${EXCLUDE_GENEVAL:-0}" = 1 ]; then
      [ -f "$BENCH_ROOT/geneval_env.sh" ] || die "run scripts/bench/geneval_setup.sbatch first"
      meta=$(bash -c "source '$BENCH_ROOT/geneval_env.sh' && echo \"\$GENEVAL_CODE\"")/prompts/evaluation_metadata.jsonl
      [ "$(wc -l < "$meta")" -eq 553 ] || die "$meta: expected the 553 GenEval prompts"
      extra+=(--exclude-prompts "$meta")
    fi
    python -m levelb.precompute_wds parts --repo "$HUB" --tar-list "$LIST" --work "$WORK" \
        --shard "${SHARD:-0}" --nshards "${NSHARDS:-1}" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" "${extra[@]}"
    ;;
  assemble)
    rows=()
    if [ -n "${ROWS:-}" ]; then rows+=(--rows "$ROWS"); fi
    python -m levelb.precompute_wds assemble --tar-list "$LIST" --work "$WORK" --out "$OUT" \
        --heldout "${HELDOUT:-2000}" --dataset "${DATASET:-$NAME}" "${rows[@]}"
    python - "$OUT" <<'PY'
import json, pathlib, re, sys
m = json.loads((pathlib.Path(sys.argv[1]) / "meta.json").read_text())
by = {}
for a in m["archives"]:
    key = re.sub(r"_?\d*\.tar$", "", a["tar"])
    by[key] = by.get(key, 0) + a["rows_used"]
print(f"rows {m['rows']} | per source {by} | dropped (excluded prompts) {m['dropped_excluded_prompts']}")
PY
    rmdir "$WORK/parts" 2>/dev/null || true
    rm -rf "$WORK/tars"
    rmdir "$WORK" 2>/dev/null || true
    ;;
  *) die "STAGE=$STAGE (parts|assemble)" ;;
esac
echo "=== $STAGE done: $NAME ==="
