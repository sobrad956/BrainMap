#!/bin/bash
# Submit neurodiff.py as a Slurm array (one experiment × method per GPU).
#
# Single-fold GPU screen (LTO lto05, all A/B/C/D methods in parallel):
#   bash slurm/submit_neurodiff.sh --pilot
#
# CPU:
#   bash slurm/submit_neurodiff.sh --pilot --cpu
#
# After the array:
#   python neurodiff.py --pilot --aggregate

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DEVICE="auto"
SBATCH_GPU=(--gpus=1)
PY_ARGS=()
CONCURRENT=12
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu)
      DEVICE="cpu"
      SBATCH_GPU=()
      shift
      ;;
    --concurrent)
      CONCURRENT="$2"
      shift 2
      ;;
    *)
      PY_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#PY_ARGS[@]} -eq 0 ]]; then
  PY_ARGS=(--pilot)
fi

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

mkdir -p "$ROOT/slurm/logs"

JOB_LIST="$(python neurodiff.py "${PY_ARGS[@]}" --list-jobs)"
N="$(printf '%s\n' "$JOB_LIST" | awk '$1 ~ /^[0-9]+$/ && !found {print $1; found=1}')"

if [[ -z "$N" || ! "$N" =~ ^[0-9]+$ || "$N" -lt 1 ]]; then
  echo "could not read job count from: python neurodiff.py ${PY_ARGS[*]} --list-jobs" >&2
  python neurodiff.py "${PY_ARGS[@]}" --list-jobs
  exit 1
fi
LAST="$((N - 1))"
if (( N < CONCURRENT )); then
  CONCURRENT=$N
fi
echo "submitting neurodiff.py  array=0-${LAST}%${CONCURRENT}  device=${DEVICE}  args=${PY_ARGS[*]}  ($N configs)"
printf '%s\n' "$JOB_LIST"

ND_ARGS=""
if [[ ${#PY_ARGS[@]} -gt 0 ]]; then
  ND_ARGS="$(IFS='+'; echo "${PY_ARGS[*]}")"
fi

MAX_ARRAY_SIZE=1001
GLOBAL_START=0
while (( GLOBAL_START <= LAST )); do
  REMAINING=$((LAST - GLOBAL_START + 1))
  CHUNK_SIZE=$MAX_ARRAY_SIZE
  if (( REMAINING < CHUNK_SIZE )); then
    CHUNK_SIZE=$REMAINING
  fi
  LOCAL_LAST=$((CHUNK_SIZE - 1))
  ARRAY_SPEC="0-${LOCAL_LAST}%${CONCURRENT}"
  echo "submitting Slurm chunk: global=${GLOBAL_START}-$((GLOBAL_START + CHUNK_SIZE - 1))  local=${ARRAY_SPEC}"
  sbatch \
    --job-name="neurodiff" \
    --chdir="$ROOT" \
    --array="$ARRAY_SPEC" \
    --mail-type=END,FAIL \
    --mail-user=so504@scarletmail.rutgers.edu \
    --output="$ROOT/slurm/logs/%x_%A_%a.out" \
    --error="$ROOT/slurm/logs/%x_%A_%a.err" \
    --export="ALL,BEH_ROOT=${ROOT},BEH_DEVICE=${DEVICE},BEH_ND_ARGS=${ND_ARGS},BEH_ARRAY_OFFSET=${GLOBAL_START}" \
    "${SBATCH_GPU[@]}" \
    "$ROOT/slurm/neurodiff.sbatch"
  GLOBAL_START=$((GLOBAL_START + CHUNK_SIZE))
  if (( GLOBAL_START <= LAST )); then
    sleep 3
  fi
done
