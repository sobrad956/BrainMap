#!/bin/bash
#SBATCH --job-name=lfpfusediff
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-user=so504@scarletmail.rutgers.edu
#SBATCH --mail-type=END,FAIL

set -euo pipefail
ROOT="${BEH_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$ROOT"
mkdir -p "$ROOT/slurm/logs"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

DEVICE="${BEH_DEVICE:-auto}"
OFFSET="${BEH_ARRAY_OFFSET:-0}"
GLOBAL_JOB_ID=$((SLURM_ARRAY_TASK_ID + OFFSET))

EXTRA=()
if [[ -n "${BEH_DIFF_ARGS:-}" ]]; then
  IFS='+' read -r -a EXTRA <<< "${BEH_DIFF_ARGS}"
fi

export PYTHONUNBUFFERED=1
if [[ -z "${BEH_FUSE_CACHE:-}" && -d /common/users/so504/Desktop/BehaviorRes/LFPFuse/paw_speed/cache ]]; then
  export BEH_FUSE_CACHE=/common/users/so504/Desktop/BehaviorRes/LFPFuse/paw_speed/cache
fi
echo "host=$(hostname)  cwd=$(pwd)  cuda=${CUDA_VISIBLE_DEVICES:-}  local_job=${SLURM_ARRAY_TASK_ID}  global_job=${GLOBAL_JOB_ID}  offset=${OFFSET}  device=$DEVICE  extra=${EXTRA[*]}  fuse_cache=${BEH_FUSE_CACHE:-}"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true
python lfpfuse_diffusion.py --job "${GLOBAL_JOB_ID}" --device "$DEVICE" "${EXTRA[@]}"
