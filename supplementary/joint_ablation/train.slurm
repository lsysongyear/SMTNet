#!/usr/bin/env bash
#SBATCH --job-name=smtnet_joint
#SBATCH --array=0-16
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONUNBUFFERED=1
exec "${PYTHON:-python3}" supplementary/joint_ablation/run.py \
  --work-dir "${WORK_DIR:?Set WORK_DIR to the prepared absolute directory}" --index "${SLURM_ARRAY_TASK_ID:?}" "$@"
