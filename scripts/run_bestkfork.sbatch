#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem=10GB
#SBATCH --cpus-per-task=2
#SBATCH --time=2-00:00:00
#SBATCH --array=1-256
#SBATCH --output=output/%x-%A-%a.txt

echo "$SLURM_JOB_ID"
echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

srun nix develop . --impure --command julia --project=. scripts/run_bestkfork.jl \
    --name-run "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
    "$SLURM_ARRAY_TASK_ID"
