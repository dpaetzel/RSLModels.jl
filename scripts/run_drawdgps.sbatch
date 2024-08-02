#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem=4GB
#SBATCH --cpus-per-task=2
#SBATCH --time=2-00:00:00
#SBATCH --array=0-255
#SBATCH --output=output/%x-%A-%a.txt

echo "$SLURM_JOB_ID"
echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"


factor=8
for i in $(seq $factor); do
    index=$(("$SLURM_ARRAY_TASK_ID" * $factor + $i))
    echo Startung run with index $index
    srun nix develop . --impure --command julia --project=. scripts/run_drawdgps.jl \
        --name-run "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" \
        $index
done
