#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --exclude=oc-compute03
#SBATCH --mem=30GB
#SBATCH --cpus-per-task=6
#SBATCH --time=2-00:00:00
#SBATCH --array=0-9
#SBATCH --output=output/%x-%A-%a.txt


# Note that for earlier versions (genkdata.jl) we needed roughly 6-7GB RAM per
# (hard-)worker (at up to DX=14) (one worker only writes the file and is not
# counted as a hard-worker). At the same time, we want RAM to be small enough
# that tasks can fit into schedule holes.


if [ -n "$(git status --porcelain)" ]; then
    printf "Dirty "
else
    printf "Clean "
fi
echo Git HEAD is at $(git rev-parse HEAD) "\""$(git log -1 --pretty=%B)"\""
echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "{SLURM_ARRAY_JOB_ID}_{SLURM_ARRAY_TASK_ID}=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo hostname=$(hostname)


# Define the configurations.
DXs=(2 3 5 8 13)
rcms=(0.5 0.8)

# Get the array task ID from the Slurm array.
idx_task=$SLURM_ARRAY_TASK_ID

# Compute DX and rcm based on the array task ID.
idx_DX=$((idx_task / ${#rcms[@]}))
idx_rcm=$((idx_task % ${#rcms[@]}))
DX=${DXs[$idx_DX]}
rcm=${rcms[$idx_rcm]}

echo DX=$DX rcm=$rcm


srun nix develop --impure .#noninteractive --command bash -c "
    just gencondsets $DX $rcm ${SLURM_ARRAY_JOB_ID}
"
