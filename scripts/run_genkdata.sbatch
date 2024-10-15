#!/usr/bin/env bash
#SBATCH --partition=cpu-prio
#SBATCH --mem=30GB
#SBATCH --cpus-per-task=6
#SBATCH --time=2-00:00:00
#SBATCH --array=0-127
#SBATCH --output=output/%x-%A-%a.txt


# We need roughly 6-7GB RAM per (hard-)worker (at up to DX=14) (one worker only
# writes the file and is not counted as a hard-worker). We want RAM to be small
# enough that we can fit into schedule holes.


echo "SLURM_ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "{SLURM_ARRAY_JOB_ID}_{SLURM_ARRAY_TASK_ID}=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo hostname=$(hostname)

n_iter=$((128 * 8192))


if (( $n_iter % $SLURM_ARRAY_TASK_COUNT != 0 )); then
    echo Error: Number of iterations not divisible by SLURM_ARRAY_TASK_COUNT
    exit 1
fi

# How many configs to do in a job. 10 is the number of DX/rate_coverage_min grid
# points (5 x 2).
n_configs_per_task=$((10 * n_iter / SLURM_ARRAY_TASK_COUNT))
echo Will do $n_configs_per_task configs per Slurm task.

start_index=$((SLURM_ARRAY_TASK_ID * n_configs_per_task + 1))
end_index=$(((SLURM_ARRAY_TASK_ID + 1) * n_configs_per_task))
procs=$((SLURM_CPUS_PER_TASK - 1))

echo \
srun \
    nix develop --impure .#noninteractive \
    --command bash -c "'
echo Installing trap to remove TMPDIR=\$TMPDIR …
trap 'echo Removing TMPDIR=\$TMPDIR … && rm -rf \$TMPDIR' EXIT
trap 'echo Removing TMPDIR=\$TMPDIR … && rm -rf \$TMPDIR' TERM
echo Starting Julia process …
exec julia --procs=$procs --project=. scripts/genkdata.jl --n-iter=$n_iter --index-start=$start_index --index-end=$end_index --name-run=$SLURM_ARRAY_JOB_ID
'"

srun \
    nix develop --impure .#noninteractive \
    --command bash -c "
echo Installing traps to remove TMPDIR=\$TMPDIR …
trap 'echo Removing TMPDIR=\$TMPDIR … && rm -rf \$TMPDIR' EXIT
trap 'echo Removing TMPDIR=\$TMPDIR … && rm -rf \$TMPDIR' TERM
echo Starting Julia process …
exec julia --procs=$procs --project=. scripts/genkdata.jl --n-iter=$n_iter --index-start=$start_index --index-end=$end_index --name-run=$SLURM_ARRAY_JOB_ID
"

# TODO --usemmap if too little RAM
