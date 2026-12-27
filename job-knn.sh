#!/bin/bash -l
#SBATCH --job-name=knn
#SBATCH --partition=rome
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-%j.out

set -eo pipefail
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS="${MPIR_CVAR_ASYNC_PROGRESS:-1}"
export KNN_PART1_SERIAL="${KNN_PART1_SERIAL:-0}"

run_dir="${SCRATCH:?SCRATCH is required for kNN output}/knn-runs"
mkdir -p "$run_dir"
run_base="$run_dir/$SLURM_JOB_ID"

# Forward the dataset, part and optional AEM to the executable.
srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    ./knn "$@" -o "${run_base}.mat" |
    awk -F, -v OFS=, -v serial="$KNN_PART1_SERIAL" \
        '{ print $1, $2, $3, $4, $5, $6, $7, serial, $8, $9 }' > "${run_base}.csv"
