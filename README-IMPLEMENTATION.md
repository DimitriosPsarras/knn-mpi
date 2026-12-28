# Running MPI kNN on Aristotle

## Build

On the Aristotle login node, open the repository root and build the executable.

```bash
source /mnt/apps/share/pds-data/sw/env.sh
make
```

The default tiles are `64×256` (query × candidate). To reproduce the `512×128`
tile configuration, use this build command in place of plain `make`.

```bash
make QUERY_TILE=512 CANDIDATE_TILE=128
```

Rebuild after your queued jobs finish. The batch script launches the `./knn`
executable from the submission directory when the job starts.

## Part 1

Submit a one-node MNIST run with the default overlap schedule and the MPI
progress thread enabled.

```bash
MPIR_CVAR_ASYNC_PROGRESS=1 KNN_PART1_SERIAL=0 sbatch --nodes=1 --ntasks=64 --cpus-per-task=2 job-knn.sh mnist 1
```

## Part 2

Submit a one-node MNIST run with the MPI progress thread enabled.

```bash
MPIR_CVAR_ASYNC_PROGRESS=1 sbatch --nodes=1 --ntasks=64 --cpus-per-task=2 job-knn.sh mnist 2
```

## Part 3

Submit a one-node MNIST run with the MPI progress thread enabled.

```bash
MPIR_CVAR_ASYNC_PROGRESS=1 sbatch --nodes=1 --ntasks=64 --cpus-per-task=2 job-knn.sh mnist 3
```

For the assignment's GIST1M measurement, run the following command only if
you still need to record that run.

```bash
MPIR_CVAR_ASYNC_PROGRESS=1 sbatch --nodes=1 --ntasks=64 --cpus-per-task=2 job-knn.sh gist1m 3
```

## Use another dataset

Replace `mnist` with `sift1m` or with the path to your own MAT file, keeping
the part number. For Personal, pass your AEM after the part number. This
example runs Part 3.

```bash
read -r -p 'AEM: ' AEM
MPIR_CVAR_ASYNC_PROGRESS=1 sbatch --nodes=1 --ntasks=64 --cpus-per-task=2 job-knn.sh personal 3 "$AEM"
```

## Find your results

`job-knn.sh` uses the `rome` partition and starts one `srun` step per job.
Slurm prints the job ID at submission. Use that ID to inspect the output.

```bash
squeue -u "$USER"
read -r -p 'Slurm job ID: ' JOB_ID
cat "knn-${JOB_ID}.out"
cat "$SCRATCH/knn-runs/${JOB_ID}.csv"
ls -lh "$SCRATCH/knn-runs/${JOB_ID}.mat"
```

The MAT file contains `idx` and `dist`. The timing CSV from `job-knn.sh`
contains one row in the following field order.

```text
job,step,data,part,p,thread,total,serial,query_tile,candidate_tile
```

When running `./knn` directly inside a batch allocation, stdout has the same
field order with `serial` omitted. Without `-o`, the executable writes named
datasets and Personal to `$SCRATCH/knn-<dataset>.mat`. A custom input defaults
to `output.mat` in the current directory. If `$SCRATCH` is unset, named
datasets and Personal also use the current directory.

## Measure Part 1 overlap

Run these two steps from the same Slurm batch job with the same task count,
CPU binding and progress setting. Save the snippet as a batch script and
submit it from the repository root with `sbatch`.

```bash
#!/bin/bash -l
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00

set -eo pipefail
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1

run_dir="$SCRATCH/knn-overlap-$SLURM_JOB_ID"
mkdir -p "$run_dir"
KNN_PART1_SERIAL=0 srun --cpu-bind=cores ./knn mnist 1 -o "$run_dir/overlap.mat" > "$run_dir/overlap.csv"
KNN_PART1_SERIAL=1 srun --cpu-bind=cores ./knn mnist 1 -o "$run_dir/serial.mat" > "$run_dir/serial.csv"
```

The serial schedule waits for each transfer immediately after posting it.
The default schedule computes on the current block before waiting. Both
use the same comparisons and messages. The difference
`total_serial - total_overlap` estimates the time saved by overlap.

See the [assignment measurement requirements](README.md#measuring-and-showing-that-you-did)
for the full set of runs to report.
