#!/bin/bash -l
set -euo pipefail

load_environment() {
    set +u
    source /mnt/apps/share/pds-data/sw/env.sh
    set -u
}

run_measurement() {
    local run_dir=$1 aem=$2 dataset=$3 part=$4 ranks=$5 cpus=$6 progress=$7 serial=$8
    local output="$run_dir/$SLURM_JOB_ID"
    local args=("$dataset" "$part")
    if [[ $dataset == personal ]]; then
        args+=("$aem")
    fi

    load_environment
    MPIR_CVAR_ASYNC_PROGRESS=$progress KNN_PART1_SERIAL=$serial \
        srun --nodes=1 --ntasks="$ranks" --cpus-per-task="$cpus" \
        "$run_dir/knn" "${args[@]}" -o "$output.mat" > "$output.stdout"
    if ! awk -F, -v OFS=, -v job="$SLURM_JOB_ID" -v dataset="$dataset" \
        -v part="$part" -v ranks="$ranks" -v progress="$progress" -v serial="$serial" '
        NF == 9 && $1 == job && $2 ~ /^[0-9]+$/ && $3 == dataset &&
            $4 == part && $5 == ranks && $6 == progress &&
            $7 ~ /^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$/ &&
            $8 == 512 && $9 == 128 {
                print $1,$2,$3,$4,$5,$6,$7,serial,$8,$9
                rows++
            }
        END { exit (rows != 1) }
    ' "$output.stdout" > "$output.csv.tmp"; then
        printf 'Expected one matching timing row. Check %s.stdout\n' "$output" >&2
        return 1
    fi
    mv -- "$output.csv.tmp" "$output.csv"
}

stage_sweep() {
    local source=$1 run_dir=$2
    python3 - "$source" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as file:
    header = next(csv.reader(file), [])
required = "job step data part p thread total serial query_tile candidate_tile status".split()
if not set(required).issubset(header):
    sys.exit("SWEEP_CSV must be the knn_sweep_runs.csv measurement manifest with its header.")
PY
    cp -- "$source" "$run_dir/sweep.csv.tmp"
    mv -- "$run_dir/sweep.csv.tmp" "$run_dir/sweep.csv"
}

collect() {
    local run_dir=$1 timing_status=0 accounting_status=0
    python3 - "$run_dir" <<'PY' || timing_status=$?
import csv
import os
import sys
from pathlib import Path

run = Path(sys.argv[1])
fields = "job step data part p thread total serial query_tile candidate_tile".split()
with (run / "jobs.csv").open(newline="") as file:
    jobs = list(csv.DictReader(file))
with (run / "gist1m.csv").open(newline="") as file:
    gist = next(csv.reader(file))

missing = []
seen = set()
with (run / "times.csv.tmp").open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow([*fields, "kind", "cpus_per_task"])
    for spec in jobs:
        path = run / f"{spec['job']}.csv"
        if not path.is_file():
            missing.append(spec["job"])
            continue
        with path.open(newline="") as result:
            row, = csv.reader(result)
        seen.add(tuple(row[:2]))
        writer.writerow([*row, "required", spec["cpus_per_task"]])

    seen.add(tuple(gist[:2]))
    writer.writerow([*gist, "required", "2"])
    sweep_path = run / "sweep.csv"
    if sweep_path.is_file():
        with sweep_path.open(newline="") as sweep:
            for record in csv.DictReader(sweep):
                if record["status"] not in {"completed", "recorded"} or not record["total"]:
                    continue
                row = [record[field] for field in fields]
                key = tuple(row[:2])
                if key in seen:
                    continue
                seen.add(key)
                writer.writerow([*row, "sweep", record.get("requested_cpus_per_task", "")])

os.replace(run / "times.csv.tmp", run / "times.csv")
print(f"Timings: {run / 'times.csv'}")
if len(jobs) != 27:
    print(f"Only {len(jobs)}/27 measurement jobs were submitted.", file=sys.stderr)
if missing:
    print("Missing timings for jobs " + ", ".join(missing) + ". Check their logs.", file=sys.stderr)
sys.exit(bool(missing) or len(jobs) != 27)
PY

    local job_ids gist_job
    job_ids=$(awk -F, 'NR > 1 {printf "%s%s", sep, $1; sep=","}' "$run_dir/jobs.csv")
    read -r gist_job < "$run_dir/gist-job-id"
    if sacct -j "${job_ids:+$job_ids,}$gist_job" -P \
        -o JobID,JobName,State,ExitCode,Elapsed,NTasks,AllocCPUS,NNodes,NodeList,MaxRSS,MaxRSSTask \
        > "$run_dir/accounting.psv.tmp"; then
        mv -- "$run_dir/accounting.psv.tmp" "$run_dir/accounting.psv"
        printf 'Slurm accounting: %s/accounting.psv\n' "$run_dir"
    else
        printf 'Slurm accounting unavailable. Run --collect again from the login node.\n' >&2
        accounting_status=1
    fi
    return "$((timing_status != 0 || accounting_status != 0))"
}

case ${1:-} in
    --worker)
        shift
        run_measurement "$@"
        exit
        ;;
    --collect)
        if [[ $# -lt 2 || $# -gt 3 || ! -r $2/jobs.csv ]]; then
            printf 'Usage: bash %s --collect RUN_DIR [SWEEP_CSV]\n' "$0" >&2
            exit 2
        fi
        if [[ $# == 3 ]]; then
            stage_sweep "$3" "$2"
        fi
        collect "$2"
        exit
        ;;
esac

if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^[0-9]+$ || ! $2 =~ ^[0-9]+$ ]]; then
    printf 'Usage from the repo root: bash %s AEM GIST_JOB_ID [SWEEP_CSV]\n' "$0" >&2
    exit 2
fi
aem=$1
gist_job=$2
sweep_csv=${3:-}
repo_dir=$PWD
if [[ ! -f Makefile || ! -f src/main.c ]]; then
    printf 'Run this script from the root of knn-mpi.\n' >&2
    exit 2
fi

load_environment
command -v mpicc >/dev/null
command -v python3 >/dev/null
gist_csv="${SCRATCH:?SCRATCH is required}/knn-runs/$gist_job.csv"
if ! awk -F, -v job="$gist_job" '
    NR == 1 && NF == 10 && $1 == job && $2 ~ /^[0-9]+$/ && $3 == "gist1m" &&
    $4 == 3 && $5 == 64 && $6 == 1 && $7 + 0 > 0 && $8 == 0 &&
    $9 == 512 && $10 == 128 { valid = 1 }
    END { exit !(NR == 1 && valid) }
' "$gist_csv"; then
    printf 'Expected a GIST1M Part 3 timing at 64 ranks, progress on, tiles 512x128: %s\n' "$gist_csv" >&2
    exit 2
fi

run_dir=$(mktemp -d "$SCRATCH/knn-measurements.XXXXXXXX")
printf 'Results directory: %s\n' "$run_dir"
if [[ -n $sweep_csv ]]; then
    stage_sweep "$sweep_csv" "$run_dir"
fi
cp -- "$gist_csv" "$run_dir/gist1m.csv"
printf '%s\n' "$gist_job" > "$run_dir/gist-job-id"
make -B CPPFLAGS="${CPPFLAGS:-} -DQUERY_TILE=512 -DCANDIDATE_TILE=128"
cp -- ./knn "$run_dir/knn"
cp -- "$0" "$run_dir/worker.sh"
printf '%s\n' 'job,data,part,p,cpus_per_task,thread,serial,repeat' > "$run_dir/jobs.csv"

last_job=
job_ids=()
submit() {
    local dataset=$1 part=$2 ranks=$3 cpus=$4 progress=$5 serial=$6 repeat=$7
    local submitted
    local dependency=()
    if [[ -n $last_job ]]; then
        dependency=(--dependency="afterany:$last_job")
    fi
    submitted=$(sbatch --parsable --partition=rome --nodes=1 --ntasks="$ranks" \
        --cpus-per-task="$cpus" --mem-per-cpu="${KNN_MEM_PER_CPU:-1G}" --time=00:20:00 \
        --chdir="$repo_dir" --job-name="knn-$dataset-p$part-r$ranks-t$progress-s$serial-$repeat" \
        --output="$run_dir/%j.log" "${dependency[@]}" "$run_dir/worker.sh" --worker \
        "$run_dir" "$aem" "$dataset" "$part" "$ranks" "$cpus" "$progress" "$serial")
    last_job=${submitted%%;*}
    if [[ ! $last_job =~ ^[0-9]+$ ]]; then
        printf 'Unexpected sbatch response: %s\n' "$submitted" >&2
        exit 1
    fi
    job_ids+=("$last_job")
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$last_job" "$dataset" "$part" \
        "$ranks" "$cpus" "$progress" "$serial" "$repeat" | tee -a "$run_dir/jobs.csv"
}

for dataset in mnist sift1m; do
    for part in 1 2 3; do
        submit "$dataset" "$part" 64 2 1 0 1
    done
done
for ranks in 8 16 32 64; do
    for part in 1 2 3; do
        submit personal "$part" "$ranks" 2 1 0 1
    done
done
submit personal 1 64 2 0 0 1
submit personal 1 128 1 0 0 1
submit personal 1 64 2 1 1 1
submit personal 1 64 2 0 1 1
submit personal 1 128 1 0 1 1
for repeat in 2 3 4 5; do
    submit personal 3 64 2 1 0 "$repeat"
done

collector_dependency=$(IFS=:; printf '%s' "${job_ids[*]}")
collector=$(sbatch --parsable --partition=rome --nodes=1 --ntasks=1 --cpus-per-task=8 \
    --mem-per-cpu=1G --time=00:05:00 --chdir="$repo_dir" --job-name=knn-collect \
    --dependency="afterany:$collector_dependency" --output="$run_dir/collect-%j.log" \
    "$run_dir/worker.sh" --collect "$run_dir")
printf 'Collector job: %s\nResults directory: %s\n' "$collector" "$run_dir"
