# kNN implementation

## Command line

```bash
srun ./knn sift1m 3
srun ./knn personal 3 10000
srun ./knn /path/to/points.mat 2 -o "$SCRATCH/knn-points.mat"
```

Replace `10000` with your AEM. Use `1`, `2`, or `3` to select the
implementation. The dataset names `mnist`, `sift1m`, and `gist1m`
resolve to the shared files on Aristotle. The named datasets and `personal`
write `knn-<dataset>.mat` in `$SCRATCH` by default. A custom input file
defaults to `output.mat`. Both defaults use the current directory if
`$SCRATCH` is unset. Use `-o` to choose another output path.

Each successful run prints one CSV row with the fields
`job,step,data,part,p,thread,total`, as described in the assignment's
[measurement instructions](README.md#measuring-and-showing-that-you-did).

## Part 1 overlap measurement

Run these two steps from the same Slurm batch job with the same task count,
CPU binding, and `MPIR_CVAR_ASYNC_PROGRESS` setting. Source the Aristotle
environment as shown in the assignment before running either step.

```bash
KNN_PART1_SERIAL=0 srun ./knn mnist 1 -o "$SCRATCH/mnist-overlap.mat" > overlap.csv
KNN_PART1_SERIAL=1 srun ./knn mnist 1 -o "$SCRATCH/mnist-serial.mat" > serial.csv
```

The serial schedule waits for each transfer immediately after posting it,
then computes on the current block. The default schedule computes before
waiting. Both use the same comparisons and messages. The difference
`total_serial - total_overlap` estimates the end-to-end time saved by
overlap for that configuration.
