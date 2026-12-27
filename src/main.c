#include "knn.h"
#include "knnio.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { PATH_CAPACITY = 4096, PERSONAL_POINTS = 1 << 19, PERSONAL_DIMENSION = 64 };

static const char data_directory[] = "/mnt/apps/share/pds-data";
static const char *const named_datasets[] = {"mnist", "sift1m", "gist1m"};

typedef struct {
    const char *dataset;
    const char *output;
    int personal;
    int part;
    uint64_t aem;
    char input_path[PATH_CAPACITY];
} Options;

static void usage(FILE *stream, const char *program);
static const char *parse_options(int argc, char **argv, Options *options);
static int any_rank_failed(int failed, MPI_Comm comm);
static const char *select_output_path(const Options *options, char path[PATH_CAPACITY]);
static int same_file(const char *input, const char *output);
static int load_points(const Options *options, int rank, int processes,
                       int64_t *n, int64_t *dimension, int64_t *first, int64_t *count,
                       double **points);
static int write_all_results(const char *path, int64_t n, const PointBlock *local,
                             const KnnResult *result, int rank, int processes,
                             MPI_Comm comm);
static void print_timing(const Options *options, int processes, int thread, double total);

int main(int argc, char **argv)
{
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) {
        fprintf(stderr, "Cannot initialize MPI.\n");
        return EXIT_FAILURE;
    }
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, processes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    int exit_status = EXIT_FAILURE;
    double *points = NULL;
    KnnResult result = {0};
    Options options = {0};
    if (argc == 2 && (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0)) {
        if (rank == 0)
            usage(stdout, argv[0]);
        exit_status = EXIT_SUCCESS;
        goto cleanup;
    }

    const char *error = parse_options(argc, argv, &options);
    if (error) {
        if (rank == 0) {
            fprintf(stderr, "%s\n", error);
            usage(stderr, argv[0]);
        }
        goto cleanup;
    }

    const char *progress = getenv("MPIR_CVAR_ASYNC_PROGRESS");
    int thread = progress && strcmp(progress, "1") == 0;
    int invalid_progress = (progress && *progress && strcmp(progress, "0") != 0 && !thread)
                        || (thread && provided < MPI_THREAD_MULTIPLE);
    if (any_rank_failed(invalid_progress, comm)) {
        if (rank == 0)
            fprintf(stderr, "Set MPIR_CVAR_ASYNC_PROGRESS to 0 or 1. "
                            "Enabling it requires MPI_THREAD_MULTIPLE.\n");
        goto cleanup;
    }

    char default_output[PATH_CAPACITY];
    const char *output = NULL;
    int failed = 0;
    if (rank == 0) {
        output = select_output_path(&options, default_output);
        if (!output) {
            fprintf(stderr, "The default output path is too long. Use -o.\n");
            failed = 1;
        } else if (!options.personal && same_file(options.input_path, output)) {
            fprintf(stderr, "Input and output point to the same file. Choose a different output path.\n");
            failed = 1;
        }
    }
    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
    if (failed)
        goto cleanup;

    int64_t n, dimension, first, count;
    int load_status = load_points(&options, rank, processes, &n, &dimension, &first, &count, &points);
    if (any_rank_failed(load_status != 0, comm)) {
        if (rank == 0)
            fprintf(stderr, "Could not load dataset %s.\n",
                    options.personal ? options.dataset : options.input_path);
        goto cleanup;
    }

    int invalid_share = n <= KNN_K || n > INT_MAX / KNN_K
                     || (uint64_t)n > SIZE_MAX / sizeof(double) / KNN_K
                     || (uint64_t)n > SIZE_MAX / sizeof(int64_t) / KNN_K
                     || dimension <= 0 || dimension > INT_MAX || count < 0 || count > n
                     || first < 0 || first > n - count;
    if (any_rank_failed(invalid_share, comm)) {
        if (rank == 0)
            fprintf(stderr, "Dataset dimensions are invalid or exceed supported MPI counts.\n");
        goto cleanup;
    }

    PointBlock local = {.points = points, .count = (int)count, .first_index = first};
    size_t entries = count ? (size_t)count * KNN_K : 1;
    result.indices = malloc(entries * sizeof(*result.indices));
    result.distances = malloc(entries * sizeof(*result.distances));
    if (any_rank_failed(!result.indices || !result.distances, comm)) {
        if (rank == 0)
            fprintf(stderr, "Cannot allocate space for local results.\n");
        goto cleanup;
    }

    int (*const parts[])(const PointBlock *, int, KnnResult *, MPI_Comm) = {
        knn_part1, knn_part2, knn_part3
    };
    MPI_Barrier(comm);
    double start = MPI_Wtime();
    int status = parts[options.part - 1](&local, (int)dimension, &result, comm);
    double elapsed = MPI_Wtime() - start;

    if (any_rank_failed(status != MPI_SUCCESS, comm)) {
        if (status != MPI_SUCCESS)
            fprintf(stderr, "Rank %d failed with MPI status %d.\n", rank, status);
        goto cleanup;
    }
    double total;
    MPI_Reduce(&elapsed, &total, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

    free(points);
    points = NULL;
    if (write_all_results(output, n, &local, &result, rank, processes, comm))
        goto cleanup;

    if (rank == 0) {
        fprintf(stderr, "Wrote %s\n", output);
        print_timing(&options, processes, thread, total);
    }
    exit_status = EXIT_SUCCESS;

cleanup:
    free(result.distances);
    free(result.indices);
    free(points);
    MPI_Finalize();
    return exit_status;
}

static void usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage:\n"
            "  %s <mnist|sift1m|gist1m|file.mat> <1|2|3> [-o output.mat]\n"
            "  %s personal <1|2|3> <AEM> [-o output.mat]\n"
            "\n"
            "Named datasets are read from %s.\n"
            "The default run is mnist, Part 1. Outputs go to $SCRATCH if set.\n"
            "Set MPIR_CVAR_ASYNC_PROGRESS to 0 or 1 before launching.\n"
            "Timing CSV fields: job,step,data,part,p,thread,total,query_tile,candidate_tile\n",
            program, program, data_directory);
}

static const char *parse_options(int argc, char **argv, Options *options)
{
    if (argc >= 3 && strcmp(argv[argc - 2], "-o") == 0) {
        options->output = argv[argc - 1];
        argc -= 2;
    }

    const char *input = argc > 1 ? argv[1] : "mnist";
    const char *part = argc > 2 ? argv[2] : "1";
    if (part[0] < '1' || part[0] > '3' || part[1])
        return "Part must be 1, 2, or 3.";
    options->part = part[0] - '0';

    options->personal = strcmp(input, "personal") == 0;
    int positional_count = options->personal ? 4 : 3;
    /* Also accept the positional output path supported by the previous CLI. */
    if (!options->output && argc == positional_count + 1)
        options->output = argv[--argc];
    if (argc > positional_count ||
        (options->output && (!*options->output || options->output[0] == '-')))
        return "Invalid output path or extra arguments.";

    if (options->personal) {
        if (argc != positional_count)
            return "The personal dataset requires a decimal AEM after the part.";
        const char *aem = argv[3];
        if (!*aem || aem[strspn(aem, "0123456789")])
            return "AEM must be an unsigned 64-bit decimal integer.";
        errno = 0;
        uintmax_t value = strtoumax(aem, NULL, 10);
        if (errno == ERANGE || value > UINT64_MAX)
            return "AEM must be an unsigned 64-bit decimal integer.";
        options->aem = (uint64_t)value;
        options->dataset = "personal";
        return NULL;
    }

    if (!*input || input[0] == '-')
        return "Specify a dataset name or a .mat input path.";

    const char *basename = strrchr(input, '/');
    basename = basename ? basename + 1 : input;
    size_t basename_length = strlen(basename);
    int has_suffix = basename_length >= 4 && strcmp(basename + basename_length - 4, ".mat") == 0;
    size_t stem_length = basename_length - (has_suffix ? 4 : 0);
    options->dataset = "custom";
    int shared_dataset = 0;
    for (size_t i = 0; i < sizeof(named_datasets) / sizeof(*named_datasets); ++i) {
        const char *name = named_datasets[i];
        if (strlen(name) == stem_length && strncmp(basename, name, stem_length) == 0) {
            options->dataset = name;
            shared_dataset = basename == input && !has_suffix;
            break;
        }
    }

    int written = snprintf(options->input_path, sizeof(options->input_path), "%s%s%s%s",
                           shared_dataset ? data_directory : "", shared_dataset ? "/" : "",
                           input, has_suffix ? "" : ".mat");
    if (written < 0 || (size_t)written >= sizeof(options->input_path))
        return "Input path is too long.";
    return NULL;
}

static int any_rank_failed(int failed, MPI_Comm comm)
{
    int any_failed;
    MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_LOR, comm);
    return any_failed;
}

static const char *select_output_path(const Options *options, char path[PATH_CAPACITY])
{
    if (options->output)
        return options->output;

    const char *scratch = getenv("SCRATCH");
    if (!scratch || !*scratch)
        scratch = ".";
    int length = strcmp(options->dataset, "custom") == 0
               ? snprintf(path, PATH_CAPACITY, "%s/output.mat", scratch)
               : snprintf(path, PATH_CAPACITY, "%s/knn-%s.mat", scratch, options->dataset);
    return length < 0 || length >= PATH_CAPACITY ? NULL : path;
}

static int same_file(const char *input, const char *output)
{
    struct stat input_info, output_info;
    return stat(input, &input_info) == 0 && stat(output, &output_info) == 0 &&
           input_info.st_dev == output_info.st_dev && input_info.st_ino == output_info.st_ino;
}

static int load_points(const Options *options, int rank, int processes,
                       int64_t *n, int64_t *dimension, int64_t *first, int64_t *count,
                       double **points)
{
    if (!options->personal)
        return read_share(options->input_path, rank, processes, n, dimension,
                          first, count, points);

    *n = PERSONAL_POINTS;
    *dimension = PERSONAL_DIMENSION;
    *first = *n * rank / processes;
    *count = *n * (rank + 1) / processes - *first;
    if (*count == 0)
        return 0;
    *points = personal_share(options->aem, *n, *dimension, *first, *count);
    return *points ? 0 : -1;
}

static int write_all_results(const char *path, int64_t n, const PointBlock *local,
                             const KnnResult *result, int rank, int processes,
                             MPI_Comm comm)
{
    if (processes == 1)
        return write_knn(path, n, KNN_K, result->indices, result->distances) != 0;

    int local_count = local->count * KNN_K;
    int *counts = NULL;
    int *displacements = NULL;
    KnnResult full = {0};
    int failed = 0;

    if (rank == 0) {
        size_t entries = (size_t)n * KNN_K;
        counts = malloc((size_t)processes * sizeof(*counts));
        displacements = malloc((size_t)processes * sizeof(*displacements));
        full.indices = malloc(entries * sizeof(*full.indices));
        full.distances = malloc(entries * sizeof(*full.distances));
        if (!counts || !displacements || !full.indices || !full.distances) {
            fprintf(stderr, "Cannot allocate space for output.\n");
            failed = 1;
        }
    }

    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
    if (failed)
        goto cleanup;

    MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);
    if (rank == 0) {
        /* Both dataset loaders assign contiguous blocks in rank order. */
        int offset = 0;
        for (int p = 0; p < processes; ++p) {
            displacements[p] = counts[p] ? offset : 0;
            offset += counts[p];
        }
    }

    MPI_Gatherv(result->indices, local_count, MPI_INT64_T,
                full.indices, counts, displacements, MPI_INT64_T, 0, comm);
    MPI_Gatherv(result->distances, local_count, MPI_DOUBLE,
                full.distances, counts, displacements, MPI_DOUBLE, 0, comm);

    if (rank == 0)
        failed = write_knn(path, n, KNN_K, full.indices, full.distances) != 0;
    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
cleanup:
    free(counts);
    free(displacements);
    free(full.indices);
    free(full.distances);
    return failed;
}

static void print_timing(const Options *options, int processes, int thread, double total)
{
    const char *job = getenv("SLURM_JOB_ID");
    const char *step = getenv("SLURM_STEP_ID");
    printf("%s,%s,%s,%d,%d,%d,%.6f,%d,%d\n", job ? job : "", step ? step : "",
           options->dataset, options->part, processes, thread, total,
           (int)QUERY_TILE, (int)CANDIDATE_TILE);
}
