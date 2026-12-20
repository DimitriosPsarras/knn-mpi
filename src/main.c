#include <mpi.h>
#include <stdlib.h>
#include "part1.h"
#include "knnio.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, NULL);

    int rank, processes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    int64_t n, dimension, first_index, count;
    double *local_points = NULL;

    if(read_share("mnist.mat", rank, processes, &n, &dimension, &first_index, &count, &local_points) != 0) {
        return 1;
    }

    PointBlock local = { .points = local_points, .count = (int)count, .first_index = first_index };
    KnnResult output = {
        .indices = malloc(sizeof(*output.indices) * count * KNN_K),
        .distances = malloc(sizeof(*output.distances) * count * KNN_K)
    };

    int status = knn_part1(&local, (int)dimension, &output, comm) != MPI_SUCCESS;
    /* A single rank owns all rows. Multiple ranks need to gather them first. */
    if (!status && processes == 1)
        status = write_knn("output.mat", n, KNN_K, output.indices, output.distances) != 0;

    free(output.distances);
    free(output.indices);
    free(local_points);
    MPI_Finalize();
    return status;
}


/*

#include <mpi.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "knnio.h"
#include "part1.h"

static int write_all_results(const char *path, int64_t n, const PointBlock *local,
                             const KnnResult *result, int rank, int processes,
                             MPI_Comm comm)
{
    int local_count = local->count * KNN_K;
    int64_t first = local->first_index * KNN_K;
    int *counts = NULL;
    int *displacements = NULL;
    int64_t *starts = NULL;
    KnnResult full = {0};

    if (rank == 0) {
        size_t entries = (size_t)n * KNN_K;
        counts = malloc((size_t)processes * sizeof(*counts));
        displacements = malloc((size_t)processes * sizeof(*displacements));
        starts = malloc((size_t)processes * sizeof(*starts));
        full.indices = malloc(entries * sizeof(*full.indices));
        full.distances = malloc(entries * sizeof(*full.distances));
        if (!counts || !displacements || !starts || !full.indices || !full.distances) {
            fprintf(stderr, "Cannot allocate space for output.\n");
            MPI_Abort(comm, EXIT_FAILURE);
        }
    }

    MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, comm);
    MPI_Gather(&first, 1, MPI_INT64_T, starts, 1, MPI_INT64_T, 0, comm);
    if (rank == 0) {
        for (int p = 0; p < processes; ++p)
            displacements[p] = counts[p] == 0 ? 0 : (int)starts[p];
    }

    MPI_Gatherv(result->indices, local_count, MPI_INT64_T,
                full.indices, counts, displacements, MPI_INT64_T, 0, comm);
    MPI_Gatherv(result->distances, local_count, MPI_DOUBLE,
                full.distances, counts, displacements, MPI_DOUBLE, 0, comm);

    int failed = 0;
    if (rank == 0)
        failed = write_knn(path, n, KNN_K, full.indices, full.distances) != 0;
    MPI_Bcast(&failed, 1, MPI_INT, 0, comm);
    free(counts);
    free(displacements);
    free(starts);
    free(full.indices);
    free(full.distances);
    return failed;
}

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);

    MPI_Comm comm = MPI_COMM_WORLD;
    int rank, processes;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);
    if (provided < MPI_THREAD_MULTIPLE) {
        if (rank == 0)
            fprintf(stderr, "This program requires MPI_THREAD_MULTIPLE.\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const char *input = argc > 1 ? argv[1] : "mnist";
    const char *part = argc > 2 ? argv[2] : "1";
    const char *output_path = argc > 3 ? argv[3] : "output.mat";
    if (argc > 4 || (strcmp(part, "1") != 0 && strcmp(part, "2") != 0)) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s [dataset-or-mat-file [1|2 [output.mat]]]\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    char filename[4096];
    size_t input_length = strlen(input);
    const char *suffix = input_length >= 4 &&
                         strcmp(input + input_length - 4, ".mat") == 0 ? "" : ".mat";
    int length = snprintf(filename, sizeof(filename), "%s%s", input, suffix);
    if (length < 0 || (size_t)length >= sizeof(filename)) {
        if (rank == 0)
            fprintf(stderr, "Input filename is too long.\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int64_t n, dimension, first_index, count;
    double *local_points = NULL;
    if (read_share(filename, rank, processes, &n, &dimension,
                   &first_index, &count, &local_points) != 0) {
        fprintf(stderr, "Rank %d could not read %s.\n", rank, filename);
        MPI_Abort(comm, EXIT_FAILURE);
    }

    if (n <= KNN_K || n > INT_MAX / KNN_K || dimension <= 0 ||
        dimension > INT_MAX || count < 0 || count > n ||
        first_index < 0 || first_index > n - count) {
        fprintf(stderr, "Rank %d got an invalid or unsupported dataset share.\n", rank);
        MPI_Abort(comm, EXIT_FAILURE);
    }

    PointBlock local = {.points = local_points, .count = (int)count,
                        .first_index = first_index};
    size_t entries = count > 0 ? (size_t)count * KNN_K : 1;
    KnnResult output = {
        .indices = malloc(entries * sizeof(*output.indices)),
        .distances = malloc(entries * sizeof(*output.distances))
    };
    if (!output.indices || !output.distances) {
        fprintf(stderr, "Rank %d cannot allocate local output.\n", rank);
        MPI_Abort(comm, EXIT_FAILURE);
    }

    MPI_Barrier(comm);
    double start = MPI_Wtime();
    int status = strcmp(part, "2") == 0
               ? knn_part2(&local, (int)dimension, &output, comm)
               : knn_part1(&local, (int)dimension, &output, comm);
    double elapsed = MPI_Wtime() - start;
    if (status != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d failed with MPI status %d.\n", rank, status);
        MPI_Abort(comm, EXIT_FAILURE);
    }
    double total;
    MPI_Reduce(&elapsed, &total, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank == 0)
        printf("part=%s ranks=%d total=%.6f s\n", part, processes, total);

    int failed = write_all_results(output_path, n, &local, &output, rank, processes, comm);
    if (failed && rank == 0)
        fprintf(stderr, "Cannot write %s.\n", output_path);

    free(output.distances);
    free(output.indices);
    free(local_points);
    MPI_Finalize();
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}


*/
