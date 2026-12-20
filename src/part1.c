#include "part1.h"

#include <cblas.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

// Fixed blocks for cache optimization
// QUERY_TILE is the number of queries processed at once
// CANDIDATE_TILE is the number of candidates processed at once
// The product of these two numbers should be small enough to fit in L2 cache.
enum { QUERY_TILE = 64, CANDIDATE_TILE = 256 };

/* 
 * Calculate ||x||^2 for each point in the block using BLAS 
 * This task is done once for every block 
*/
static void squared_norms_blas(const PointBlock *block, int dimension, double *norms)
{
    for (int i = 0; i < block->count; ++i)
        norms[i] = cblas_ddot(dimension, block->points + (size_t)i * dimension, 1,
                              block->points + (size_t)i * dimension, 1);
}

// Possible optimization: Quickselect for the K nearest neighbors of a point in a sorted list of distances
static void find_neighbors(int64_t index, double distance2,
                           int64_t *indices, double *distances2)
{
    int slot = KNN_K - 1;
    if (distance2 >= distances2[slot])
        return;

    while (slot > 0 && distance2 < distances2[slot - 1]) {
        distances2[slot] = distances2[slot - 1];
        indices[slot] = indices[slot - 1];
        --slot;
    }
    distances2[slot] = distance2;
    indices[slot] = index;
}

/*
 * Compute pairwise squared distances between points in local and candidates blocks
 * Blockwise operations becuase of memory constraints and to optimize cache usage
 */
static void compute_squared_distances(const PointBlock *local, const double *local_norms,
                              const PointBlock *candidates,
                              const double *candidate_norms, int dimension,
                              KnnResult *result, double *products)
{
    for (int a = 0; a < local->count;) {
        int rows = local->count - a;
        if (rows > QUERY_TILE)
            rows = QUERY_TILE;

        for (int b = 0; b < candidates->count;) {
            int cols = candidates->count - b;
            if (cols > CANDIDATE_TILE)
                cols = CANDIDATE_TILE;

            // calculate -2 * x.y using BLAS
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        rows, cols, dimension, 1.0,
                        local->points + (size_t)a * dimension, dimension,
                        candidates->points + (size_t)b * dimension, dimension,
                        0.0, products, cols);

            // Calculate squared distances = ||x||^2 + ||y||^2 - 2 * x.y
            for (int i = 0; i < rows; ++i) {
                size_t offset = (size_t)(a + i) * KNN_K;
                int64_t query_index = local->first_index + a + i;
                for (int j = 0; j < cols; ++j) {
                    int64_t candidate_index = candidates->first_index + b + j;
                    if (candidate_index == query_index)
                        continue;

                    double distance2 = local_norms[a + i] + candidate_norms[b + j]
                                     - 2.0 * products[(size_t)i * cols + j];
                    if (distance2 < 0.0)
                        distance2 = 0.0;
                    find_neighbors(candidate_index, distance2,
                                   result->indices + offset, result->distances + offset);
                }
            }

            b += cols;
        }
        a += rows;
    }
}

int knn_part1(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm)
{
    int rank, processes, any_error;
    MPI_Comm_rank(comm, &rank);          // get the rank of the calling process in the communicator
    MPI_Comm_size(comm, &processes);    // get the number of processes in the communicator

    // check for invalid input parameters
    int invalid = !local || dimension <= 0 || local->count < 0
               || local->count > INT_MAX / dimension || local->first_index < 0
               || local->first_index > INT64_MAX - local->count
               || (local->count && (!local->points || !result->indices
                                  || !result->distances));
    MPI_Allreduce(&invalid, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error)
        return MPI_ERR_ARG;

    // Collect the counts and first indices of all processes to determine the total number of points 
    int64_t *blocks = malloc((size_t)processes * 2 * sizeof(*blocks));
    int no_memory = blocks == NULL;
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(blocks);
        return MPI_ERR_NO_MEM;
    }
    int64_t descriptor[] = {local->first_index, local->count};
    MPI_Allgather(descriptor, 2, MPI_INT64_T, blocks, 2, MPI_INT64_T, comm);

    // Determine the maximum count of points across all processes and the total number of points
    int max_count = 0;
    int64_t total = 0;
    for (int p = 0; p < processes; ++p) {
        int count = (int)blocks[(size_t)p * 2 + 1];
        total += count;
        if (count > max_count)
            max_count = count;
    }
    if (total <= KNN_K) {
        free(blocks);
        return MPI_ERR_ARG;
    }

    /* One allocation for norms, the BLAS tile and both receive buffers. */
    size_t local_norm_count = (size_t)local->count;
    size_t tile_count = QUERY_TILE * CANDIDATE_TILE;
    size_t buffer_count = processes > 1 ? (size_t)max_count * dimension : 0;
    double *work = malloc((local_norm_count + max_count + tile_count
                           + 2 * buffer_count) * sizeof(*work));
    no_memory = work == NULL;
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(work);
        free(blocks);
        return MPI_ERR_NO_MEM;
    }

    // Split the work array into sections for local norms, received norms, products, and buffers
    double *local_norms = work;
    double *received_norms = local_norms + local_norm_count;
    double *products = received_norms + max_count;
    double *buffers[] = {products + tile_count, products + tile_count + buffer_count};
    
    // Total number of entries in the result arrays
    // Initialize the result arrays with default values (infinity for distances and -1 for indices)
    size_t entries = (size_t)local->count * KNN_K;
    for (size_t i = 0; i < entries; ++i) {
        result->indices[i] = -1;
        result->distances[i] = INFINITY;
    }

    int left = rank == 0 ? processes - 1 : rank - 1;
    int right = rank == processes - 1 ? 0 : rank + 1;
    int owner = rank;
    int receive_buffer = 0;
    PointBlock current = *local;

    // Precompute the squared norms of the first block to avoid redundant calculations
    squared_norms_blas(&current, dimension, local_norms);

    for (int step = 0; step < processes; ++step) {
        MPI_Request requests[2];
        int has_next = step + 1 < processes;
        int next_owner = owner == 0 ? processes - 1 : owner - 1;
        int next_count = (int)blocks[(size_t)next_owner * 2 + 1];

        if (has_next) {
            MPI_Irecv(buffers[receive_buffer], next_count * dimension, MPI_DOUBLE,
                      left, 0, comm, &requests[0]);
            MPI_Isend(current.points, current.count * dimension, MPI_DOUBLE,
                      right, 0, comm, &requests[1]);
        }

        const double *current_norms = local_norms;
        if (step > 0) {
            squared_norms_blas(&current, dimension, received_norms);
            current_norms = received_norms;
        }
        compute_squared_distances(local, local_norms, &current, current_norms,
                          dimension, result, products);

        if (has_next) {
            MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
            current = (PointBlock){
                .points = buffers[receive_buffer],
                .count = next_count,
                .first_index = blocks[(size_t)next_owner * 2]
            };
            owner = next_owner;
            receive_buffer ^= 1;
        }
    }

    for (size_t i = 0; i < entries; ++i)
        result->distances[i] = sqrt(result->distances[i]);

    free(work);
    free(blocks);
    return MPI_SUCCESS;
}
