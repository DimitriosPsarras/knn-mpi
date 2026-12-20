#include "part1.h"

#include <cblas.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

enum { QUERY_TILE = 64, CANDIDATE_TILE = 256 };

typedef struct {
    int64_t indices[KNN_K];
    double distances[KNN_K];
} TopK;

static void squared_norms_blas(const PointBlock *block, int dimension, double *norms)
{
    for (int i = 0; i < block->count; ++i) {
        const double *point = block->points + (size_t)i * dimension;
        norms[i] = cblas_ddot(dimension, point, 1, point, 1);
    }
}

static int precedes(double distance, int64_t index,
                    double other_distance, int64_t other_index)
{
    return distance < other_distance ||
           (distance == other_distance && index < other_index);
}

static void find_neighbors(int64_t index, double distance2,
                           int64_t *indices, double *distances2)
{
    int slot = KNN_K - 1;
    if (!precedes(distance2, index, distances2[slot], indices[slot]))
        return;

    while (slot > 0 &&
           precedes(distance2, index, distances2[slot - 1], indices[slot - 1])) {
        distances2[slot] = distances2[slot - 1];
        indices[slot] = indices[slot - 1];
        --slot;
    }
    distances2[slot] = distance2;
    indices[slot] = index;
}

static void update_pair(TopK *partial, int64_t i, int64_t j, double distance2)
{
    find_neighbors(j, distance2, partial[i].indices, partial[i].distances);
    find_neighbors(i, distance2, partial[j].indices, partial[j].distances);
}

static double squared_distance(double norm_a, double norm_b, double dot)
{
    double distance2 = norm_a + norm_b - 2.0 * dot;
    return distance2 < 0.0 ? 0.0 : distance2;
}

/* Part 1 passes its local output. Part 2 passes the global partial lists.
 * For a symmetric comparison of a block with itself, visit only i < j. */
static void compute_squared_distances(const PointBlock *local, const double *local_norms,
                                      const PointBlock *candidates,
                                      const double *candidate_norms, int dimension,
                                      KnnResult *result, TopK *partial, int triangle,
                                      double *products)
{
    for (int a = 0; a < local->count;) {
        int rows = local->count - a;
        if (rows > QUERY_TILE)
            rows = QUERY_TILE;

        if (triangle) {
            /* The diagonal tile needs only its strict upper triangle. */
            for (int i = a; i < a + rows; ++i) {
                for (int j = i + 1; j < a + rows; ++j) {
                    const double *x = local->points + (size_t)i * dimension;
                    const double *y = local->points + (size_t)j * dimension;
                    double dot = cblas_ddot(dimension, x, 1, y, 1);
                    double distance2 = squared_distance(local_norms[i], local_norms[j], dot);
                    update_pair(partial, local->first_index + i,
                                local->first_index + j, distance2);
                }
            }
        }

        for (int b = triangle ? a + rows : 0; b < candidates->count;) {
            int cols = candidates->count - b;
            if (cols > CANDIDATE_TILE)
                cols = CANDIDATE_TILE;

            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        rows, cols, dimension, 1.0,
                        local->points + (size_t)a * dimension, dimension,
                        candidates->points + (size_t)b * dimension, dimension,
                        0.0, products, cols);

            for (int i = 0; i < rows; ++i) {
                size_t offset = (size_t)(a + i) * KNN_K;
                int64_t query_index = local->first_index + a + i;
                for (int j = 0; j < cols; ++j) {
                    int64_t candidate_index = candidates->first_index + b + j;
                    if (candidate_index == query_index)
                        continue;

                    double distance2 = squared_distance(local_norms[a + i],
                                                        candidate_norms[b + j],
                                                        products[(size_t)i * cols + j]);
                    if (partial)
                        update_pair(partial, query_index, candidate_index, distance2);
                    else
                        find_neighbors(candidate_index, distance2,
                                       result->indices + offset, result->distances + offset);
                }
            }

            b += cols;
        }
        a += rows;
    }
}

static void merge_top10(void *input, void *inout, int *length, MPI_Datatype *type)
{
    (void)type;
    const TopK *left = input;
    TopK *right = inout;

    for (int point = 0; point < *length; ++point) {
        TopK merged;
        int a = 0;
        int b = 0;
        for (int k = 0; k < KNN_K; ++k) {
            if (precedes(left[point].distances[a], left[point].indices[a],
                         right[point].distances[b], right[point].indices[b])) {
                merged.indices[k] = left[point].indices[a];
                merged.distances[k] = left[point].distances[a++];
            } else {
                merged.indices[k] = right[point].indices[b];
                merged.distances[k] = right[point].distances[b++];
            }
        }
        right[point] = merged;
    }
}

static void reduce_partial_results(TopK *partial, TopK *owned,
                                   const int *counts, MPI_Comm comm)
{
    int lengths[] = {KNN_K, KNN_K};
    MPI_Aint offsets[] = {offsetof(TopK, indices), offsetof(TopK, distances)};
    MPI_Datatype member_types[] = {MPI_INT64_T, MPI_DOUBLE};
    MPI_Datatype members;
    MPI_Datatype topk_type;
    MPI_Op merge;

    MPI_Type_create_struct(2, lengths, offsets, member_types, &members);
    MPI_Type_create_resized(members, 0, sizeof(TopK), &topk_type);
    MPI_Type_commit(&topk_type);
    MPI_Op_create(merge_top10, 1, &merge);

    MPI_Reduce_scatter(partial, owned, counts, topk_type, merge, comm);

    MPI_Op_free(&merge);
    MPI_Type_free(&topk_type);
    MPI_Type_free(&members);
}

static int knn_ring(const PointBlock *local, int dimension, KnnResult *result,
                    MPI_Comm comm, int symmetric)
{
    int rank, processes, any_error;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    int invalid = !local || !result || dimension <= 0 || local->count < 0
               || local->count > INT_MAX / dimension || local->first_index < 0
               || local->first_index > INT64_MAX - local->count
               || (local->count && (!local->points || !result->indices
                                  || !result->distances));
    MPI_Allreduce(&invalid, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error)
        return MPI_ERR_ARG;

    int64_t *blocks = malloc((size_t)processes * 2 * sizeof(*blocks));
    int no_memory = blocks == NULL;
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(blocks);
        return MPI_ERR_NO_MEM;
    }

    int64_t descriptor[] = {local->first_index, local->count};
    MPI_Allgather(descriptor, 2, MPI_INT64_T, blocks, 2, MPI_INT64_T, comm);

    int max_count = 0;
    int64_t total = 0;
    for (int p = 0; p < processes; ++p) {
        int count = (int)blocks[(size_t)p * 2 + 1];
        if (symmetric && count && blocks[(size_t)p * 2] != total) {
            free(blocks);
            return MPI_ERR_ARG;
        }
        total += count;
        if (count > max_count)
            max_count = count;
    }
    if (total <= KNN_K || (symmetric && (uint64_t)total > SIZE_MAX / sizeof(TopK))) {
        free(blocks);
        return MPI_ERR_ARG;
    }

    size_t local_norm_count = (size_t)local->count;
    size_t tile_count = QUERY_TILE * CANDIDATE_TILE;
    size_t buffer_count = processes > 1 ? (size_t)max_count * dimension : 0;
    double *work = malloc((local_norm_count + max_count + tile_count
                           + 2 * buffer_count) * sizeof(*work));
    TopK *partial = symmetric ? malloc((size_t)total * sizeof(*partial)) : NULL;
    size_t owned_count = local->count ? (size_t)local->count : 1;
    TopK *owned = symmetric ? malloc(owned_count * sizeof(*owned)) : NULL;
    int *counts = symmetric ? malloc((size_t)processes * sizeof(*counts)) : NULL;

    no_memory = !work || (symmetric && (!partial || !owned || !counts));
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(counts);
        free(owned);
        free(partial);
        free(work);
        free(blocks);
        return MPI_ERR_NO_MEM;
    }

    double *local_norms = work;
    double *received_norms = local_norms + local_norm_count;
    double *products = received_norms + max_count;
    double *buffers[] = {products + tile_count, products + tile_count + buffer_count};
    squared_norms_blas(local, dimension, local_norms);

    size_t entries = (size_t)local->count * KNN_K;
    if (symmetric) {
        for (int p = 0; p < processes; ++p)
            counts[p] = (int)blocks[(size_t)p * 2 + 1];
        for (int64_t point = 0; point < total; ++point) {
            for (int k = 0; k < KNN_K; ++k) {
                partial[point].indices[k] = -1;
                partial[point].distances[k] = INFINITY;
            }
        }
    } else {
        for (size_t i = 0; i < entries; ++i) {
            result->indices[i] = -1;
            result->distances[i] = INFINITY;
        }
    }

    int left = rank == 0 ? processes - 1 : rank - 1;
    int right = rank == processes - 1 ? 0 : rank + 1;
    int owner = rank;
    int receive_buffer = 0;
    PointBlock current = *local;
    int shifts = symmetric ? processes / 2 : processes - 1;

    for (int step = 0; step <= shifts; ++step) {
        MPI_Request requests[2];
        int has_next = step < shifts;
        int next_owner = owner == 0 ? processes - 1 : owner - 1;

        if (has_next) {
            int next_count = (int)blocks[(size_t)next_owner * 2 + 1];
            MPI_Irecv(buffers[receive_buffer], next_count * dimension, MPI_DOUBLE,
                      left, 0, comm, &requests[0]);
            MPI_Isend(current.points, current.count * dimension, MPI_DOUBLE,
                      right, 0, comm, &requests[1]);
        }

        /* An even ring sees opposite blocks in both directions. */
        int opposite = symmetric && processes % 2 == 0 && step == shifts;
        if (!opposite || rank < owner) {
            const double *current_norms = local_norms;
            if (step > 0) {
                squared_norms_blas(&current, dimension, received_norms);
                current_norms = received_norms;
            }

            compute_squared_distances(local, local_norms, &current, current_norms,
                                      dimension, result, partial, symmetric && step == 0,
                                      products);
        }

        if (has_next) {
            MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
            current = (PointBlock){
                .points = buffers[receive_buffer],
                .count = (int)blocks[(size_t)next_owner * 2 + 1],
                .first_index = blocks[(size_t)next_owner * 2]
            };
            owner = next_owner;
            receive_buffer ^= 1;
        }
    }

    free(work);
    free(blocks);
    if (symmetric) {
        reduce_partial_results(partial, owned, counts, comm);
        for (int i = 0; i < local->count; ++i) {
            size_t offset = (size_t)i * KNN_K;
            for (int k = 0; k < KNN_K; ++k) {
                result->indices[offset + k] = owned[i].indices[k];
                result->distances[offset + k] = owned[i].distances[k];
            }
        }
    }
    for (size_t i = 0; i < entries; ++i)
        result->distances[i] = sqrt(result->distances[i]);

    free(counts);
    free(owned);
    free(partial);
    return MPI_SUCCESS;
}

int knn_part1(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm)
{
    return knn_ring(local, dimension, result, comm, 0);
}

int knn_part2(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm)
{
    return knn_ring(local, dimension, result, comm, 1);
}