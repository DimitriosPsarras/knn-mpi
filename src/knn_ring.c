/* 
 * Part 1 and Part 2 implementations 
 * Part 1: Initialize the KNN ring algorithm with MPI communication hiding
 * Part 2: Use the ring algorithm to compute KNN with symmetric results
 */
#include "knn.h"
#include "knn_kernels.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

enum { FIRST_INDEX, POINT_COUNT, DIMENSION, SYMMETRIC, DESCRIPTOR_SIZE };

static void merge_top10(void *input, void *inout, int *length, MPI_Datatype *type)
{
    (void)type;
    const TopK *left = input;
    TopK *right = inout;

    for (int point = 0; point < *length; ++point)
        knn_merge_topk(&right[point], &left[point]);
}

static void reduce_partial_results(TopK *partial, TopK *owned,
                                   const int *counts, MPI_Comm comm)
{
    MPI_Datatype topk_type = knn_topk_type();
    MPI_Op merge;
    MPI_Op_create(merge_top10, 1, &merge);

    MPI_Reduce_scatter(partial, owned, counts, topk_type, merge, comm);

    MPI_Op_free(&merge);
    MPI_Type_free(&topk_type);
}

static ScoredBlock slice_scored_block(ScoredBlock source, int first, int count,
                                     int dimension, PointBlock *slice)
{
    *slice = (PointBlock){
        .points = source.block->points + (size_t)first * dimension,
        .count = count,
        .first_index = source.block->first_index + first
    };
    return (ScoredBlock){slice, source.norms + first, source.best + first};
}

/* Both ranks use the lower rank's block as rows and split the same grid of
 * pairs at its midpoint. Only the row containing the split can be shared. */
static void compare_opposite_blocks(ScoredBlock rows, ScoredBlock columns,
                                    int dimension, int first_half, double *products)
{
    int row_count = rows.block->count;
    int col_count = columns.block->count;
    if (!row_count || !col_count)
        return;

    int64_t midpoint = (int64_t)row_count * col_count / 2;
    int split_row = (int)(midpoint / col_count);
    int split_col = (int)(midpoint % col_count);

    int first_row = first_half ? 0 : split_row + (split_col != 0);
    int full_rows = first_half ? split_row : row_count - first_row;
    PointBlock row_slice;
    ScoredBlock full = slice_scored_block(rows, first_row, full_rows, dimension, &row_slice);
    knn_compare_blocks(full, columns, dimension, KNN_BOTH_BLOCKS, products);

    if (split_col != 0) {
        int first_col = first_half ? 0 : split_col;
        int partial_cols = first_half ? split_col : col_count - split_col;
        PointBlock col_slice;
        ScoredBlock row = slice_scored_block(rows, split_row, 1, dimension, &row_slice);
        ScoredBlock cols = slice_scored_block(columns, first_col, partial_cols,
                                              dimension, &col_slice);
        knn_compare_blocks(row, cols, dimension, KNN_BOTH_BLOCKS, products);
    }
}

int knn_ring(const PointBlock *local, int dimension, KnnResult *result,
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

    int64_t (*blocks)[DESCRIPTOR_SIZE] = malloc((size_t)processes * sizeof(*blocks));
    int no_memory = blocks == NULL;
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(blocks);
        return MPI_ERR_NO_MEM;
    }

    /* 
     * Descriptor is each block's ID
     * Gather the descriptors of all blocks. Each rank provides its own descriptor
     * and receives the descriptors of all other ranks. 
     */
    int64_t descriptor[DESCRIPTOR_SIZE] = {
        [FIRST_INDEX] = local->first_index,
        [POINT_COUNT] = local->count,
        [DIMENSION] = dimension,
        [SYMMETRIC] = symmetric
    }; 
    // Store the descriptors of every block in the blocks array
    MPI_Allgather(descriptor, DESCRIPTOR_SIZE, MPI_INT64_T,
                  blocks, DESCRIPTOR_SIZE, MPI_INT64_T, comm);

    int max_count = 0;
    int64_t total = 0;
    for (int p = 0; p < processes; ++p) {  
        int count = (int)blocks[p][POINT_COUNT];
        if (blocks[p][DIMENSION] != dimension || blocks[p][SYMMETRIC] != symmetric ||
            (symmetric && count && blocks[p][FIRST_INDEX] != total)) {
            free(blocks);
            return MPI_ERR_ARG;
        }
        total += count;
        if (count > max_count)   
            max_count = count;
        // we could also use MPI_Allreduce to find the maximum count across all ranks - not optimal
    }
    /* A ring message contains the coordinates and one squared norm per point. */
    size_t values_per_point = (size_t)dimension + 1;
    if (total <= KNN_K ||
        (processes > 1 && (size_t)max_count > INT_MAX / values_per_point) ||
        (symmetric && (total > INT_MAX || (uint64_t)total > SIZE_MAX / sizeof(TopK)))) {
        free(blocks);
        return MPI_ERR_ARG;
    }

    size_t tile_count = QUERY_TILE * CANDIDATE_TILE;
    size_t buffer_capacity = processes > 1 ? (size_t)max_count * values_per_point : 0;
    uint64_t work_count = (uint64_t)local->count + tile_count + 2 * (uint64_t)buffer_capacity;
    double *work = work_count <= SIZE_MAX / sizeof(*work)
                 ? malloc((size_t)work_count * sizeof(*work)) : NULL;
    TopK *partial = symmetric ? malloc((size_t)total * sizeof(*partial)) : NULL;
    size_t owned_count = local->count ? (size_t)local->count : 1;
    TopK *owned = owned_count <= SIZE_MAX / sizeof(*owned)
                ? malloc(owned_count * sizeof(*owned)) : NULL;
    int *counts = symmetric ? malloc((size_t)processes * sizeof(*counts)) : NULL;

    no_memory = !work || !owned || (symmetric && (!partial || !counts));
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
    double *products = local_norms + local->count;
    double *buffers[] = {products + tile_count, products + tile_count + buffer_capacity};
    knn_squared_norms(local, dimension, local_norms);

    PointBlock current = *local;
    if (processes > 1) {
        /* Pack the initial block once. Received blocks already have this layout. */
        size_t coordinates = (size_t)local->count * dimension;
        if (local->count) {
            memcpy(buffers[0], local->points, coordinates * sizeof(double));
            memcpy(buffers[0] + coordinates, local_norms, (size_t)local->count * sizeof(double));
        }
        current.points = buffers[0];
    }

    TopK *local_best = owned;
    if (symmetric) {
        for (int p = 0; p < processes; ++p)
            counts[p] = (int)blocks[p][POINT_COUNT];
        knn_init_neighbors(partial, (size_t)total);
        local_best = local->count ? partial + local->first_index : partial;
    } else {
        knn_init_neighbors(owned, (size_t)local->count);
    }
    ScoredBlock local_block = {local, local_norms, local_best};

    int left = rank == 0 ? processes - 1 : rank - 1;
    int right = rank == processes - 1 ? 0 : rank + 1;
    int owner = rank;
    int receive_buffer = 1;
    int shifts = symmetric ? processes / 2 : processes - 1;
    const char *serial = symmetric ? NULL : getenv("KNN_PART1_SERIAL");
    int wait_before_compute = serial && strcmp(serial, "1") == 0;

    for (int step = 0; step <= shifts; ++step) {
        MPI_Request requests[2];
        MPI_Status statuses[2];
        int has_next = step < shifts;
        int next_owner = owner == 0 ? processes - 1 : owner - 1;
        int next_count = (int)blocks[next_owner][POINT_COUNT];

        if (has_next) {
            MPI_Irecv(buffers[receive_buffer], (int)(next_count * values_per_point),
                      MPI_DOUBLE, left, 0, comm, &requests[0]);
            MPI_Isend(current.points, (int)(current.count * values_per_point),
                      MPI_DOUBLE, right, 0, comm, &requests[1]);
            /* The Part 1 baseline runs the same work with an immediate wait. */
            if (wait_before_compute)
                MPI_Waitall(2, requests, statuses);
        }

        const double *current_norms = step == 0 ? local_norms
                                    : current.points + (size_t)current.count * dimension;
        TopK *current_best = symmetric && current.count ? partial + current.first_index : partial;
        ScoredBlock current_block = {&current, current_norms, current_best};
        int opposite = symmetric && processes % 2 == 0 && step == shifts;
        if (opposite) {
            if (rank < owner)
                compare_opposite_blocks(local_block, current_block, dimension, 1, products);
            else
                compare_opposite_blocks(current_block, local_block, dimension, 0, products);
        } else {
            KnnComparison comparison = KNN_QUERY_ONLY;
            if (symmetric)
                comparison = step == 0 ? KNN_SELF_TRIANGLE : KNN_BOTH_BLOCKS;
            knn_compare_blocks(local_block, current_block, dimension, comparison, products);
        }

        if (has_next) {
            if (!wait_before_compute)
                MPI_Waitall(2, requests, statuses);
            current = (PointBlock){
                .points = buffers[receive_buffer],
                .count = next_count,
                .first_index = blocks[next_owner][FIRST_INDEX]
            };
            owner = next_owner;
            receive_buffer ^= 1;
        }
    }

    free(work);
    free(blocks);
    if (symmetric)
        reduce_partial_results(partial, owned, counts, comm);
    knn_export_results(owned, local->count, result);

    free(counts);
    free(owned);
    free(partial);
    return MPI_SUCCESS;
}

/* Part 1 and Part 2 wrappers for the ring algorithm. */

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
