/* Part 3: Implement the KNN algorithm with a three-phase approach */
#include "knn_kernels.h"
#include "knn.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

/*
 * Each rank keeps its own block and sends a copy to the right in two halves.
 * When a rank receives half of another block, it compares those points
 * against its entire local block. Each distance updates both points'
 * neighbor lists. The local point's list stays with its owner, while the
 * visiting point's list travels with its coordinates and norm. The owner merges
 * the two lists when the traveling list returns.
 */

enum { POINTS_TAG, NEIGHBORS_TAG };
enum { FIRST_INDEX, POINT_COUNT, DIMENSION, DESCRIPTOR_SIZE };

/* A half-block's payload contains its coordinates followed by its squared norms.
 * block.points points to the start of the payload. */
typedef struct {
    double *payload;
    PointBlock block;
    TopK *best;
} TransitBlock;

static void merge_returned(const PointBlock *local, TopK *best,
                           const TransitBlock *returned)
{
    /* Merge neighbors found here with those found while the block traveled. */
    int start = (int)(returned->block.first_index - local->first_index);
    for (int i = 0; i < returned->block.count; ++i)
        knn_merge_topk(&best[start + i], &returned->best[i]);
}

/* Move hops positions to the left, wrapping around past rank 0. */
static int rank_behind(int rank, int hops, int processes)
{
    return rank >= hops ? rank - hops : processes - (hops - rank);
}

/* The first half gets the extra point when the count is odd.
 * first_index is still a global index into the original dataset. */
static PointBlock chunk_at(const int64_t block[DESCRIPTOR_SIZE], int half,
                           const double *coordinates)
{
    int count = (int)block[POINT_COUNT];
    int split = count / 2 + count % 2;
    return (PointBlock){
        .points = coordinates,
        .count = half ? count - split : split,
        .first_index = block[FIRST_INDEX] + (half ? split : 0)
    };
}

int knn_part3(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm)
{
    int rank, processes, any_error;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processes);

    /* All ranks must agree to proceed so no rank waits for messages
     * from a rank that has already returned. */
    int invalid = !local || !result || dimension <= 0 || local->count < 0
               || local->first_index < 0 || local->first_index > INT64_MAX - local->count
               || (uint64_t)local->count > SIZE_MAX / sizeof(double) / dimension
               || (uint64_t)local->count > SIZE_MAX / sizeof(TopK)
               || (local->count && (!local->points || !result->indices || !result->distances));
    MPI_Allreduce(&invalid, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error)
        return MPI_ERR_ARG;

    int64_t (*blocks)[DESCRIPTOR_SIZE] = (size_t)processes <= SIZE_MAX / sizeof(*blocks)
                                      ? malloc((size_t)processes * sizeof(*blocks)) : NULL;
    int no_memory = !blocks;
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    if (any_error) {
        free(blocks);
        return MPI_ERR_NO_MEM;
    }
    int64_t share[DESCRIPTOR_SIZE] = {
        [FIRST_INDEX] = local->first_index,
        [POINT_COUNT] = local->count,
        [DIMENSION] = dimension
    };
    MPI_Allgather(share, DESCRIPTOR_SIZE, MPI_INT64_T,
                  blocks, DESCRIPTOR_SIZE, MPI_INT64_T, comm);

    int max_count = 0;
    int64_t total = 0;
    for (int p = 0; p < processes; ++p) {
        int count = (int)blocks[p][POINT_COUNT];
        if (blocks[p][DIMENSION] != dimension || (count && blocks[p][FIRST_INDEX] != total)) {
            free(blocks);
            return MPI_ERR_ARG;
        }
        total += count;
        if (count > max_count)
            max_count = count;
    }

    /* For any two ranks, the number of rightward hops from each rank to
     * the other adds up to p. The shorter path takes at most floor(p/2)
     * hops. With even p, opposite ranks are tied, so choose one direction. */
    int shifts = processes / 2;
    int capacity = shifts ? max_count / 2 + max_count % 2 : 0;
    size_t values_per_point = (size_t)dimension + 1;
    /* Every rank derives these limits from the same descriptors. */
    if (total <= KNN_K || (size_t)capacity > INT_MAX / values_per_point ||
        (size_t)capacity > SIZE_MAX / sizeof(double) / values_per_point) {
        free(blocks);
        return MPI_ERR_ARG;
    }

    size_t payload_capacity = (size_t)capacity * values_per_point;
    size_t local_capacity = local->count ? (size_t)local->count : 1;
    double *norms = malloc(local_capacity * sizeof(*norms));
    double *products = malloc(QUERY_TILE * CANDIDATE_TILE * sizeof(*products));
    TopK *local_best = malloc(local_capacity * sizeof(*local_best));
    TransitBlock buffers[3] = {0};
    no_memory = !norms || !products || !local_best;
    if (shifts) {
        for (int b = 0; b < 3; ++b) {
            TransitBlock *buffer = &buffers[b];
            buffer->payload = malloc(payload_capacity * sizeof(*buffer->payload));
            buffer->best = malloc((size_t)capacity * sizeof(*buffer->best));
            no_memory |= !buffer->payload || !buffer->best;
        }
    }
    MPI_Allreduce(&no_memory, &any_error, 1, MPI_INT, MPI_LOR, comm);
    int status = MPI_ERR_NO_MEM;
    if (any_error)
        goto cleanup;

    knn_init_neighbors(local_best, (size_t)local->count);
    knn_squared_norms(local, dimension, norms);
    ScoredBlock local_block = {local, norms, local_best};
    MPI_Datatype topk_type = MPI_DATATYPE_NULL;
    if (shifts)
        topk_type = knn_topk_type();
    else
        knn_compare_blocks(local_block, local_block, dimension, KNN_SELF_TRIANGLE, products);

    int left = rank_behind(rank, 1, processes);
    int right = rank_behind(rank, processes - 1, processes);
    int return_to = rank_behind(rank, shifts, processes);
    int return_from = rank_behind(rank, processes - shifts, processes);
    int64_t rounds = shifts ? 2 * ((int64_t)shifts + 1) : 0;

    /*
     * Each shift takes two rounds, first for half A and then for half B.
     * In round e, the three buffers have different roles.
     *   e % 3       receives the next half.
     *   (e - 1) % 3 holds the half we are comparing now.
     *   (e + 1) % 3 sends the half we updated in the previous round.
     *
     * In the first round, send our own A while comparing points within
     * the local block. In the second, send our own B while comparing the A
     * received from the left. In the third, send A's updated lists while
     * comparing the B that just arrived.
     */
    for (int64_t e = 0; e < rounds; ++e) {
        int hop = (int)(e / 2) + 1;
        int half = (int)(e % 2);
        /* After the shifts, send the lists directly to their owner.
         * The coordinates and norms can stay in the buffer. */
        int returning = hop > shifts;
        int source = returning ? return_from : left;
        int destination = returning ? return_to : right;
        int owner = returning ? rank : rank_behind(rank, hop, processes);
        TransitBlock *incoming = &buffers[e % 3];
        incoming->block = chunk_at(blocks[owner], half, incoming->payload);
        int incoming_count = incoming->block.count;

        MPI_Request requests[4];
        MPI_Status statuses[4];
        int pending = 0;
        if (!returning)
            MPI_Irecv(incoming->payload, (int)(incoming_count * values_per_point),
                      MPI_DOUBLE, source, POINTS_TAG, comm, &requests[pending++]);
        if (hop > 1)
            MPI_Irecv(incoming->best, incoming_count, topk_type,
                      source, NEIGHBORS_TAG, comm, &requests[pending++]);

        TransitBlock *outgoing = &buffers[(e + 1) % 3];
        /* Pack our own halves once. Received halves can be forwarded as is. */
        if (hop == 1) {
            outgoing->block = chunk_at(blocks[rank], half, outgoing->payload);
            if (outgoing->block.count) {
                size_t start = (size_t)(outgoing->block.first_index - local->first_index);
                size_t count = (size_t)outgoing->block.count;
                size_t coordinates = count * dimension;
                memcpy(outgoing->payload, local->points + start * dimension,
                       coordinates * sizeof(double));
                memcpy(outgoing->payload + coordinates, norms + start, count * sizeof(double));
            }
        }

        int outgoing_count = outgoing->block.count;
        if (!returning)
            MPI_Isend(outgoing->payload, (int)(outgoing_count * values_per_point),
                      MPI_DOUBLE, destination, POINTS_TAG, comm, &requests[pending++]);
        if (hop > 1)
            MPI_Isend(outgoing->best, outgoing_count, topk_type,
                      destination, NEIGHBORS_TAG, comm, &requests[pending++]);

        if (e == 0) {
            knn_compare_blocks(local_block, local_block, dimension, KNN_SELF_TRIANGLE, products);
        } else {
            TransitBlock *active = &buffers[(e - 1) % 3];
            int active_hop = (int)((e - 1) / 2) + 1;
            if (active_hop > shifts) {
                merge_returned(local, local_best, active);
            } else {
                if (active_hop == 1)
                    knn_init_neighbors(active->best, (size_t)active->block.count);

                /* On the last shift of an even-sized ring, opposite ranks
                 * receive each other's blocks. Only the lower rank
                 * evaluates the pair. */
                int opposite = processes % 2 == 0 && active_hop == shifts;
                if (!opposite || rank < rank_behind(rank, active_hop, processes)) {
                    const double *remote_norms = active->payload + (size_t)active->block.count * dimension;
                    ScoredBlock active_block = {&active->block, remote_norms, active->best};
                    knn_compare_blocks(local_block, active_block, dimension,
                                       KNN_BOTH_BLOCKS, products);
                }
            }
        }

        /* Wait after the computation. With asynchronous MPI progress,
         * the transfers can advance during the computation. */
        MPI_Waitall(pending, requests, statuses);
    }

    /* The final receive completes after the last in-loop merge. */
    if (rounds) {
        merge_returned(local, local_best, &buffers[(rounds - 1) % 3]);
        MPI_Type_free(&topk_type);
    }
    knn_export_results(local_best, local->count, result);
    status = MPI_SUCCESS;

cleanup:
    for (int b = 0; b < 3; ++b) {
        free(buffers[b].best);
        free(buffers[b].payload);
    }
    free(local_best);
    free(products);
    free(norms);
    free(blocks);
    return status;
}
