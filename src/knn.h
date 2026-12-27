#ifndef KNN_H
#define KNN_H

#include <limits.h>
#include <mpi.h>
#include <stdint.h>

#ifndef QUERY_TILE
#define QUERY_TILE 64
#endif

#ifndef CANDIDATE_TILE
#define CANDIDATE_TILE 256
#endif

#if QUERY_TILE < 1 || QUERY_TILE > INT_MAX || CANDIDATE_TILE < 1 || CANDIDATE_TILE > INT_MAX
#error "QUERY_TILE and CANDIDATE_TILE must be positive integers within INT_MAX"
#endif

enum { KNN_K = 10 };

typedef struct {
    const double *points;  /* count consecutive points, dimension doubles each */
    int count;
    int64_t first_index;   /* Zero-based global index of points[0] */
} PointBlock;

typedef struct {
    int64_t *indices;
    double *distances;
} KnnResult;

/* 
 * Internal lists store squared distances until they are exported. 
 * The TopK struct is used to store the best K neighbors for each point.
 * It changes on each comparison and is merged across ranks in Part 2 and 3.
 */
typedef struct {
    int64_t indices[KNN_K];
    double distances[KNN_K];
} TopK;

typedef struct {
    const PointBlock *block;
    const double *norms;
    TopK *best;
} ScoredBlock;

typedef enum {
    KNN_QUERY_ONLY,     /* Update just the first block. */
    KNN_BOTH_BLOCKS,    /* Update both blocks for every cross-block pair. */
    KNN_SELF_TRIANGLE   /* Use both endpoints of each pair i < j in one block. */
} KnnComparison;

int knn_ring(const PointBlock *local, int dimension, KnnResult *result,
               MPI_Comm comm, int symmetric);

/*
 * Collective on comm. Use a communicator dedicated to this calculation or
 * call with no other point-to-point messages outstanding on comm.
 *
 * The inputs form a disjoint, contiguous partition of the dataset. dimension
 * is positive and identical on every rank. There must be at least 11 points.
 * Each rank provides KNN_K * local->count elements in each output array.
 * Results are stored point by point, in increasing distance, with zero-based
 * global indices and Euclidean distances. Empty ranks can pass NULL arrays.
 *
 * Returns MPI_SUCCESS, MPI_ERR_ARG or MPI_ERR_NO_MEM. MPI calls use the error
 * handler of comm, which normally aborts the job if communication fails.
 */
int knn_part1(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm);

/* Same output contract as Part 1. Nonempty blocks are ordered by rank
 * and cover global indices 0 through n-1. */
int knn_part2(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm);

/* Same partition and output contract as Part 2. */
int knn_part3(const PointBlock *local, int dimension, KnnResult *result,
              MPI_Comm comm);

#endif
