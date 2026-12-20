#ifndef KNN_PART1_H
#define KNN_PART1_H

#include <mpi.h>
#include <stdint.h>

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

#endif