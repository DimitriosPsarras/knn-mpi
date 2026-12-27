/*
 * The kernel functions for computing K-nearest neighbors.
 * The functions are designed to be called from the higher-level wrappers
 * They are common for every part of the assignment, and are not specific to any particular part.
 */
#ifndef KNN_KERNELS_H
#define KNN_KERNELS_H

#include "knn.h"

#include <stddef.h>

/* The scratch buffer fits both a rectangular tile and a square diagonal tile. */
#define KNN_PRODUCT_COUNT ((uint64_t)QUERY_TILE * \
                           (QUERY_TILE > CANDIDATE_TILE ? QUERY_TILE : CANDIDATE_TILE))
_Static_assert(KNN_PRODUCT_COUNT <= SIZE_MAX / sizeof(double), "Tile buffer exceeds SIZE_MAX");

/* Initialize the neighbor lists for each point. */
void knn_init_neighbors(TopK *best, size_t count);

/* 
 * Compute squared norms of each point in the block. 
 * The computation is done once per block and reused for every cross-block comparison.
 */
void knn_squared_norms(const PointBlock *block, int dimension, double *norms);

/* 
 * Compare two blocks of points and update their neighbor lists.
 * The comparison is performed in tiles to reduce memory usage and improve cache locality.
 * The products buffer must hold KNN_PRODUCT_COUNT doubles.
 */
void knn_compare_blocks(ScoredBlock local, ScoredBlock remote, int dimension,
                        KnnComparison comparison, double *products);


/* 
 * Merge sets of top-k neighbors, keeping only the best k.
 * Part 2 and 3 require merging partial results from multiple ranks.
 */
void knn_merge_topk(TopK *destination, const TopK *source);

/* Compute the square root of squared distances and export the results. */
void knn_export_results(const TopK *best, int count, KnnResult *result);

MPI_Datatype knn_topk_type(void);

#endif
