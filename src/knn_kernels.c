#include "knn_kernels.h"

#include <cblas.h>
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void knn_init_neighbors(TopK *best, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        for (int k = 0; k < KNN_K; ++k) {
            best[i].indices[k] = -1;
            best[i].distances[k] = INFINITY;
        }
    }
}

void knn_squared_norms(const PointBlock *block, int dimension, double *norms)
{
    for (int i = 0; i < block->count; ++i) {
        const double *point = block->points + (size_t)i * dimension;
        norms[i] = cblas_ddot(dimension, point, 1, point, 1);
    }
}

/* 
 * Return true if the first candidate ranks ahead of the second in TopK.
 * A smaller squared distance wins. At equal distances, a valid index
 * beats an empty slot, and the smaller global index wins between valid entries.
 */
static int is_better_neighbor(double distance, int64_t index,
                              double other_distance, int64_t other_index)
{
    return distance < other_distance ||
           (distance == other_distance && index >= 0 &&
            (other_index < 0 || index < other_index));
}

static void find_neighbors(int64_t index, double distance2,
                           int64_t *indices, double *distances2)
{
    int slot = KNN_K - 1;
    if (!is_better_neighbor(distance2, index, distances2[slot], indices[slot]))
        return;

    while (slot > 0 &&
           is_better_neighbor(distance2, index, distances2[slot - 1], indices[slot - 1])) {
        distances2[slot] = distances2[slot - 1];
        indices[slot] = indices[slot - 1];
        --slot;
    }
    distances2[slot] = distance2;
    indices[slot] = index;
}

static double squared_distance(const double *x, const double *y, int dimension,
                               double norm_a, double norm_b, double dot)
{
    double norm_sum = norm_a + norm_b;
    double distance2 = norm_sum - 2.0 * dot;
    double cancellation_threshold = (sqrt(DBL_EPSILON) * dimension) * norm_sum;
    if (isfinite(distance2) && distance2 > cancellation_threshold)
        return distance2;

    /* Nearby points can lose their distance when the large terms cancel. */
    distance2 = 0.0;
    for (int d = 0; d < dimension; ++d) {
        double delta = x[d] - y[d];
        distance2 += delta * delta;
    }
    return distance2;
}

/* Store global neighbor IDs in the lists for the two block-local rows. */
static void update_pair(ScoredBlock local, ScoredBlock remote, int i, int j,
                        double distance2, int symmetric)
{
    find_neighbors(remote.block->first_index + j, distance2,
                   local.best[i].indices, local.best[i].distances);
    if (symmetric)
        find_neighbors(local.block->first_index + i, distance2,
                       remote.best[j].indices, remote.best[j].distances);
}

void knn_compare_blocks(ScoredBlock local, ScoredBlock remote, int dimension,
                        KnnComparison comparison, double *products)
{
    const PointBlock *queries = local.block;
    const PointBlock *candidates = remote.block;
    // flags for the type of comparison being performed
    int triangle = comparison == KNN_SELF_TRIANGLE;
    int symmetric = comparison != KNN_QUERY_ONLY;

    for (int a = 0; a < queries->count;) {
        int rows = queries->count - a;
        if (rows > QUERY_TILE)
            rows = QUERY_TILE;
        const double *tile = queries->points + (size_t)a * dimension;

        if (triangle) {
            /* BLAS fills the upper triangle of the diagonal tile. */
            cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, rows, dimension,
                        1.0, tile, dimension, 0.0, products, rows);
            for (int i = a; i < a + rows; ++i) {
                for (int j = i + 1; j < a + rows; ++j) {
                    const double *x = queries->points + (size_t)i * dimension;
                    const double *y = queries->points + (size_t)j * dimension;
                    double dot = products[(size_t)(i - a) * rows + (j - a)];
                    double d2 = squared_distance(x, y, dimension,
                                                 local.norms[i], local.norms[j], dot);
                    update_pair(local, local, i, j, d2, 1);
                }
            }
        }

        for (int b = triangle ? a + rows : 0; b < candidates->count;) {
            int cols = candidates->count - b;
            if (cols > CANDIDATE_TILE)
                cols = CANDIDATE_TILE;

            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, cols, dimension,
                        1.0, tile, dimension, candidates->points + (size_t)b * dimension,
                        dimension, 0.0, products, cols);

            for (int i = 0; i < rows; ++i) {
                const double *x = queries->points + (size_t)(a + i) * dimension;
                int64_t query_index = queries->first_index + a + i;
                for (int j = 0; j < cols; ++j) {
                    if (candidates->first_index + b + j == query_index)
                        continue;

                    const double *y = candidates->points + (size_t)(b + j) * dimension;
                    double d2 = squared_distance(x, y, dimension,
                                                 local.norms[a + i], remote.norms[b + j],
                                                 products[(size_t)i * cols + j]);
                    update_pair(local, remote, a + i, b + j, d2, symmetric);
                }
            }
            b += cols;
        }
        a += rows;
    }
}

void knn_merge_topk(TopK *destination, const TopK *source)
{
    TopK merged;
    int a = 0;
    int b = 0;
    for (int k = 0; k < KNN_K; ++k) {
        if (is_better_neighbor(source->distances[a], source->indices[a],
                               destination->distances[b], destination->indices[b])) {
            merged.indices[k] = source->indices[a];
            merged.distances[k] = source->distances[a++];
        } else {
            merged.indices[k] = destination->indices[b];
            merged.distances[k] = destination->distances[b++];
        }
    }
    *destination = merged;
}

void knn_export_results(const TopK *best, int count, KnnResult *result)
{
    for (int i = 0; i < count; ++i) {
        size_t offset = (size_t)i * KNN_K;
        for (int k = 0; k < KNN_K; ++k) {
            result->indices[offset + k] = best[i].indices[k];
            result->distances[offset + k] = sqrt(best[i].distances[k]);
        }
    }
}
