#include "knn_kernels.h"

#include <stddef.h>

MPI_Datatype knn_topk_type(void)
{
    int lengths[] = {KNN_K, KNN_K};
    MPI_Aint offsets[] = {offsetof(TopK, indices), offsetof(TopK, distances)};
    MPI_Datatype types[] = {MPI_INT64_T, MPI_DOUBLE};
    MPI_Datatype members, topk;

    MPI_Type_create_struct(2, lengths, offsets, types, &members);
    MPI_Type_create_resized(members, 0, sizeof(TopK), &topk);
    MPI_Type_free(&members);
    MPI_Type_commit(&topk);
    return topk;
}
