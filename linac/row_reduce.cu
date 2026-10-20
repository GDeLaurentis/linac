#define FIELD_CHARACTERISTIC {FIELD_CHARACTERISTIC}{EXTENSION}
#define REAL {REAL}
#define MOD64 {MOD64}
#define NBR_ROWS {NBR_ROWS}
#define NBR_ROW_FOLDINGS {NBR_ROW_FOLDINGS}
#define NBR_COLUMNS {NBR_COLUMNS}            // Pitch - includes padding
#define TRUE_NBR_COLUMNS {TRUE_NBR_COLUMNS}  // True (logical) number of columns
#define THRESHOLD {THRESHOLD}

#include <pycuda-complex.hpp>
#include <stdio.h>
#include <math.h>
#include <stdint.h>

#if FIELD_CHARACTERISTIC > 0
  #if MOD64
    using matrix_type = uint64_t;
    using unsig_t     = uint64_t;
    using wide_t      = unsigned __int128;
    using pack_t      = ulonglong2;
    #define CHUNKSIZE 2
  #else
    using matrix_type = uint32_t;
    using unsig_t     = uint32_t;
    using wide_t      = uint64_t;
    using pack_t      = uint4;
    #define CHUNKSIZE 4
  #endif
#else
  #if REAL
    using matrix_type = double;                  // real numbers (64-bit)
    using pack_t      = double2;
    #define CHUNKSIZE 2
  #else
    using matrix_type = pycuda::complex<double>; // complex numbers (2×64-bit)
    #define CHUNKSIZE 1
  #endif
#endif

/*!!!  DECLARATION  !!!*/

// DEVICE VARIABLES

__device__ __constant__ unsigned long int NbrRows = static_cast<unsigned long int>(NBR_ROWS);
__device__ __constant__ unsigned long int NbrColumns = static_cast<unsigned long int>(NBR_COLUMNS);
__device__ __constant__ unsigned long int TrueNbrColumns = static_cast<unsigned long int>(TRUE_NBR_COLUMNS);
__device__ __constant__ unsigned long int MaxMatrixId = static_cast<unsigned long int>(NBR_ROWS) * static_cast<unsigned long int>(NBR_COLUMNS);
__device__ unsigned long int i = 0;  // row counter
__device__ unsigned long int j = 0;  // column counter
__device__ bool bHeadIsBiggerThanTolerance = true;

#if FIELD_CHARACTERISTIC > 0
__device__ unsig_t PivotInverse;
#elif REAL
__device__ double PivotValue;
#else
__device__ double2 PivotValue;  // Plain storage: pycuda::complex has a constructor.
#endif

#if FIELD_CHARACTERISTIC > 0
static constexpr unsig_t prime_u = static_cast<unsig_t>(FIELD_CHARACTERISTIC);
static constexpr wide_t  prime_w = static_cast<wide_t>(FIELD_CHARACTERISTIC);
__device__ int tolerance = 0;
#else
__device__ double tolerance = THRESHOLD; // default is 10^-9
__device__ double RowScales[NBR_ROWS];
#endif
__device__ unsigned long int IndexOfMaximum = 0;
__device__ unsigned long int IndicesOfMaxmiumCandidates[NBR_ROW_FOLDINGS];

// DEVICE FUNCTIONS

#if FIELD_CHARACTERISTIC > 0
__device__ __forceinline__ unsig_t pow_mod(unsig_t base, unsig_t exp);
__device__ __forceinline__ unsig_t inv_mod(unsig_t a);
__device__ __forceinline__ unsig_t sub_mod(unsig_t a, unsig_t b);
__device__ __forceinline__ unsig_t mul_mod(unsig_t a, unsig_t b) ;
#endif
__device__ void RescaleRow (matrix_type *Matrix);
__device__ void RowReduce (matrix_type *Matrix);

// GLOBAL FUNCTIONS

__global__ void IncrementCounters ();
__global__ void CompareHeadToTolerance (matrix_type *Matrix);
__global__ void ConditionalRescaleRow (matrix_type *Matrix);
__global__ void ConditionalRowReduce (matrix_type *Matrix);
__global__ void SwitchRows (matrix_type *Matrix);
__global__ void ThreadsReduceToMaxIndex (matrix_type *Matrix);
__global__ void BlocksReduceToMaxIndex (matrix_type *Matrix);
#if FIELD_CHARACTERISTIC == 0
__global__ void SetRowScales (matrix_type *Matrix);
__global__ void RescaleRows (matrix_type *Matrix);
#endif


/*!!!  IMPLEMENTATION  !!!*/

// DEVICE FUNCTIONS

#if FIELD_CHARACTERISTIC > 0
__device__ __forceinline__ unsig_t pow_mod(unsig_t base, unsig_t exp) {
    unsig_t res = 1 % prime_u;
    unsig_t x = base % prime_u;
    while (exp) {
        if (exp & 1) res = mul_mod(res, x);
        x = mul_mod(x, x);
        exp >>= 1;
    }
    return res;
}

__device__ __forceinline__ unsig_t inv_mod(unsig_t a) {
    return pow_mod(a, static_cast<unsig_t>(prime_u - 2));
}

__device__ __forceinline__ unsig_t mul_mod(unsig_t a, unsig_t b) {
    wide_t prod = static_cast<wide_t>(a) * static_cast<wide_t>(b);
    return static_cast<unsig_t>(prod % prime_w);
}

__device__ __forceinline__ unsig_t sub_mod(unsig_t a, unsig_t b) {
    return (a < b) ? (a + prime_u - b) : (a - b);
}
#endif

__device__ void RescaleRow(matrix_type *Matrix) {
    int FoldingLength = blockDim.x;
    unsigned long int MaxId     = i * NbrColumns + TrueNbrColumns;
    unsigned long int id        = i * NbrColumns + FoldingLength * blockIdx.x + threadIdx.x;
    if (id < MaxId) {
#if FIELD_CHARACTERISTIC > 0
        Matrix[id] = mul_mod(Matrix[id], PivotInverse);
#elif REAL
        Matrix[id] = Matrix[id] / PivotValue;
#else
        Matrix[id] = Matrix[id] / matrix_type(PivotValue.x, PivotValue.y);
#endif
    }
}

__device__ void RowReduce(matrix_type *Matrix) {

    if (blockIdx.x == i) {
        return;
    }

    unsigned long int id_j_head = blockIdx.x * NbrColumns + j;
    matrix_type matrix_id_j_head = Matrix[id_j_head];

#if FIELD_CHARACTERISTIC > 0
    if (matrix_id_j_head == 0) {
        return;
    }
#endif

    int idx_min = j/CHUNKSIZE + threadIdx.x; 
    for (int idx = idx_min; idx < NbrColumns/CHUNKSIZE; idx += blockDim.x) {
        unsigned long int id = blockIdx.x * NbrColumns/CHUNKSIZE + idx;
        unsigned long int id_i = i * NbrColumns/CHUNKSIZE + idx;
#if CHUNKSIZE > 1
        pack_t result = reinterpret_cast<pack_t*>(Matrix)[id];
        pack_t ref = reinterpret_cast<pack_t*>(Matrix)[id_i];
  #if FIELD_CHARACTERISTIC > 0
        if(idx * CHUNKSIZE > j){
            result.x = sub_mod(result.x, mul_mod(ref.x, matrix_id_j_head));
        }
        if(idx * CHUNKSIZE + 1 > j){
            result.y = sub_mod(result.y, mul_mod(ref.y, matrix_id_j_head));
        }
    #if !MOD64
        if(idx * CHUNKSIZE + 2 > j){
            result.z = sub_mod(result.z, mul_mod(ref.z, matrix_id_j_head));
        }
        if(idx * CHUNKSIZE + 3 > j){
            result.w = sub_mod(result.w, mul_mod(ref.w, matrix_id_j_head));
        }
    #endif
  #elif REAL
        if(idx * CHUNKSIZE > j){
            result.x = result.x - ref.x * matrix_id_j_head;
        }
        if(idx * CHUNKSIZE + 1 > j){
            result.y = result.y - ref.y * matrix_id_j_head;
        }
  #endif
        reinterpret_cast<pack_t*>(Matrix)[id] = result;
#else
        if(idx > j){
            Matrix[id] = Matrix[id] - Matrix[id_i] * matrix_id_j_head;
        }
#endif
    }

    __syncthreads();

    if (threadIdx.x == 0 && id_j_head < MaxMatrixId) {
        Matrix[id_j_head] = 0;
    }
}

// GLOBAL FUNCTIONS

#if FIELD_CHARACTERISTIC == 0
__global__ void SetRowScales(matrix_type *Matrix) {
    __shared__ double sdata[1024]; // Existing launcher uses at most 1024 threads.
    unsigned int tid = threadIdx.x;
    unsigned long int RowId = blockIdx.x;

    double threadMax = 0.0;
    for (unsigned long int col = tid; col < TrueNbrColumns; col += blockDim.x) {
        double value = abs(Matrix[RowId * NbrColumns + col]);
        if (value > threadMax) threadMax = value;
    }
    sdata[tid] = threadMax;
    __syncthreads();

    for (unsigned int s = (blockDim.x + 1) / 2; s > 0;
        s = (s == 1) ? 0 : ((s + 1) >> 1)) {
        if (tid < s && tid + s < blockDim.x &&
            sdata[tid] < sdata[tid + s]) {
            sdata[tid] = sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) RowScales[RowId] = sdata[0];
}

__global__ void RescaleRows (matrix_type *Matrix) {
    __shared__ double rowScale;

    if (threadIdx.x == 0) {
        rowScale = RowScales[blockIdx.x];
    }
    __syncthreads();

    if (rowScale == 0.0) return;  // avoid division by zero for zero rows

    int RowId = blockIdx.x;
    int NbrFoldings = ceil(NbrColumns / (1.0 * blockDim.x));
    int NbrColumnsPerIteration = ceil(NbrColumns / (1.0 * NbrFoldings));

    for (unsigned int r = 0; r < NbrFoldings; r++) {
        int ColumnId = threadIdx.x + r * NbrColumnsPerIteration;
        int MatrixId = RowId * NbrColumns + ColumnId;
        if (MatrixId < RowId * NbrColumns + TrueNbrColumns) {
            Matrix[MatrixId] = Matrix[MatrixId] / rowScale;
        }
    }
}
#endif

__global__ void SwitchRows(matrix_type *Matrix) {
    int FoldingLength = blockDim.x;
    unsigned long int id_i = i * NbrColumns + blockIdx.x * FoldingLength + threadIdx.x;
    unsigned long int id_j = IndexOfMaximum * NbrColumns + blockIdx.x * FoldingLength + threadIdx.x;
    // if (threadIdx.x == 0) {
    // printf("Switching rows %d and %d. Max value: %i. \\n ", i, IndexOfMaximum, Matrix[id_j + j]);
    // }
    if (id_j < IndexOfMaximum * NbrColumns + TrueNbrColumns && id_i < MaxMatrixId && id_j < MaxMatrixId) {
        matrix_type temporary = Matrix[id_i];
        Matrix[id_i] = Matrix[id_j];
        Matrix[id_j] = temporary;
    }
}

__global__ void ThreadsReduceToMaxIndex(matrix_type *Matrix) {
#if FIELD_CHARACTERISTIC == 0
    __shared__ double sdata[1024];
#else
    __shared__ matrix_type sdata[1024];
#endif
    __shared__ unsigned long int idata[1024];

    // blockDim is (len+1)/2

    unsigned int NbrFoldings = gridDim.x;
    unsigned int tid = threadIdx.x;
    sdata[tid] = 0;
    idata[tid] = NbrRows;  // marks a thread/block with no remaining row

    unsigned long int RowId1 = i + tid + 2UL * blockDim.x * blockIdx.x;  // ColumnId is j
    unsigned long int RowId2 = RowId1 + blockDim.x;
    if (RowId2 < NbrRows) {
        unsigned long int MatrixId1 = RowId1 * NbrColumns + j;
        unsigned long int MatrixId2 = RowId2 * NbrColumns + j;
#if FIELD_CHARACTERISTIC == 0
        double value1 = abs(Matrix[MatrixId1]);
        double value2 = abs(Matrix[MatrixId2]);
#else
        matrix_type value1 = Matrix[MatrixId1];
        matrix_type value2 = Matrix[MatrixId2];
#endif
        if (value1 > value2) {
            idata[tid] = RowId1;
            sdata[tid] = value1;
        } else {
            idata[tid] = RowId2;
            sdata[tid] = value2;
        }
    } else if (RowId1 < NbrRows) {
        unsigned long int MatrixId1 = RowId1 * NbrColumns + j;
        idata[tid] = RowId1;
#if FIELD_CHARACTERISTIC == 0
        sdata[tid] = abs(Matrix[MatrixId1]);
#else
        sdata[tid] = Matrix[MatrixId1];
#endif
    }
    __syncthreads();

    for (unsigned int s = (blockDim.x + 1) / 2; s > 0; s = (s == 1) ? 0 : ((s + 1) >> 1)) {
        if (tid < s && tid + s < blockDim.x && idata[tid + s] < NbrRows && sdata[tid] < sdata[tid + s]) {
            idata[tid] = idata[tid + s];
            sdata[tid] = sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0 && NbrFoldings == 1) {
        IndexOfMaximum = idata[0];
    } else if (tid == 0) {
        IndicesOfMaxmiumCandidates[blockIdx.x] = idata[0];
    }
}

__global__ void BlocksReduceToMaxIndex(matrix_type *Matrix) {
#if FIELD_CHARACTERISTIC == 0
    __shared__ double sdata[1024];
#else
    __shared__ matrix_type sdata[1024];
#endif
    __shared__ unsigned long int idata[1024];

    unsigned int tid = threadIdx.x;
    sdata[tid] = 0;
    idata[tid] = NbrRows;  // marks a thread with no valid block candidate

    // Consecutive threads read consecutive candidates on each iteration.
    for (unsigned int candidate = tid; candidate < NBR_ROW_FOLDINGS; candidate += blockDim.x) {
        unsigned long int RowId = IndicesOfMaxmiumCandidates[candidate];
        if (RowId >= i && RowId < NbrRows) {
            unsigned long int MatrixId = RowId * NbrColumns + j;
#if FIELD_CHARACTERISTIC == 0
            double value = abs(Matrix[MatrixId]);
#else
            matrix_type value = Matrix[MatrixId];
#endif
            if (sdata[tid] <= value) {  // Also accepts the first valid candidate when it is zero.
                idata[tid] = RowId;
                sdata[tid] = value;
            }
        }
    }
    __syncthreads();

    for (unsigned int s = (blockDim.x + 1) / 2; s > 0; s = (s == 1) ? 0 : ((s + 1) >> 1)) {
        if (tid < s && tid + s < blockDim.x && idata[tid + s] < NbrRows && sdata[tid] < sdata[tid + s]) {
            idata[tid] = idata[tid + s];
            sdata[tid] = sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        IndexOfMaximum = idata[0];
    }
}

__global__ void IncrementCounters () {
    if (bHeadIsBiggerThanTolerance) {
        i += 1;
        j += 1;
    } else {
        j += 1;
    }
}

__global__ void CompareHeadToTolerance(matrix_type *Matrix) {
    unsigned long int MatrixId = i * NbrColumns + j;
    // printf("Head MatrixId %li. \\n ", MatrixId);
    // printf("Head MaxMatrixId %li. \\n ", MaxMatrixId);
    // printf("i, j %li, %li. \\n ", i, j);
#if FIELD_CHARACTERISTIC > 0
    if (MatrixId < MaxMatrixId && Matrix[MatrixId] != 0) {
#else
    if (MatrixId < MaxMatrixId && abs(Matrix[MatrixId]) > tolerance) {
#endif
        bHeadIsBiggerThanTolerance = true;
#if FIELD_CHARACTERISTIC > 0
        PivotInverse = inv_mod(Matrix[MatrixId]);
#elif REAL
        PivotValue = Matrix[MatrixId];
#else
        PivotValue = make_double2(Matrix[MatrixId].real(), Matrix[MatrixId].imag());
#endif
    } else {
        bHeadIsBiggerThanTolerance = false;
    }
}

__global__ void ConditionalRescaleRow(matrix_type *Matrix) {
    if (bHeadIsBiggerThanTolerance == true){
        RescaleRow(Matrix);
    }
}

__global__ void ConditionalRowReduce(matrix_type *Matrix) {
    if (bHeadIsBiggerThanTolerance == true){
        RowReduce(Matrix);
    }
}
