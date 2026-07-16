import time

import numpy
import galois

from pycoretools import mapThreads
from linac.cpp_acceleration.cpp_matmul import matmul_barrett32


def _block_diag_matmul_galois_worker(args):
    A_i, B_i, p, out_dtype = args
    GFp = galois.GF(p, compile="jit-calculate")
    C_i = A_i.view(GFp) @ B_i.view(GFp)
    return numpy.asarray(C_i, dtype=out_dtype)


def _block_diag_matmul_galois_worker_cpp(args):
    A_i, B_i, p, out_dtype = args
    C_i = matmul_barrett32(A_i, B_i, p)
    return numpy.asarray(C_i, dtype=out_dtype)


def block_diag_matmul_galois(A_blocks, B, p, cores=1, use_cpp_acceleration=True, verbose=False):
    """
    Compute C = A @ B over GF(p), where A is block diagonal with blocks A_blocks.
    Parallelises over the diagonal blocks.
    """
    total_A_cols = sum(A_i.shape[1] for A_i in A_blocks)
    total_A_rows = sum(A_i.shape[0] for A_i in A_blocks)

    assert B.shape[0] == total_A_cols

    row_offsets = numpy.cumsum([0] + [A_i.shape[0] for A_i in A_blocks])
    col_offsets = numpy.cumsum([0] + [A_i.shape[1] for A_i in A_blocks])

    tasks = [(A_i, B[col_offsets[i]:col_offsets[i + 1], :], p, B.dtype, ) for i, A_i in enumerate(A_blocks)]

    if use_cpp_acceleration:
        C_blocks = mapThreads(_block_diag_matmul_galois_worker_cpp, tasks, Cores=cores, UseParallelisation=cores > 1, verbose=verbose, )
    else:
        C_blocks = mapThreads(_block_diag_matmul_galois_worker, tasks, Cores=cores, UseParallelisation=cores > 1, verbose=verbose, )
    C = numpy.empty((total_A_rows, B.shape[1]), dtype=B.dtype)

    for i, C_i in enumerate(C_blocks):
        C[row_offsets[i]:row_offsets[i + 1], :] = C_i

    return C


def _matmul_galois_column_block(args):
    left_matrix, right_matrix_block, p, out_dtype = args
    GFp = galois.GF(p, compile="jit-calculate")
    active_inner_mask = numpy.any(right_matrix_block != 0, axis=1)
    left_matrix = left_matrix[:, active_inner_mask]
    right_matrix_block = right_matrix_block[active_inner_mask, :]
    result_block = left_matrix.view(GFp) @ right_matrix_block.view(GFp)
    return numpy.asarray(result_block, dtype=out_dtype)


def _matmul_galois_column_block_cpp(args):
    left_matrix, right_matrix_block, p, out_dtype = args
    active_inner_mask = numpy.any(right_matrix_block != 0, axis=1)
    left_matrix = left_matrix[:, active_inner_mask]
    right_matrix_block = right_matrix_block[active_inner_mask, :]
    result_block = matmul_barrett32(left_matrix, right_matrix_block, p)
    return numpy.asarray(result_block, dtype=out_dtype)


def matmul_galois_by_column_blocks(left_matrix, right_matrix, p, cores=1, use_cpp_acceleration=True, blocks_per_core=2, verbose=False):
    """Computes left_matrix @ right_matrix distributing work across cores."""
    lhs_is_vector = left_matrix.ndim == 1

    if lhs_is_vector:
        left_matrix = left_matrix.reshape(1, -1)

    assert left_matrix.shape[1] == right_matrix.shape[0]

    left_active_inner_mask = numpy.any(left_matrix != 0, axis=0)
    left_matrix = left_matrix[:, left_active_inner_mask]
    right_matrix = right_matrix[left_active_inner_mask, :]

    n_col_blocks = max(1, cores * blocks_per_core)

    column_blocks = numpy.array_split(numpy.arange(right_matrix.shape[1]), n_col_blocks, )
    column_blocks = [cols for cols in column_blocks if len(cols) != 0]

    tasks = [(left_matrix, right_matrix[:, cols[0]:cols[-1] + 1], p, left_matrix.dtype, ) for cols in column_blocks]

    if use_cpp_acceleration:
        result_blocks = mapThreads(
            _matmul_galois_column_block_cpp, tasks,
            Cores=cores, ParallelisationType="Thread", UseParallelisation=cores > 1, verbose=verbose,
        )
    else:
        result_blocks = mapThreads(_matmul_galois_column_block, tasks, Cores=cores, UseParallelisation=cores > 1, verbose=verbose, )

    result = numpy.hstack(result_blocks)

    if lhs_is_vector:
        return result[0, :]

    return result
