# Author: Giuseppe
# Created: 11/02/2021

import os
import math
import time
import numpy

from types import SimpleNamespace

from linac.pycuda_tools import cuda_set_vars_and_get_funcs, number_of_foldings, folded_number_of_columns, round_to_multiple_of
from linac.timeit_decorator import timeit

local_directory = os.path.dirname(os.path.abspath(__file__))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #


@timeit
def cuda_row_reduce(matrix, field_characteristic=0, verbose=False, _real=None, _mod64=None, *, threshold=1e-9, _debug=False):
    r"""
    Args:
        matrix (2D numpy.ndarray):
            The matrix to be cast to row-reduced echelon form.
        field_characteristic (int, optional, default: 0):
            The characteristic p of the field, or 0 for real and complex matrices.
        verbose (bool, optional, default: False):
            If True, prints additional information.
        threshold (float, optional, default: 1e-9):
            Absolute pivot cutoff after initial row normalisation; applies only to floating-point modes.
    """

    import pycuda.driver as cuda
    import pycuda.autoinit                     # noqa
    from pycuda.compiler import SourceModule   # noqa

    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")

    if _debug:  # debug - check cuda context per thread/process, useful when parallelising
        print(f"[pid {os.getpid()}] ctx={cuda.Context.get_current()}")

    # Compile Cuda Code - sets Cuda.* Functions
    NbrRows, NbrColumns = matrix.shape
    NbrRowFoldings = number_of_foldings(NbrRows, FoldingMaxLength=2048)

    # Push Matrix To Device
    if field_characteristic > 0:
        _real = True  # doesn't matter
        if _mod64 or (_mod64 is None and field_characteristic > 2 ** 32 - 1):
            matrix_cpu = matrix.astype('uint64')
            _mod64 = True
        else:
            matrix_cpu = matrix.astype('uint32')
            _mod64 = False
    else:
        _mod64 = False  # doesn't matter
        if matrix.dtype.kind == "O":  # Normalize object arrays, e.g. mpmath numbers or Fractions.
            matrix = matrix.astype("complex128")
        if _real or (_real is None and not numpy.any(matrix.imag)):
            matrix_cpu = matrix.real.astype("float64")
            _real = True
        else:  # runs with complex128
            matrix_cpu = matrix.astype("complex128")
            _real = False
    width = NbrColumns * matrix_cpu.dtype.itemsize
    height = NbrRows

    # Need alignment in order to access uint32 as 4 vector
    access_size = 16
    if width % access_size == 0:
        pad = 0
    else:
        pad = access_size - width % access_size
    pitch = width + pad
    matrix_gpu = cuda.mem_alloc(pitch * height)

    EffNbrColumns = pitch // matrix_cpu.dtype.itemsize

    # Copy matrix to device
    matrix_copier = cuda.Memcpy2D()
    matrix_copier.set_src_host(matrix_cpu)
    matrix_copier.set_dst_device(matrix_gpu)
    matrix_copier.width_in_bytes = width
    matrix_copier.src_pitch = width
    matrix_copier.dst_pitch = pitch
    matrix_copier.height = height
    matrix_copier(aligned=True)

    kernels = {}
    exec(str(cuda_set_vars_and_get_funcs(path_to_cuda_script=local_directory + "/row_reduce.cu",
                                         FIELD_CHARACTERISTIC=field_characteristic,
                                         REAL=int(_real), MOD64=int(_mod64), EXTENSION='ULL' if _mod64 else 'u')),
         locals(), kernels)
    Cuda = SimpleNamespace(**kernels)

    index_size = Cuda.Module.get_global('IndexOfMaximum')[1]  # used to recover the type, `unsigned long int`
    indices_of_maximum_candidates_gpu = cuda.mem_alloc(NbrRowFoldings * index_size)
    runtime_vars = {
        'NbrRows': NbrRows, 'NbrColumns': EffNbrColumns, 'TrueNbrColumns': NbrColumns,
        'MaxMatrixId': NbrRows * EffNbrColumns, 'NbrRowFoldings': NbrRowFoldings,
        'IndicesOfMaxmiumCandidates': int(indices_of_maximum_candidates_gpu),
    }
    if field_characteristic == 0:
        row_scales_gpu = cuda.mem_alloc(NbrRows * numpy.dtype('float64').itemsize)
        runtime_vars['RowScales'] = int(row_scales_gpu)
        cuda.memcpy_htod(Cuda.Module.get_global('tolerance')[0], numpy.array(threshold, dtype='float64'))

    for name, value in runtime_vars.items():
        address, size = Cuda.Module.get_global(name)
        cuda.memcpy_htod(address, numpy.array(value, dtype=f'u{size}'))

    if field_characteristic == 0:  # Set The Row Scales Array On The Gpu
        Cuda.SetRowScales(matrix_gpu, block=(int(math.ceil(folded_number_of_columns(EffNbrColumns, FoldingMaxLength=2048) / 2.0)), 1, 1), grid=(NbrRows, 1))
        Cuda.RescaleRows(matrix_gpu, block=(int(math.ceil(folded_number_of_columns(EffNbrColumns))), 1, 1), grid=(NbrRows, 1))

    time_on_gpu, time_pivoting, time_compare, time_rescale, time_reduce, time_increment = [], [], [], [], [], []

    # Reduction To Reduced Echelon Form
    for i in range(NbrColumns):

        if verbose:  # perhaps limit printing rate
            print(f"\r@{i}/{max(NbrRows, NbrColumns)}               ", end="")

        time_on_gpu += [-time.time()]

        time_pivoting += [-time.time()]
        # Scaled Partial Pivoting - for finite fields partial rook pivoting would be equally good
        Cuda.ThreadsReduceToMaxIndex(matrix_gpu,
                                     block=(int(math.ceil(folded_number_of_columns(NbrRows, FoldingMaxLength=2048) / 2.0)), 1, 1),
                                     grid=(NbrRowFoldings, 1))
        if NbrRowFoldings > 1:
            Cuda.BlocksReduceToMaxIndex(matrix_gpu, block=(min(1024, int(math.ceil(NbrRowFoldings / 2.0))), 1, 1), grid=(1, 1))
        Cuda.SwitchRows(matrix_gpu, block=(folded_number_of_columns(NbrColumns), 1, 1), grid=(number_of_foldings(NbrColumns), 1))
        time_pivoting[-1] += time.time()

        time_compare += [-time.time()]
        Cuda.CompareHeadToTolerance(matrix_gpu, block=(1, 1, 1), grid=(1, 1))
        time_compare[-1] += time.time()

        time_rescale += [-time.time()]
        Cuda.ConditionalRescaleRow(matrix_gpu, block=(folded_number_of_columns(NbrColumns), 1, 1), grid=(number_of_foldings(NbrColumns), 1))
        time_rescale[-1] += time.time()

        if i == NbrColumns:
            break

        time_reduce += [-time.time()]
        Cuda.ConditionalRowReduce(matrix_gpu, block=(round_to_multiple_of(folded_number_of_columns(EffNbrColumns - i, 512), 32), 1, 1), grid=(NbrRows, 1))
        time_reduce[-1] += time.time()

        time_increment += [-time.time()]
        # Increment Mirrored Counters
        Cuda.IncrementCounters(block=(1, 1, 1), grid=(1, 1))
        time_increment[-1] += time.time()

        time_on_gpu[-1] += time.time()

    if verbose:
        print("\rTime elapsed on gpu: ", sum(time_on_gpu), ". ", end="\n")
        print("time_pivoting", sum(time_pivoting), end="\n")
        print("time_compare", sum(time_compare), end="\n")
        print("time_rescale", sum(time_rescale), end="\n")
        print("time_reduce", sum(time_reduce), end="\n")
        print("time_increment", sum(time_increment), end="\n")

    # Pull Matrix From Device
    matrix_copier = cuda.Memcpy2D()
    matrix_copier.set_src_device(matrix_gpu)
    matrix_copier.set_dst_host(matrix_cpu)
    matrix_copier.width_in_bytes = width
    matrix_copier.src_pitch = pitch
    matrix_copier.dst_pitch = width
    matrix_copier.height = height
    matrix_copier(aligned=True)

    return matrix_cpu
